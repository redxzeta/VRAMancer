// Package llamacpp runs models as llama-server processes, one per model.
//
// Load spawns `llama-server --model ... --port N` in its own process group,
// tees its output to a log file and polls GET /health until it answers 200.
// Stop signals the direct child and escalates after
// runtime.StopGrace. No VRAM knowledge lives here: the scheduler measures
// the process through the GPU monitor by PID.
package llamacpp

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	goruntime "runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/redxzeta/VRAMancer/internal/config"
	"github.com/redxzeta/VRAMancer/internal/model"
	"github.com/redxzeta/VRAMancer/internal/runtime"
)

// Runtime implements runtime.Runtime for llama.cpp.
type Runtime struct {
	binary string

	loadTimeout time.Duration
	logDir      string

	// HealthInterval is the poll period while waiting for readiness.
	HealthInterval time.Duration
	// Env is appended to the child environment (e.g. CUDA_VISIBLE_DEVICES).
	Env []string
	// Registry, when set, records live children for orphan cleanup.
	Registry *Registry
	// tailLines is how many log lines are attached to a load error.
	tailLines int

	versionOnce sync.Once
	version     string
}

var errWarmupOOM = errors.New("device out of memory during warmup")

// versionTimeout bounds `llama-server --version`. A CUDA build initialises
// the driver to list devices first, which takes a fraction of a second.
const versionTimeout = 5 * time.Second

// Version implements runtime.Versioned: "b<build>-<commit>", plus the GPU
// backends the binary loaded ("b11060-a1b2c3d+CUDA"). The binary is asked
// once; "" if it does not answer in time or prints no version line.
func (r *Runtime) Version() string {
	r.versionOnce.Do(func() {
		ctx, cancel := context.WithTimeout(context.Background(), versionTimeout)
		defer cancel()
		cmd := exec.CommandContext(ctx, r.binary, "--version")
		cmd.Env = childEnv(r.Env)
		cmd.WaitDelay = time.Second
		var out bytes.Buffer
		log := &boundedLog{file: &out, remaining: 64 << 10}
		cmd.Stdout, cmd.Stderr = log, log
		_ = cmd.Run()
		r.version = parseVersion(out.String())
	})
	return r.version
}

var (
	// "version: 11060 (a1b2c3d)" (older builds) or
	// "version: 0.4.1-dev (build 11060, commit 426090367)" (b11060).
	versionLine = regexp.MustCompile(`(?m)^version:\s*(?:(\d+)\s*\(([0-9a-f]+)\)|\S+\s*\(build\s+(\d+),\s*commit\s+([0-9a-f]+)\))`)
	backendLine = regexp.MustCompile(`(?m)^load_backend: loaded (\S+) backend`)
)

// parseVersion extracts the build identity from `llama-server --version`:
//
//	0.00.000.204 I srv  llama_server: initializing ...
//	version: 0.4.1-dev (build 11060, commit 426090367)
//	built with GNU 13.3.0 for Linux x86_64
//
// Builds with dynamically loaded backends also print "load_backend: loaded
// CUDA backend from ..."; the CPU backend is always present and left out.
func parseVersion(out string) string {
	m := versionLine.FindStringSubmatch(out)
	if m == nil {
		return ""
	}
	build, commit := m[1], m[2]
	if build == "" {
		build, commit = m[3], m[4]
	}
	id := "b" + build + "-" + commit
	seen := map[string]bool{}
	var backends []string
	for _, b := range backendLine.FindAllStringSubmatch(out, -1) {
		if name := b[1]; name != "CPU" && !seen[name] {
			seen[name] = true
			backends = append(backends, name)
		}
	}
	sort.Strings(backends)
	if len(backends) > 0 {
		id += "+" + strings.Join(backends, "+")
	}
	return id
}

// New creates a runtime from its config entry. logDir receives one bounded file per model.
func New(rc config.Runtime, logDir string) *Runtime {
	return &Runtime{

		binary: rc.Binary,

		loadTimeout:    rc.LoadTimeout,
		logDir:         logDir,
		HealthInterval: 200 * time.Millisecond,
		tailLines:      50,
	}
}

// Args builds the llama-server command line for spec on port.
func (r *Runtime) Args(spec *model.Spec, port int) []string {
	args := []string{
		"--model", spec.Path,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--ctx-size", strconv.Itoa(spec.Ctx),
		"--parallel", strconv.Itoa(spec.Parallel),
		"--alias", spec.ID,
		"--no-webui",
	}
	if !hasFlag(spec.LaunchArgs(), "-ngl", "--gpu-layers", "--n-gpu-layers") {
		args = append(args, "--n-gpu-layers", "999")
	}
	if spec.MMProj != "" {
		args = append(args, "--mmproj", spec.MMProj)
	} else {
		// Newer llama-server auto-downloads mmproj for known VL models; we
		// never want network access from the runtime.
		args = append(args, "--no-mmproj-auto")
	}
	if spec.HasCapability(config.CapEmbedding) && !spec.HasCapability(config.CapChat) && !spec.HasCapability(config.CapCompletion) {
		args = append(args, "--embedding")
	}
	args = append(args, spec.LaunchArgs()...)
	return args
}

func hasFlag(args []string, names ...string) bool {
	for _, a := range args {
		for _, n := range names {
			if a == n || strings.HasPrefix(a, n+"=") {
				return true
			}
		}
	}
	return false
}

// Load implements runtime.Runtime.
func (r *Runtime) Load(ctx context.Context, spec *model.Spec, port int) (runtime.Instance, error) {
	if r.loadTimeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, r.loadTimeout)
		defer cancel()
	}

	if !spec.Unchanged() {
		return nil, errors.New("launch files changed; restart required")
	}
	var logFile *os.File
	if r.logDir != "" {
		if err := os.MkdirAll(r.logDir, 0o700); err != nil {
			return nil, fmt.Errorf("llamacpp: log dir: %w", err)
		}
		name := filepath.Join(r.logDir, sanitize(spec.ID)+".log")
		f, err := os.OpenFile(name, os.O_CREATE|os.O_WRONLY|os.O_TRUNC|syscall.O_NOFOLLOW, 0o600)
		if err != nil {
			return nil, fmt.Errorf("llamacpp: open log: %w", err)
		}
		logFile = f
	}

	args := r.Args(spec, port)
	cmd := exec.Command(r.binary, args...)
	cmd.Env = childEnv(r.Env)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true, Pdeathsig: syscall.SIGKILL}
	// Do not tie the child's lifetime to ctx: ctx bounds the *load*, and a
	// timed-out load is killed explicitly below.

	tail := newTail(r.tailLines)
	cmd.WaitDelay = time.Second
	output := &boundedLog{tail: tail, remaining: 4 << 20}
	if logFile != nil {
		output.file = logFile
	}
	cmd.Stdout = output
	cmd.Stderr = output
	// Linux delivers Pdeathsig when the creating thread exits. Pin that
	// thread until Wait, including the interval before registration.
	started := make(chan error, 1)
	registered := make(chan struct{})
	exited := make(chan error, 1)
	go func() {
		goruntime.LockOSThread()
		defer goruntime.UnlockOSThread()
		err := cmd.Start()
		started <- err
		if err == nil {
			<-registered
			exited <- cmd.Wait()
		}
	}()
	if err := <-started; err != nil {
		if logFile != nil {
			logFile.Close()
		}
		return nil, fmt.Errorf("llamacpp start: %w", err)
	}

	inst := &Instance{
		addr: "127.0.0.1:" + strconv.Itoa(port),
		cmd:  cmd,
		done: make(chan struct{}),
		tail: tail,

		client: &http.Client{Timeout: 2 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }},
	}
	var registration error
	if r.Registry != nil {
		registration = r.Registry.Add(RegistryEntry{PID: inst.PID(), Model: spec.ID, Port: port, Binary: r.binary}, args)
	}
	close(registered)
	go func() {
		err := <-exited
		tail.finish()
		if logFile != nil {
			if closeErr := logFile.Close(); closeErr != nil {
				slog.Warn("child log close failed")
			}
		}
		inst.setErr(err)
		if r.Registry != nil {
			if err := r.Registry.Remove(inst.PID()); err != nil {
				slog.Error("child registry cleanup failed; verify state on restart")
			}
		}
		close(inst.done)
	}()
	abort := func(cause error) (runtime.Instance, error) {
		if err := inst.Stop(context.Background()); err != nil {
			return inst, errors.Join(cause, err)
		}
		return nil, cause
	}
	if registration != nil {
		return abort(fmt.Errorf("record child: %w", registration))
	}
	loadError := func(cause error) *LoadError {
		return &LoadError{Model: spec.ID, Cause: cause, tail: tail.String(), Summary: tail.Summary()}
	}
	// Wait for readiness.
	tick := time.NewTicker(r.HealthInterval)
	defer tick.Stop()
	for {
		select {
		case <-inst.done:
			return nil, loadError(fmt.Errorf("exited during load: %v", inst.Err()))
		case <-ctx.Done():
			if errors.Is(ctx.Err(), context.DeadlineExceeded) {
				return abort(loadError(runtime.ErrLoadTimeout))
			}
			return abort(ctx.Err())
		case <-tick.C:
			if ownsListener(inst.PID(), port) && inst.Health(ctx) == nil {
				if tail.OOMs() > 0 {
					return abort(loadError(errWarmupOOM))
				}
				if !spec.Unchanged() {
					return abort(errors.New("launch files changed during start"))
				}

				return inst, nil
			}
		}
	}
}

// LoadError keeps diagnostic detail local. The API maps it to a stable error.
type LoadError struct {
	Model   string
	Cause   error
	Summary string // most relevant output line (last error, else last line)
	tail    string
}

func (e *LoadError) Error() string {
	if e.Summary != "" {
		return fmt.Sprintf("llamacpp: %s %v: %s", e.Model, e.Cause, e.Summary)
	}
	return fmt.Sprintf("llamacpp: %s %v", e.Model, e.Cause)
}

func (e *LoadError) Unwrap() error { return e.Cause }

// Tail returns the last lines of llama-server output.
func (e *LoadError) Tail() string { return e.tail }

// OOM reports whether the output indicates the device ran out of memory.
func (e *LoadError) OOM() bool {
	return errors.Is(e.Cause, errWarmupOOM) || looksLikeOOM(e.Summary) || looksLikeOOM(e.tail)
}

// looksLikeOOM recognizes runtime allocation failures.
func looksLikeOOM(s string) bool {
	l := strings.ToLower(s)
	return strings.Contains(l, "out of memory") ||
		(strings.Contains(l, "failed to allocate") && (strings.Contains(l, "cuda") || strings.Contains(l, "buffer"))) ||
		strings.Contains(l, "unable to allocate") ||
		strings.Contains(l, "insufficient memory") ||
		strings.Contains(l, "erroroutofmemory")
}

// Instance is one llama-server process.
type Instance struct {
	addr string
	cmd  *exec.Cmd

	tail *tail

	client *http.Client

	done    chan struct{}
	errMu   sync.Mutex
	err     error
	stopMu  sync.Mutex
	stopped bool
}

func (i *Instance) Addr() string { return i.addr }
func (i *Instance) PID() int     { return i.cmd.Process.Pid }

func (i *Instance) Done() <-chan struct{} { return i.done }

// OOMs implements runtime.OOMReporter.
func (i *Instance) OOMs() int { return i.tail.OOMs() }

func (i *Instance) Err() error {
	i.errMu.Lock()
	defer i.errMu.Unlock()
	return i.err
}

func (i *Instance) setErr(err error) {
	i.errMu.Lock()
	defer i.errMu.Unlock()
	i.err = err
}

// Health implements runtime.Instance. llama-server answers 503 while the
// model is still loading and 200 once slots are available.
func (i *Instance) Health(ctx context.Context) error {
	select {
	case <-i.done:
		return errors.New("llamacpp: process exited")
	default:
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://"+i.addr+"/health", nil)
	if err != nil {
		return err
	}
	resp, err := i.client.Do(req)
	if err != nil {
		return err
	}
	io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("llamacpp: health %d", resp.StatusCode)
	}
	return nil
}

// Stop implements runtime.Instance: SIGTERM to the direct child, then
// SIGKILL after runtime.StopGrace. Safe to call more than once.
func (i *Instance) Stop(ctx context.Context) error {
	i.stopMu.Lock()
	already := i.stopped
	i.stopped = true
	i.stopMu.Unlock()

	select {
	case <-i.done:
		return nil
	default:
	}
	if !already {
		if err := i.cmd.Process.Signal(syscall.SIGTERM); err != nil && !errors.Is(err, os.ErrProcessDone) {
			return fmt.Errorf("llamacpp: SIGTERM: %w", err)
		}
	}
	grace := time.NewTimer(runtime.StopGrace)
	defer grace.Stop()
	select {
	case <-i.done:
		return nil
	case <-grace.C:
	case <-ctx.Done():
	}
	if err := i.cmd.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
		return err
	}
	select {
	case <-i.done:
		return nil
	case <-time.After(5 * time.Second):
		return errors.New("llamacpp: process did not exit after SIGKILL")
	}
}

// ---- helpers ----

// tail keeps the last n lines of the child's output for error messages.
type tail struct {
	mu       sync.Mutex
	n        int
	lines    []string
	buf      []byte
	firstOOM string // retained even when the diagnostic tail rolls over
	ooms     int    // out-of-memory lines seen, over the whole output
}

func newTail(n int) *tail { return &tail{n: n} }

func (t *tail) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	n := len(p)
	for len(p) > 0 {
		end := bytes.IndexByte(p, '\n')
		if end < 0 {
			end = len(p)
		}
		size := min(4096-len(t.buf), end)
		t.buf = append(t.buf, p[:size]...)
		p = p[size:]
		if size == end && len(p) > 0 {
			p = p[1:]
		} else if len(t.buf) < 4096 {
			break
		}
		t.push(string(t.buf))
		t.buf = t.buf[:0]
	}
	return n, nil
}

// A crashing process may exit without a final newline.
func (t *tail) finish() {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.buf) > 0 {
		t.push(string(t.buf))
		t.buf = nil
	}
}

func (t *tail) push(line string) {
	if looksLikeOOM(line) {
		if t.ooms == 0 {
			t.firstOOM = line
		}
		t.ooms++
	}
	t.lines = append(t.lines, line)
	if len(t.lines) > t.n {
		t.lines = t.lines[len(t.lines)-t.n:]
	}
}

// OOMs counts out-of-memory lines in the output so far.
func (t *tail) OOMs() int {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.ooms
}

// Summary picks the first allocation error or a recent diagnostic.
func (t *tail) Summary() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	lines := append([]string(nil), t.lines...)
	if len(t.buf) > 0 {
		lines = append(lines, string(t.buf))
	}
	if t.firstOOM != "" {
		lines = append([]string{t.firstOOM}, lines...)
	}
	for _, raw := range lines {
		if looksLikeOOM(raw) {
			if f := strings.Fields(strings.TrimSpace(raw)); len(f) > 2 && f[1] == "E" {
				return strings.Join(f[2:], " ")
			}
			return strings.TrimSpace(raw)
		}
	}
	var last, lastErr string
	for _, raw := range lines {
		l := strings.TrimSpace(raw)
		if l == "" {
			continue
		}
		last = l
		// llama.cpp log format: "<time> E <component> message"
		if f := strings.Fields(l); len(f) > 2 && f[1] == "E" {
			return strings.TrimSpace(strings.Join(f[2:], " "))
		}
		if strings.Contains(strings.ToLower(l), "error") {
			lastErr = l
		}
	}
	if lastErr != "" {
		return lastErr
	}
	return last
}

func (t *tail) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	lines := append([]string(nil), t.lines...)
	if len(t.buf) > 0 {
		lines = append(lines, string(t.buf))
	}
	if len(lines) == 0 {
		return "(no output)"
	}
	var b strings.Builder
	w := bufio.NewWriter(&b)
	fmt.Fprintf(w, "--- last %d lines of llama-server output ---\n", len(lines))
	for _, l := range lines {
		fmt.Fprintln(w, l)
	}
	w.Flush()
	return b.String()
}

func sanitize(s string) string {
	return strings.Map(func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '-', r == '_', r == '.':
			return r
		}
		return '_'
	}, s)
}

// Never let a disk failure break the child's stdout pipe. Continue
// scanning for OOM messages after the on-disk log reaches its cap.
type boundedLog struct {
	tail      *tail
	file      io.Writer
	remaining int
}

func (l *boundedLog) Write(p []byte) (int, error) {
	if l.tail != nil {
		l.tail.Write(p)
	}
	if l.remaining > 0 && l.file != nil {
		n := min(len(p), l.remaining)
		if written, err := l.file.Write(p[:n]); err != nil || written != n {
			slog.Warn("child log unavailable")
			l.remaining = 0
		} else {
			l.remaining -= n
		}
	}
	return len(p), nil
}

func childEnv(extra []string) []string {
	var out []string
	for _, v := range os.Environ() {
		if strings.HasPrefix(v, "VRAMANCER_") || strings.HasPrefix(v, "LLAMA_ARG_") {
			continue
		}
		out = append(out, v)
	}
	return append(out, extra...)
}

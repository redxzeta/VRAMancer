// Package config loads, defaults and validates the VRAMancer YAML config.
//
// The config is pure data: it does not touch the filesystem beyond reading
// the file itself. Path existence is checked separately via CheckFiles so
// that tests and the simulation runtime can run without any model files.
package config

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/netip"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"

	"go.yaml.in/yaml/v3"

	"github.com/redxzeta/VRAMancer/internal/job"
)

// Runtime types known to the process supervisor.
const (
	RuntimeLlamaCpp   = "llamacpp"
	RuntimeSimulation = "simulation"
)

// Capabilities a model may declare. They gate which endpoints may target it.
const (
	CapChat       = "chat"
	CapCompletion = "completion"
	CapEmbedding  = "embedding"
	CapVision     = "vision"
	CapAudio      = "audio"
)

var knownCapabilities = map[string]bool{
	CapChat: true, CapCompletion: true, CapEmbedding: true, CapVision: true, CapAudio: true,
}

// Config is the root configuration.
type Config struct {
	Server   Server             `yaml:"server"`
	GPU      GPU                `yaml:"gpu"`
	Runtimes map[string]Runtime `yaml:"runtimes"`
	Models   map[string]Model   `yaml:"models"`
	Families map[string]Family  `yaml:"families"`
	Policy   Policy             `yaml:"policy"`

	// StateDir is where profiles.json and child logs live. Not set from YAML;
	// resolved from $XDG_STATE_HOME or --state-dir.
	StateDir string `yaml:"-"`
}

type Server struct {
	AdminListen string `yaml:"admin_listen"`
	Listen      string `yaml:"listen"`
	// AllowedHosts adds HTTP hostnames/IPs (without ports) to loopback and
	// the concrete listen host. Wildcard listen addresses add no hosts.
	AllowedHosts []string `yaml:"allowed_hosts"`
}

type GPU struct {
	Device string `yaml:"device"`
	// VRAMLimitMB caps the budget below the physical total. nil = no cap.
	VRAMLimitMB *int `yaml:"vram_limit_mb"`
	// HeadroomMB is subtracted from the budget to absorb fragmentation and
	// compute buffers not attributed to a process.
	HeadroomMB   int           `yaml:"headroom_mb"`
	PollInterval time.Duration `yaml:"poll_interval"`
	// SimulatedTotalMB is the capacity of the simulated device (device: simulation).
	SimulatedTotalMB int `yaml:"simulated_total_mb"`
}

type Runtime struct {
	// Type selects the adapter (llamacpp | simulation). Defaults to the map key.
	Type        string        `yaml:"type"`
	Binary      string        `yaml:"binary"`
	PortRange   [2]int        `yaml:"port_range"`
	LoadTimeout time.Duration `yaml:"load_timeout"`
	DefaultArgs []string      `yaml:"default_args"`
	// SimulatedRequestDelay is how long a simulated instance takes per request.
	SimulatedRequestDelay time.Duration `yaml:"simulated_request_delay"`
}

type Model struct {
	Runtime      string   `yaml:"runtime"`
	Path         string   `yaml:"path"`
	MMProj       string   `yaml:"mmproj"`
	Capabilities []string `yaml:"capabilities"`
	// Ctx is the total context pool shared by all slots (llama-server
	// --ctx-size). Parallel is the slot count (--parallel) and therefore the
	// model's request concurrency.
	Ctx      int      `yaml:"ctx"`
	Parallel int      `yaml:"parallel"`
	Args     []string `yaml:"args"`
	Aliases  []string `yaml:"aliases"`
	// Pinned models are preloaded, restored after crashes, and protected
	// from normal eviction. Automatic recovery respects the circuit breaker.
	Pinned bool `yaml:"pinned"`
	// Preload retries startup loading until Ready but leaves the model evictable.
	Preload bool `yaml:"preload"`

	// Simulation knobs (ignored by real runtimes). Let tests and demos
	// describe a model's footprint without a file on disk.
	SimulatedVRAMMB int           `yaml:"simulated_vram_mb"`
	SimulatedLoad   time.Duration `yaml:"simulated_load_time"`
}

// Family groups variants of one model (sizes or quants of the same weights,
// one prompt format) under one name. A request for the family is served by
// the variant the scheduler can run with the least disruption, never below
// the quality the request asks for. Each tier names one configured model;
// at least one tier is required.
type Family struct {
	Preferred string   `yaml:"preferred"`
	Balanced  string   `yaml:"balanced"`
	Compact   string   `yaml:"compact"`
	Aliases   []string `yaml:"aliases"`
}

// Quality is the minimum tier a family request accepts.
type Quality string

const (
	QualityPreferred Quality = "preferred"
	QualityBalanced  Quality = "balanced"
	QualityCompact   Quality = "compact"
)

// ParseQuality validates a user-supplied quality ("" = compact, any tier).
func ParseQuality(s string) (Quality, error) {
	switch q := Quality(s); q {
	case "":
		return QualityCompact, nil
	case QualityPreferred, QualityBalanced, QualityCompact:
		return q, nil
	}
	return "", fmt.Errorf("unknown quality %q (want preferred, balanced or compact)", s)
}

// Variants returns the family's models best first, down to and including
// tier min.
func (f Family) Variants(min Quality) []string {
	var out []string
	for _, t := range []struct {
		q  Quality
		id string
	}{{QualityPreferred, f.Preferred}, {QualityBalanced, f.Balanced}, {QualityCompact, f.Compact}} {
		if t.id != "" {
			out = append(out, t.id)
		}
		if t.q == min {
			break
		}
	}
	return out
}

type Policy struct {
	DefaultClass                    job.Class                 `yaml:"default_class"`
	Classes                         map[job.Class]ClassPolicy `yaml:"classes"`
	InteractiveIdleBeforeBackground time.Duration             `yaml:"interactive_idle_before_background"`
	// BackgroundMaxStarvation bounds how long background/batch work can be
	// held back by continuous interactive traffic. Once a background job
	// has made no progress for this long, one background step at a time may
	// run alongside interactive work. Unset = 3s; "0s" disables the
	// guarantee (strict exclusivity). A pointer so that 0 and unset differ.
	BackgroundMaxStarvation *time.Duration `yaml:"background_max_starvation"`
	// BackgroundShare caps how much of the time under continuous interactive
	// load one background/batch step may run alongside it, once
	// background_max_starvation has let it in. After a step of length d the
	// next one waits d*(1/share - 1), so steps of any length add up to the
	// share. Default 0.5, valid range (0, 1].
	BackgroundShare    *float64 `yaml:"background_share"`
	EmbeddingChunkSize int      `yaml:"embedding_chunk_size"`
	// Eviction chooses victims among the models the residency rules allow:
	// "cost" (default) keeps the models that would be expensive to lose,
	// weighing reload time by recent demand; "lru" evicts the least recently
	// used first.
	Eviction string `yaml:"eviction"`
	// MinResidency keeps models from pushing each other out on every step:
	// batch work does not evict a model background used this recently, and
	// a model loaded for background (batch) work is not replaced by other
	// background (batch) work before it has been resident this long.
	// Interactive work is not affected. Unset = 30s; "0s" disables.
	MinResidency *time.Duration `yaml:"min_residency"`
	// BatchMaxStarvation bounds how long batch work waits behind
	// background. A batch job that has made no progress for this long gets
	// one step even while background has work queued, and may evict a model
	// background is using (never a hot or pinned one). Unset = 2m; "0s"
	// disables the bound (batch runs only when background leaves room).
	BatchMaxStarvation *time.Duration `yaml:"batch_max_starvation"`
}

// BatchMaxStarvationOrDefault returns the effective batch_max_starvation.
func (p Policy) BatchMaxStarvationOrDefault() time.Duration {
	if p.BatchMaxStarvation == nil {
		return 2 * time.Minute
	}
	return *p.BatchMaxStarvation
}

// Eviction policies.
const (
	EvictionCost = "cost"
	EvictionLRU  = "lru"
)

// MaxStarvation returns the effective background_max_starvation.
func (p Policy) MaxStarvation() time.Duration {
	if p.BackgroundMaxStarvation == nil {
		return 3 * time.Second
	}
	return *p.BackgroundMaxStarvation
}

// BackgroundShareOrDefault returns the effective background_share.
func (p Policy) BackgroundShareOrDefault() float64 {
	if p.BackgroundShare == nil {
		return 0.5
	}
	return *p.BackgroundShare
}

// MinResidencyOrDefault returns the effective min_residency.
func (p Policy) MinResidencyOrDefault() time.Duration {
	if p.MinResidency == nil {
		return 30 * time.Second
	}
	return *p.MinResidency
}

type ClassPolicy struct {
	Priority int `yaml:"priority"`
	// HotTTL only applies to interactive: how long after the last interactive
	// use a model stays "hot" (protected from eviction by lower classes).
	HotTTL time.Duration `yaml:"hot_ttl"`
}

// Default returns a config with every default applied and no models.
func Default() *Config {
	c := &Config{}
	c.applyDefaults()
	return c
}

// Load reads, defaults and validates a config file.
func Load(path string) (*Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	c, err := Parse(raw)
	if err == nil && len(c.Models) == 0 {
		return nil, errors.New("configure at least one model")
	}
	return c, err
}

// Parse decodes YAML bytes, applies defaults and validates.
func Parse(raw []byte) (*Config, error) {
	var c Config
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true) // typos in keys are errors, not silent no-ops
	if err := dec.Decode(&c); err != nil && !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("parse config: %w", err)
	}
	if err := dec.Decode(new(any)); !errors.Is(err, io.EOF) {
		return nil, errors.New("expected a single YAML document")
	}
	c.applyDefaults()
	if err := c.Validate(); err != nil {
		return nil, err
	}
	return &c, nil
}

func (c *Config) applyDefaults() {
	if c.Server.AdminListen == "" {
		c.Server.AdminListen = "127.0.0.1:8081"
	}
	if c.Server.Listen == "" {
		c.Server.Listen = "127.0.0.1:8080"
	}
	if c.GPU.Device == "" {
		c.GPU.Device = "nvidia:0"
	}
	if c.GPU.HeadroomMB == 0 {
		c.GPU.HeadroomMB = 512
	}
	if c.GPU.PollInterval == 0 {
		c.GPU.PollInterval = 500 * time.Millisecond
	}
	if c.GPU.SimulatedTotalMB == 0 {
		c.GPU.SimulatedTotalMB = 16384
	}

	if c.Runtimes == nil {
		c.Runtimes = map[string]Runtime{}
	}
	for name, rt := range c.Runtimes {
		if rt.Type == "" {
			rt.Type = name
		}
		if rt.PortRange == [2]int{} {
			rt.PortRange = [2]int{41000, 41999}
		}
		if rt.LoadTimeout == 0 {
			rt.LoadTimeout = 120 * time.Second
		}
		if rt.Type == RuntimeSimulation && rt.SimulatedRequestDelay == 0 {
			rt.SimulatedRequestDelay = 50 * time.Millisecond
		}
		c.Runtimes[name] = rt
	}

	if c.Models == nil {
		c.Models = map[string]Model{}
	}
	for id, m := range c.Models {
		if m.Ctx == 0 {
			m.Ctx = 4096
		}
		if m.Parallel == 0 {
			m.Parallel = 1
		}
		if m.Pinned {
			m.Preload = true
		}
		m.Path = expandHome(m.Path)
		m.MMProj = expandHome(m.MMProj)
		c.Models[id] = m
	}

	if c.Policy.DefaultClass == "" {
		c.Policy.DefaultClass = job.Interactive
	}
	if c.Policy.Classes == nil {
		c.Policy.Classes = map[job.Class]ClassPolicy{}
	}
	defaults := map[job.Class]ClassPolicy{
		job.Interactive: {Priority: 100, HotTTL: 5 * time.Minute},
		job.Background:  {Priority: 30},
		job.Batch:       {Priority: 10},
	}
	for cls, d := range defaults {
		p, ok := c.Policy.Classes[cls]
		if !ok {
			c.Policy.Classes[cls] = d
			continue
		}
		if p.Priority == 0 {
			p.Priority = d.Priority
		}
		if p.HotTTL == 0 {
			p.HotTTL = d.HotTTL
		}
		c.Policy.Classes[cls] = p
	}
	if c.Policy.InteractiveIdleBeforeBackground == 0 {
		c.Policy.InteractiveIdleBeforeBackground = 2 * time.Second
	}
	if c.Policy.EmbeddingChunkSize == 0 {
		c.Policy.EmbeddingChunkSize = 32
	}
	if c.Policy.Eviction == "" {
		c.Policy.Eviction = EvictionCost
	}
}

// Validate checks internal consistency. It never touches the filesystem.
func (c *Config) Validate() error {
	var errs []error
	add := func(format string, a ...any) { errs = append(errs, fmt.Errorf(format, a...)) }

	for _, addr := range []string{c.Server.Listen, c.Server.AdminListen} {
		ap, err := netip.ParseAddrPort(addr)
		if err != nil || !ap.Addr().IsLoopback() || ap.Port() == 0 {
			add("server: require a literal loopback address and port")
		}
	}
	if c.Server.Listen == c.Server.AdminListen {
		add("server: use separate admin and inference ports")
	}
	if c.GPU.SimulatedTotalMB <= 0 || c.GPU.SimulatedTotalMB > 1<<30 || c.GPU.HeadroomMB > 1<<30 {
		add("invalid GPU memory bounds")
	}
	for _, host := range c.Server.AllowedHosts {
		if !validServerHost(host) {
			add("server.allowed_hosts %q: want a hostname or IP without a scheme, port or wildcard", host)
		}
	}

	if c.GPU.HeadroomMB < 0 {
		add("gpu.headroom_mb must be >= 0")
	}
	minPoll := 100 * time.Millisecond
	if c.GPU.Device == "simulation" {
		minPoll = 5 * time.Millisecond
	}
	if c.GPU.PollInterval > 5*time.Second || c.GPU.PollInterval < minPoll {
		add("gpu.poll_interval must be > 0 (%s to 5s)", minPoll)
	}
	if c.GPU.VRAMLimitMB != nil && *c.GPU.VRAMLimitMB <= 0 {
		add("gpu.vram_limit_mb must be > 0 when set")
	}
	if !validDevice(c.GPU.Device) {
		add("gpu.device %q: want nvidia:<index> or simulation", c.GPU.Device)
	}

	for name, rt := range c.Runtimes {
		if (rt.Type == RuntimeSimulation) != (c.GPU.Device == "simulation") {
			add("runtimes.%s: simulation monitor and runtime must be paired", name)
		}
		switch rt.Type {
		case RuntimeLlamaCpp:
			if rt.Binary == "" {
				add("runtimes.%s.binary is required", name)
			}
		case RuntimeSimulation:
		default:
			add("runtimes.%s.type %q: want llamacpp or simulation", name, rt.Type)
		}
		lo, hi := rt.PortRange[0], rt.PortRange[1]
		if lo < 1024 || hi > 65535 || lo > hi {
			add("runtimes.%s.port_range [%d, %d] is invalid", name, lo, hi)
		}
		if rt.LoadTimeout <= 0 {
			add("runtimes.%s.load_timeout must be > 0", name)
		}
	}

	// Models and families share a request namespace. IDs also appear in headers.
	seen := map[string]string{}
	register := func(owner, name string) {
		switch {
		case strings.TrimSpace(name) == "" || strings.IndexFunc(name, unicode.IsControl) >= 0:
			add("%s: invalid empty name or control character", owner)
		case strings.Contains(name, "@"):
			add("%s: %q must not contain '@' (reserved for class suffix)", owner, name)
		case seen[name] != "":
			add("%s: %q already used by %s", owner, name, seen[name])
		default:
			seen[name] = owner
		}
	}
	for _, id := range slices.Sorted(maps.Keys(c.Models)) {
		m := c.Models[id]
		register("models."+id, id)
		for _, a := range m.Aliases {
			register("models."+id+".aliases", a)
		}
		rt, ok := c.Runtimes[m.Runtime]
		if !ok {
			add("models.%s.runtime %q is not defined in runtimes", id, m.Runtime)
		}
		if m.Path == "" && rt.Type != RuntimeSimulation {
			add("models.%s.path is required", id)
		}
		if ok && rt.Type == RuntimeSimulation && m.SimulatedVRAMMB <= 0 {
			add("models.%s.simulated_vram_mb must be > 0 for simulation runtimes", id)
		}
		if len(m.Capabilities) == 0 {
			add("models.%s.capabilities must not be empty", id)
		}
		for _, cap := range m.Capabilities {
			if !knownCapabilities[cap] {
				add("models.%s.capabilities: unknown %q", id, cap)
			}
		}
		if (m.HasCapability(CapVision) || m.HasCapability(CapAudio)) && !m.HasCapability(CapChat) {
			add("models.%s: vision and audio require chat", id)
		}
		if m.HasCapability(CapEmbedding) && len(m.Capabilities) != 1 {
			add("models.%s: use a dedicated embedding model", id)
		}
		if len(id) > 128 || id == "." || id == ".." || strings.ContainsAny(id, "/\\") {
			add("invalid model id")
		}
		if rt.Type == RuntimeLlamaCpp {
			if err := validateArgs(slices.Concat(rt.DefaultArgs, m.Args)); err != nil {
				add("models.%s: %v", id, err)
			}
		}
		if m.SimulatedVRAMMB > 1<<30 {
			add("models.%s: simulated_vram_mb exceeds limit", id)
		}
		if m.Ctx <= 0 || m.Ctx > 1<<22 {
			add("models.%s.ctx must be between 1 and 4194304", id)
		}
		if m.Parallel <= 0 || m.Parallel > 32 || m.Parallel > m.Ctx {
			add("models.%s.parallel must be between 1 and 32 and cannot exceed ctx", id)
		}
	}
	for _, id := range slices.Sorted(maps.Keys(c.Families)) {
		f := c.Families[id]
		register("families."+id, id)
		for _, a := range f.Aliases {
			register("families."+id+".aliases", a)
		}
		variants := f.Variants(QualityCompact)
		if len(variants) == 0 {
			add("families.%s: set at least one of preferred, balanced, compact", id)
		}
		inFamily := map[string]bool{}
		for _, v := range variants {
			m, ok := c.Models[v]
			if !ok {
				add("families.%s: variant %q is not a configured model", id, v)
				continue
			}
			if inFamily[v] {
				add("families.%s: %q is listed twice", id, v)
			}
			inFamily[v] = true
			if m.HasCapability(CapEmbedding) {
				add("families.%s: %q is an embedding model; vectors from different models are not comparable, so embeddings cannot be served by a family", id, v)
			}
		}
	}

	if _, ok := c.Policy.Classes[c.Policy.DefaultClass]; !ok {
		add("policy.default_class %q is not a known class", c.Policy.DefaultClass)
	}
	for cls := range c.Policy.Classes {
		if _, err := job.ParseClass(string(cls)); err != nil {
			add("policy.classes: %v", err)
		}
	}
	if c.Policy.EmbeddingChunkSize <= 0 || c.Policy.EmbeddingChunkSize > 1024 {
		add("policy.embedding_chunk_size must be > 0")
	}
	if c.Policy.InteractiveIdleBeforeBackground < 0 {
		add("policy.interactive_idle_before_background must be >= 0")
	}
	if c.Policy.BackgroundMaxStarvation != nil && *c.Policy.BackgroundMaxStarvation < 0 {
		add("policy.background_max_starvation must be >= 0")
	}
	if v := c.Policy.BackgroundShare; v != nil && (*v <= 0 || *v > 1) {
		add("policy.background_share %v: want a fraction in (0, 1]; background_max_starvation: 0s stops background under interactive load", *v)
	}
	if c.Policy.Eviction != EvictionCost && c.Policy.Eviction != EvictionLRU {
		add("policy.eviction %q: want cost or lru", c.Policy.Eviction)
	}
	if c.Policy.MinResidency != nil && *c.Policy.MinResidency < 0 {
		add("policy.min_residency must be >= 0")
	}
	if c.Policy.BatchMaxStarvation != nil && *c.Policy.BatchMaxStarvation < 0 {
		add("policy.batch_max_starvation must be >= 0")
	}

	return errors.Join(errs...)
}

// CheckFiles verifies that runtime binaries and model files exist. Simulation
// runtimes are skipped. Call this from `serve`, not from tests.
func (c *Config) CheckFiles() error {
	var errs []error
	for name, rt := range c.Runtimes {
		if rt.Type == RuntimeSimulation {
			continue
		}
		if !filepath.IsAbs(rt.Binary) {
			errs = append(errs, fmt.Errorf("runtimes.%s.binary: absolute path required", name))
		}
		if st, err := os.Stat(rt.Binary); err == nil && (!st.Mode().IsRegular() || st.Mode()&0111 == 0) {
			errs = append(errs, fmt.Errorf("runtimes.%s.binary: not executable", name))
		} else if err != nil {
			errs = append(errs, fmt.Errorf("runtimes.%s.binary: %w", name, err))
		}
	}
	for id, m := range c.Models {
		if c.Runtimes[m.Runtime].Type == RuntimeSimulation {
			continue
		}
		if st, err := os.Stat(m.Path); err == nil && !st.Mode().IsRegular() {
			errs = append(errs, fmt.Errorf("models.%s.path: regular file required", id))
		} else if err != nil {
			errs = append(errs, fmt.Errorf("models.%s.path: %w", id, err))
		}
		if m.MMProj != "" {
			if st, err := os.Stat(m.MMProj); err == nil && !st.Mode().IsRegular() {
				errs = append(errs, fmt.Errorf("models.%s.mmproj: regular file required", id))
			} else if err != nil {
				errs = append(errs, fmt.Errorf("models.%s.mmproj: %w", id, err))
			}
		}
	}
	return errors.Join(errs...)
}

// ResolveModel maps a user-facing name (id or alias) to a model id.
func (c *Config) ResolveModel(name string) (string, bool) {
	if _, ok := c.Models[name]; ok {
		return name, true
	}
	for id, m := range c.Models {
		if slices.Contains(m.Aliases, name) {
			return id, true
		}
	}
	return "", false
}

// ResolveFamily maps a user-facing name (family id or alias) to a family id.
func (c *Config) ResolveFamily(name string) (string, bool) {
	if _, ok := c.Families[name]; ok {
		return name, true
	}
	for id, f := range c.Families {
		if slices.Contains(f.Aliases, name) {
			return id, true
		}
	}
	return "", false
}

// HasCapability reports whether model id declares cap.
func (m Model) HasCapability(cap string) bool {
	return slices.Contains(m.Capabilities, cap)
}

// DefaultConfigPath returns $XDG_CONFIG_HOME/vramancer/config.yaml.
func DefaultConfigPath() string {
	base := os.Getenv("XDG_CONFIG_HOME")
	if base == "" {
		home, _ := os.UserHomeDir()
		base = filepath.Join(home, ".config")
	}
	return filepath.Join(base, "vramancer", "config.yaml")
}

// DefaultStateDir returns $XDG_STATE_HOME/vramancer.
func DefaultStateDir() string {
	base := os.Getenv("XDG_STATE_HOME")
	if base == "" {
		home, _ := os.UserHomeDir()
		base = filepath.Join(home, ".local", "state")
	}
	return filepath.Join(base, "vramancer")
}

func validServerHost(host string) bool {
	if ip, err := netip.ParseAddr(host); err == nil {
		return ip.Zone() == "" && !ip.Unmap().IsUnspecified()
	}
	host = strings.TrimSuffix(host, ".")
	if len(host) == 0 || len(host) > 253 {
		return false
	}
	for _, label := range strings.Split(host, ".") {
		if len(label) == 0 || len(label) > 63 || label[0] == '-' || label[len(label)-1] == '-' {
			return false
		}
		for _, ch := range label {
			if !(ch >= 'a' && ch <= 'z' || ch >= 'A' && ch <= 'Z' || ch >= '0' && ch <= '9' || ch == '-') {
				return false
			}
		}
	}
	return true
}

func validDevice(d string) bool {
	if d == "simulation" {
		return true
	}
	idx, ok := strings.CutPrefix(d, "nvidia:")
	n, err := strconv.ParseUint(idx, 10, 16)
	return ok && err == nil && strconv.FormatUint(n, 10) == idx
}

func expandHome(p string) string {
	if p == "~" || strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, p[1:])
		}
	}
	return p
}

// Only accept launch controls with understood memory and binding semantics.
func validateArgs(args []string) error {
	// Treat aliases as the same launch control across defaults and model args.
	aliases := map[string]string{
		"-ngl": "--gpu-layers", "--n-gpu-layers": "--gpu-layers",
		"-cmoe": "--cpu-moe", "-ncmoe": "--n-cpu-moe",
		"-ctk": "--cache-type-k", "-ctv": "--cache-type-v", "-fa": "--flash-attn", "-t": "--threads",
	}
	seen := map[string]bool{}
	for i := 0; i < len(args); i++ {
		flag, val, inline := strings.Cut(args[i], "=")
		if name := aliases[flag]; name != "" {
			flag = name
		}
		if seen[flag] {
			return fmt.Errorf("duplicate launch option %s", flag)
		}
		seen[flag] = true
		if seen["--cpu-moe"] && seen["--n-cpu-moe"] {
			return errors.New("choose either --cpu-moe or --n-cpu-moe")
		}
		switch flag {
		case "--jinja", "--cpu-moe", "--no-mmap":
			if inline {
				return fmt.Errorf("unexpected value for %s", flag)
			}
			continue
		case "--flash-attn", "--gpu-layers", "--n-cpu-moe", "--cache-type-k", "--cache-type-v", "--threads":
		default:
			return errors.New("unsupported runtime argument")
		}
		if !inline {
			i++
			if i == len(args) {
				return fmt.Errorf("missing value for %s", flag)
			}
			val = args[i]
		}
		switch flag {
		case "--flash-attn":
			if val != "on" && val != "off" && val != "auto" {
				return errors.New("invalid flash attention mode")
			}
		case "--cache-type-k", "--cache-type-v":
			switch val {
			case "f16", "f32", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1":
			default:
				return errors.New("unsupported KV cache type")
			}
		default:
			if _, err := strconv.ParseUint(val, 10, 16); err != nil {
				return fmt.Errorf("invalid value for %s", flag)
			}
		}
	}
	return nil
}

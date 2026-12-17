// Package scheduler owns all decisions: which job runs next, which model is
// loaded or evicted, and how VRAM is reserved.
//
// A single goroutine (Run) owns every piece of mutable state. The API layer
// submits jobs and receives Grants through a Handle; runtimes and the GPU
// monitor report through events. There are no locks around policy code.
package scheduler

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/redxzeta/VRAMancer/internal/config"
	"github.com/redxzeta/VRAMancer/internal/gpu"
	"github.com/redxzeta/VRAMancer/internal/job"
	"github.com/redxzeta/VRAMancer/internal/metrics"
	"github.com/redxzeta/VRAMancer/internal/model"
	"github.com/redxzeta/VRAMancer/internal/portalloc"
	"github.com/redxzeta/VRAMancer/internal/procname"
	"github.com/redxzeta/VRAMancer/internal/residency"
	"github.com/redxzeta/VRAMancer/internal/runtime"
)

// Options tune the loop. Zero values mean defaults.
type Options struct {
	Tick             time.Duration // deadline / idle-window re-evaluation; default 200ms
	Now              func() time.Time
	BreakerThreshold int           // failures within BreakerWindow that disable a model; default 3
	BreakerWindow    time.Duration // default 5m
	ShutdownTimeout  time.Duration // drain steps and clean up instances on shutdown; default 30s
	Logger           *slog.Logger
	// ProcessName returns the executable name of a PID on the GPU;
	// default procname.Name.
	ProcessName func(pid int) string
}

func (o *Options) defaults() {
	if o.Tick <= 0 {
		o.Tick = 200 * time.Millisecond
	}
	if o.Now == nil {
		o.Now = time.Now
	}
	if o.BreakerThreshold <= 0 {
		o.BreakerThreshold = 3
	}
	if o.BreakerWindow <= 0 {
		o.BreakerWindow = 5 * time.Minute
	}
	if o.ShutdownTimeout <= 0 {
		o.ShutdownTimeout = 30 * time.Second
	}
	if o.Logger == nil {
		o.Logger = slog.Default()
	}
}

// Scheduler is the control plane for one GPU.
type Scheduler struct {
	cfg      *config.Config
	specs    map[string]*model.Spec
	runtimes map[string]runtime.Runtime
	gpu      gpu.Monitor
	store    *model.Store
	m        *metrics.Metrics
	opts     Options
	log      *slog.Logger

	sending sync.RWMutex
	events  chan event
	stopped chan struct{}

	// Loads share a lifetime separate from running inference: shutdown
	// cancels loads immediately while allowing granted steps to drain.
	loadCtx     context.Context
	cancelLoads context.CancelFunc

	// ---- loop-owned state below; never touch from other goroutines ----
	q         *queue
	res       *residency.Set
	jobs      map[string]*jobState
	ports     *portalloc.Allocator
	binaryIDs map[string]string
	breakers  map[string]*breaker
	disabled  map[string]string // model id -> reason
	ring      *eventRing

	snap        gpu.Snapshot
	snapOK      bool
	polling     bool
	externalMB  int
	generation  uint64
	reconciled  bool
	gpuName     string
	profileKeys map[string]string
	names       *procname.Cache
	procNames   map[int]string

	oomUntil time.Time
	ooms     map[runtime.Instance]int

	runningInteractive int
	lastInteractiveEnd time.Time
	// interactiveLoadPending is set during a planning pass when an
	// interactive job is freeing memory for its model or waiting for the
	// load slot; lower classes then start no loads (see loadHold).
	interactiveLoadPending bool
	// preloads tracks startup and admin loads until Ready, plus pinned recovery loads.
	preloads     map[string]*preloadState
	mode         string
	shuttingDown bool

	settleUntil  time.Time
	snapFailures int // consecutive gpu snapshot failures, for log rate-limiting

	loads    map[string][]time.Time // successful loads per model within thrashWindow
	thrashAt map[string]time.Time   // last thrash warning per model

	// guard is the background/batch step let in alongside interactive work
	// by the starvation guard; nextLowerAt is when the next one may start
	// (policy.background_share).
	guard       guardStep
	nextLowerAt time.Time
}

type guardStep struct {
	job    string
	step   int
	start  time.Time
	active bool
}

// New wires a scheduler. runtimes is keyed by config runtime name.
func New(cfg *config.Config, runtimes map[string]runtime.Runtime, mon gpu.Monitor, store *model.Store, m *metrics.Metrics, opts Options) (*Scheduler, error) {
	opts.defaults()
	if store == nil {
		var err error
		if store, err = model.OpenStore(""); err != nil {
			return nil, err
		}
	}
	if m == nil {
		m = metrics.New()
	}
	specs := model.FromConfig(cfg)
	if err := model.Prepare(specs); err != nil {
		return nil, err
	}
	if limit := cfg.GPU.VRAMLimitMB; limit != nil {
		if err := CheckPinnedFit(cfg, specs, *limit); err != nil {
			return nil, err
		}
	}
	s := &Scheduler{
		cfg:         cfg,
		specs:       specs,
		profileKeys: map[string]string{},
		runtimes:    runtimes,
		gpu:         mon,
		store:       store,
		m:           m,
		opts:        opts,
		log:         opts.Logger.With("component", "scheduler"),
		events:      make(chan event, 256),
		stopped:     make(chan struct{}),
		q:           newQueue(),
		jobs:        map[string]*jobState{},
		ports:       portalloc.New(),
		binaryIDs:   map[string]string{},
		breakers:    map[string]*breaker{},
		disabled:    map[string]string{},
		preloads:    map[string]*preloadState{},
		ring:        newEventRing(eventBuffer),
		mode:        "idle",
		loads:       map[string][]time.Time{},
		thrashAt:    map[string]time.Time{},
		ooms:        map[runtime.Instance]int{},
		names:       procname.NewCache(opts.ProcessName),
	}
	weights := map[job.Class]float64{}
	for c, p := range cfg.Policy.Classes {
		weights[c] = float64(p.Priority) / 100
	}
	s.res = residency.NewWithOptions(residency.Options{
		HotTTL:        cfg.Policy.Classes[job.Interactive].HotTTL,
		MinResidency:  cfg.Policy.MinResidencyOrDefault(),
		Cost:          cfg.Policy.Eviction == config.EvictionCost,
		ClassWeight:   weights,
		ReloadSeconds: s.reloadSeconds,
	})
	for name, rc := range cfg.Runtimes {
		if _, ok := runtimes[name]; !ok {
			return nil, fmt.Errorf("scheduler: no runtime implementation for %q", name)
		}
		s.binaryIDs[name] = RuntimeID(rc, runtimes[name])
		s.log.Info("runtime", "name", name, "id", s.binaryIDs[name])
	}
	s.loadCtx, s.cancelLoads = context.WithCancel(context.Background())
	return s, nil
}

// CheckPinnedFit rejects permanently impossible pinned sets before startup
// when a device capacity or explicit limit is available.
func CheckPinnedFit(cfg *config.Config, specs map[string]*model.Spec, total int) error {
	if limit := cfg.GPU.VRAMLimitMB; limit != nil {
		total = min(total, *limit)
	}
	budget := total - cfg.GPU.HeadroomMB
	need := 0
	var ids []string
	for _, id := range slices.Sorted(maps.Keys(specs)) {
		sp := specs[id]
		if !sp.Pinned {
			continue
		}
		est := sp.EstimateVRAMMB()
		if est <= 0 {
			return fmt.Errorf("pinned model %s: unknown VRAM estimate", id)
		}
		need += est
		ids = append(ids, fmt.Sprintf("%s ~%d MB", id, est))
	}
	if need > 0 {
		need += cfg.GPU.HeadroomMB
	} // one cold start at a time
	if need > 0 && need > budget {
		return fmt.Errorf("pinned models (%s) need about %d MB but capacity %d minus headroom %d leaves %d MB",
			strings.Join(ids, ", "), need, total, cfg.GPU.HeadroomMB, budget)
	}
	return nil
}

// RuntimeID identifies the runtime build for profile keys: the version the
// adapter reports (llama.cpp: build number, commit and GPU backend), or the
// binary metadata if the version is unavailable.
func RuntimeID(rc config.Runtime, rt runtime.Runtime) string {
	if v, ok := rt.(runtime.Versioned); ok {
		if id := v.Version(); id != "" {
			return id
		}
	}
	return binaryID(rc)
}

func binaryID(rc config.Runtime) string {
	if rc.Type == config.RuntimeSimulation {
		return "simulation"
	}
	st, err := os.Stat(rc.Binary)
	if err != nil {
		return rc.Binary
	}
	return fmt.Sprintf("%s@%d:%d", rc.Binary, st.ModTime().Unix(), st.Size())
}

const (
	MaxJobs  = 64
	MaxSteps = 64
	MaxWait  = 10 * time.Minute
)

// Submit enqueues a job. The returned Handle delivers Grants and the terminal
// result. Submit fails synchronously only for malformed jobs or when the
// scheduler is shutting down.
func (s *Scheduler) Submit(j *job.Job) (*Handle, error) {
	if j.Steps < 1 || j.Steps > MaxSteps {
		return nil, errors.New("scheduler: invalid step count")
	}
	switch {
	case j.Family != "" && j.ModelID == "":
		if len(j.Variants) == 0 {
			return nil, fmt.Errorf("scheduler: family %q job has no variants", j.Family)
		}
		for _, v := range j.Variants {
			if _, ok := s.specs[v]; !ok {
				return nil, fmt.Errorf("scheduler: unknown model %q in family %q", v, j.Family)
			}
		}
	default:
		if _, ok := s.specs[j.ModelID]; !ok {
			return nil, fmt.Errorf("scheduler: unknown model %q", j.ModelID)
		}
	}
	if _, err := job.ParseClass(string(j.Class)); err != nil {
		return nil, err
	}
	if j.Ctx == nil {
		j.Ctx = context.Background()
	}
	if j.Enqueued.IsZero() {
		j.Enqueued = s.opts.Now()
	}
	if j.MaxWait <= 0 || j.MaxWait > MaxWait {
		j.MaxWait = MaxWait
	}
	h := newHandle(s, j)
	js := &jobState{job: j, handle: h, steps: map[int]*residency.Entry{}, stepStart: map[int]time.Time{}}
	if !s.send(evSubmit{js: js}) {
		return nil, ErrShuttingDown
	}
	// Propagate client disconnects.
	go func() {
		select {
		case <-j.Ctx.Done():
			h.Cancel()
		case <-h.done:
		}
	}()
	return h, nil
}

// State returns a consistent snapshot of the scheduler for /admin/state.
func (s *Scheduler) State() State {
	reply := make(chan State, 1)
	if !s.send(evStateReq{reply: reply}) {
		return State{Now: s.opts.Now(), Mode: "stopped"}
	}
	select {
	case st := <-reply:
		return st
	case <-s.stopped:
		return State{Now: s.opts.Now(), Mode: "stopped"}
	}
}

// LoadModel asks the scheduler to make a model resident (admin action). It
// returns once the decision is made, not once the model is loaded.
func (s *Scheduler) LoadModel(id string) error { return s.admin("load", id) }

// UnloadModel evicts a model (admin action). Pinned models cannot be unloaded.
func (s *Scheduler) UnloadModel(id string) error { return s.admin("unload", id) }

// EnableModel clears a circuit breaker.
func (s *Scheduler) EnableModel(id string) error { return s.admin("enable", id) }

func (s *Scheduler) admin(op, id string) error {
	if _, ok := s.specs[id]; !ok {
		return fmt.Errorf("unknown model %q", id)
	}
	reply := make(chan error, 1)
	if !s.send(evAdmin{op: op, model: id, reply: reply}) {
		return ErrShuttingDown
	}
	select {
	case err := <-reply:
		return err
	case <-s.stopped:
		return ErrShuttingDown
	}
}

// send delivers an event to the loop unless it has exited.
func (s *Scheduler) send(ev event) bool {
	s.sending.RLock()
	defer s.sending.RUnlock()
	select {
	case <-s.stopped:
		return false
	default:
	}
	select {
	case s.events <- ev:
		return true
	case <-s.stopped:
		return false
	}
}

// drainAfterStop answers events that slipped into the channel while the
// loop was exiting so no caller blocks forever.
func (s *Scheduler) drainAfterStop() {
	for {
		select {
		case ev := <-s.events:
			switch e := ev.(type) {
			case evSubmit:
				e.js.handle.finish(ErrShuttingDown)
			case evStateReq:
				e.reply <- State{Now: s.opts.Now(), Mode: "stopped"}
			case evAdmin:
				e.reply <- ErrShuttingDown
			case evLoaded:
				var reservation *portalloc.Reservation
				if ent, ok := s.res.Get(e.id); ok {
					reservation = s.ports.Get(ent.Port)
				}
				if e.inst != nil {
					go func() {
						stopLate(e.inst, reservation)
					}()
				} else {
					reservation.Release()
				}
			}
		default:
			return
		}
	}
}

func (s *Scheduler) now() time.Time { return s.opts.Now() }

// Run executes the loop until ctx is cancelled, then drains and stops every
// instance. It returns nil on a clean shutdown.
func (s *Scheduler) Run(ctx context.Context) error {
	defer func() {
		close(s.stopped)
		s.sending.Lock()
		s.sending.Unlock() // all concurrent senders have settled
		s.drainAfterStop()
	}()

	// Subsequent failures recover on the ordinary poll cadence.
	_ = s.snapshotSync(ctx)
	s.preload()

	tick := time.NewTicker(s.opts.Tick)
	defer tick.Stop()
	poll := time.NewTicker(s.cfg.GPU.PollInterval)
	defer poll.Stop()

	for {
		select {
		case <-ctx.Done():
			s.shutdown()
			if s.res.Len() != 0 {
				return errors.New("shutdown timed out with unverified child exits")
			}
			return nil
		case ev := <-s.events:
			s.handle(ev)
			if _, readOnly := ev.(evStateReq); !readOnly {
				s.schedule()
			}
		case <-tick.C:
			s.checkDeadlines()
			s.schedule()
		case <-poll.C:
			s.pollGPU()
		}
	}
}

func (s *Scheduler) snapshotSync(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	snap, err := s.gpu.Snapshot(ctx)
	if err != nil {
		s.onSnapshot(evSnapshot{generation: s.generation, err: err})
		return err
	}
	s.onSnapshot(evSnapshot{generation: s.generation, snap: snap, names: s.processNames(snap)})
	return nil
}

func (s *Scheduler) pollGPU() {
	if s.polling {
		return
	}
	s.polling = true
	generation := s.generation
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		snap, err := s.gpu.Snapshot(ctx)
		var names map[int]string
		if err == nil {
			names = s.processNames(snap)
		}
		s.send(evSnapshot{generation: generation, snap: snap, names: names, err: err})
	}()
}

// processNames names the processes of snap. It runs on the polling
// goroutine; the cache asks the OS only about PIDs new since the last poll.
func (s *Scheduler) processNames(snap gpu.Snapshot) map[int]string {
	pids := make([]int, len(snap.Processes))
	for i, p := range snap.Processes {
		pids[i] = p.PID
	}
	return s.names.Names(pids)
}

// shutdown fails queued jobs, waits for in-flight steps, stops instances.
func (s *Scheduler) shutdown() {
	s.shuttingDown = true
	s.cancelLoads()
	s.event(EvShutdown, "scheduler", "draining")
	for _, js := range s.q.all() {
		s.fail(js, ErrShuttingDown, "shutdown")
	}
	shutdownCtx, cancel := context.WithTimeout(context.Background(), s.opts.ShutdownTimeout)
	defer cancel()

	inflight := func() int {
		n := 0
		for _, js := range s.jobs {
			n += js.inflight
		}
		return n
	}
	for inflight() > 0 {
		select {
		case ev := <-s.events:
			s.handle(ev)
		case <-shutdownCtx.Done():
			s.log.Warn("shutdown: giving up on in-flight steps", "inflight", inflight())
			goto stop
		}
	}
stop:
	for _, js := range s.jobs {
		s.fail(js, ErrShuttingDown, "shutdown")
	}
	for _, e := range s.res.All() {
		if e.Instance != nil && e.State != residency.Stopping && e.State != residency.Quarantined {
			// Past the drain deadline nothing is coming back; stop anyway
			// rather than leak the process to the next start's reaper.
			e.Running = 0
			s.stopEntry(e, "shutdown")
		}
	}
	// Loading entries count too: Load must finish its cancellation cleanup
	// or hand back an instance that we can stop before shutdown completes.
	for s.res.Len() > 0 {
		select {
		case ev := <-s.events:
			s.handle(ev)
			if loaded, ok := ev.(evLoaded); ok {
				// Readiness can win the race with load cancellation.
				if e, ok := s.res.Get(loaded.id); ok && e.Instance != nil {
					s.stopEntry(e, "shutdown")
				}
			}
		case <-shutdownCtx.Done():
			s.log.Warn("shutdown: instances still loading or stopping", "pending", s.res.Len())
			return
		}
	}
}

// Late results remain responsible for the lock after the loop exits.
func stopLate(inst runtime.Instance, r *portalloc.Reservation) {
	_ = inst.Stop(context.Background())
	<-inst.Done()
	r.Release()
}

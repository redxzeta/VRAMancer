package scheduler

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"time"

	"github.com/redxzeta/VRAMancer/internal/gpu"
	"github.com/redxzeta/VRAMancer/internal/job"
	"github.com/redxzeta/VRAMancer/internal/model"
	"github.com/redxzeta/VRAMancer/internal/residency"
	"github.com/redxzeta/VRAMancer/internal/runtime"
)

// event is anything the loop reacts to. All mutation happens in handle().
type event interface{ isEvent() }

type evSubmit struct{ js *jobState }
type evStepDone struct {
	owner *Handle
	id    string
	step  int
	err   error
	usage Usage
}
type evCancel struct {
	id    string
	owner *Handle
}
type evLoaded struct {
	entry *residency.Entry
	id    string
	inst  runtime.Instance
	err   error
}
type evDied struct {
	id   string
	inst runtime.Instance
}
type evStopped struct {
	id     string
	inst   runtime.Instance
	reason string
}
type evSnapshot struct {
	generation uint64
	snap       gpu.Snapshot
	names      map[int]string // pid -> executable name, for snap.Processes
	err        error
}
type evStateReq struct{ reply chan State }
type evAdmin struct {
	op    string
	model string
	reply chan error
}

func (evSubmit) isEvent()   {}
func (evStepDone) isEvent() {}
func (evCancel) isEvent()   {}
func (evLoaded) isEvent()   {}
func (evDied) isEvent()     {}
func (evStopped) isEvent()  {}
func (evSnapshot) isEvent() {}
func (evStateReq) isEvent() {}
func (evAdmin) isEvent()    {}

func (s *Scheduler) handle(ev event) {
	switch e := ev.(type) {
	case evSubmit:
		s.onSubmit(e)
	case evStepDone:
		s.onStepDone(e)
	case evCancel:
		s.onCancel(e)
	case evLoaded:
		s.onLoaded(e)
	case evDied:
		s.onDied(e)
	case evStopped:
		s.onStopped(e)
	case evSnapshot:
		s.onSnapshot(e)
	case evStateReq:
		e.reply <- s.buildState()
	case evAdmin:
		e.reply <- s.onAdmin(e)
	}
}

// ---- jobs ----

func (s *Scheduler) onSubmit(e evSubmit) {
	js := e.js
	if s.shuttingDown {
		js.handle.finish(ErrShuttingDown)
		return
	}
	if len(s.jobs) >= MaxJobs || s.jobs[js.job.ID] != nil {
		js.handle.finish(ErrOverloaded)
		return
	}
	s.jobs[js.job.ID] = js
	js.job.State = job.Queued
	js.lastProgress = js.job.Enqueued // starvation is measured from arrival
	s.q.push(js)
	s.event(EvEnqueue, js.job.ID, fmt.Sprintf("%s %s %s steps=%d", js.job.Class, js.job.Kind, js.job.Target(), js.job.Steps))
}

func (s *Scheduler) onStepDone(e evStepDone) {
	js, ok := s.jobs[e.id]
	if !ok || js.handle != e.owner {
		return // job already gone (e.g. crash cleanup); nothing to account
	}
	now := s.now()
	stepEntry, had := js.steps[e.step]
	if !had {
		return // duplicate or unknown step
	}
	delete(js.steps, e.step)
	js.inflight--
	js.lastProgress = now
	if s.guard.active && s.guard.job == e.id && s.guard.step == e.step {
		// A step of length d at share f is followed by d*(1/f - 1) without
		// one, so lower-class work takes f of the time whatever its step
		// length. f = 1 lets the next step in right away.
		s.guard.active = false
		if f := s.cfg.Policy.BackgroundShareOrDefault(); f < 1 {
			d := now.Sub(s.guard.start)
			s.nextLowerAt = now.Add(time.Duration(float64(d) * (1/f - 1)))
		}
	}
	// A late completion still accounts for its job, but must not return a
	// slot (or finish draining) on a replacement instance of the same model.
	if ent, ok := s.res.Get(stepEntry.ID); ok && ent == stepEntry && ent.State != residency.Loading {
		if ent.Running > 0 {
			ent.Running--
		}
		s.checkOOM(ent, now)
		if ent.State == residency.Draining && ent.Running == 0 {
			s.stopEntry(ent, "evicted")
		}
	}
	if js.job.Class == job.Interactive {
		if s.runningInteractive > 0 {
			s.runningInteractive--
		}
		s.lastInteractiveEnd = now
	}
	if start, ok := js.stepStart[e.step]; ok {
		delete(js.stepStart, e.step)
		s.m.ExecutionSeconds.WithLabelValues(string(js.job.Class), js.job.ModelID).Observe(now.Sub(start).Seconds())
	}
	s.recordUsage(js.job.ModelID, e.usage)

	if e.err != nil {
		if !js.failed {
			outcome := "step_error"
			var sc interface{ StatusCode() int }
			if errors.As(e.err, &sc) && sc.StatusCode() >= 400 && sc.StatusCode() < 500 {
				outcome = "client_error" // the runtime rejected the request (e.g. context too long)
			}
			s.fail(js, fmt.Errorf("%w: step %d: %v", ErrStepFailed, e.step, e.err), outcome)
		}
	} else if !js.failed {
		js.completed++
		if js.completed == js.job.Steps {
			s.complete(js)
		}
	}
	if js.failed && js.inflight == 0 {
		delete(s.jobs, js.job.ID)
	}
}

func (s *Scheduler) onCancel(e evCancel) {
	js, ok := s.jobs[e.id]
	if !ok || js.handle != e.owner || js.failed {
		return
	}
	phase := "running"
	if js.dispatched == 0 {
		phase = "queued"
	}
	s.m.JobsCancelled.WithLabelValues(string(js.job.Class), phase).Inc()
	s.fail(js, ErrCancelled, "cancelled")
}

// fail marks a job terminal with err. Slots held by in-flight steps are
// returned as their StepDone events arrive.
func (s *Scheduler) fail(js *jobState, err error, outcome string) {
	if js.failed {
		return
	}
	js.failed = true

	s.q.remove(js)
	switch {
	case errors.Is(err, ErrQueueTimeout):
		js.job.State = job.TimedOut
		s.event(EvTimeout, js.job.ID, err.Error())
	case errors.Is(err, ErrCancelled):
		js.job.State = job.Cancelled
		s.event(EvCancel, js.job.ID, "")
	default:
		js.job.State = job.Failed
		s.event(EvFail, js.job.ID, outcome)
	}
	s.m.JobsTotal.WithLabelValues(string(js.job.Class), string(js.job.Kind), outcome).Inc()
	js.handle.finish(err)
	if js.inflight == 0 {
		delete(s.jobs, js.job.ID)
	}
}

func (s *Scheduler) complete(js *jobState) {
	js.job.State = job.Done
	s.m.JobsTotal.WithLabelValues(string(js.job.Class), string(js.job.Kind), "ok").Inc()
	s.event(EvComplete, js.job.ID, fmt.Sprintf("%s %s", js.job.Class, js.job.ModelID))
	js.handle.finish(nil)
	delete(s.jobs, js.job.ID)
}

// failQueuedFor fails every not-yet-dispatched job that targets model id.
func (s *Scheduler) failQueuedFor(id string, err error, outcome string) {
	for _, js := range s.q.all() {
		if js.job.ModelID == id && js.dispatched == 0 {
			s.fail(js, err, outcome)
		}
	}
}

func (s *Scheduler) checkDeadlines() {
	for _, js := range s.q.all() {
		s.expired(js)
	}
}

func (s *Scheduler) recordUsage(modelID string, u Usage) {
	if u.PromptTokens > 0 {
		s.m.TokensTotal.WithLabelValues(modelID, "prompt").Add(float64(u.PromptTokens))
	}
	if u.CompletionTokens > 0 {
		s.m.TokensTotal.WithLabelValues(modelID, "generated").Add(float64(u.CompletionTokens))
	}
	if u.PromptTPS > 0 || u.GenTPS > 0 {
		if sp, ok := s.specs[modelID]; ok {
			s.updateProfile(sp, func(p *model.Profile) { p.ObserveThroughput(u.PromptTPS, u.GenTPS) })
		}
	}
}

// ---- instances ----

func (s *Scheduler) onLoaded(e evLoaded) {
	ent, ok := s.res.Get(e.id)
	if !ok || ent != e.entry || ent.State != residency.Loading {
		// A late result cannot mutate or terminate a replacement.
		if e.inst != nil && (!ok || ent.Instance != e.inst) {
			go func() { _ = e.inst.Stop(context.Background()) }()
		}
		return
	}
	s.invalidate()
	now := s.now()
	dur := now.Sub(ent.LoadStarted)
	if e.err != nil {
		if e.inst != nil {
			ent.Instance = e.inst
			s.quarantine(ent)
			go func() { <-e.inst.Done(); s.send(evDied{id: e.id, inst: e.inst}) }()
		} else {
			s.res.Remove(e.id)
			s.ports.Release(ent.Port)
		}
		if s.shuttingDown && errors.Is(e.err, context.Canceled) {
			// An intentional shutdown is not a load failure or breaker strike.
			s.updateResidentGauge()
			return
		}
		outcome := "error"
		if errors.Is(e.err, runtime.ErrLoadTimeout) {
			outcome = "timeout"
		}
		var oom runtime.OOMError
		if errors.As(e.err, &oom) && oom.OOM() {
			outcome = "oom"
			if !s.observeOOM(ent, now) {
				s.holdOOM(ent, now, 1)
			}
		}
		s.event(EvLoadFail, e.id, outcome)
		s.log.Error("model load failed", "model", e.id, "reason", outcome, "took", dur)
		s.m.ModelLoadsTotal.WithLabelValues(e.id, outcome).Inc()
		// Jobs that triggered this load learn the real cause; only later
		// arrivals see the breaker.
		s.failQueuedFor(e.id, ErrLoadFailed, "load_error")
		s.recordFailure(e.id, "load failed")
		s.retryPreloadAfterFailure(ent.Spec, now)
		s.updateResidentGauge()
		return
	}
	ent.Instance = e.inst
	ent.State = residency.Ready
	delete(s.preloads, e.id)
	ent.LoadedAt = now
	if ent.LastUsed.IsZero() {
		ent.LastUsed = now // never-used models are LRU-ordered by load time
	}
	s.updateProfile(ent.Spec, func(p *model.Profile) { p.ObserveLoad(dur) })
	s.m.ModelLoadSeconds.WithLabelValues(e.id).Observe(dur.Seconds())
	s.m.ModelLoadsTotal.WithLabelValues(e.id, "ok").Inc()
	s.event(EvLoaded, e.id, fmt.Sprintf("%.1fs pid=%d addr=%s", dur.Seconds(), e.inst.PID(), e.inst.Addr()))
	s.log.Info("model loaded", "model", e.id, "took", dur, "addr", e.inst.Addr(), "vram_mb", ent.VRAMMB)
	s.updateResidentGauge()
	s.checkThrash(e.id, now)

	inst := e.inst
	go func() {
		<-inst.Done()
		s.send(evDied{id: e.id, inst: inst})
	}()
}

func (s *Scheduler) onDied(e evDied) {
	ent, ok := s.res.Get(e.id)
	if !ok || ent.Instance != e.inst || ent.State == residency.Stopping {
		return // expected exit (we stopped it) or already replaced
	}
	if ent.State == residency.Quarantined {
		s.onStopped(evStopped{id: e.id, inst: e.inst, reason: "verified exit"})
		return
	}
	alreadyCounted := s.ooms[e.inst] > 0
	s.observeOOM(ent, s.now())
	delete(s.ooms, e.inst)
	s.res.Remove(e.id)
	s.ports.Release(ent.Port)
	s.settleUntil = time.Now().Add(time.Second)
	s.invalidate()
	s.m.InstanceCrashes.WithLabelValues(e.id).Inc()
	detail := "process exited"
	s.event(EvCrash, e.id, detail)
	s.log.Error("model instance died", "model", e.id, "detail", detail)
	if !alreadyCounted {
		s.recordFailure(e.id, "crash: "+detail)
	}
	s.retryPreloadAfterFailure(ent.Spec, s.now())
	// Steps in flight on this instance will fail on their own; make the
	// outcome explicit so the API layer can stop waiting for other steps.
	for _, js := range s.jobs {
		for _, stepEntry := range js.steps {
			if stepEntry == ent && !js.failed {
				s.fail(js, fmt.Errorf("%w: %s", ErrInstanceFailed, detail), "instance_failed")
				break
			}
		}
	}
	s.updateResidentGauge()
}

func (s *Scheduler) onStopped(e evStopped) {
	ent, ok := s.res.Get(e.id)
	if !ok || ent.Instance != e.inst {
		return
	}
	select {
	case <-e.inst.Done():
	default:
		s.quarantine(ent)
		return
	}
	s.observeOOM(ent, s.now())
	delete(s.ooms, e.inst)
	s.res.Remove(e.id)
	s.ports.Release(ent.Port)
	s.settleUntil = time.Now().Add(time.Second)
	s.invalidate()
	s.m.ModelEvictions.WithLabelValues(e.id, e.reason).Inc()
	s.event(EvUnloaded, e.id, e.reason)
	s.log.Info("model unloaded", "model", e.id, "reason", e.reason)
	if ent.Spec.Pinned {
		s.retryPreloadAfterFailure(ent.Spec, s.now())
	}
	s.updateResidentGauge()
}

func (s *Scheduler) quarantine(ent *residency.Entry) {
	ent.State = residency.Quarantined
	ent.Evicting = false
	s.event(EvFail, ent.ID, "exit unverified; reservation retained")
	s.failQueuedFor(ent.ID, ErrInstanceFailed, "quarantined")
}

// stopEntry transitions a drained entry to Stopping and stops it
// asynchronously. Callers guarantee Running == 0 (invariant #1).
func (s *Scheduler) stopEntry(ent *residency.Entry, reason string) {
	if ent.State == residency.Stopping || ent.State == residency.Quarantined || ent.Instance == nil {
		return
	}
	if ent.Running > 0 {
		s.log.Error("BUG: stopEntry with running steps", "model", ent.ID, "running", ent.Running)
		return
	}
	ent.State = residency.Stopping
	inst := ent.Instance
	id := ent.ID
	reservation := s.ports.Get(ent.Port)
	go func() {
		if err := inst.Stop(context.Background()); err != nil {
			s.log.Warn("instance stop", "model", id, "err", err)
		}
		select {
		case <-inst.Done():
			reservation.Release()
		default:
		}
		if !s.send(evStopped{id: id, inst: inst, reason: reason}) {
			<-inst.Done()
			reservation.Release()
		}
	}()
}

// ---- admin ----

func (s *Scheduler) onAdmin(e evAdmin) error {
	if s.shuttingDown {
		return ErrShuttingDown
	}
	sp := s.specs[e.model]
	now := s.now()
	switch e.op {
	case "load":
		status, err := s.ensureLoaded(sp, job.Background, false, now)
		if err != nil {
			return err
		}
		if status != "loading" && status != "ready" {
			return errors.New("load temporarily unavailable")
		}
		return nil
	case "unload":
		ent, ok := s.res.Get(e.model)
		if !ok {
			return errors.New("model is not resident")
		}
		if sp.Pinned {
			return errors.New("model is pinned")
		}
		if ent.State != residency.Ready {
			return fmt.Errorf("model is %s", ent.State)
		}
		s.evict(ent, "admin")
		return nil
	case "enable":
		delete(s.disabled, e.model)
		delete(s.breakers, e.model)
		if sp.Pinned || s.preloads[e.model] != nil {
			p := s.queuePreload(e.model)
			p.nextAttempt = time.Time{}
			p.status = ""
		}
		s.event(EvEnabled, e.model, "")
		return nil
	}
	return fmt.Errorf("unknown admin op %q", e.op)
}

// ---- thrash ----

// A model loaded thrashLoads times within thrashWindow is being pushed out
// and brought back over and over: the models in use do not fit together.
// The scheduler cannot fix that (min_residency only slows it down), so it
// says so, once per window.
const (
	thrashWindow = 5 * time.Minute
	thrashLoads  = 6
)

func (s *Scheduler) checkThrash(id string, now time.Time) {
	kept := s.loads[id][:0]
	for _, t := range s.loads[id] {
		if now.Sub(t) < thrashWindow {
			kept = append(kept, t)
		}
	}
	s.loads[id] = append(kept, now)
	if len(s.loads[id]) < thrashLoads {
		return
	}
	if last, ok := s.thrashAt[id]; ok && now.Sub(last) < thrashWindow {
		return
	}
	s.thrashAt[id] = now
	s.m.ModelThrash.WithLabelValues(id).Inc()
	detail := fmt.Sprintf("loaded %d times in %s: the models in use do not fit together; lower ctx or parallel of some of them, or headroom_mb", len(s.loads[id]), thrashWindow)
	s.event(EvThrash, id, detail)
	s.log.Warn("model thrash", "model", id, "loads", len(s.loads[id]), "window", thrashWindow)
}

// ---- breaker ----

type breaker struct{ failures []time.Time }

func (s *Scheduler) recordFailure(id, detail string) {
	now := s.now()
	b := s.breakers[id]
	if b == nil {
		b = &breaker{}
		s.breakers[id] = b
	}
	kept := b.failures[:0]
	for _, t := range b.failures {
		if now.Sub(t) < s.opts.BreakerWindow {
			kept = append(kept, t)
		}
	}
	b.failures = append(kept, now)
	if len(b.failures) >= s.opts.BreakerThreshold {
		if _, already := s.disabled[id]; !already {
			s.disabled[id] = detail
			s.event(EvDisabled, id, fmt.Sprintf("%d failures within %s; last: %s", len(b.failures), s.opts.BreakerWindow, detail))
			s.log.Error("model disabled by circuit breaker", "model", id, "failures", len(b.failures))
		}
		s.failQueuedFor(id, ErrModelDisabled, "disabled")
	}
}

// ---- helpers ----

func (s *Scheduler) event(kind, subject, detail string) {
	s.ring.add(Event{At: s.now(), Kind: kind, Subject: subject, Detail: detail})
}

func (s *Scheduler) profileKey(sp *model.Spec) string {
	return s.profileKeys[sp.ID]
}

// updateProfile applies fn to sp's profile, recording which runtime build
// and GPU it belongs to.
func (s *Scheduler) updateProfile(sp *model.Spec, fn func(*model.Profile)) {
	rt, gpuName := s.binaryIDs[sp.Runtime], s.gpuName
	s.store.Update(s.profileKey(sp), sp.ID, func(p *model.Profile) {
		p.Runtime, p.GPU = rt, gpuName
		fn(p)
	})
}

func (s *Scheduler) updateResidentGauge() {
	n := 0
	for _, e := range s.res.All() {
		if e.State == residency.Ready || e.State == residency.Draining {
			n++
		}
	}
	s.m.ModelsResident.Set(float64(n))
	s.m.GPUVRAMReserved.Set(float64(s.reservedMB()) * 1024 * 1024)
}

func sortedSpecIDs(specs map[string]*model.Spec) []string {
	ids := make([]string, 0, len(specs))
	for id := range specs {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

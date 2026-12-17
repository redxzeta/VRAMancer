package scheduler

import (
	"context"
	"fmt"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/redxzeta/VRAMancer/internal/config"
	"github.com/redxzeta/VRAMancer/internal/job"
	"github.com/redxzeta/VRAMancer/internal/model"
	"github.com/redxzeta/VRAMancer/internal/residency"
)

// schedule runs one planning pass over the queues. It is called after every
// event and on every tick, so it must be cheap and idempotent.
func (s *Scheduler) schedule() {
	if s.shuttingDown {
		return
	}
	now := s.now()
	// Give an overdue resident job a chance at the same slot before
	// another interactive handoff. Keep the existing share cooldown.
	if s.interactiveMode(now) && s.runningLowerSteps() == 0 && !now.Before(s.nextLowerAt) {
		for _, js := range s.starvedJobs(now) {
			ent, _ := s.res.Get(js.job.ModelID)
			sameSlot := false
			for _, other := range s.q.list(job.Interactive) {
				if other.job.ModelID == js.job.ModelID {
					sameSlot = true
					break
				}
			}
			if !sameSlot || ent == nil || ent.FreeSlots() == 0 {
				continue
			}
			before := js.dispatched
			s.planJobLimited(js, now, 1)
			if js.dispatched > before {
				s.guard = guardStep{job: js.job.ID, step: before, start: now, active: true}
				s.event(EvPreempt, js.job.ID, "overdue resident step")
				break
			}
		}
	}

	// Interactive jobs are always considered, each independently: one waiting
	// for a load must not block another whose model is resident.
	s.interactiveLoadPending = false
	for _, js := range slices.Clone(s.q.list(job.Interactive)) {
		s.planJob(js, now)
	}

	interactive := s.interactiveMode(now)
	s.setMode(interactive, now)
	s.retryPreloads(now)
	if interactive {
		// Bounded starvation: once lower-class jobs have waited too long, let
		// a single step through even though interactive work is active. Its
		// impact is one small step's worth of contention. Jobs are tried
		// oldest-progress first, but one whose model cannot be made resident
		// (e.g. it would need to evict a hot model) must not block others
		// whose model is already loaded. background_share spaces these steps
		// out (see onStepDone).
		if s.runningLowerSteps() == 0 && !now.Before(s.nextLowerAt) {
			for _, js := range s.starvedJobs(now) {
				before := js.dispatched
				s.planJobLimited(js, now, 1)
				if js.dispatched > before {
					s.guard = guardStep{job: js.job.ID, step: before, start: now, active: true}
					s.event(EvPreempt, js.job.ID, fmt.Sprintf("%s starved %s; running one step alongside interactive", js.job.Class, now.Sub(js.lastProgress).Round(time.Millisecond)))
					break
				}
			}
		}
		reason := "interactive mode"
		if now.Before(s.nextLowerAt) {
			reason = "interactive mode; background share, next step in " + s.nextLowerAt.Sub(now).Round(100*time.Millisecond).String()
		}
		for _, js := range s.q.list(job.Background) {
			if js.reason == "" || js.remaining() > 0 {
				js.reason = reason
			}
		}
		for _, js := range s.q.list(job.Batch) {
			js.reason = reason
		}
	} else {
		for _, js := range slices.Clone(s.q.list(job.Background)) {
			s.planJob(js, now)
		}
		// Batch only runs when background has nothing waiting, except that
		// a batch job overdue by batch_max_starvation gets one step at a
		// time anyway.
		if s.q.len(job.Background) == 0 {
			for _, js := range slices.Clone(s.q.list(job.Batch)) {
				s.planJob(js, now)
			}
		} else {
			for _, js := range slices.Clone(s.q.list(job.Batch)) {
				if !s.batchOverdue(js, now) || js.inflight > 0 {
					js.reason = "background queued"
					continue
				}
				before := js.dispatched
				s.planJobLimited(js, now, 1)
				if js.dispatched > before {
					s.event(EvPreempt, js.job.ID, fmt.Sprintf("batch waited %s behind background; running one step", now.Sub(js.lastProgress).Round(time.Second)))
				}
			}
		}
	}
	s.updateGauges()
}

// interactiveMode reports whether background/batch steps must not start.
// Queued interactive jobs count: they are about to run and should not have
// to compete with freshly started background steps.
func (s *Scheduler) interactiveMode(now time.Time) bool {
	if s.runningInteractive > 0 || s.q.len(job.Interactive) > 0 {
		return true
	}
	idle := s.cfg.Policy.InteractiveIdleBeforeBackground
	return !s.lastInteractiveEnd.IsZero() && now.Sub(s.lastInteractiveEnd) < idle
}

func (s *Scheduler) setMode(interactive bool, now time.Time) {
	mode := "idle"
	if interactive {
		mode = "interactive"
	}
	if mode != s.mode {
		s.mode = mode
		s.event(EvMode, "gpu", mode)
	}
}

// starvedJobs returns background/batch jobs that have made no progress for
// longer than policy.background_max_starvation, oldest first.
func (s *Scheduler) starvedJobs(now time.Time) []*jobState {
	limit := s.cfg.Policy.MaxStarvation()
	if limit <= 0 {
		return nil
	}
	var out []*jobState
	for _, c := range []job.Class{job.Background, job.Batch} {
		for _, js := range s.q.list(c) {
			if js.failed || js.remaining() == 0 || now.Sub(js.lastProgress) < limit {
				continue
			}
			out = append(out, js)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].lastProgress.Before(out[j].lastProgress) })
	return out
}

// batchOverdue reports whether js is a batch job that has made no progress
// for policy.batch_max_starvation: it may then run past queued background
// work and take a model background is using.
func (s *Scheduler) batchOverdue(js *jobState, now time.Time) bool {
	limit := s.cfg.Policy.BatchMaxStarvationOrDefault()
	return js.job.Class == job.Batch && limit > 0 && now.Sub(js.lastProgress) >= limit
}

// runningLowerSteps counts in-flight background/batch steps.
func (s *Scheduler) runningLowerSteps() int {
	n := 0
	for _, js := range s.jobs {
		if js.job.Class != job.Interactive {
			n += js.inflight
		}
	}
	return n
}

// planJob tries to dispatch as many steps of js as possible right now, or
// starts whatever is needed (load, eviction) so it can run later.
func (s *Scheduler) planJob(js *jobState, now time.Time) {
	s.planJobLimited(js, now, 0)
}

// planJobLimited is planJob with a cap on steps dispatched in this pass
// (0 = no cap).
func (s *Scheduler) planJobLimited(js *jobState, now time.Time, maxSteps int) {
	if js.failed || js.remaining() == 0 || s.expired(js) {
		return
	}
	if js.job.ModelID == "" && !s.pickVariant(js, now) {
		return
	}
	id := js.job.ModelID
	if reason, off := s.disabled[id]; off {
		s.fail(js, fmt.Errorf("%w: %s", ErrModelDisabled, reason), "disabled")
		return
	}
	sp := s.specs[id]

	if ent, ok := s.res.Get(id); ok {
		switch ent.State {
		case residency.Loading:
			js.reason = "model loading"
		case residency.Draining, residency.Stopping:
			js.reason = "model unloading"
		case residency.Quarantined:
			s.fail(js, ErrInstanceFailed, "quarantined")
		case residency.Ready:
			if !s.fresh() || !s.reconciled {
				js.reason = "waiting for GPU reconciliation"
				return
			}
			if s.committedMB() > s.budgetMB() {
				// External allocations can disappear. Our own recorded peaks
				// persist, so waiting for another sample cannot resolve them.
				js.reason = "waiting for VRAM"
				if ent.Measured && ent.VRAMMB > s.capacityMB(sp) {
					s.fail(js, &FitError{ent.VRAMMB, s.capacityMB(sp)}, "admission")
					return
				}
				if !s.res.Transitioning() {
					gap := s.res.CommittedMB() - s.budgetMB() - s.pendingFreeMB()
					if gap > 0 {
						victims := s.res.VictimsFor(gap, js.job.Class, s.batchOverdue(js, now), now, id)
						s.makeRoom(sp, victims, now)
					}
				}
				return
			}
			select {
			case <-ent.Instance.Done():
				s.fail(js, ErrInstanceFailed, "exited")
				return
			default:
			}
			n := 0
			for js.remaining() > 0 && ent.FreeSlots() > 0 && (maxSteps == 0 || n < maxSteps) {
				if s.expired(js) {
					return
				}
				s.dispatch(js, ent, s.now())
				n++
			}
			if js.remaining() > 0 {
				js.reason = "waiting for slot"
			}
		}
		return
	}

	if why := s.loadHold(js.job.Class, now); why != "" {
		js.reason = why
		return
	}
	status, err := s.ensureLoaded(sp, js.job.Class, s.batchOverdue(js, now), now)
	if js.job.Class == job.Interactive && (status == "evicting" || status == "load-queued") {
		s.interactiveLoadPending = true
	}
	if err != nil {
		s.fail(js, err, "admission")
		return
	}
	switch status {
	case "loading":
		js.reason = "model loading"
	case "evicting":
		js.reason = "evicting to make room"
	case "load-queued":
		js.reason = "waiting for another model to finish loading"
	default:
		js.reason = "waiting for VRAM" + s.heldBy(js.job.Class, now)
	}
}

// heldBy names the resident models that the residency rules keep from
// being evicted for class c, e.g. " (kept: e4b in use by background)".
// Pinned models are left out: they are always kept.
func (s *Scheduler) heldBy(c job.Class, now time.Time) string {
	var held []string
	for _, e := range s.res.All() {
		if e.State != residency.Ready || e.Evicting {
			continue
		}
		if p, why := s.res.Protected(e, c, now); p && why != "pinned" {
			held = append(held, e.ID+" "+why)
		}
	}
	if len(held) == 0 {
		return ""
	}
	return " (kept: " + strings.Join(held, ", ") + ")"
}

// ensureLoaded admits a model that is not resident. It returns one of:
//
//	"ready"    already resident
//	"loading"  a load was started (or is in progress)
//	"evicting" victims were marked; the load starts once they are gone
//	"load-queued" another model is loading; this one is next
//	"waiting"  nothing can be done right now
//
// or an error when the model can never fit. overdue marks a batch job past
// batch_max_starvation (see residency.VictimsFor).
func (s *Scheduler) ensureLoaded(sp *model.Spec, c job.Class, overdue bool, now time.Time) (string, error) {
	if _, off := s.disabled[sp.ID]; off {
		return "", ErrModelDisabled
	}
	if ent, ok := s.res.Get(sp.ID); ok {
		if ent.State != residency.Ready && ent.State != residency.Loading {
			return "waiting", nil
		}
		if ent.State == residency.Loading {
			return "loading", nil
		}
		return "ready", nil
	}
	decision, need, victims, err := s.planLoad(sp, c, overdue, now)
	if err != nil {
		return "", err
	}
	switch decision {
	case admFree:
		if err := s.startLoad(sp, need, c, now); err != nil {
			return "", err
		}
		return "loading", nil
	case admPending:
		return "load-queued", nil
	case admEvict: // apply this decision below
	default:
		return "waiting", nil
	}
	s.makeRoom(sp, victims, now)
	return "evicting", nil
}

func (s *Scheduler) makeRoom(sp *model.Spec, victims []*residency.Entry, now time.Time) {
	for _, v := range victims {
		reason := "make room for " + sp.ID
		if s.cfg.Policy.Eviction == config.EvictionCost {
			reason += fmt.Sprintf(", cost %.2g", s.res.Cost(v, now))
		}
		s.evict(v, reason)
	}
}

// reloadSeconds is the stored load time of e's model, or 0 when unknown.
func (s *Scheduler) reloadSeconds(e *residency.Entry) float64 {
	if p, ok := s.store.Get(s.profileKey(e.Spec)); ok {
		return p.LoadMS / 1000
	}
	return 0
}

// pendingFreeMB is the footprint of entries marked for eviction that have
// not been removed yet (draining or stopping).
func (s *Scheduler) pendingFreeMB() int {
	n := 0
	for _, e := range s.res.All() {
		if e.Evicting {
			n += e.VRAMMB
		}
	}
	return n
}

func (s *Scheduler) startLoad(sp *model.Spec, needMB int, c job.Class, now time.Time) error {
	rt, ok := s.runtimes[sp.Runtime]
	if !ok {
		return fmt.Errorf("no runtime %q", sp.Runtime)
	}
	reservation, err := s.ports.Reserve(s.cfg.Runtimes[sp.Runtime].PortRange)
	if err != nil {
		return err
	}
	port := reservation.Port
	ent := &residency.Entry{
		ID:          sp.ID,
		Spec:        sp,
		State:       residency.Loading,
		Port:        port,
		VRAMMB:      needMB,
		Slots:       sp.Parallel,
		LoadedFor:   c,
		LoadStarted: now,
	}
	s.res.Add(ent)
	s.event(EvLoad, sp.ID, fmt.Sprintf("reserve %d MB port=%d", needMB, port))
	s.log.Info("loading model", "model", sp.ID, "reserve_mb", needMB, "port", port)
	s.m.GPUVRAMReserved.Set(float64(s.reservedMB()) * 1024 * 1024)

	timeout := s.cfg.Runtimes[sp.Runtime].LoadTimeout
	go func() {
		ctx, cancel := context.WithTimeout(s.loadCtx, timeout)
		defer cancel()
		inst, err := rt.Load(ctx, sp, port)
		if s.send(evLoaded{id: sp.ID, entry: ent, inst: inst, err: err}) {
			return
		}
		if inst != nil {
			stopLate(inst, reservation)
			return
		}
		reservation.Release()
	}()
	return nil
}

// evict marks ent as a victim. It is stopped now if idle, otherwise when its
// last running step completes.
func (s *Scheduler) evict(ent *residency.Entry, reason string) {
	if ent.Evicting {
		return
	}
	ent.Evicting = true
	ent.State = residency.Draining
	s.event(EvEvict, ent.ID, fmt.Sprintf("%s (running=%d)", reason, ent.Running))
	s.log.Info("evicting model", "model", ent.ID, "reason", reason, "running", ent.Running)
	if ent.Running == 0 {
		s.stopEntry(ent, "evicted")
	}
}

func (s *Scheduler) dispatch(js *jobState, ent *residency.Entry, now time.Time) {
	step := js.dispatched
	js.dispatched++
	js.inflight++
	js.steps[step] = ent
	js.stepStart[step] = now
	ent.Running++
	s.res.Touch(ent.ID, js.job.Class, now)
	if step == 0 {
		s.res.Use(ent.ID, js.job.Class, now) // demand counts requests, not chunks
	}
	if js.job.Class == job.Interactive {
		s.runningInteractive++
	}
	if js.firstGrant.IsZero() {
		js.firstGrant = now
		js.job.State = job.Running
		s.m.QueueSeconds.WithLabelValues(string(js.job.Class)).Observe(now.Sub(js.job.Enqueued).Seconds())
	}
	if js.remaining() == 0 {
		s.q.remove(js)
	}
	js.reason = ""
	js.handle.grants <- Grant{
		Step:     step,
		Model:    ent.ID,
		Addr:     ent.Instance.Addr(),
		Instance: fmt.Sprintf("%s:%d", ent.ID, ent.Port),
		Queued:   js.firstGrant.Sub(js.job.Enqueued),
	}
	if step == 0 || js.job.Steps > 1 && step == js.job.Steps-1 {
		s.event(EvDispatch, js.job.ID, fmt.Sprintf("%s step %d/%d -> %s", js.job.Class, step+1, js.job.Steps, ent.ID))
	}
}

// ---- VRAM accounting ----

// budgetMB is what the scheduler may hand out in total.
func (s *Scheduler) budgetMB() int {
	if !s.snapOK {
		return 0
	}
	total := s.snap.TotalMB
	if s.cfg.GPU.VRAMLimitMB != nil && *s.cfg.GPU.VRAMLimitMB < total {
		total = *s.cfg.GPU.VRAMLimitMB
	}
	if b := total - s.cfg.GPU.HeadroomMB; b > 0 {
		return b
	}
	return 0
}

// committedMB is everything already spoken for: reservations, resident
// footprints and memory used by processes we do not manage.
func (s *Scheduler) committedMB() int { return s.res.CommittedMB() + s.externalMB }

func (s *Scheduler) availableMB() int {
	if a := s.budgetMB() - s.committedMB(); a > 0 {
		return a
	}
	return 0
}

func (s *Scheduler) reservedMB() int {
	n := 0
	for _, e := range s.res.All() {
		if e.State == residency.Loading {
			n += e.VRAMMB
		}
	}
	return n
}

// planLoad is the same side-effect-free decision for family selection,
// requests, preloads and admin loads. Only ensureLoaded changes residency.
func (s *Scheduler) planLoad(sp *model.Spec, c job.Class, overdue bool, now time.Time) (admission, int, []*residency.Entry, error) {
	if !s.fresh() || !s.reconciled || s.loadHold(c, now) != "" {
		return admNone, 0, nil, nil
	}
	need := s.needMB(sp)
	capacity := s.capacityMB(sp)
	if need <= 0 || need > capacity {
		return admNone, 0, nil, &FitError{need, capacity}
	}
	if s.res.Transitioning() {
		return admPending, 0, nil, nil
	}
	if need > capacity-s.externalMB {
		return admNone, 0, nil, nil
	}
	avail := s.budgetMB() - s.committedMB() // include any existing deficit in the eviction target
	if need <= avail {
		return admFree, need, nil, nil
	}
	// Account for lingering memory immediately but defer additional evictions.
	if s.externalMB > 0 && time.Now().Before(s.settleUntil) {
		return admNone, 0, nil, nil
	}
	gap := need - avail - s.pendingFreeMB()
	if gap <= 0 {
		return admEvict, 0, nil, nil
	}
	victims := s.res.VictimsFor(gap, c, overdue, now, sp.ID)
	if victims == nil {
		return admNone, 0, nil, nil
	}
	return admEvict, 0, victims, nil
}

// capacityMB excludes transient external usage, so preload retries can
// distinguish a temporarily busy device from a model that cannot fit it.
func (s *Scheduler) capacityMB(sp *model.Spec) int {
	mx := s.budgetMB()
	for id, other := range s.specs {
		if id == sp.ID || !other.Pinned {
			continue
		}
		// Temporary cold margins are already included in committedMB.
		mx -= s.floorMB(other)
	}
	return max(0, mx)
}

func (s *Scheduler) floorMB(sp *model.Spec) int {
	p, _ := s.store.Get(s.profileKey(sp))
	return max(sp.EstimateVRAMMB(), p.VRAMMB)
}

// Keep a separate cold-start margin until positive attribution.
func (s *Scheduler) needMB(sp *model.Spec) int {
	return s.floorMB(sp) + s.cfg.GPU.HeadroomMB
}

func (s *Scheduler) expired(js *jobState) bool {
	if js.job.Ctx.Err() != nil {
		s.onCancel(evCancel{id: js.job.ID, owner: js.handle})
		return true
	}
	if js.inflight == 0 && js.job.MaxWait > 0 && s.now().Sub(js.lastProgress) >= js.job.MaxWait {
		s.fail(js, ErrQueueTimeout, "timeout")
		return true
	}
	return false
}

func (s *Scheduler) updateGauges() {
	for _, c := range job.Classes {
		s.m.JobsQueued.WithLabelValues(string(c)).Set(float64(s.q.len(c)))
	}
	running := map[job.Class]int{}
	for _, js := range s.jobs {
		if js.inflight > 0 {
			running[js.job.Class]++
		}
	}
	for _, c := range job.Classes {
		s.m.JobsRunning.WithLabelValues(string(c)).Set(float64(running[c]))
	}
}

// ---- state snapshot ----

func (s *Scheduler) buildState() State {
	now := s.now()
	st := State{Now: now, Mode: s.mode, Events: s.ring.list()}
	st.GPU = GPUState{
		Name:        s.snap.Name,
		TotalMB:     s.snap.TotalMB,
		BudgetMB:    s.budgetMB(),
		UsedMB:      s.snap.UsedMB,
		ReservedMB:  s.reservedMB(),
		CommittedMB: s.committedMB(),
		AvailableMB: s.availableMB(),
		ExternalMB:  s.externalMB,
		UtilPct:     s.snap.UtilPct,
		SnapshotAt:  s.snap.At,
		Fresh:       s.fresh(),
		Ownership:   s.ownership(),
	}
	if now.Before(s.oomUntil) {
		st.GPU.OOMCooldownUntil = s.oomUntil
	}
	st.Healthy = !s.shuttingDown && st.GPU.Fresh && s.reconciled && s.committedMB() <= s.budgetMB() && !now.Before(s.oomUntil) && st.GPU.Ownership != "quarantined"
	st.GPU.Processes = s.gpuProcesses()
	for id, sp := range s.specs {
		p := s.preloads[id]
		if p == nil && !sp.Pinned {
			continue
		}
		if e, ok := s.res.Get(id); ok && e.State == residency.Ready {
			continue
		}
		if sp.Pinned {
			st.Healthy = false
		}
		load := PendingLoad{ID: id, Pinned: sp.Pinned, Status: "waiting"}
		if p != nil && p.status != "" {
			load.Status = p.status
		}
		if s.snapOK {
			capacity := s.capacityMB(sp)
			load.NeedMB, load.CapacityMB = s.needMB(sp), &capacity
			if load.NeedMB > capacity {
				load.Status = "model_too_large"
			}
		}
		st.PendingLoads = append(st.PendingLoads, load)
	}
	slices.SortFunc(st.PendingLoads, func(a, b PendingLoad) int { return strings.Compare(a.ID, b.ID) })
	for _, e := range s.res.All() {
		peak, _ := s.store.Get(s.profileKey(e.Spec))
		rm := ResidentModel{
			EstimateMB:      e.Spec.EstimateVRAMMB(),
			PeakMB:          peak.VRAMMB,
			ID:              e.ID,
			State:           string(e.State),
			Tier:            string(s.res.Tier(e, now)),
			VRAMMB:          e.VRAMMB,
			Measured:        e.Measured,
			Slots:           e.Slots,
			BusySlots:       e.Running,
			LoadedAt:        e.LoadedAt,
			LastUsed:        e.LastUsed,
			LastInteractive: e.LastInteractive,
			EvictCost:       s.res.Cost(e, now),
		}
		if e.Instance != nil {
			rm.PID = e.Instance.PID()
			rm.Addr = e.Instance.Addr()
			if !e.LoadedAt.IsZero() {
				rm.LoadSeconds = e.LoadedAt.Sub(e.LoadStarted).Seconds()
			}
		}
		st.Resident = append(st.Resident, rm)
	}
	for _, js := range s.jobs {
		if js.inflight == 0 && js.dispatched == 0 {
			continue
		}
		st.Running = append(st.Running, s.jobState(js, now))
	}
	for _, js := range s.q.all() {
		if js.dispatched > 0 {
			continue // partially dispatched jobs show under Running
		}
		st.Queued = append(st.Queued, s.jobState(js, now))
	}
	for id := range s.disabled {
		st.Disabled = append(st.Disabled, id)
	}
	sortJobStates(st.Running)
	slices.Sort(st.Disabled)
	return st
}

// gpuProcesses lists the processes of the latest snapshot, largest first
// (ties by PID), with their names and the model each of ours belongs to.
func (s *Scheduler) gpuProcesses() []GPUProcess {
	models := map[int]string{}
	for _, e := range s.res.All() {
		if e.Instance != nil {
			models[e.Instance.PID()] = e.ID
		}
	}
	out := make([]GPUProcess, 0, len(s.snap.Processes))
	for _, p := range s.snap.Processes {
		out = append(out, GPUProcess{PID: p.PID, Name: s.procNames[p.PID], UsedMB: p.UsedMB, Model: models[p.PID]})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].UsedMB != out[j].UsedMB {
			return out[i].UsedMB > out[j].UsedMB
		}
		return out[i].PID < out[j].PID
	})
	return out
}

func (s *Scheduler) jobState(js *jobState, now time.Time) JobState {
	waited := now.Sub(js.job.Enqueued)
	if !js.firstGrant.IsZero() {
		waited = js.firstGrant.Sub(js.job.Enqueued)
	}
	model := js.job.ModelID
	if model == "" {
		model = js.job.Family
	}
	out := JobState{
		ID:         js.job.ID,
		Class:      string(js.job.Class),
		Kind:       string(js.job.Kind),
		Model:      model,
		Family:     js.job.Family,
		State:      string(js.job.State),
		Enqueued:   js.job.Enqueued,
		WaitedMS:   waited.Milliseconds(),
		Steps:      js.job.Steps,
		Dispatched: js.dispatched,
		Completed:  js.completed,
		MaxWaitMS:  js.job.MaxWait.Milliseconds(),
	}
	if js.dispatched < js.job.Steps {
		out.Reason = js.reason
	}
	return out
}

func sortJobStates(l []JobState) {
	sort.Slice(l, func(i, j int) bool { return l[i].Enqueued.Before(l[j].Enqueued) })
}

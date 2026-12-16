package scheduler

import (
	"github.com/redxzeta/VRAMancer/internal/model"
	"github.com/redxzeta/VRAMancer/internal/residency"
)

// In-flight readings can span a start or exit. Never reconcile a new
// allocation against a sample begun before the transition.
func (s *Scheduler) invalidate() {
	s.generation++
	s.reconciled = false
	if !s.shuttingDown {
		s.pollGPU()
	}
}

func (s *Scheduler) fresh() bool {
	return s.snapOK && s.snapFailures == 0 && s.snap.Fresh(s.cfg.GPU.PollInterval)
}

// onSnapshot reconciles PID measurements against reservations. Attribute
// only known children. The remainder includes external and driver memory.
// A poll begun before a load or exit cannot confirm the new allocation.
func (s *Scheduler) onSnapshot(e evSnapshot) {
	s.polling = false
	now := s.now()
	for _, ent := range s.res.All() {
		s.checkOOM(ent, now)
	}
	if e.generation != s.generation {
		if !s.shuttingDown {
			s.pollGPU()
		}
		return
	}
	mismatch := s.snapOK && (s.gpuName != e.snap.Name || s.snap.DeviceID != e.snap.DeviceID || s.snap.TotalMB != e.snap.TotalMB || e.snap.At.Before(s.snap.At))
	if e.err != nil || mismatch || !e.snap.Consistent() || !e.snap.Fresh(s.cfg.GPU.PollInterval) {
		s.snapFailures++
		if s.snapFailures == 1 {
			s.event(EvFail, "gpu", "telemetry unavailable")
			s.log.Warn("GPU telemetry unavailable")
		}
		return
	}
	s.snapFailures = 0
	s.snap = e.snap
	s.procNames = e.names
	if !s.snapOK {
		s.gpuName = e.snap.Name
		identity := s.gpuName
		if e.snap.DeviceID != "" {
			identity += "\x00" + e.snap.DeviceID
		}
		for id, sp := range s.specs {
			s.profileKeys[id] = sp.ProfileKey(s.binaryIDs[sp.Runtime], identity)
		}
	}
	s.snapOK = true
	s.reconciled = true
	ours := 0
	for _, ent := range s.res.All() {
		if ent.Instance == nil {
			continue
		}
		mb := e.snap.UsedByPID(ent.Instance.PID())
		if mb <= 0 {
			// Missing attribution is never free capacity. For a real child
			// require a positive sample even if the rest of the GPU appears idle.
			if ent.Spec.RuntimeType != "simulation" {
				s.reconciled = false
			}
			continue
		}
		ours += mb
		peak, _ := s.store.Get(s.profileKey(ent.Spec))
		if !ent.Measured || mb > peak.VRAMMB {
			s.updateProfile(ent.Spec, func(p *model.Profile) { p.ObserveVRAM(mb) })
			charge := max(s.floorMB(ent.Spec), mb)
			if ent.State != residency.Ready {
				charge = max(charge, ent.VRAMMB)
			}
			ent.VRAMMB = charge
			ent.Measured = true
		}
	}
	s.externalMB = e.snap.UsedMB - ours
	mb := func(v int) float64 { return float64(v) * 1024 * 1024 }
	s.m.GPUVRAMUsedBytes.Set(mb(e.snap.UsedMB))
	s.m.GPUVRAMTotalBytes.Set(mb(s.budgetMB()))
	s.m.GPUVRAMReserved.Set(mb(s.reservedMB()))
	s.m.GPUUtilization.Set(float64(e.snap.UtilPct))
}

func (s *Scheduler) ownership() string {
	for _, e := range s.res.All() {
		if e.State == residency.Quarantined {
			return "quarantined"
		}
	}
	if !s.fresh() {
		return "telemetry unavailable"
	}
	if !s.reconciled {
		return "reconciling"
	}
	if s.committedMB() > s.budgetMB() {
		return "over budget"
	}
	if s.now().Before(s.oomUntil) {
		return "OOM cooldown"
	}
	if s.cfg.GPU.Device == "simulation" {
		return "simulation"
	}
	return "standalone (external ownership unverified)"
}

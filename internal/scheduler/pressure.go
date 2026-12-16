package scheduler

import (
	"fmt"
	"time"

	"github.com/redxzeta/VRAMancer/internal/job"
	"github.com/redxzeta/VRAMancer/internal/residency"
	"github.com/redxzeta/VRAMancer/internal/runtime"
)

const oomHold = 30 * time.Second

func (s *Scheduler) loadHold(c job.Class, now time.Time) string {
	if now.Before(s.oomUntil) {
		return "device out of memory: cooling down"
	}
	if c != job.Interactive && s.interactiveLoadPending {
		return "interactive request waiting for a load"
	}
	return ""
}

func (s *Scheduler) holdOOM(e *residency.Entry, now time.Time, n int) {
	s.oomUntil = now.Add(oomHold)
	s.m.DeviceOOMs.WithLabelValues(e.ID).Add(float64(n))
	s.event(EvOOM, e.ID, fmt.Sprintf("%d errors, cold starts paused", n))
}

// Inspect the cumulative count on exit too. A runtime can fail and exit
// entirely between two GPU polls.
func (s *Scheduler) observeOOM(e *residency.Entry, now time.Time) bool {
	rep, ok := e.Instance.(runtime.OOMReporter)
	if !ok {
		return false
	}
	n := rep.OOMs()
	delta := n - s.ooms[e.Instance]
	if delta <= 0 {
		return false
	}
	s.ooms[e.Instance] = n
	s.holdOOM(e, now, delta)
	return true
}

func (s *Scheduler) checkOOM(e *residency.Entry, now time.Time) {
	if e.State == residency.Ready && s.observeOOM(e, now) {
		s.recordFailure(e.ID, "device out of memory")
		s.evict(e, "device out of memory")
	}
}

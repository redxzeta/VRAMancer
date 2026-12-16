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

func (s *Scheduler) checkOOMs(now time.Time) {
	for _, e := range s.res.All() {
		rep, ok := e.Instance.(runtime.OOMReporter)
		if !ok || e.State != residency.Ready {
			continue
		}
		n := rep.OOMs()
		if d := n - s.ooms[e.Instance]; d > 0 {
			s.holdOOM(e, now, d)
			s.recordFailure(e.ID, "device out of memory")
			s.evict(e, "device out of memory")
		}
		s.ooms[e.Instance] = n
	}
}

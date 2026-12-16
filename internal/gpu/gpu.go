// Package gpu abstracts "how much memory does the GPU have, who is using it".
//
// The scheduler polls Monitor.Snapshot at gpu.poll_interval and attributes
// per-process usage to model instances by PID. Implementations: nvidia
// (nvidia-smi) and simulation.
package gpu

import (
	"context"
	"time"
)

// ProcessUsage is one process's footprint on the device.
type ProcessUsage struct {
	PID    int
	UsedMB int
}

// Snapshot is a point-in-time reading of one device.
type Snapshot struct {
	Name      string
	DeviceID  string `json:"-"` // private identity for profile keys
	TotalMB   int
	UsedMB    int // all users, including non-VRAMancer processes
	UtilPct   int // 0-100; -1 if unavailable
	Processes []ProcessUsage
	At        time.Time
}

// Fresh bounds sample age from the start of the device query.
func (s Snapshot) Fresh(interval time.Duration) bool {
	age := time.Since(s.At)
	return age >= 0 && age <= max(time.Second, 2*interval)
}

// Consistent rejects ambiguous device totals and duplicate PID attribution.
func (snap Snapshot) Consistent() bool {
	if snap.TotalMB <= 0 || snap.TotalMB > 1<<30 || snap.UsedMB < 0 || snap.UsedMB > snap.TotalMB || snap.UtilPct < -1 || snap.UtilPct > 100 || snap.Name == "" || snap.At.IsZero() {
		return false
	}
	seen := map[int]bool{}
	total := 0
	for _, p := range snap.Processes {
		if seen[p.PID] || p.PID <= 0 || p.UsedMB < 0 || p.UsedMB > snap.UsedMB {
			return false
		}
		seen[p.PID] = true
		total += p.UsedMB
	}
	return total <= snap.UsedMB
}

// UsedByPID returns the usage attributed to pid, or 0.
func (s Snapshot) UsedByPID(pid int) int {
	for _, p := range s.Processes {
		if p.PID == pid {
			return p.UsedMB
		}
	}
	return 0
}

// Monitor reads device state.
type Monitor interface {
	// Snapshot returns the current state. Implementations should be cheap
	// enough to call every few hundred milliseconds.
	Snapshot(ctx context.Context) (Snapshot, error)
}

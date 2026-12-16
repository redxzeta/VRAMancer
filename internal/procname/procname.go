// Package procname finds the executable name of a process by PID, for
// showing who else is using the GPU.
package procname

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
)

func Name(pid int) string { return FromProc("/proc", pid) }

// FromProc reads <procRoot>/<pid>/comm (Linux layout). Exported so tests can use a fake tree.
func FromProc(procRoot string, pid int) string {
	if pid <= 0 {
		return ""
	}
	b, err := os.ReadFile(filepath.Join(procRoot, strconv.Itoa(pid), "comm"))
	if err != nil {
		return ""
	}
	return strings.TrimRight(string(b), "\r\n")
}

// Cache remembers process names by PID. Safe for concurrent use.
type Cache struct {
	lookup func(pid int) string

	mu    sync.Mutex
	names map[int]string
}

// NewCache returns a cache that resolves names with lookup (Name if nil).
func NewCache(lookup func(pid int) string) *Cache {
	if lookup == nil {
		lookup = Name
	}
	return &Cache{lookup: lookup, names: map[int]string{}}
}

// Names returns the names of pids. Only PIDs missing from the previous call
// are looked up; the others keep the name they had. PIDs not in pids are
// forgotten, so a PID that comes back later (possibly reused by another
// process) is looked up again. A name that can't be determined is "" and is
// not retried while the PID stays.
func (c *Cache) Names(pids []int) map[int]string {
	c.mu.Lock()
	defer c.mu.Unlock()
	next := make(map[int]string, len(pids))
	for _, pid := range pids {
		if _, ok := next[pid]; ok {
			continue
		}
		name, ok := c.names[pid]
		if !ok {
			name = c.lookup(pid)
		}
		next[pid] = name
	}
	c.names = next
	out := make(map[int]string, len(next))
	for pid, name := range next {
		out[pid] = name
	}
	return out
}

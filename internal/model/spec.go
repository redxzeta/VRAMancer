// Package model holds the static description of a model variant (Spec) and
// the measured, persisted facts about it on this machine (Profile).
//
// A "model" for VRAMancer is a variant with launch args, not a file: VRAM and
// load time depend on (path, ctx, parallel, args, runtime binary, GPU).
package model

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"strings"
	"syscall"
	"time"

	"github.com/redxzeta/VRAMancer/internal/config"
)

// Spec is the scheduler's immutable view of a configured model.
type Spec struct {
	ID          string
	Runtime     string // runtime name in config (e.g. "llamacpp")
	RuntimeType string // adapter type (config.RuntimeLlamaCpp | config.RuntimeSimulation)

	Path         string
	MMProj       string
	Capabilities []string
	Ctx          int
	Parallel     int
	Args         []string
	Aliases      []string

	// DefaultArgs are the runtime's arguments applied before Args. The
	// adapter applies them; keep a copy here for profile identity.
	DefaultArgs []string

	Pinned  bool
	Preload bool

	binary, artifacts string
	estimate          Estimate

	// Simulation knobs.
	SimulatedVRAMMB int
	SimulatedLoad   time.Duration
}

// FromConfig materialises Specs for every configured model.
func FromConfig(cfg *config.Config) map[string]*Spec {
	out := make(map[string]*Spec, len(cfg.Models))
	for id, m := range cfg.Models {
		out[id] = &Spec{
			ID:              id,
			Runtime:         m.Runtime,
			RuntimeType:     cfg.Runtimes[m.Runtime].Type,
			Path:            m.Path,
			MMProj:          m.MMProj,
			Capabilities:    append([]string(nil), m.Capabilities...),
			Ctx:             m.Ctx,
			Parallel:        m.Parallel,
			Args:            append([]string(nil), m.Args...),
			DefaultArgs:     append([]string(nil), cfg.Runtimes[m.Runtime].DefaultArgs...),
			Aliases:         append([]string(nil), m.Aliases...),
			Pinned:          m.Pinned,
			Preload:         m.Preload,
			binary:          cfg.Runtimes[m.Runtime].Binary,
			SimulatedVRAMMB: m.SimulatedVRAMMB,
			SimulatedLoad:   m.SimulatedLoad,
		}
		out[id].artifacts = out[id].identity()
	}
	return out
}

// HasCapability reports whether the model declares cap.
func (s *Spec) HasCapability(cap string) bool {
	for _, c := range s.Capabilities {
		if c == cap {
			return true
		}
	}
	return false
}

// ProfileKey identifies the (variant, runtime build, gpu) tuple a Profile
// belongs to. runtimeID names the runtime build (scheduler.RuntimeID) so
// that a different llama.cpp starts with fresh measurements; gpuName is the
// device name reported by the monitor. Runtime defaults and model arguments
// retain their exact argv order, including flag/value pairs and overrides.
func (s *Spec) ProfileKey(runtimeID, gpuName string) string {
	path := s.Path
	if path == "" { // simulated models have no file; identify them by id
		path = "id:" + s.ID
	}
	parts := []string{
		// Older schemas omitted runtime defaults or sorted model arguments;
		// their launch settings cannot be reconstructed safely.
		"profile-v4", s.ID, s.artifacts, strings.Join(s.Capabilities, "\x00"), fmt.Sprint(s.SimulatedVRAMMB),
		s.RuntimeType, path, s.MMProj,
		fmt.Sprint(s.Ctx), fmt.Sprint(s.Parallel),
		strings.Join(s.DefaultArgs, "\x00"),
		strings.Join(s.Args, "\x00"),
		runtimeID, gpuName,
	}
	sum := sha256.Sum256([]byte(strings.Join(parts, "\x01")))
	return hex.EncodeToString(sum[:16])
}

// EstimateVRAMMB is the pre-measurement admission size. See EstimateVRAM
// for the breakdown.
func (s *Spec) EstimateVRAMMB() int {
	if s.estimate.Method != "" {
		return s.estimate.TotalMB
	}
	return EstimateVRAM(s).TotalMB
}

func (s *Spec) LaunchArgs() []string {
	return append(append([]string(nil), s.DefaultArgs...), s.Args...)
}

// Detect replacement even if the size and mtime are preserved. Read only
// metadata, never hash gigabytes of weights on the scheduling path.
func (s *Spec) identity() string {
	if s.RuntimeType == config.RuntimeSimulation {
		return "simulation"
	}
	var b strings.Builder
	for _, p := range []string{s.Path, s.MMProj, s.binary} {
		if p == "" {
			continue
		}
		st, err := os.Stat(p)
		if err != nil || !st.Mode().IsRegular() {
			return ""
		}
		stat := st.Sys().(*syscall.Stat_t)
		fmt.Fprintf(&b, "%q:%d:%d:%d:%d:%v;", p, stat.Dev, stat.Ino, st.Size(), st.ModTime().UnixNano(), stat.Ctim)
	}
	return b.String()
}

func (s *Spec) Unchanged() bool {
	return s.binary == "" || s.artifacts != "" && s.artifacts == s.identity()
}

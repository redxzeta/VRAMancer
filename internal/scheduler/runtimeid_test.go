package scheduler

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/redxzeta/VRAMancer/internal/config"
	"github.com/redxzeta/VRAMancer/internal/model"
	"github.com/redxzeta/VRAMancer/internal/runtime/llamacpp"
)

// The reported build identifier is independent of the file fingerprint.
func TestRuntimeIDFollowsBuildNotFile(t *testing.T) {
	bin := filepath.Join(t.TempDir(), "llama-server")
	write := func(build string) config.Runtime {
		t.Helper()
		stub := "#!/bin/sh\necho 'version: " + build + " (a1b2c3d)' >&2\n"
		if err := os.WriteFile(bin, []byte(stub), 0o755); err != nil {
			t.Fatal(err)
		}
		return config.Runtime{Type: config.RuntimeLlamaCpp, Binary: bin}
	}
	id := func(rc config.Runtime) string { return RuntimeID(rc, llamacpp.New(rc, "")) }

	rc := write("11060")
	first := id(rc)
	if first != "b11060-a1b2c3d" {
		t.Fatalf("RuntimeID = %q", first)
	}
	later := time.Now().Add(time.Hour)
	if err := os.Chtimes(bin, later, later); err != nil {
		t.Fatal(err)
	}
	if again := id(rc); again != first {
		t.Errorf("same build, new mtime: %q != %q", again, first)
	}
	if other := id(write("11100")); other == first {
		t.Errorf("a different build must change the id, got %q", other)
	}

	// A binary that does not report a version falls back to path+mtime+size.
	if err := os.WriteFile(bin, []byte("#!/bin/sh\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if fb := id(rc); fb == "" || fb == first || filepath.Dir(fb) != filepath.Dir(bin) {
		t.Errorf("fallback id = %q", fb)
	}
}

func TestAdmissionInvalidatesStaleProfile(t *testing.T) {
	s := fixtureScheduler(t)
	sp := s.specs["chat"]
	for _, change := range []string{"defaults", "arguments", "build", "device"} {
		old := *sp
		build, device := "simulation", "test"
		switch change {
		case "defaults":
			old.DefaultArgs = []string{"-ngl", "0"}
		case "arguments":
			old.Args = []string{"-ctk", "q8_0"}
		case "build":
			build = "old"
		case "device":
			device = "other"
		}
		s.store.Update(old.ProfileKey(build, device), sp.ID, func(p *model.Profile) { p.ObserveVRAM(15000) })
		if s.floorMB(sp) != sp.EstimateVRAMMB() {
			t.Fatal("stale measurement reused after change to", change)
		}
	}
}

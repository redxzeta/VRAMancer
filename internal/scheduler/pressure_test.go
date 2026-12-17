package scheduler

import (
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/redxzeta/VRAMancer/internal/job"
)

// Three models that fit together in 16 GB, plus a pinned embedder.
const (
	pmA = "  a: { runtime: sim, capabilities: [chat], simulated_vram_mb: 3000, simulated_load_time: 5ms, parallel: 2 }\n"
	pmB = "  b: { runtime: sim, capabilities: [chat], simulated_vram_mb: 3000, simulated_load_time: 5ms, parallel: 2 }\n"
	pmC = "  c: { runtime: sim, capabilities: [chat], simulated_vram_mb: 3000, simulated_load_time: 5ms, parallel: 2 }\n"
	pmE = "  e: { runtime: sim, capabilities: [embedding], simulated_vram_mb: 500, simulated_load_time: 5ms, parallel: 2, pinned: true }\n"
)

func queuedReason(sub string) func(State) bool {
	return func(st State) bool {
		for _, j := range st.Queued {
			if strings.Contains(j.Reason, sub) {
				return true
			}
		}
		return false
	}
}

func TestInteractiveLoadNotStarvedByLowerLoads(t *testing.T) {
	models := "  big: { runtime: sim, capabilities: [chat], simulated_vram_mb: 10000, simulated_load_time: 100ms, parallel: 2 }\n" +
		"  x: { runtime: sim, capabilities: [chat], simulated_vram_mb: 6000, simulated_load_time: 100ms, parallel: 2 }\n" +
		"  y: { runtime: sim, capabilities: [chat], simulated_vram_mb: 5000, simulated_load_time: 100ms, parallel: 2 }\n"
	h := newHarness(t, 16000, models)
	bg := h.submit(job.Background, "x", 1)
	h.eventually(func(st State) bool { r := h.resident("x"); return r != nil }, "x loading for background")
	chat := h.submit(job.Interactive, "big", 1)
	batch := h.submit(job.Batch, "y", 1)
	h.clock.Advance(5 * time.Second) // background and batch count as starved from now on
	if err := h.runToCompletion(chat, wait); err != nil {
		t.Fatalf("interactive request: %v\n%s", err, h.dump())
	}
	if n := h.loadsOf("x") + h.loadsOf("y"); n > 2 {
		t.Errorf("lower classes loaded %d times while interactive waited", n)
	}
	h.clock.Advance(time.Second) // big turns cold, interactive mode ends
	for _, hd := range []*Handle{bg, batch} {
		if err := h.runToCompletion(hd, wait); err != nil {
			t.Fatalf("lower classes must still get their turn: %v\n%s", err, h.dump())
		}
	}
}

func TestColdStartsSerialized(t *testing.T) {
	slow := strings.ReplaceAll(pmA+pmB, "simulated_load_time: 5ms", "simulated_load_time: 70ms")
	h := newHarness(t, 16000, slow)
	ha := h.submit(job.Interactive, "a", 1)
	hb := h.submit(job.Interactive, "b", 1)
	h.eventually(func(st State) bool {
		loading := 0
		for _, r := range st.Resident {
			if r.State == "loading" {
				loading++
			}
		}
		return loading == 1 && queuedReason("another model to finish loading")(st)
	}, "one load at a time, the other says why it waits")
	for _, hd := range []*Handle{ha, hb} {
		if err := h.runToCompletion(hd, wait); err != nil {
			t.Fatal(err)
		}
	}
}

func TestOOMTargetsReporter(t *testing.T) {
	h := newHarness(t, 16000, pmA+pmB+pmC)
	h.run(job.Interactive, "a")
	h.run(job.Interactive, "b")
	h.rt.Instance("a").ReportOOM(2)
	h.eventually(notResident("a"), "OOM process exits")
	if h.resident("b") == nil || len(h.events(EvOOM)) != 1 {
		t.Fatal(h.dump())
	}
	if got := h.s.State().GPU.OOMCooldownUntil; !got.Equal(h.clock.Now().Add(oomHold)) {
		t.Fatalf("wrong cooldown deadline %v", got)
	}
	c := h.submit(job.Interactive, "c", 1)
	h.eventually(queuedReason("out of memory"), "all classes held")
	h.clock.Advance(oomHold + time.Second)
	if !h.s.State().GPU.OOMCooldownUntil.IsZero() {
		t.Fatal("expired cooldown still shown")
	}
	if err := h.runToCompletion(c, wait); err != nil {
		t.Fatal(err)
	}
}

func TestExternalPressurePausesAndResumesResidentWork(t *testing.T) {
	h := newHarness(t, 16000, pmA+pmB)
	h.run(job.Interactive, "a")
	h.run(job.Interactive, "b")
	for range 2 {
		h.gpu.SetExternal(9800)
		h.eventually(func(st State) bool { return st.GPU.Ownership == "over budget" }, "external pressure")
		j := h.submit(job.Interactive, "a", 1)
		h.eventually(func(st State) bool { return len(st.Queued) == 1 && len(st.Running) == 0 }, "hold resident grant")
		h.gpu.SetExternal(0)
		if err := h.runToCompletion(j, wait); err != nil {
			t.Fatal(err)
		}
	}
	if len(h.events(EvEvict)) != 0 || h.loadsOf("a") != 1 || h.loadsOf("b") != 1 {
		t.Fatal(h.dump())
	}
}

func TestPeakGrowthWhileResident(t *testing.T) {
	h := newHarness(t, 16000, pmA+pmB)
	h.run(job.Interactive, "a")
	h.run(job.Interactive, "b")
	pid := h.resident("a").PID
	h.gpu.Attach(pid, 12800) // two resident models now exceed the 15488 MiB budget
	h.eventually(func(st State) bool { return st.GPU.Ownership == "over budget" }, "peak growth")
	h.run(job.Interactive, "a")
	if r := h.resident("a"); r.EstimateMB != 3000 || r.PeakMB != 12800 || h.resident("b") != nil || h.loadsOf("a") != 1 {
		t.Fatal(h.dump())
	}
	h.gpu.Attach(pid, 15800)
	h.eventually(func(st State) bool { return st.GPU.Ownership == "over budget" }, "single model over budget")
	j := h.submit(job.Interactive, "a", 1)
	if err := h.finish(j, wait); !errors.Is(err, ErrModelTooLarge) {
		t.Fatal(err)
	}
}

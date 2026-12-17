package scheduler

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/redxzeta/VRAMancer/internal/config"
	"github.com/redxzeta/VRAMancer/internal/gguf/gguftest"
	sim "github.com/redxzeta/VRAMancer/internal/gpu/simulation"
	"github.com/redxzeta/VRAMancer/internal/job"
	"github.com/redxzeta/VRAMancer/internal/model"
	"github.com/redxzeta/VRAMancer/internal/residency"
	"github.com/redxzeta/VRAMancer/internal/runtime"
	rs "github.com/redxzeta/VRAMancer/internal/runtime/simulation"
)

func fixtureScheduler(t testing.TB) *Scheduler {
	c, err := config.Parse([]byte(fmt.Sprintf(baseYAML, 48100, 48109, chat+chat2+vision)))
	if err != nil {
		t.Fatal(err)
	}
	g := sim.New("test", 16000)
	s, err := New(c, map[string]runtime.Runtime{"sim": rs.New(g)}, g, nil, nil, Options{Logger: slog.New(slog.NewTextHandler(io.Discard, nil)), ShutdownTimeout: 30 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	if err = s.snapshotSync(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.shutdown(); close(s.stopped); s.drainAfterStop() })
	return s
}

type failedStop struct {
	runtime.Instance
	done chan struct{}
}

func (i *failedStop) Stop(context.Context) error { return errors.New("still live") }
func (i *failedStop) Done() <-chan struct{}      { return i.done }
func (i *failedStop) PID() int                   { return 111 }
func (i *failedStop) Addr() string               { return "stub" }

func TestFailClosedAdmission(t *testing.T) {
	s := fixtureScheduler(t)
	sp := s.specs["chat"]
	s.snap.At = time.Now().Add(-time.Hour)
	blocked := func() {
		status, err := s.ensureLoaded(sp, job.Interactive, false, s.now())
		if err != nil || status != "waiting" || s.committedMB() != 0 {
			t.Fatal(status, err, s.committedMB())
		}
	}
	blocked()
	s.snap.At = time.Now()
	bad := s.snap
	bad.UsedMB = bad.TotalMB + 1
	s.onSnapshot(evSnapshot{snap: bad})
	blocked()
	if err := s.snapshotSync(t.Context()); err != nil {
		t.Fatal(err)
	}
	s.onSnapshot(evSnapshot{err: errors.New("poll failed")})
	blocked()
	if err := s.snapshotSync(t.Context()); err != nil {
		t.Fatal(err)
	}
	i := &failedStop{done: make(chan struct{})}
	s.updateProfile(sp, func(p *model.Profile) { p.ObserveVRAM(10000) })
	r, err := s.ports.Reserve([2]int{48100, 48109})
	if err != nil {
		t.Fatal(err)
	}
	ent := &residency.Entry{ID: "chat", Spec: sp, State: residency.Ready, Slots: 1, VRAMMB: s.needMB(sp), Instance: i, Port: r.Port}
	s.res.Add(ent)
	// A failed result from an older start must not release the current port.
	s.onLoaded(evLoaded{id: ent.ID, entry: &residency.Entry{}, err: errors.New("late failure")})
	if current, ok := s.res.Get(ent.ID); !ok || current != ent || s.ports.Get(r.Port) == nil {
		t.Fatal("old load disturbed current instance")
	}
	s.gpu.(*sim.Monitor).Attach(111, 4000)
	if err := s.snapshotSync(t.Context()); err != nil {
		t.Fatal(err)
	}
	if s.committedMB() != 10000 {
		t.Fatal("lowered trusted peak", s.committedMB())
	}
	// A real child absent from the process list blocks all new starts.
	sp.RuntimeType = config.RuntimeLlamaCpp
	s.gpu.(*sim.Monitor).Detach(111)
	if err := s.snapshotSync(t.Context()); err != nil || s.reconciled || s.committedMB() != 10000 {
		t.Fatal("missing attribution treated as free")
	}
	s.stopEntry(ent, "test")
	s.handle(<-s.events)
	if s.committedMB() != 10000 || ent.State != residency.Quarantined || s.ports.Get(r.Port) == nil {
		t.Fatal("released live reservation")
	}
	close(i.done)
	s.onDied(evDied{id: ent.ID, inst: i})
	if s.committedMB() != 0 || s.ports.Len() != 0 {
		t.Fatal("failed to reconcile verified death")
	}
}

func TestExternalDuringColdLoad(t *testing.T) {
	h := newHarness(t, 24576, strings.ReplaceAll(chat+chat2, "20ms", "150ms"))
	a := h.submit(job.Interactive, "chat", 1)
	h.eventually(func(st State) bool {
		return len(st.Resident) == 1 && st.Resident[0].State == "loading" && st.GPU.ReservedMB == 9512
	}, "first load")
	h.gpu.SetExternal(10000)
	h.eventually(func(st State) bool { return st.GPU.ExternalMB == 10000 }, "external allocation immediately visible")
	b := h.submit(job.Interactive, "chat2", 1)
	g := h.grant(a, wait)
	st := h.s.State()
	if len(st.Resident) != 1 || st.GPU.ReservedMB != 0 || st.GPU.CommittedMB != 19000 || st.GPU.BudgetMB != 24064 || h.loadsOf("chat2") != 0 {
		t.Fatal(h.dump())
	}
	b.Cancel()
	h.finish(b, wait)
	a.StepDone(g.Step, nil, Usage{})
}

func TestDispatchBoundary(t *testing.T) {
	h := newHarness(t, 16000, chat)
	h.run(job.Interactive, "chat")
	for _, cancelled := range []bool{true, false} {
		hd := h.submit(job.Interactive, "chat", 1, func(j *job.Job) {
			if cancelled {
				ctx, cancel := context.WithCancel(j.Ctx)
				cancel()
				j.Ctx = ctx
			} else {
				j.Enqueued = j.Enqueued.Add(-time.Second)
				j.MaxWait = time.Millisecond
			}
		})
		want := ErrQueueTimeout
		if cancelled {
			want = ErrCancelled
		}
		if err := h.finish(hd, wait); !errors.Is(err, want) || len(hd.grants) != 0 {
			t.Fatal(err)
		}
	}
	cur := h.submit(job.Interactive, "chat", 1)
	g := h.grant(cur, wait)
	bg := h.submit(job.Background, "chat", 1)
	next := h.submit(job.Interactive, "chat", 1)
	h.s.State()
	h.clock.Advance(4 * time.Second)
	cur.StepDone(g.Step, nil, Usage{})
	gb := h.grant(bg, wait)
	bg.StepDone(gb.Step, nil, Usage{})
	if err := h.runToCompletion(next, wait); err != nil {
		t.Fatal(err)
	}
}

func TestQueueCapacityAndImpossibleFamily(t *testing.T) {
	s := fixtureScheduler(t)
	for i := range MaxJobs + 1 {
		j := job.New(fmt.Sprint(i), t.Context(), job.Interactive, job.Chat, "chat")
		h, err := s.Submit(j)
		if err != nil {
			t.Fatal(err)
		}
		s.handle(<-s.events)
		if i == MaxJobs && !errors.Is(h.Err(), ErrOverloaded) {
			t.Fatal(h.Err())
		}
	}
	h := newHarness(t, 4000, chat+chat2)
	hd := h.submit(job.Interactive, "", 1, func(j *job.Job) { j.Family = "family"; j.Variants = []string{"chat", "chat2"} })
	if err := h.finish(hd, wait); !errors.Is(err, ErrModelTooLarge) {
		t.Fatal(err)
	}
}

func BenchmarkAuditDrain(b *testing.B) {
	for _, n := range []int{16, 256, 1024} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			l := make([]*jobState, n)
			for i := range l {
				l[i] = &jobState{job: &job.Job{Class: job.Interactive}}
			}
			q := newQueue()
			b.ReportAllocs()
			for b.Loop() {
				q.byClass[job.Interactive] = append([]*jobState(nil), l...)
				for _, v := range l {
					q.remove(v)
				}
			}
		})
	}
}

func BenchmarkAuditBlocked(b *testing.B) {
	var w gguftest.Writer
	w.String("general.architecture", "qwen3")
	w.U32("qwen3.block_count", 40)
	w.U32("qwen3.embedding_length", 5120)
	w.U32("qwen3.attention.head_count", 40)
	w.U32("qwen3.attention.head_count_kv", 8)
	for i := 0; i < 40; i++ {
		for j := 0; j < 7; j++ {
			w.Tensor(fmt.Sprintf("blk.%d.w%d", i, j), gguftest.Q4_K, 5120, 5120)
		}
	}
	path := filepath.Join(b.TempDir(), "fixture.gguf")
	if err := os.WriteFile(path, w.Bytes(), 0600); err != nil {
		b.Fatal(err)
	}
	for _, known := range []bool{false, true} {
		b.Run(fmt.Sprint(known), func(b *testing.B) {
			s := fixtureScheduler(b)
			s.cfg.GPU.PollInterval = 5 * time.Second
			sp := s.specs["chat"]
			sp.Ctx = 8192
			sp.Path = path
			sp.RuntimeType = "llamacpp"
			if err := model.Prepare(s.specs); err != nil {
				b.Fatal(err)
			}
			s.profileKeys[sp.ID] = sp.ProfileKey("simulation", "test")
			if known {
				s.updateProfile(sp, func(p *model.Profile) { p.ObserveVRAM(5500) })
			}
			s.res.Add(&residency.Entry{ID: "chat2", Spec: s.specs["chat2"], State: residency.Loading, VRAMMB: 12000})
			defer s.res.Remove("chat2")
			for i := 0; i < 16; i++ {
				j := job.New(fmt.Sprint(i), context.Background(), job.Interactive, job.Chat, "chat")
				s.onSubmit(evSubmit{js: &jobState{job: j, handle: newHandle(s, j)}})
			}
			b.ReportAllocs()
			for b.Loop() {
				s.schedule()
			}
			if !s.fresh() || s.res.Len() != 1 || s.q.len(job.Interactive) != 16 {
				b.Fatal("expected all blocked")
			}
		})
	}
}

func TestOOMExitBetweenPolls(t *testing.T) {
	s := fixtureScheduler(t)
	sp := s.specs["chat"]
	inst, err := s.runtimes["sim"].Load(t.Context(), sp, 0)
	if err != nil {
		t.Fatal(err)
	}
	i := inst.(*rs.Instance)
	s.res.Add(&residency.Entry{ID: sp.ID, Spec: sp, State: residency.Ready, Instance: i})
	i.ReportOOM(1)
	i.Kill()
	<-i.Done()
	s.onDied(evDied{id: sp.ID, inst: i})
	if s.loadHold(job.Interactive, s.now()) == "" || len(s.breakers[sp.ID].failures) != 1 {
		t.Fatal("expected cooldown and one failure for OOM crash")
	}
}

func TestQuarantineKeepsColdReservation(t *testing.T) {
	s := fixtureScheduler(t)
	sp := s.specs["chat"]
	inst := &failedStop{done: make(chan struct{})}
	charge := s.needMB(sp)
	s.res.Add(&residency.Entry{ID: sp.ID, Spec: sp, Instance: inst, State: residency.Quarantined, VRAMMB: charge})
	s.gpu.(*sim.Monitor).Attach(inst.PID(), 4000)
	if err := s.snapshotSync(t.Context()); err != nil || s.committedMB() != charge {
		t.Fatal(err, s.committedMB(), charge)
	}
	h, err := s.Submit(job.NewFamily("family", t.Context(), job.Interactive, job.Chat, "family", []string{sp.ID}))
	if err != nil {
		t.Fatal(err)
	}
	s.handle(<-s.events)
	s.schedule()
	if !errors.Is(h.Err(), ErrInstanceFailed) {
		t.Fatal("quarantined family should fail immediately", h.Err())
	}
	close(inst.done)
	s.onDied(evDied{id: sp.ID, inst: inst})
}

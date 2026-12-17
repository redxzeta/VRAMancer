package scheduler

import (
	"slices"

	"github.com/redxzeta/VRAMancer/internal/job"
)

// queue holds waiting jobs, one FIFO per class. The planner chooses among classes.
type queue struct {
	byClass map[job.Class][]*jobState
}

func newQueue() *queue {
	return &queue{byClass: map[job.Class][]*jobState{}}
}

func (q *queue) push(js *jobState) {
	q.byClass[js.job.Class] = append(q.byClass[js.job.Class], js)
}

func (q *queue) remove(js *jobState) {
	c := js.job.Class
	if i := slices.Index(q.byClass[c], js); i >= 0 {
		q.byClass[c] = slices.Delete(q.byClass[c], i, i+1)
	}
}

// list returns the waiting jobs of class c in FIFO order (shared slice; do
// not mutate).
func (q *queue) list(c job.Class) []*jobState { return q.byClass[c] }

func (q *queue) len(c job.Class) int { return len(q.byClass[c]) }

// all returns every waiting job, highest class first, FIFO within class.
func (q *queue) all() []*jobState {
	var out []*jobState
	for _, c := range job.Classes {
		out = append(out, q.byClass[c]...)
	}
	return out
}

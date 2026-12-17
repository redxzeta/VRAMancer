// Package api is the HTTP surface: OpenAI-compatible endpoints, admin state
// and metrics. It translates requests into jobs and proxies bytes; it holds
// no scheduling policy.
package api

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"sort"
	"sync"
	"time"

	"github.com/redxzeta/VRAMancer/internal/config"
	"github.com/redxzeta/VRAMancer/internal/job"
	"github.com/redxzeta/VRAMancer/internal/metrics"
	"github.com/redxzeta/VRAMancer/internal/scheduler"
)

// Scheduler is what the API needs from the control plane.
type Scheduler interface {
	Submit(j *job.Job) (*scheduler.Handle, error)
	State() scheduler.State
	LoadModel(id string) error
	UnloadModel(id string) error
	EnableModel(id string) error
}

// Server wires handlers.
type Server struct {
	cfg                 *config.Config
	metrics             *metrics.Metrics
	sched               Scheduler
	version             string
	admin, inferenceMux *http.ServeMux
	mu                  sync.Mutex
	active              int
	buffered            int64
	proxy               *proxy
	allowedHosts        map[string]bool

	// MaxBodyBytes bounds request bodies (vision requests carry base64
	// images). Default 32 MB.
	MaxBodyBytes int64
}

// New builds the handler tree. sched may be nil for a control-plane-less
// server (inference endpoints then answer 503).
func New(cfg *config.Config, m *metrics.Metrics, sched Scheduler, version string) *Server {
	s := &Server{
		cfg:          cfg,
		metrics:      m,
		sched:        sched,
		version:      version,
		admin:        http.NewServeMux(),
		inferenceMux: http.NewServeMux(),
		proxy:        newProxy(),
		allowedHosts: allowedHosts(cfg.Server),
		MaxBodyBytes: 32 << 20,
	}
	s.routes()
	return s
}

func (s *Server) routes() {
	s.admin.HandleFunc("GET /health", s.health)
	s.admin.Handle("GET /metrics", s.metrics.Handler())
	s.admin.HandleFunc("GET /{$}", s.root)
	s.admin.HandleFunc("GET /admin/ui", s.adminUI)
	s.admin.HandleFunc("GET /admin/state", s.adminState)
	s.admin.HandleFunc("POST /admin/models/{id}/load", s.adminModel("load"))
	s.admin.HandleFunc("POST /admin/models/{id}/unload", s.adminModel("unload"))
	s.admin.HandleFunc("POST /admin/models/{id}/enable", s.adminModel("enable"))
	s.inferenceMux.HandleFunc("GET /v1/models", s.listModels)
	s.inferenceMux.HandleFunc("POST /v1/chat/completions", s.inference(job.Chat))
	s.inferenceMux.HandleFunc("POST /v1/completions", s.inference(job.Completion))
	s.inferenceMux.HandleFunc("POST /v1/embeddings", s.inference(job.Embedding))
}

func (s *Server) AdminHandler() http.Handler { return s.wrap(s.admin) }

func (s *Server) InferenceHandler(key string) http.Handler {
	return s.wrap(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if key == "" || subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+key)) != 1 {
			w.Header().Set("WWW-Authenticate", "Bearer")
			WriteError(w, 401, "authentication_error", "unauthorized", "valid bearer token required")
			return
		}
		s.inferenceMux.ServeHTTP(w, r)
	}))
}

type timedWriter struct{ http.ResponseWriter }

func (w timedWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }
func (w timedWriter) Write(p []byte) (int, error) {
	_ = http.NewResponseController(w.ResponseWriter).SetWriteDeadline(time.Now().Add(30 * time.Second))
	return w.ResponseWriter.Write(p)
}

func (s *Server) wrap(next http.Handler) http.Handler {
	protected := s.protectBrowserRequests(next)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Server", "vramancer/"+s.version)
		w.Header().Set("X-Content-Type-Options", "nosniff")
		protected.ServeHTTP(timedWriter{w}, r)
	})
}

func (s *Server) health(w http.ResponseWriter, _ *http.Request) {
	if s.sched == nil || !s.sched.State().Healthy {
		writeJSON(w, 503, map[string]any{"status": "degraded", "version": s.version})
		return
	}
	writeJSON(w, 200, map[string]any{"status": "ok", "version": s.version})
}

func (s *Server) adminState(w http.ResponseWriter, _ *http.Request) {
	if s.sched == nil {
		writeJSON(w, http.StatusOK, scheduler.State{Mode: "no scheduler"})
		return
	}
	writeJSON(w, http.StatusOK, s.sched.State())
}

func (s *Server) adminModel(op string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.sched == nil {
			WriteError(w, http.StatusServiceUnavailable, "server_error", "no_scheduler", "scheduler not running")
			return
		}
		id := r.PathValue("id")
		if _, ok := s.cfg.Models[id]; !ok {
			WriteError(w, http.StatusNotFound, "invalid_request_error", "model_not_found", "unknown model")
			return
		}
		var err error
		switch op {
		case "load":
			err = s.sched.LoadModel(id)
		case "unload":
			err = s.sched.UnloadModel(id)
		case "enable":
			err = s.sched.EnableModel(id)
		}
		if err != nil {
			if errors.Is(err, scheduler.ErrModelTooLarge) || errors.Is(err, scheduler.ErrModelDisabled) || errors.Is(err, scheduler.ErrShuttingDown) {
				writeJobError(w, false, err)
				return
			}
			WriteError(w, http.StatusConflict, "server_error", "admin_"+op+"_failed", "operation unavailable")
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "model": id, "op": op})
	}
}

// listModels answers GET /v1/models in OpenAI shape, including aliases as
// separate entries so `client.models.list()` shows every name that works.
func (s *Server) listModels(w http.ResponseWriter, _ *http.Request) {
	type entry struct {
		ID           string   `json:"id"`
		Object       string   `json:"object"`
		OwnedBy      string   `json:"owned_by"`
		Root         string   `json:"root,omitempty"`
		Capabilities []string `json:"capabilities,omitempty"`
		Variants     []string `json:"variants,omitempty"` // families: best first
	}
	var data []entry
	for id, m := range s.cfg.Models {
		data = append(data, entry{ID: id, Object: "model", OwnedBy: "vramancer", Capabilities: m.Capabilities})
		for _, a := range m.Aliases {
			data = append(data, entry{ID: a, Object: "model", OwnedBy: "vramancer", Root: id})
		}
	}
	for id, f := range s.cfg.Families {
		data = append(data, entry{ID: id, Object: "model", OwnedBy: "vramancer", Variants: f.Variants(config.QualityCompact)})
		for _, a := range f.Aliases {
			data = append(data, entry{ID: a, Object: "model", OwnedBy: "vramancer", Root: id})
		}
	}
	sort.Slice(data, func(i, j int) bool { return data[i].ID < data[j].ID })
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": data})
}

// WriteError emits an OpenAI-shaped error body.
func WriteError(w http.ResponseWriter, status int, typ, code, msg string) {
	writeJSON(w, status, errorBody(typ, code, msg))
}

func errorBody(typ, code, msg string) map[string]any {
	return map[string]any{
		"error": map[string]any{"message": msg, "type": typ, "code": code, "param": nil},
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)

	_ = enc.Encode(v)
}

func newJobID() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

// Reserve request bytes before decoding, including a full allowance for
// unknown-length uploads. The counter is a wire-byte budget, not RSS.
const bodyBudget = 64 << 20

func (s *Server) acquire(n int64) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.active >= scheduler.MaxJobs || n > bodyBudget-s.buffered {
		return false
	}
	s.active++
	s.buffered += n
	return true
}

func (s *Server) release(n int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.active--
	s.buffered -= n
}

func overload(w http.ResponseWriter) {
	w.Header().Set("Retry-After", "2")
	WriteError(w, 429, "rate_limit_error", "overloaded", "inference capacity reached")
}

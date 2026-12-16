package api

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/redxzeta/VRAMancer/internal/config"
	"github.com/redxzeta/VRAMancer/internal/job"
	"github.com/redxzeta/VRAMancer/internal/metrics"
	"github.com/redxzeta/VRAMancer/internal/scheduler"
)

type securityScheduler struct{ calls []string }

func (s *securityScheduler) Submit(*job.Job) (*scheduler.Handle, error) {
	s.calls = append(s.calls, "submit")
	return nil, errors.New("test stops before dispatch")
}
func (s *securityScheduler) State() scheduler.State {
	s.calls = append(s.calls, "state")
	return scheduler.State{Mode: "test", Healthy: true}
}
func (s *securityScheduler) LoadModel(string) error {
	s.calls = append(s.calls, "load")
	return nil
}
func (s *securityScheduler) UnloadModel(string) error {
	s.calls = append(s.calls, "unload")
	return nil
}
func (s *securityScheduler) EnableModel(string) error {
	s.calls = append(s.calls, "enable")
	return nil
}

func securityHandler(t *testing.T, server config.Server) (http.Handler, *securityScheduler) {
	t.Helper()
	cfg := parseCfg(t)
	cfg.Server = server
	spy := &securityScheduler{}
	return New(cfg, metrics.New(), spy, "test").Handler(), spy
}

func TestRejectCrossOriginBeforeScheduling(t *testing.T) {
	for _, path := range []string{
		"/admin/models/chat/load", "/admin/models/chat/unload", "/admin/models/chat/enable",
		"/v1/chat/completions", "/v1/completions", "/v1/embeddings",
	} {
		t.Run(path, func(t *testing.T) {
			handler, spy := securityHandler(t, config.Server{Listen: "127.0.0.1:8080"})
			r := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:8080"+path, strings.NewReader(`{"model":"chat"}`))
			r.Header.Set("Origin", "https://untrusted.example")
			r.Header.Set("Sec-Fetch-Site", "cross-site")
			r.Header.Set("Content-Type", "text/plain")
			if strings.HasPrefix(path, "/admin/") {
				r.Header.Set("Content-Type", "application/x-www-form-urlencoded")
			}
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, r)
			if w.Code != http.StatusForbidden || errCode(t, w.Result()) != "cross_origin_request" {
				t.Fatalf("status=%d, want cross-origin rejection", w.Code)
			}
			if len(spy.calls) != 0 {
				t.Fatalf("cross-origin request reached scheduler: %v", spy.calls)
			}
		})
	}
}

func TestBrowserOriginAndCLICompatibility(t *testing.T) {
	for _, tc := range []struct {
		name, origin, site string
		allowed            bool
	}{
		{"CLI without browser headers", "", "", true},
		{"same origin with fetch metadata", "http://127.0.0.1:8080", "same-origin", true},
		{"same origin without fetch metadata", "http://127.0.0.1:8080", "", true},
		{"foreign origin without fetch metadata", "https://untrusted.example", "", false},
		{"opaque origin", "null", "", false},
		{"malformed origin", "://invalid", "", false},
		{"cross-site without origin", "", "cross-site", false},
		{"same-site different origin", "http://localhost:8080", "same-site", false},
		{"different port", "http://127.0.0.1:8081", "", false},
		{"allowed host is not a trusted origin", "https://proxy.example", "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			handler, spy := securityHandler(t, config.Server{Listen: "127.0.0.1:8080", AllowedHosts: []string{"proxy.example"}})
			r := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:8080/admin/models/chat/load", nil)
			if tc.origin != "" {
				r.Header.Set("Origin", tc.origin)
			}
			if tc.site != "" {
				r.Header.Set("Sec-Fetch-Site", tc.site)
			}
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, r)
			if tc.allowed {
				if w.Code != http.StatusOK || len(spy.calls) != 1 || spy.calls[0] != "load" {
					t.Fatalf("status=%d calls=%v", w.Code, spy.calls)
				}
			} else if w.Code != http.StatusForbidden || len(spy.calls) != 0 {
				t.Fatalf("status=%d calls=%v, want rejection before scheduler", w.Code, spy.calls)
			}
		})
	}
}

func TestRejectRebindingHostOnEveryEndpoint(t *testing.T) {
	for _, tc := range []struct{ method, path string }{
		{"GET", "/"}, {"GET", "/health"}, {"GET", "/metrics"},
		{"GET", "/admin/ui"}, {"GET", "/admin/state"}, {"GET", "/v1/models"},
		{"HEAD", "/admin/state"}, {"OPTIONS", "/v1/chat/completions"},
		{"POST", "/admin/models/chat/load"}, {"POST", "/admin/models/chat/unload"},
		{"POST", "/admin/models/chat/enable"}, {"POST", "/v1/chat/completions"},
		{"POST", "/v1/completions"}, {"POST", "/v1/embeddings"},
	} {
		t.Run(tc.method+tc.path, func(t *testing.T) {
			handler, spy := securityHandler(t, config.Server{Listen: "127.0.0.1:8080"})
			r := httptest.NewRequest(tc.method, "http://rebound.example:8080"+tc.path, nil)
			// Rebinding is same-origin to the browser, so a CSRF check alone
			// would accept it. Forwarded headers must not bypass Host checks.
			r.Header.Set("Origin", "http://rebound.example:8080")
			r.Header.Set("Sec-Fetch-Site", "same-origin")
			r.Header.Set("X-Forwarded-Host", "127.0.0.1:8080")
			r.Header.Set("Forwarded", "host=localhost:8080")
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, r)
			if w.Code != http.StatusForbidden || errCode(t, w.Result()) != "invalid_host" {
				t.Fatalf("status=%d, want Host rejection", w.Code)
			}
			if len(spy.calls) != 0 {
				t.Fatalf("rebinding request reached scheduler: %v", spy.calls)
			}
		})
	}
}

func TestAllowedRequestHosts(t *testing.T) {
	for _, tc := range []struct {
		name, listen, host string
		extra              []string
		allowed            bool
	}{
		{"loopback", "127.0.0.1:8080", "127.0.0.1:8080", nil, true},
		{"loopback subnet", "127.0.0.1:8080", "127.0.0.2:8080", nil, true},
		{"IPv6 loopback", "127.0.0.1:8080", "[::1]:8080", nil, true},
		{"mapped loopback", "127.0.0.1:8080", "[::ffff:127.0.0.1]:8080", nil, true},
		{"localhost", "127.0.0.1:8080", "localhost:8080", nil, true},
		{"case and trailing dot", "127.0.0.1:8080", "LOCALHOST.:8080", nil, true},
		{"without port", "127.0.0.1:8080", "localhost", nil, true},
		{"concrete LAN IP", "192.0.2.5:8080", "192.0.2.5:8080", nil, true},
		{"concrete hostname", "vramancer.example.com:8080", "VRAMANCER.EXAMPLE.COM.:8080", nil, true},
		{"concrete IPv6", "[2001:db8::5]:8080", "[2001:db8:0::5]:8080", nil, true},
		{"explicit proxy hostname", "127.0.0.1:8080", "proxy.example:443", []string{"Proxy.Example"}, true},
		{"wildcard IPv4 is not a Host wildcard", "0.0.0.0:8080", "rebound.example:8080", nil, false},
		{"wildcard IPv6 is not a Host wildcard", "[::]:8080", "rebound.example:8080", nil, false},
		{"empty listen host is not a Host wildcard", ":8080", "rebound.example:8080", nil, false},
		{"wildcard listen with explicit LAN IP", "0.0.0.0:8080", "192.0.2.5:8080", []string{"192.0.2.5"}, true},
		{"wildcard IPv4 literal", "0.0.0.0:8080", "0.0.0.0:8080", nil, false},
		{"wildcard IPv6 literal", "[::]:8080", "[::]:8080", nil, false},
		{"loopback DNS suffix", "127.0.0.1:8080", "127.0.0.1.untrusted.example:8080", nil, false},
		{"localhost DNS suffix", "127.0.0.1:8080", "localhost.untrusted.example:8080", nil, false},
		{"empty host", "127.0.0.1:8080", "", nil, false},
		{"userinfo", "127.0.0.1:8080", "untrusted.example@localhost:8080", nil, false},
		{"path", "127.0.0.1:8080", "localhost:8080/untrusted", nil, false},
		{"invalid port", "127.0.0.1:8080", "localhost:invalid", nil, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			handler, _ := securityHandler(t, config.Server{Listen: tc.listen, AllowedHosts: tc.extra})
			r := httptest.NewRequest(http.MethodGet, "http://127.0.0.1:8080/health", nil)
			r.Host = tc.host
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, r)
			want := http.StatusForbidden
			if tc.allowed {
				want = http.StatusOK
			}
			if w.Code != want {
				t.Fatalf("Host %q: status=%d want=%d", tc.host, w.Code, want)
			}
		})
	}
}

func TestInferenceRequiresJSONBeforeScheduling(t *testing.T) {
	for _, endpoint := range []struct{ path, body string }{
		{"/v1/chat/completions", `{"model":"chat","messages":[]}`},
		{"/v1/completions", `{"model":"raw","prompt":"hi"}`},
		{"/v1/embeddings", `{"model":"embed","input":"hi"}`},
	} {
		for _, contentType := range []string{"", "text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=test", "application/json; charset", "application/json, text/plain"} {
			t.Run(endpoint.path+"/"+contentType, func(t *testing.T) {
				handler, spy := securityHandler(t, config.Server{Listen: "127.0.0.1:8080"})
				r := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:8080"+endpoint.path, strings.NewReader(endpoint.body))
				if contentType != "" {
					r.Header.Set("Content-Type", contentType)
				}
				w := httptest.NewRecorder()
				handler.ServeHTTP(w, r)
				if w.Code != http.StatusUnsupportedMediaType || errCode(t, w.Result()) != "unsupported_media_type" {
					t.Fatalf("status=%d, want media type rejection", w.Code)
				}
				if len(spy.calls) != 0 {
					t.Fatalf("non-JSON request reached scheduler: %v", spy.calls)
				}
			})
		}
	}
}

type unreadBody struct{ t *testing.T }

func (b unreadBody) Read([]byte) (int, error) {
	b.t.Fatal("rejected request body read")
	return 0, io.EOF
}
func (b unreadBody) Close() error { return nil }

func TestAccessAndCapacityBeforeParsing(t *testing.T) {
	spy := &securityScheduler{}
	srv := New(parseCfg(t), metrics.New(), spy, "test")
	token := newJobID() + newJobID()
	infer := srv.InferenceHandler(token)
	check := func(handler http.Handler, method, path, key string, want int) {
		r := httptest.NewRequest(method, "http://127.0.0.1"+path, unreadBody{t})
		r.Header.Set("Content-Type", "application/json")
		if key != "" {
			r.Header.Set("Authorization", "Bearer "+key)
		}
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, r)
		if w.Code != want || want == 429 && w.Header().Get("Retry-After") == "" {
			t.Fatalf("%s: %d", path, w.Code)
		}
	}
	check(infer, "POST", "/v1/chat/completions", "", 401)
	check(infer, "GET", "/v1/models", newJobID(), 401)
	check(infer, "GET", "/v1/models", token, 200)
	check(infer, "GET", "/admin/state", token, 404)
	check(srv.AdminHandler(), "GET", "/v1/models", token, 404)
	for range scheduler.MaxJobs {
		if !srv.acquire(1) {
			t.Fatal("missing capacity")
		}
	}
	check(infer, "POST", "/v1/chat/completions", token, 429)
	for range scheduler.MaxJobs {
		srv.release(1)
	}
	if !srv.acquire(bodyBudget) {
		t.Fatal("permit leak")
	}
	check(infer, "POST", "/v1/chat/completions", token, 429)
	srv.release(bodyBudget)
	if len(spy.calls) != 0 {
		t.Fatal(spy.calls)
	}
}

type roundTrip func(*http.Request) (*http.Response, error)

func (f roundTrip) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestSingleAttemptAndEmbeddingIntegrity(t *testing.T) {
	l := newLive(t)
	var attempts atomic.Int32
	l.api.proxy.client.Transport = roundTrip(func(r *http.Request) (*http.Response, error) {
		attempts.Add(1)
		io.Copy(io.Discard, r.Body)
		r.Body.Close()
		return nil, io.EOF
	})
	resp := l.post(t, "/v1/chat/completions", `{"model":"chat"}`, nil)
	if code := errCode(t, resp); code != "upstream_unreachable" || attempts.Load() != 1 {
		t.Fatal(code, attempts.Load())
	}
	for _, tc := range []struct {
		indices string
		status  int
	}{
		{`[{"index":0,"embedding":[1]}]`, 502},
		{`[{"index":0,"embedding":[1]},{"index":0,"embedding":[2]}]`, 502},
		{`[{"embedding":[1]},{"index":1,"embedding":[2]}]`, 502},
		{`[{"index":0,"embedding":[1]},{"index":2,"embedding":[2]}]`, 502},
		{`[{"index":1,"embedding":[2]},{"index":0,"embedding":[1]}]`, 200},
	} {
		l.api.proxy.client.Transport = roundTrip(func(r *http.Request) (*http.Response, error) {
			r.Body.Close()
			return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"data":` + tc.indices + `}`))}, nil
		})
		resp = l.post(t, "/v1/embeddings", `{"model":"embed","input":["a","b"]}`, nil)
		out := readJSON(t, resp)
		if resp.StatusCode != tc.status {
			t.Fatal(tc, out)
		}
		if tc.status == 200 && out["data"].([]any)[0].(map[string]any)["embedding"].([]any)[0] != float64(1) {
			t.Fatal("lost upstream index")
		}
	}
}

func TestBoundedInputs(t *testing.T) {
	cfg := parseCfg(t)
	cfg.Policy.EmbeddingChunkSize = 1
	for _, n := range []int{65, 1025} {
		_, err := parse(t, cfg, job.Embedding, `{"model":"embed","input":[`+strings.Repeat(`"x",`, n-1)+`"x"]}`, nil)
		if err == nil {
			t.Fatal(n)
		}
	}
	if _, err := parse(t, cfg, job.Chat, `{"model":"chat"}`, map[string]string{HeaderMaxWait: "9223372036854775807"}); err == nil {
		t.Fatal("overflow accepted")
	}
	if _, err := readResponse(strings.NewReader("abcd"), 3); err == nil {
		t.Fatal("oversize response accepted")
	}
}

// A failure must interrupt an in-flight sibling and return both granted slots.
func TestEmbeddingFailureCancelsSibling(t *testing.T) {
	l := newLive(t)
	started := make(chan struct{})
	var calls atomic.Int32
	l.api.proxy.client.Transport = roundTrip(func(r *http.Request) (*http.Response, error) {
		r.Body.Close()
		if calls.Add(1) == 1 {
			close(started)
			select {
			case <-r.Context().Done():
				return nil, r.Context().Err()
			case <-time.After(2 * time.Second):
				t.Error("sibling not cancelled")
				return nil, io.EOF
			}
		}
		<-started
		return &http.Response{StatusCode: 502, Body: io.NopCloser(strings.NewReader("private detail"))}, nil
	})
	resp := l.post(t, "/v1/embeddings", `{"model":"embed","input":["a","b","c","d","e"]}`, nil)
	defer resp.Body.Close()
	if resp.StatusCode != 502 || calls.Load() != 2 {
		t.Fatal(resp.StatusCode, calls.Load())
	}
	state := l.sched.State()
	if len(state.Running) != 0 || len(state.Queued) != 0 || len(state.Resident) != 1 || state.Resident[0].BusySlots != 0 {
		t.Fatal("leaked slots", state)
	}
}

func TestMalformedRuntimeSuccess(t *testing.T) {
	const sse = "text/event-stream"
	for _, tc := range []struct {
		name, media, body string
		stream, committed bool
	}{
		{"json error", "application/json", `{"error":{"message":"private"}}`, false, false},
		{"wrong type", "application/json", "private", true, false},
		{"wrong type after queue", "application/json", "private", true, true},
		{"stream error", sse, "data: {\"error\":\"private\"}\n\ndata: [DONE]\n\n", true, false},
		{"empty", sse, "data: [DONE]\n\n", true, false},
		{"truncated", sse, "data: {\"choices\":[]}\n\n", true, false},
		{"oversized", sse, "data: " + strings.Repeat("x", 1<<20) + "\n\n", true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := newProxy()
			p.client.Transport = roundTrip(func(r *http.Request) (*http.Response, error) {
				r.Body.Close()
				return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {tc.media}}, Body: io.NopCloser(strings.NewReader(tc.body))}, nil
			})
			w := httptest.NewRecorder()
			res := p.forward(t.Context(), w, tc.committed, "127.0.0.1:1", "/v1/chat/completions", []byte("{}"), tc.stream)
			out := w.Body.String()
			if res.err == nil || strings.Contains(out, "private") || !strings.Contains(out, "upstream_error") {
				t.Fatal("invalid runtime reply was not rejected and sanitized")
			}
			if tc.committed || tc.media == sse {
				if strings.Count(out, "[DONE]") != 1 {
					t.Fatal("expected one terminal event")
				}
			} else if w.Code != 502 {
				t.Fatal(w.Code)
			}
		})
	}
}

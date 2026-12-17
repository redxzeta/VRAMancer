package api

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"mime"
	"net"
	"net/http"
	"sort"
	"strconv"
	"sync"
	"time"

	"github.com/redxzeta/VRAMancer/internal/job"
	"github.com/redxzeta/VRAMancer/internal/scheduler"
)

// keepaliveAfter is how long a streaming request may sit in the queue before
// we commit a 200/text-event-stream and start sending SSE comments. Until
// then the real upstream status can still be passed through.
const keepaliveAfter = 5 * time.Second

// keepaliveEvery is the interval between SSE comments once started.
const keepaliveEvery = 5 * time.Second

// proxy holds the upstream HTTP client.
type proxy struct {
	client *http.Client
}

func newProxy() *proxy {
	return &proxy{client: &http.Client{
		// No overall timeout: generations can run for minutes and streaming
		// responses stay open. Cancellation comes from the request context.
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		Transport: &http.Transport{ResponseHeaderTimeout: 5 * time.Minute, MaxResponseHeaderBytes: 64 << 10,
			DialContext: dialRuntime,
			// llama-server (cpp-httplib) closes a keep-alive connection after
			// a handful of requests and a few idle seconds; reusing one that
			// the server already closed cost us a failed request each time.
			// Connections are loopback, so a fresh one per request is cheap.
			DisableKeepAlives: true,
			// llama-server sends chunked SSE; never buffer.
			DisableCompression: true,
		},
	}}
}

// Bound inactivity independently of stream duration. Reset before each
// read so healthy long-running generations have no overall time limit.
type runtimeConn struct{ net.Conn }

func dialRuntime(ctx context.Context, network, address string) (net.Conn, error) {
	c, err := (&net.Dialer{Timeout: 5 * time.Second}).DialContext(ctx, network, address)
	if err != nil {
		return nil, err
	}
	return runtimeConn{c}, nil
}

func (c runtimeConn) Read(p []byte) (int, error) {
	if err := c.SetReadDeadline(time.Now().Add(5 * time.Minute)); err != nil {
		return 0, err
	}
	return c.Conn.Read(p)
}

func (c runtimeConn) Write(p []byte) (int, error) {
	if err := c.SetWriteDeadline(time.Now().Add(30 * time.Second)); err != nil {
		return 0, err
	}
	return c.Conn.Write(p)
}

func (p *proxy) post(ctx context.Context, url string, body []byte, hdr http.Header) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header = hdr
	return p.client.Do(req)
}

const maxResponse = 16 << 20

func readResponse(body io.Reader, limit int64) ([]byte, error) {
	b, err := io.ReadAll(io.LimitReader(body, limit+1))
	if int64(len(b)) > limit {
		return nil, errors.New("runtime response too large")
	}
	return b, err
}

// logUpstreamErr logs a failed upstream call; a client that went away is
// routine and only logged at debug level.
func logUpstreamErr(ctx context.Context, addr, path string, err error) {
	if ctx.Err() != nil {
		slog.Debug("upstream request cancelled by client", "addr", addr, "path", path)
		return
	}
	slog.Warn("upstream unreachable", "addr", addr, "path", path, "err", err)
}

// inference is the shared handler for the three OpenAI endpoints.
func (s *Server) inference(kind job.Kind) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.sched == nil {
			WriteError(w, http.StatusServiceUnavailable, "server_error", "no_scheduler", "scheduler not running")
			return
		}
		n := r.ContentLength
		if n < 0 {
			n = s.MaxBodyBytes
		}
		if n > s.MaxBodyBytes {
			WriteError(w, 413, "invalid_request_error", "body_too_large", "request too large")
			return
		}
		if !s.acquire(n) {
			overload(w)
			return
		}
		defer s.release(n)
		req, aerr := parseInferenceRequest(r, kind, s.cfg, s.MaxBodyBytes)
		if aerr != nil {
			WriteError(w, aerr.status, aerr.typ, aerr.code, aerr.msg)
			return
		}

		var j *job.Job
		if req.family != "" {
			j = job.NewFamily(newJobID(), r.Context(), req.class, kind, req.family, req.variants)
		} else {
			j = job.New(newJobID(), r.Context(), req.class, kind, req.modelID)
		}
		j.MaxWait = req.maxWait
		j.Steps = req.steps
		h, err := s.sched.Submit(j)
		if err != nil {
			if errors.Is(err, scheduler.ErrShuttingDown) {
				WriteError(w, http.StatusServiceUnavailable, "server_error", "shutting_down", "VRAMancer is shutting down")
				return
			}
			WriteError(w, http.StatusBadRequest, "invalid_request_error", "submit_failed", "invalid request")
			return
		}
		w.Header().Set(HeaderJobID, j.ID)
		if req.family != "" {
			w.Header().Set(HeaderFamily, req.family) // the model follows with the grant
		} else {
			w.Header().Set(HeaderModel, req.modelID)
		}

		if kind != job.Embedding {
			s.single(w, r, req, h)
		} else {
			s.chunked(w, r, req, h)
		}
	}
}

// single proxies a one-step job: wait for the grant, forward the request,
// stream the response back.
func (s *Server) single(w http.ResponseWriter, r *http.Request, req *inferenceRequest, h *scheduler.Handle) {
	g, committed, err := waitGrant(w, r, req, h)
	if err != nil {
		abandon(h, err)
		writeJobError(w, committed, err)
		return
	}
	req.setModel(g.Model)
	if !committed {
		w.Header().Set(HeaderModel, g.Model)
		w.Header().Set(HeaderQueueMS, strconv.FormatInt(g.Queued.Milliseconds(), 10))
	} else {
		// Headers are gone (SSE keep-alive started); report the wait as a
		// comment so streaming clients can still show it.
		if err := comment(w, fmt.Sprintf(": vramancer queue_ms=%d model=%s\n\n", g.Queued.Milliseconds(), g.Model)); err != nil {
			h.StepDone(g.Step, err, scheduler.Usage{})
			return
		}
	}
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	go func() {
		select {
		case <-h.Done():
			cancel()
		case <-ctx.Done():
		}
	}()
	res := s.proxy.forward(ctx, w, committed, g.Addr, r.URL.Path, req.marshalBody(), req.stream)
	h.StepDone(g.Step, res.err, res.usage)
}

// chunked runs a multi-step embeddings job: every grant fans out one chunk,
// results are reassembled in input order.
func (s *Server) chunked(w http.ResponseWriter, r *http.Request, req *inferenceRequest, h *scheduler.Handle) {
	size := s.cfg.Policy.EmbeddingChunkSize
	type chunkResult struct {
		data  []embeddingItem
		usage embeddingUsage
		model string
	}
	results := make([]*chunkResult, req.steps)
	var (
		mu       sync.Mutex
		wg       sync.WaitGroup
		firstErr error
		queued   time.Duration
		gotFirst bool
	)
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()

	runChunk := func(g scheduler.Grant) {
		defer wg.Done()
		lo := g.Step * size
		hi := min(lo+size, len(req.input))
		var body []byte
		if len(req.input) == 0 {
			body = req.marshalBody()
			hi = 1
		} else {
			body = req.chunkBody(lo, hi)
		}
		var out struct {
			Error json.RawMessage `json:"error"`
			Data  []embeddingItem `json:"data"`
			Usage embeddingUsage  `json:"usage"`
			Model string          `json:"model"`
		}
		status, raw, err := s.proxy.call(ctx, g.Addr, r.URL.Path, body, maxResponse/int64(req.steps))
		var u scheduler.Usage
		switch {
		case err != nil:
		case status/100 != 2:
			err = &upstreamError{status: status}
		case json.Unmarshal(raw, &out) != nil || out.Error != nil || !validEmbeddings(out.Data, hi-lo):
			err = errors.New("invalid embedding response")
		default:
			for i := range out.Data {
				out.Data[i].Index += lo
			}
			u = scheduler.Usage{PromptTokens: out.Usage.PromptTokens}
			mu.Lock()
			results[g.Step] = &chunkResult{data: out.Data, usage: out.Usage, model: out.Model}
			mu.Unlock()
		}
		if err != nil {
			mu.Lock()
			if firstErr == nil {
				firstErr = err
				cancel()
			}
			mu.Unlock()
		}
		h.StepDone(g.Step, err, u)
	}

	for {
		select {
		case g := <-h.Grants():
			if err := h.Err(); err != nil {
				h.StepDone(g.Step, err, scheduler.Usage{})
				continue
			}
			if !gotFirst {
				gotFirst = true
				queued = g.Queued
				req.setModel(g.Model) // before any chunk goroutine reads the body
				w.Header().Set(HeaderModel, g.Model)
			}
			wg.Add(1)
			go runChunk(g)
		case <-h.Done():
			cancel()
			wg.Wait()
			abandon(h, h.Err()) // grants delivered before the failure must not leak slots
			if err := h.Err(); err != nil {
				mu.Lock()
				up := firstErr
				mu.Unlock()
				if up != nil {
					writeUpstreamError(w, up)
					return
				}
				writeJobError(w, false, err)
				return
			}
			// All steps completed: assemble.
			var data []embeddingItem
			var usage embeddingUsage
			model := req.modelID
			for _, cr := range results {
				if cr == nil {
					writeJobError(w, false, errors.New("internal: missing chunk result"))
					return
				}
				data = append(data, cr.data...)
				usage.PromptTokens += cr.usage.PromptTokens
				usage.TotalTokens += cr.usage.TotalTokens
				if cr.model != "" {
					model = cr.model
				}
			}
			sort.Slice(data, func(i, j int) bool { return data[i].Index < data[j].Index })
			w.Header().Set(HeaderQueueMS, strconv.FormatInt(queued.Milliseconds(), 10))
			writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": data, "model": model, "usage": usage})
			return
		}
	}
}

type embeddingItem struct {
	Object    string          `json:"object"`
	Index     int             `json:"index"`
	Embedding json.RawMessage `json:"embedding"`
}

func (i *embeddingItem) UnmarshalJSON(raw []byte) error {
	type item embeddingItem
	i.Index = -1
	return json.Unmarshal(raw, (*item)(i))
}

func validEmbeddings(data []embeddingItem, n int) bool {
	if len(data) != n {
		return false
	}
	seen := make([]bool, n)
	for _, v := range data {
		if v.Index < 0 || v.Index >= n || seen[v.Index] || len(v.Embedding) == 0 || (v.Embedding[0] != '[' && v.Embedding[0] != '"') {
			return false
		}
		seen[v.Index] = true
	}
	return true
}

type embeddingUsage struct {
	PromptTokens int `json:"prompt_tokens"`
	TotalTokens  int `json:"total_tokens"`
}

// abandon returns any grants already sitting in the channel to the
// scheduler as failed steps. Without this a client that disconnects at the
// same instant a grant is issued would leave the slot busy forever.
func abandon(h *scheduler.Handle, cause error) {
	if cause == nil {
		cause = errors.New("abandoned")
	}
	for {
		select {
		case g := <-h.Grants():
			h.StepDone(g.Step, cause, scheduler.Usage{})
		default:
			return
		}
	}
}

// waitGrant blocks until the job gets its first grant or terminates. For
// streaming requests that wait longer than keepaliveAfter it commits an SSE
// response and emits comments so clients and proxies keep the connection.
// committed reports whether headers were already written.
func waitGrant(w http.ResponseWriter, r *http.Request, req *inferenceRequest, h *scheduler.Handle) (g scheduler.Grant, committed bool, err error) {
	first := time.NewTimer(keepaliveAfter)
	defer first.Stop()
	var tick *time.Ticker
	defer func() {
		if tick != nil {
			tick.Stop()
		}
	}()
	var tickC <-chan time.Time
	for {
		select {
		case g = <-h.Grants():
			if err := h.Err(); err != nil {
				h.StepDone(g.Step, err, scheduler.Usage{})
				return scheduler.Grant{}, committed, err
			}
			return g, committed, nil
		case <-h.Done():
			if err := h.Err(); err != nil {
				return scheduler.Grant{}, committed, err
			}
			return scheduler.Grant{}, committed, errors.New("job finished without a grant")
		case <-first.C:
			if !req.stream {
				continue
			}
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.Header().Set("X-Accel-Buffering", "no")
			w.WriteHeader(http.StatusOK)
			committed = true
			if err := comment(w, ": vramancer queued\n\n"); err != nil {
				h.Cancel()
				<-h.Done()
				return scheduler.Grant{}, true, scheduler.ErrCancelled
			}
			tick = time.NewTicker(keepaliveEvery)
			tickC = tick.C
		case <-tickC:
			if err := comment(w, ": vramancer queued\n\n"); err != nil {
				h.Cancel()
				<-h.Done()
				return scheduler.Grant{}, true, scheduler.ErrCancelled
			}
		case <-r.Context().Done():
			// Client went away. Tell the scheduler and wait until it has
			// stopped dispatching; grants that were already on their way are
			// handed back so no slot leaks.
			h.Cancel()
			<-h.Done()
			return scheduler.Grant{}, committed, scheduler.ErrCancelled
		}
	}
}

func comment(w http.ResponseWriter, text string) error {
	if _, err := io.WriteString(w, text); err != nil {
		return err
	}
	return http.NewResponseController(w).Flush()
}

// stepResult is the outcome of one forwarded request.
type stepResult struct {
	usage scheduler.Usage
	err   error // transport failure or non-2xx upstream
}

// forward sends body to addr+path and relays the response to w. When
// committed is true the SSE response has already started, so upstream errors
// are delivered as SSE error events.
func (p *proxy) forward(ctx context.Context, w http.ResponseWriter, committed bool, addr, path string, body []byte, stream bool) stepResult {
	hdr := http.Header{"Content-Type": {"application/json"}}
	if stream {
		hdr.Set("Accept", "text/event-stream")
	}
	resp, err := p.post(ctx, "http://"+addr+path, body, hdr)
	if err != nil {
		logUpstreamErr(ctx, addr, path, err)
		if !committed {
			WriteError(w, http.StatusBadGateway, "server_error", "upstream_unreachable", "inference runtime did not respond")
		} else {
			writeSSEError(w, "upstream_unreachable", "inference runtime unavailable")
		}
		return stepResult{err: err}
	}
	defer resp.Body.Close()
	res := stepResult{}
	rc := http.NewResponseController(w)

	if resp.StatusCode/100 != 2 {
		res.err = &upstreamError{status: resp.StatusCode}
		if committed {
			writeSSEError(w, "upstream_error", "runtime rejected request")
		} else {
			writeUpstreamError(w, res.err)
		}
		return res
	}
	if stream {
		media, _, err := mime.ParseMediaType(resp.Header.Get("Content-Type"))
		if err != nil || media != "text/event-stream" {
			res.err = errors.New("expected runtime event stream")
			if committed {
				writeSSEError(w, "upstream_error", "invalid runtime stream")
			} else {
				writeUpstreamError(w, res.err)
			}
			return res
		}
		if !committed {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.WriteHeader(200)
		}
		res.usage, res.err = relay(w, rc, resp.Body)
		return res
	}
	raw, err := readResponse(resp.Body, maxResponse)
	var ok bool
	res.usage, ok = completionUsage(raw)
	if err != nil || !ok {
		res.err = errors.New("invalid runtime response")
		writeUpstreamError(w, res.err)
		return res
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Content-Length", strconv.Itoa(len(raw)))
	_, res.err = w.Write(raw)
	return res
}

// llama-server emits one JSON data line per SSE event. Validate before
// forwarding so a runtime error cannot expose diagnostics to clients.
func relay(w http.ResponseWriter, rc *http.ResponseController, body io.Reader) (scheduler.Usage, error) {
	var usage scheduler.Usage
	sawChunk := false
	sc := bufio.NewScanner(body)
	sc.Buffer(make([]byte, 32<<10), 1<<20)
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		if line[0] == ':' {
			if err := comment(w, ": keep-alive\n\n"); err != nil {
				return usage, err
			}
			continue
		}
		data, ok := bytes.CutPrefix(line, []byte("data:"))
		if !ok || bytes.IndexByte(data, '\r') >= 0 {
			break
		}
		data = bytes.TrimSpace(data)
		if bytes.Equal(data, []byte("[DONE]")) {
			if !sawChunk {
				break
			}
			return usage, comment(w, "data: [DONE]\n\n")
		}
		u, ok := completionUsage(data)
		if !ok {
			break
		}
		sawChunk = true
		if u != (scheduler.Usage{}) {
			usage = u
		}
		if _, err := w.Write(line); err != nil {
			return usage, err
		}
		if _, err := io.WriteString(w, "\n\n"); err != nil {
			return usage, err
		}
		if err := rc.Flush(); err != nil {
			return usage, err
		}
	}
	writeSSEError(w, "upstream_error", "invalid or interrupted runtime stream")
	return usage, errors.New("invalid or interrupted runtime stream")
}

// call performs a request and returns status and body (chunked embeddings).
func (p *proxy) call(ctx context.Context, addr, path string, body []byte, limit int64) (int, []byte, error) {
	resp, err := p.post(ctx, "http://"+addr+path, body, http.Header{"Content-Type": {"application/json"}})
	if err != nil {
		logUpstreamErr(ctx, addr, path, err)
		return 0, nil, err
	}
	defer resp.Body.Close()
	raw, err := readResponse(resp.Body, limit)
	return resp.StatusCode, raw, err
}

// Require a completion envelope even on HTTP 200.
func completionUsage(raw []byte) (scheduler.Usage, bool) {
	var v struct {
		Choices []struct{}      `json:"choices"`
		Error   json.RawMessage `json:"error"`
		Usage   struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
		Timings struct {
			PromptPerSecond    float64 `json:"prompt_per_second"`
			PredictedPerSecond float64 `json:"predicted_per_second"`
		} `json:"timings"`
	}
	if json.Unmarshal(raw, &v) != nil || v.Error != nil || v.Choices == nil {
		return scheduler.Usage{}, false
	}
	return scheduler.Usage{
		PromptTokens:     v.Usage.PromptTokens,
		CompletionTokens: v.Usage.CompletionTokens,
		PromptTPS:        v.Timings.PromptPerSecond,
		GenTPS:           v.Timings.PredictedPerSecond,
	}, true
}

// upstreamError carries a non-2xx runtime response.
type upstreamError struct {
	status int
}

func (e *upstreamError) Error() string { return fmt.Sprintf("upstream status %d", e.status) }

// StatusCode lets the scheduler tell client errors (4xx) from runtime
// failures (5xx) when labelling outcomes.
func (e *upstreamError) StatusCode() int { return e.status }

func writeUpstreamError(w http.ResponseWriter, err error) {
	var up *upstreamError
	status := 502
	if errors.As(err, &up) && up.status >= 400 && up.status <= 599 {
		status = up.status
	}
	WriteError(w, status, "server_error", "upstream_error", "inference runtime failed")
}

// writeJobError maps scheduler outcomes to HTTP.
func writeJobError(w http.ResponseWriter, committed bool, err error) {
	status, code, msg := http.StatusInternalServerError, "internal_error", "inference unavailable"
	typ := "server_error"
	switch {
	case errors.Is(err, scheduler.ErrCancelled):
		return // client is gone
	case errors.Is(err, scheduler.ErrOverloaded):
		overload(w)
		return
	case errors.Is(err, scheduler.ErrQueueTimeout):
		status, code = http.StatusServiceUnavailable, "queue_timeout"
		msg = "request waited longer than max_wait; retry later or lower the load"
		w.Header().Set("Retry-After", "5")
	case errors.Is(err, scheduler.ErrModelDisabled):
		status, code, msg = http.StatusServiceUnavailable, "model_disabled", scheduler.ErrModelDisabled.Error()
	case errors.Is(err, scheduler.ErrModelTooLarge):
		status, code, msg = http.StatusServiceUnavailable, "model_too_large", scheduler.ErrModelTooLarge.Error()
		if fit, ok := errors.AsType[*scheduler.FitError](err); ok {
			msg = fit.Error()
		}
	case errors.Is(err, scheduler.ErrLoadFailed):
		status, code, msg = http.StatusBadGateway, "model_load_failed", scheduler.ErrLoadFailed.Error()
	case errors.Is(err, scheduler.ErrInstanceFailed):
		status, code = http.StatusBadGateway, "instance_failed"
	case errors.Is(err, scheduler.ErrShuttingDown):
		status, code = http.StatusServiceUnavailable, "shutting_down"
	case errors.Is(err, scheduler.ErrStepFailed):
		status, code = http.StatusBadGateway, "upstream_error"
	}
	if committed {
		writeSSEError(w, code, msg)
		return
	}
	WriteError(w, status, typ, code, msg)
}

// writeSSEError emits an OpenAI-style error event on an open SSE stream.
func writeSSEError(w http.ResponseWriter, code, msg string) {
	payload, _ := json.Marshal(errorBody("server_error", code, msg))
	_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", payload)
	_ = http.NewResponseController(w).Flush()
}

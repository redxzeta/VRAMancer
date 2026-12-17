package api

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"mime"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/redxzeta/VRAMancer/internal/config"
	"github.com/redxzeta/VRAMancer/internal/job"
	"github.com/redxzeta/VRAMancer/internal/scheduler"
)

// Request headers understood by VRAMancer.
const (
	HeaderClass   = "X-VRAMancer-Class"
	HeaderMaxWait = "X-VRAMancer-Max-Wait-Ms"
	HeaderQuality = "X-VRAMancer-Quality"
	HeaderJobID   = "X-VRAMancer-Job-Id"
	HeaderModel   = "X-VRAMancer-Model"
	HeaderFamily  = "X-VRAMancer-Family"
	HeaderQueueMS = "X-VRAMancer-Queue-Ms"
)

// apiError is a client-facing error with an HTTP status.
type apiError struct {
	status int
	typ    string
	code   string
	msg    string
}

func (e *apiError) Error() string { return e.msg }

func badRequest(code, msg string) *apiError {
	return &apiError{status: http.StatusBadRequest, typ: "invalid_request_error", code: code, msg: msg}
}

// inferenceRequest is a parsed and validated inference call.
type inferenceRequest struct {
	kind    job.Kind
	class   job.Class
	maxWait time.Duration
	modelID string // "" for a family request until a variant is granted
	stream  bool

	// family and variants (best first) are set for family requests.
	family   string
	variants []string

	// body is the request with VRAMancer fields stripped and the model
	// rewritten to the resolved id (for a family, at grant time).
	// Re-marshalled per step.
	body map[string]json.RawMessage
	// input holds batch items (strings or token arrays). A flat token array
	// is one input and stays in body so it is forwarded intact.
	input []json.RawMessage
	steps int
}

// parseInferenceRequest reads and validates the body. Class precedence:
// header, body "vramancer" object, "model@class" suffix, policy default.
func parseInferenceRequest(r *http.Request, kind job.Kind, cfg *config.Config, maxBody int64) (*inferenceRequest, *apiError) {
	mediaType, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mediaType != "application/json" {
		return nil, &apiError{status: http.StatusUnsupportedMediaType, typ: "invalid_request_error", code: "unsupported_media_type",
			msg: "Content-Type must be application/json"}
	}
	raw, err := io.ReadAll(http.MaxBytesReader(nil, r.Body, maxBody))
	if err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			return nil, &apiError{status: http.StatusRequestEntityTooLarge, typ: "invalid_request_error", code: "body_too_large",
				msg: fmt.Sprintf("request body exceeds %d bytes", maxBody)}
		}
		return nil, badRequest("invalid_body", "could not read request body")
	}
	// Bound the number of map allocations while decoding, before a large
	// object can expand into millions of fields. Reject ambiguous duplicates.
	body := make(map[string]json.RawMessage)
	dec := json.NewDecoder(bytes.NewReader(raw))
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		return nil, badRequest("invalid_json", "expected a JSON object")
	}
	for dec.More() {
		if len(body) >= 128 {
			return nil, badRequest("invalid_body", "too many request fields")
		}
		tok, err := dec.Token()
		key, ok := tok.(string)
		var val json.RawMessage
		if err != nil || !ok || body[key] != nil || dec.Decode(&val) != nil {
			return nil, badRequest("invalid_json", "invalid or duplicate request field")
		}
		body[key] = val
	}
	if tok, err := dec.Token(); err != nil || tok != json.Delim('}') || len(bytes.TrimSpace(raw[dec.InputOffset():])) != 0 {
		return nil, badRequest("invalid_json", "invalid request body")
	}
	req := &inferenceRequest{kind: kind, body: body, steps: 1}

	// model (required) and optional @class suffix
	var modelName string
	if rawModel, ok := body["model"]; ok {
		if err := json.Unmarshal(rawModel, &modelName); err != nil {
			return nil, badRequest("invalid_model", "model must be a string")
		}
	}
	if modelName == "" {
		return nil, badRequest("model_required", "model is required")
	}
	var suffixClass string
	if name, cls, found := strings.Cut(modelName, "@"); found {
		modelName, suffixClass = name, cls
	}

	// body "vramancer": {"class": "...", "max_wait_ms": N, "quality": "..."}
	var bodyOpts struct {
		Class     string `json:"class"`
		MaxWaitMS *int64 `json:"max_wait_ms"`
		Quality   string `json:"quality"`
	}
	if rawOpts, ok := body["vramancer"]; ok {
		if err := json.Unmarshal(rawOpts, &bodyOpts); err != nil {
			return nil, badRequest("invalid_vramancer", `"vramancer" must be an object like {"class":"background","max_wait_ms":5000}`)
		}
		delete(body, "vramancer")
	}

	// class precedence
	classStr := string(cfg.Policy.DefaultClass)
	switch {
	case r.Header.Get(HeaderClass) != "":
		classStr = r.Header.Get(HeaderClass)
	case bodyOpts.Class != "":
		classStr = bodyOpts.Class
	case suffixClass != "":
		classStr = suffixClass
	}
	class, err := job.ParseClass(strings.ToLower(strings.TrimSpace(classStr)))
	if err != nil {
		return nil, badRequest("invalid_class", "invalid workload class")
	}
	req.class = class

	// max_wait precedence: header, body
	if v := r.Header.Get(HeaderMaxWait); v != "" {
		ms, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64)
		if err != nil || ms < 0 || ms > scheduler.MaxWait.Milliseconds() {
			return nil, badRequest("invalid_max_wait", HeaderMaxWait+" must be between 0 and 600000")
		}
		req.maxWait = time.Duration(ms) * time.Millisecond
	} else if bodyOpts.MaxWaitMS != nil {
		if *bodyOpts.MaxWaitMS < 0 || *bodyOpts.MaxWaitMS > scheduler.MaxWait.Milliseconds() {
			return nil, badRequest("invalid_max_wait", "vramancer.max_wait_ms must be between 0 and 600000")
		}
		req.maxWait = time.Duration(*bodyOpts.MaxWaitMS) * time.Millisecond
	}

	// model or family resolution and capability
	var media []string // capabilities the message content needs
	if kind == job.Chat {
		parts := contentParts(body)
		if parts["image_url"] || parts["input_image"] {
			media = append(media, config.CapVision)
		}
		if parts["input_audio"] {
			media = append(media, config.CapAudio)
		}
	}
	canServe := func(m config.Model) bool {
		for _, cap := range media {
			if !m.HasCapability(cap) {
				return false
			}
		}
		return capabilityOK(kind, m)
	}
	need := endpointName(kind)
	if len(media) > 0 {
		need += " with " + strings.Join(media, " and ") + " input"
	}
	if id, ok := cfg.ResolveModel(modelName); ok {
		if bodyOpts.Quality != "" || r.Header.Get(HeaderQuality) != "" {
			return nil, badRequest("invalid_quality", "quality applies only to model families")
		}
		req.modelID = id
		m := cfg.Models[id]
		if !canServe(m) {
			return nil, badRequest("model_capability",
				fmt.Sprintf("model %q (capabilities %v) cannot serve %s", id, m.Capabilities, need))
		}
		body["model"], _ = json.Marshal(id)
	} else if fam, ok := cfg.ResolveFamily(modelName); ok {
		qualityStr := bodyOpts.Quality
		if v := r.Header.Get(HeaderQuality); v != "" {
			qualityStr = v
		}
		quality, err := config.ParseQuality(strings.ToLower(strings.TrimSpace(qualityStr)))
		if err != nil {
			return nil, badRequest("invalid_quality", "invalid quality")
		}
		for _, v := range cfg.Families[fam].Variants(quality) {
			if canServe(cfg.Models[v]) {
				req.variants = append(req.variants, v)
			}
		}
		if len(req.variants) == 0 {
			return nil, badRequest("model_capability",
				fmt.Sprintf("family %q has no variant at quality %s or better that can serve %s", fam, quality, need))
		}
		req.family = fam
	} else {
		return nil, &apiError{status: http.StatusNotFound, typ: "invalid_request_error", code: "model_not_found",
			msg: "model is not configured"}
	}

	if rawStream, ok := body["stream"]; ok {
		if json.Unmarshal(rawStream, &req.stream) != nil {
			return nil, badRequest("invalid_stream", "stream must be a boolean")
		}
	}

	// Embeddings: chunk batches, never the tokens of a single input.
	if kind == job.Embedding {
		if req.stream {
			return nil, badRequest("invalid_stream", "embeddings do not stream")
		}
		rawInput, ok := body["input"]
		if !ok {
			return nil, badRequest("input_required", "input is required")
		}
		if len(rawInput) > 0 && rawInput[0] == '[' {
			var arr []json.RawMessage
			dec := json.NewDecoder(bytes.NewReader(rawInput))
			_, _ = dec.Token()
			for dec.More() {
				if len(arr) >= 1024 {
					return nil, badRequest("input_limit", "maximum 1024 input elements")
				}
				var item json.RawMessage
				if dec.Decode(&item) != nil {
					return nil, badRequest("invalid_input", "invalid input")
				}
				arr = append(arr, item)
			}

			if len(arr) == 0 {
				return nil, badRequest("input_empty", "input must not be empty")
			}
			if isEmbeddingBatch(arr) {
				if len(raw)-len(rawInput) > 64<<10 {
					return nil, badRequest("body_too_large", "embedding options too large")
				}
				req.input = arr
				if n, size := len(arr), cfg.Policy.EmbeddingChunkSize; n > size {
					req.steps = (n + size - 1) / size
					if req.steps > scheduler.MaxSteps {
						return nil, badRequest("step_limit", "too many embedding chunks")
					}
				}
			}
		}
	}
	return req, nil
}

// isEmbeddingBatch recognises homogeneous batches of strings or token arrays.
// Flat token arrays and unsupported shapes are passed through as one request;
// the runtime retains responsibility for validating the contents.
func isEmbeddingBatch(input []json.RawMessage) bool {
	if len(input) == 0 {
		return false
	}
	kind := bytes.TrimSpace(input[0])[0]
	if kind != '"' && kind != '[' {
		return false
	}
	for _, item := range input {
		if bytes.TrimSpace(item)[0] != kind {
			return false
		}
	}
	return true
}

// contentParts returns the part types used in a chat request's message
// content arrays ({"type": "image_url"}, {"type": "input_audio"}, ...).
func contentParts(body map[string]json.RawMessage) map[string]bool {
	types := map[string]bool{}
	var msgs []struct {
		Content json.RawMessage `json:"content"`
	}
	if json.Unmarshal(body["messages"], &msgs) != nil {
		return types
	}
	for _, m := range msgs {
		var parts []struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(m.Content, &parts) != nil {
			continue // plain string content
		}
		for _, p := range parts {
			types[p.Type] = true
		}
	}
	return types
}

// setModel points the forwarded body at the granted model: a family request
// only learns its variant at grant time.
func (req *inferenceRequest) setModel(id string) {
	if req.modelID == id {
		return
	}
	req.modelID = id
	req.body["model"], _ = json.Marshal(id)
}

// capabilityOK implements the endpoint -> capability table:
//
//	/v1/chat/completions  chat
//	/v1/completions       completion or chat
//	/v1/embeddings        embedding
func capabilityOK(kind job.Kind, m config.Model) bool {
	switch kind {
	case job.Chat:
		return m.HasCapability(config.CapChat)
	case job.Completion:
		return m.HasCapability(config.CapCompletion) || m.HasCapability(config.CapChat)
	case job.Embedding:
		return m.HasCapability(config.CapEmbedding)
	}
	return false
}

func endpointName(kind job.Kind) string {
	switch kind {
	case job.Chat:
		return "/v1/chat/completions"
	case job.Completion:
		return "/v1/completions"
	case job.Embedding:
		return "/v1/embeddings"
	}
	return string(kind)
}

// marshalBody re-encodes the (possibly modified) body.
func (req *inferenceRequest) marshalBody() []byte {
	b, _ := json.Marshal(req.body)
	return b
}

// chunkBody returns the body with input replaced by items [lo, hi).
func (req *inferenceRequest) chunkBody(lo, hi int) []byte {
	clone := maps.Clone(req.body)
	clone["input"], _ = json.Marshal(req.input[lo:hi])
	b, _ := json.Marshal(clone)
	return b
}

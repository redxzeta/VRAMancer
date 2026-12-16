package model

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"
)

// Profile is what VRAMancer has measured about a model variant on this
// machine. Values are learned, not configured.
type Profile struct {
	Key     string `json:"key"`
	ModelID string `json:"model_id"`
	// Runtime and GPU are the runtime build and device name the key was
	// derived from.
	Runtime string `json:"runtime,omitempty"`
	GPU     string `json:"gpu,omitempty"`

	VRAMMB    int     `json:"vram_mb"`    // max per-process VRAM observed while resident
	LoadMS    float64 `json:"load_ms"`    // EMA of spawn -> healthy
	GenTPS    float64 `json:"gen_tps"`    // EMA generation tokens/s
	PromptTPS float64 `json:"prompt_tps"` // EMA prompt tokens/s
	Samples   int     `json:"samples"`

	UpdatedAt time.Time `json:"updated_at"`
}

// emaAlpha weights new observations; ~last 10 samples matter.
const emaAlpha = 0.2

func ema(prev, obs float64, samples int) float64 {
	if samples == 0 || prev == 0 {
		return obs
	}
	return prev*(1-emaAlpha) + obs*emaAlpha
}

// ObserveLoad records a successful load duration.
func (p *Profile) ObserveLoad(d time.Duration) {
	p.LoadMS = ema(p.LoadMS, float64(d.Milliseconds()), p.Samples)
	p.Samples++
	p.UpdatedAt = time.Now()
}

// ObserveVRAM records a per-process VRAM reading; keeps the max.
func (p *Profile) ObserveVRAM(mb int) {
	if mb > p.VRAMMB {
		p.VRAMMB = mb
		p.UpdatedAt = time.Now()
	}
}

// ObserveThroughput records tokens/s from a finished request. Zero values
// are ignored so partial usage info does not drag the average down.
func (p *Profile) ObserveThroughput(promptTPS, genTPS float64) {
	if promptTPS > 0 {
		p.PromptTPS = ema(p.PromptTPS, promptTPS, p.Samples)
	}
	if genTPS > 0 {
		p.GenTPS = ema(p.GenTPS, genTPS, p.Samples)
	}
	p.UpdatedAt = time.Now()
}

// One daemon owns the file. Update only touches memory. A single writer
// takes a snapshot under the mutex and performs all disk I/O outside it.
type Store struct {
	path     string
	mu       sync.Mutex
	dirty    bool
	profiles map[string]Profile
}

func OpenStore(path string) (*Store, error) {
	s := &Store{path: path, profiles: map[string]Profile{}}
	if path == "" {
		return s, nil
	}
	raw, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return s, nil
	}
	if err != nil {
		return nil, err
	}
	var list []Profile
	if err := json.Unmarshal(raw, &list); err != nil {
		return nil, err
	}
	for _, p := range list {
		if p.Key == "" || p.VRAMMB < 0 || p.VRAMMB > 1<<30 || s.profiles[p.Key].Key != "" {
			return nil, fmt.Errorf("invalid profile")
		}
		s.profiles[p.Key] = p
	}
	return s, nil
}

func (s *Store) Get(key string) (Profile, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.profiles[key]
	return p, ok
}

func (s *Store) Update(key, id string, fn func(*Profile)) {
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.profiles[key]
	if !ok {
		p = Profile{Key: key, ModelID: id}
	}
	fn(&p)
	if p != s.profiles[key] {
		s.profiles[key] = p
		s.dirty = true
	}
}

func (s *Store) Flush() error {
	s.mu.Lock()
	if !s.dirty || s.path == "" {
		s.mu.Unlock()
		return nil
	}
	list := make([]Profile, 0, len(s.profiles))
	for _, p := range s.profiles {
		list = append(list, p)
	}
	s.dirty = false
	s.mu.Unlock()
	sort.Slice(list, func(i, j int) bool { return list[i].Key < list[j].Key })
	err := s.write(list)
	if err != nil {
		s.mu.Lock()
		s.dirty = true
		s.mu.Unlock()
	}
	return err
}

func (s *Store) write(list []Profile) error {
	dir := filepath.Dir(s.path)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".profiles-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	if err := errors.Join(json.NewEncoder(f).Encode(list), f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), s.path)
}

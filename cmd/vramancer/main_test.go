package main

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/redxzeta/VRAMancer/internal/config"
	"github.com/redxzeta/VRAMancer/internal/runtime/llamacpp"
)

func TestCheckRejectsNegativePollInterval(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte("gpu: {device: simulation, poll_interval: -1s}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := cmdCheck([]string{"--config", path}); err == nil || !strings.Contains(err.Error(), "gpu.poll_interval must be > 0") {
		t.Fatalf("check accepted an interval that would panic the scheduler: %v", err)
	}
}

func TestDeviceSelection(t *testing.T) {
	const uuid = "GPU-00000000-1111-2222-3333-444444444444"
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	t.Setenv("TEST_UUID", uuid)
	const script = `#!/bin/sh
case "$1 $2" in
  "--id=2 --query-gpu=uuid") echo "$TEST_UUID" ;;
  "--id=$TEST_UUID --query-gpu=name,"*) echo "test, 24000, 42, 0" ;;
  "--id=$TEST_UUID --query-compute-apps="*) echo "123, 42" ;;
  *) exit 1 ;;
esac
`
	if err := os.WriteFile(filepath.Join(dir, "nvidia-smi"), []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{GPU: config.GPU{Device: "nvidia:2"}, Runtimes: map[string]config.Runtime{"test": {}}}
	mon, rts, err := buildBackends(cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	snap, err := mon.Snapshot(t.Context())
	if err != nil || snap.DeviceID != uuid || snap.UsedByPID(123) != 42 {
		t.Fatal(snap, err)
	}
	env := rts["test"].(*llamacpp.Runtime).Env
	if len(env) != 1 || env[0] != "CUDA_VISIBLE_DEVICES="+uuid {
		t.Fatal(env)
	}
	t.Setenv("TEST_UUID", uuid+"\n"+uuid)
	if _, _, err := buildBackends(cfg, nil); err == nil {
		t.Fatal("ambiguous selection accepted")
	}
}

func TestStatusResponse(t *testing.T) {
	const stopped = `{"mode":"stopped","healthy":false}`
	for _, tc := range []struct {
		code  int
		body  string
		valid bool
	}{
		{502, stopped, false},
		{200, `{"error":"private"}`, false},
		{200, `{"mode":"idle","now":"private"}`, false},
		{200, `{"mode":"idle","now":"2026-01-01T12:00:00Z","gpu":{"ownership":"telemetry unavailable"}}`, true},
		{200, stopped, true},
		{200, stopped + strings.Repeat(" ", 4<<20), false},
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(tc.code)
			w.Write([]byte(tc.body))
		}))
		_, raw, err := fetchState(srv.Listener.Addr().String())
		srv.Close()
		if (err == nil) != tc.valid || (raw != nil) != tc.valid || err != nil && strings.Contains(err.Error(), "private") {
			t.Fatal("unexpected status result", tc.code, err)
		}
	}
}

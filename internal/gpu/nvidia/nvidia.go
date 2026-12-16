// Package nvidia implements gpu.Monitor on top of nvidia-smi.
package nvidia

import (
	"context"
	"fmt"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/redxzeta/VRAMancer/internal/gpu"
)

const (
	gpuQuery  = "name,memory.total,memory.used,utilization.gpu"
	procQuery = "pid,used_memory"
	csvFormat = "csv,noheader,nounits"
)

// Resolve the nvidia-smi index once. CUDA ordinals need not match it.
type Monitor struct{ uuid string }

var gpuUUID = regexp.MustCompile("^GPU-[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$")

func New(index string) (*Monitor, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := run(ctx, "--id="+index, "--query-gpu=uuid", "--format="+csvFormat)
	if err != nil {
		return nil, err
	}
	id := strings.TrimSpace(string(out))
	if !gpuUUID.MatchString(id) {
		return nil, fmt.Errorf("nvidia-smi: expected one full GPU UUID")
	}
	return &Monitor{uuid: id}, nil
}

func (m *Monitor) UUID() string { return m.uuid }

// Snapshot implements gpu.Monitor.
func (m *Monitor) Snapshot(ctx context.Context) (gpu.Snapshot, error) {
	started := time.Now()
	id := m.uuid
	gpuOut, err := run(ctx, "--id="+id, "--query-gpu="+gpuQuery, "--format="+csvFormat)
	if err != nil {
		return gpu.Snapshot{}, err
	}
	procOut, err := run(ctx, "--id="+id, "--query-compute-apps="+procQuery, "--format="+csvFormat)
	if err != nil {
		return gpu.Snapshot{}, err
	}
	snap, err := ParseGPU(gpuOut)
	if err != nil {
		return gpu.Snapshot{}, err
	}
	procs, err := ParseProcesses(procOut)
	if err != nil {
		return gpu.Snapshot{}, err
	}
	snap.DeviceID = id
	snap.Processes = procs
	snap.At = started
	return snap, nil
}

func run(ctx context.Context, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, "nvidia-smi", args...)
	cmd.WaitDelay = time.Second
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("nvidia-smi query failed: %w", err)
	}
	return out, nil
}

// ParseGPU parses one line of `--query-gpu=name,memory.total,memory.used,
// utilization.gpu --format=csv,noheader,nounits`.
func ParseGPU(out []byte) (gpu.Snapshot, error) {
	line := strings.TrimSpace(string(out))
	if line == "" {
		return gpu.Snapshot{}, fmt.Errorf("nvidia-smi: empty gpu query output")
	}
	if strings.Contains(line, "\n") {
		return gpu.Snapshot{}, fmt.Errorf("ambiguous GPU reading")
	}
	f := splitCSV(line)
	if len(f) != 4 {
		return gpu.Snapshot{}, fmt.Errorf("nvidia-smi: want 4 gpu fields, got %d in %q", len(f), line)
	}
	total, err := atoi(f[1])
	if err != nil {
		return gpu.Snapshot{}, fmt.Errorf("nvidia-smi: memory.total: %w", err)
	}
	used, err := atoi(f[2])
	if err != nil {
		return gpu.Snapshot{}, fmt.Errorf("nvidia-smi: memory.used: %w", err)
	}
	util := -1
	if v, err := atoi(f[3]); err == nil {
		util = v
	}
	return gpu.Snapshot{
		Name:    f[0],
		TotalMB: total,
		UsedMB:  used,
		UtilPct: util,
	}, nil
}

// ParseProcesses parses `--query-compute-apps=pid,used_memory` output.
// Empty output (no compute processes) is valid.
func ParseProcesses(out []byte) ([]gpu.ProcessUsage, error) {
	var procs []gpu.ProcessUsage
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		f := splitCSV(line)
		if len(f) != 2 {
			return nil, fmt.Errorf("nvidia-smi: want 2 process fields, got %d in %q", len(f), line)
		}
		pid, err := atoi(f[0])
		if err != nil {
			return nil, fmt.Errorf("nvidia-smi: pid: %w", err)
		}
		mb, err := atoi(f[1])
		if err != nil || mb < 0 || pid <= 0 {
			return nil, fmt.Errorf("invalid GPU process usage")
		}
		procs = append(procs, gpu.ProcessUsage{PID: pid, UsedMB: mb})
	}
	return procs, nil
}

func splitCSV(line string) []string {
	parts := strings.Split(line, ",")
	for i := range parts {
		parts[i] = strings.TrimSpace(parts[i])
	}
	return parts
}

func atoi(s string) (int, error) {
	return strconv.Atoi(strings.TrimSpace(s))
}

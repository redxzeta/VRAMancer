package main

import (
	"path/filepath"
	"strconv"
	"strings"

	"github.com/redxzeta/VRAMancer/internal/config"
	"github.com/redxzeta/VRAMancer/internal/gpu"
	"github.com/redxzeta/VRAMancer/internal/gpu/nvidia"
	gpusim "github.com/redxzeta/VRAMancer/internal/gpu/simulation"
	"github.com/redxzeta/VRAMancer/internal/runtime"
	"github.com/redxzeta/VRAMancer/internal/runtime/llamacpp"
	rtsim "github.com/redxzeta/VRAMancer/internal/runtime/simulation"
)

func buildBackends(cfg *config.Config, reg *llamacpp.Registry) (gpu.Monitor, map[string]runtime.Runtime) {
	var mon gpu.Monitor
	var sim *gpusim.Monitor
	if cfg.GPU.Device == "simulation" {
		sim = gpusim.New("Simulated GPU", cfg.GPU.SimulatedTotalMB)
		mon = sim
	} else {
		index, _ := strconv.Atoi(strings.TrimPrefix(cfg.GPU.Device, "nvidia:"))
		mon = nvidia.New(index)
	}
	runtimes := map[string]runtime.Runtime{}
	for name, rc := range cfg.Runtimes {
		if sim != nil {
			rt := rtsim.New(sim)
			rt.RequestDelay = rc.SimulatedRequestDelay
			rt.LoadTimeout = rc.LoadTimeout
			runtimes[name] = rt
		} else {
			rt := llamacpp.New(rc, filepath.Join(cfg.StateDir, "logs"))
			rt.Registry = reg
			rt.Env = []string{"CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES=" + strings.TrimPrefix(cfg.GPU.Device, "nvidia:")}
			runtimes[name] = rt
		}
	}
	return mon, runtimes
}

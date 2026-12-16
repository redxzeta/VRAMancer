package main

import (
	"path/filepath"
	"strings"

	"github.com/redxzeta/VRAMancer/internal/config"
	"github.com/redxzeta/VRAMancer/internal/gpu"
	"github.com/redxzeta/VRAMancer/internal/gpu/nvidia"
	gpusim "github.com/redxzeta/VRAMancer/internal/gpu/simulation"
	"github.com/redxzeta/VRAMancer/internal/runtime"
	"github.com/redxzeta/VRAMancer/internal/runtime/llamacpp"
	rtsim "github.com/redxzeta/VRAMancer/internal/runtime/simulation"
)

func buildBackends(cfg *config.Config, reg *llamacpp.Registry) (gpu.Monitor, map[string]runtime.Runtime, error) {
	var mon gpu.Monitor
	var deviceID string
	var sim *gpusim.Monitor
	if cfg.GPU.Device == "simulation" {
		sim = gpusim.New("Simulated GPU", cfg.GPU.SimulatedTotalMB)
		mon = sim
	} else {
		device, err := nvidia.New(strings.TrimPrefix(cfg.GPU.Device, "nvidia:"))
		if err != nil {
			return nil, nil, err
		}
		mon = device
		deviceID = device.UUID()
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
			rt.Env = []string{"CUDA_VISIBLE_DEVICES=" + deviceID}
			runtimes[name] = rt
		}
	}
	return mon, runtimes, nil
}

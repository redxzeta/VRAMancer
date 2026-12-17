// Command vramancer is a workload scheduler for local AI computers.
//
//	vramancer serve   [--config PATH] [--state-dir DIR]   run the daemon
//	vramancer check   [--config PATH]                     validate config and files
//	vramancer status  [--addr HOST:PORT] [--watch]        show scheduler state
//	vramancer models  [--config PATH]                     list configured models
//	vramancer version
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"maps"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"time"

	"github.com/redxzeta/VRAMancer/internal/api"
	"github.com/redxzeta/VRAMancer/internal/config"
	"github.com/redxzeta/VRAMancer/internal/metrics"
	"github.com/redxzeta/VRAMancer/internal/model"
	"github.com/redxzeta/VRAMancer/internal/runtime/llamacpp"
	"github.com/redxzeta/VRAMancer/internal/scheduler"
)

// version is set by the linker (see Makefile).
var version = "dev"

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "serve":
		err = cmdServe(os.Args[2:])
	case "check":
		err = cmdCheck(os.Args[2:])
	case "status":
		err = cmdStatus(os.Args[2:])
	case "models":
		err = cmdModels(os.Args[2:])
	case "version", "--version", "-v":
		fmt.Println("vramancer", version)
	case "help", "-h", "--help":
		usage()
	default:
		fmt.Fprintf(os.Stderr, "vramancer: unknown command %q\n\n", os.Args[1])
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "vramancer:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprint(os.Stderr, `vramancer — a workload scheduler for local AI computers

Usage:
  vramancer serve   [--config PATH] [--state-dir DIR] [--log-level LEVEL]
  vramancer check   [--config PATH]
  vramancer status  [--addr HOST:PORT] [--watch] [--json]
  vramancer models  [--config PATH] [--explain]
  vramancer version

Config defaults to $XDG_CONFIG_HOME/vramancer/config.yaml (or $VRAMANCER_CONFIG).
`)
}

func configFlag(fs *flag.FlagSet) *string {
	def := os.Getenv("VRAMANCER_CONFIG")
	if def == "" {
		def = config.DefaultConfigPath()
	}
	return fs.String("config", def, "path to config.yaml")
}

func loadConfig(path, stateDir string) (*config.Config, error) {
	cfg, err := config.Load(path)
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", path, err)
	}
	if stateDir == "" {
		stateDir = config.DefaultStateDir()
	}
	cfg.StateDir = stateDir
	return cfg, nil
}

func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	cfgPath := configFlag(fs)
	stateDir := fs.String("state-dir", "", "state directory (default $XDG_STATE_HOME/vramancer)")
	logLevel := fs.String("log-level", "info", "debug|info|warn|error")
	_ = fs.Parse(args)

	setupLogging(*logLevel)
	cfg, err := loadConfig(*cfgPath, *stateDir)
	if err != nil {
		return err
	}
	if err := cfg.CheckFiles(); err != nil {
		return fmt.Errorf("config files: %w", err)
	}

	key := os.Getenv("VRAMANCER_API_KEY")
	if len(key) < 24 || strings.ContainsAny(key, " \r\n\t") {
		return errors.New("set VRAMANCER_API_KEY to a random token of at least 24 characters")
	}
	// No subprocess, including the device monitor, needs this credential.
	if err := os.Unsetenv("VRAMANCER_API_KEY"); err != nil {
		return err
	}
	lock, err := llamacpp.LockState(cfg.StateDir)
	if err != nil {
		return err
	}
	defer lock.Close()
	// Bind both surfaces before any orphan reconciliation.
	inference, err := net.Listen("tcp", cfg.Server.Listen)
	if err != nil {
		return err
	}
	defer inference.Close()
	admin, err := net.Listen("tcp", cfg.Server.AdminListen)
	if err != nil {
		return err
	}
	defer admin.Close()
	store, err := model.OpenStore(filepath.Join(cfg.StateDir, "profiles.json"))
	if err != nil {
		return err
	}
	registry, err := llamacpp.OpenRegistry(filepath.Join(cfg.StateDir, "instances.json"))
	if err != nil {
		return err
	}
	mon, runtimes, err := buildBackends(cfg, registry)
	if err != nil {
		return err
	}
	m := metrics.New()
	sched, err := scheduler.New(cfg, runtimes, mon, store, m, scheduler.Options{})
	if err != nil {
		return err
	}
	if cfg.GPU.Device != "simulation" {
		if err := registry.Reconcile(); err != nil {
			return err
		}
	}
	srv := api.New(cfg, m, sched, version)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	done := make(chan error, 1)
	go func() { done <- sched.Run(ctx) }()
	errCh := make(chan error, 2)
	serve := func(ln net.Listener, handler http.Handler) *http.Server {
		server := &http.Server{Handler: handler, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 30 * time.Second, IdleTimeout: 60 * time.Second, MaxHeaderBytes: 32 << 10}
		go func() { errCh <- server.Serve(ln) }()
		return server
	}
	public := serve(inference, srv.InferenceHandler(key))
	local := serve(admin, srv.AdminHandler())
	slog.Info("VRAMancer listening", "inference", inference.Addr(), "admin", admin.Addr())
	// Coalesce profile observations. A crash may lose recent hints, never
	// the estimator floor or the independent live child registry.
	tick := time.NewTicker(5 * time.Second)
	defer tick.Stop()
	for ctx.Err() == nil {
		select {
		case <-ctx.Done():
		case err = <-errCh:
			stop()
		case <-tick.C:
			if e := store.Flush(); e != nil {
				slog.Warn("profile flush failed")
			}
		}
	}
	deadline, cancel := context.WithTimeout(context.Background(), 35*time.Second)
	defer cancel()
	defer public.Close()
	defer local.Close()
	select {
	case e := <-done:
		err = errors.Join(err, e)
	case <-deadline.Done():
		return deadline.Err()
	}
	return errors.Join(err, store.Flush(), public.Shutdown(deadline), local.Shutdown(deadline))
}

func cmdCheck(args []string) error {
	fs := flag.NewFlagSet("check", flag.ExitOnError)
	cfgPath := configFlag(fs)
	_ = fs.Parse(args)

	cfg, err := loadConfig(*cfgPath, "")
	if err != nil {
		return err
	}
	fmt.Printf("config: ok (%d runtimes, %d models)\n", len(cfg.Runtimes), len(cfg.Models))
	if err := cfg.CheckFiles(); err != nil {
		return fmt.Errorf("files:\n%w", err)
	}
	fmt.Println("files:  ok")
	specs := model.FromConfig(cfg)
	if err := model.Prepare(specs); err != nil {
		return err
	}
	mon, _, err := buildBackends(cfg, nil)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	snap, err := mon.Snapshot(ctx)
	if err != nil {
		return fmt.Errorf("gpu: %w", err)
	}
	if !snap.Consistent() || !snap.Fresh(cfg.GPU.PollInterval) {
		return errors.New("stale or inconsistent GPU telemetry")
	}
	if err := scheduler.CheckPinnedFit(cfg, specs, snap.TotalMB); err != nil {
		return err
	}
	fmt.Printf("gpu:    ok (%s, %d MiB, %d MiB in use)\n", snap.Name, snap.TotalMB, snap.UsedMB)
	return nil
}

func cmdModels(args []string) error {
	fs := flag.NewFlagSet("models", flag.ExitOnError)
	cfgPath := configFlag(fs)
	explain := fs.Bool("explain", false, "show the VRAM estimate breakdown per model (reads GGUF headers)")
	_ = fs.Parse(args)

	cfg, err := loadConfig(*cfgPath, "")
	if err != nil {
		return err
	}
	ids := slices.Sorted(maps.Keys(cfg.Models))
	specs := model.FromConfig(cfg)
	fmt.Printf("%-16s %-12s %-22s %6s %4s %8s  %s\n", "ID", "RUNTIME", "CAPABILITIES", "CTX", "PAR", "EST MB", "FLAGS")
	for _, id := range ids {
		m := cfg.Models[id]
		flags := ""
		if m.Pinned {
			flags += "pinned "
		} else if m.Preload {
			flags += "preload "
		}
		if len(m.Aliases) > 0 {
			flags += fmt.Sprintf("aliases=%v", m.Aliases)
		}
		est := model.EstimateVRAM(specs[id])
		size := "unknown"
		if est.TotalMB > 0 {
			size = fmt.Sprint(est.TotalMB)
		}
		fmt.Printf("%-16s %-12s %-22s %6d %4d %8s  %s\n", id, m.Runtime, strings.Join(m.Capabilities, ","), m.Ctx, m.Parallel, size, flags)
		if *explain {
			fmt.Printf("%-16s   %s\n", "", est)
		}
	}
	return nil
}

func setupLogging(level string) {
	var lvl slog.Level
	switch level {
	case "debug":
		lvl = slog.LevelDebug
	case "warn":
		lvl = slog.LevelWarn
	case "error":
		lvl = slog.LevelError
	default:
		lvl = slog.LevelInfo
	}
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: lvl})))
}

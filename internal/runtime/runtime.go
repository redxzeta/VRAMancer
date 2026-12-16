// Package runtime defines the process-lifecycle contract between the
// scheduler and inference engines.
//
// A Runtime knows how to start a model and hand back an Instance. It knows
// nothing about VRAM or scheduling. The API proxies HTTP to Instance.Addr().
package runtime

import (
	"context"
	"errors"
	"time"

	"github.com/redxzeta/VRAMancer/internal/model"
)

// ErrLoadTimeout is returned by Load when the instance did not become
// healthy within the runtime's load timeout.
var ErrLoadTimeout = errors.New("runtime: load timed out")

// Runtime starts model instances.
type Runtime interface {
	// Load starts spec on the given local port and blocks until the instance
	// is healthy, ctx is cancelled, or the load timeout elapses. On failed cleanup return the live instance with the error.
	Load(ctx context.Context, spec *model.Spec, port int) (Instance, error)
}

// Instance is one running model process.
type Instance interface {
	// Addr is the host:port the proxy should target (127.0.0.1:41003).
	Addr() string
	// PID identifies the process for per-process VRAM attribution.
	PID() int
	// Health probes the instance; nil means ready to serve.
	Health(ctx context.Context) error
	// Stop terminates the process: graceful first, then forcibly after a
	// grace period. Callers must have drained running jobs first.
	Stop(ctx context.Context) error
	// Done is closed when the process has exited for any reason.
	Done() <-chan struct{}
	// Err returns the exit error after Done is closed (nil = clean exit).
	Err() error
}

// Versioned is implemented by runtimes that can name the build they run.
// Profile identity also includes the metadata of the launch files.
type Versioned interface {
	// Version identifies the build, or "" when it cannot be determined.
	Version() string
}

// StopGrace is how long Stop waits after SIGTERM before SIGKILL.
const StopGrace = 5 * time.Second

// OOMError is implemented by load errors caused by the device running out
// of memory. The scheduler treats it as "the admission size was wrong".
type OOMError interface {
	error
	OOM() bool
}

// OOMReporter is implemented by instances that can tell the device ran out
// of memory while serving.
type OOMReporter interface {
	// OOMs counts out-of-memory errors since the instance started.
	OOMs() int
}

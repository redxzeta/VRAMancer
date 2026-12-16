# Developing without a GPU

Start from the [agent guide](../AGENTS.md). Use Linux amd64 with Git, Make, Go matching [go.mod](../go.mod), Python 3.9+ with `os.pidfd_open`, procfs and a C compiler for the race detector. The production binary does not require Python. A first Go build may fetch the selected toolchain and modules.

## First session

```sh
make context
make help
make doctor
make verify
```

`make context` reads local Git metadata, the module and tracked changes. It reports dirty status even when a new file has no tracked directory entry. It omits remote URLs, commit messages and untracked filenames. Verify the integration head separately before delivery.

`make doctor` checks the selected Go toolchain and local prerequisites offline. If the preferred toolchain is missing, run `go version` in the repository to let Go fetch it, or select an installed supported toolchain with `GOTOOLCHAIN`. `make verify` runs the following stages in order.

1. Check development prerequisites.
2. `make check` validates local documentation references, runs `go vet` and uncached tests.
3. `make race` runs the API, scheduler and runtime tests with the race detector.
4. `make smoke` builds `bin/vramancer` and drives two CPU-only daemon runs with temporary state. It checks bearer authentication, separated listeners, lock contention, chat, SSE, embeddings, eviction, dashboard, metrics, status, profile persistence and shutdown.

Tests need local sockets and permission to start their own fixtures. Avoid running two copies of the package suite concurrently on one host because some fixtures share port ranges. The [smoke test](../scripts/smoke.py) generates its own configuration, key and ports. It ignores operator credentials and proxy settings. For manual exploration, use the [simulation quickstart](../README.md) after checking the example ports are unused.

## Focused checks

Run only the relevant commands while iterating. Add `-v` to identify skipped tests, particularly Python-backed supervisor fixtures. A “no tests to run” message means the filter missed.

```sh
# Memory, interference, quarantine and OOM
go test -count=1 ./internal/scheduler -run 'FailClosedAdmission|ExternalDuringColdLoad|PeakGrowth|Quarantine|OOM'

# Deadlines, cancellation and shutdown
go test -race -count=1 ./internal/scheduler -run 'DispatchBoundary|Cancel|Shutdown|LateStep'

# Authentication, streaming and embeddings
go test -race -count=1 ./internal/api -run 'AccessAndCapacity|Stream|Cancel|MalformedRuntimeSuccess|Embedding'

# Identity, listener ownership and verified exit
go test -v -count=1 ./internal/runtime/llamacpp -run 'Registry|Orphan|Reconcile|Listener|Stop'

# Metadata, cache placement, profiles and launch arguments
go test -count=1 ./internal/gguf ./internal/model ./internal/runtime/llamacpp ./internal/scheduler -run 'GGUF|Estimate|Profile|Launch|Args'
```

## Reuse fixtures

| Need | Existing tool |
| --- | --- |
| Drive queue decisions | [newHarness](../internal/scheduler/harness_test.go) submits jobs and waits for grants or observable state. Advance `h.clock` for policy time. Tickers and socket deadlines still use real time. |
| Inject external usage or a peak | [GPU simulator](../internal/gpu/simulation/simulation.go) exposes `SetExternal`, `Attach`, `Detach` and `Linger`. |
| Fail a model | [Runtime simulator](../internal/runtime/simulation/simulation.go) supports `SetFailLoad`, `ReportOOM` and `Kill` on test instances. |
| Exercise process identity | [Supervisor fixtures](../internal/runtime/llamacpp/llamacpp_test.go) create a temporary Python server. Use only the test's own child. |
| Generate metadata | [GGUF writer](../internal/gguf/gguftest/writer.go) creates synthetic headers and tensors. |
| Check HTTP behavior | [Live API fixture](../internal/api/server_test.go) runs simulated inference. [Security fixtures](../internal/api/security_test.go) inject malformed replies and prove rejected bodies stay unread. |

For scheduler performance run `make bench` on both revisions using the same toolchain and CPU conditions. Compare `ns/op`, `B/op` and `allocs/op` for [BenchmarkAuditBlocked and BenchmarkAuditDrain](../internal/scheduler/admission_test.go). They measure planner and queue costs. They cannot establish generation throughput or physical VRAM use.

When changing a contract, update the [invariants](invariants.md) and corresponding examples. Keep test output local and summarize failures without prompts, paths, secrets or host identifiers.

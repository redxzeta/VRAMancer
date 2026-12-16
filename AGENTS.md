# Working on VRAMancer

VRAMancer schedules inference for **one operator** and their trusted applications.
It runs on one Linux amd64 host with one NVIDIA GPU, existing llama.cpp binaries
and local GGUF files. Development uses a CPU-only simulator. Keep the appliance
small enough to maintain after months away.

## Start here

1. Read the current request and inspect `git status -sb` and `make context`.
   Check for unrelated edits and other worktrees. Preserve them.
2. Check [ROADMAP.md](ROADMAP.md) for open qualification work. The current
   checkout, source and tests take precedence over historical audit findings.
3. Find the affected path below. Read the relevant [invariants](docs/invariants.md)
   before changing admission, ownership, security or request completion.
4. Run `make doctor` before testing. `make help` lists the local commands.
   No GPU, API key, model files or service installation are needed for tests.

Use the [architecture diagrams](docs/architecture.md) to trace requests and
model lifetimes. The [README](README.md) covers operator usage and rollback.
[Development recipes](docs/development.md) give focused commands and fixtures.
[Diagnostics](docs/troubleshooting.md) describe what a state snapshot can prove.

## Where to edit

Paths in this table are relative to the repository root.

| Task | First place to read |
| --- | --- |
| CLI, startup, shutdown | `cmd/vramancer/main.go` |
| Device selection, CUDA visibility | `cmd/vramancer/backends.go` |
| Status and admin JSON | `cmd/vramancer/status.go`, `internal/scheduler/state.go` |
| Configuration and validation | `internal/config/config.go` |
| Authentication, admission limits | `internal/api/server.go`, `internal/api/security.go` |
| Request parsing, proxy, streaming | `internal/api/request.go`, `internal/api/proxy.go` |
| Dashboard | `internal/api/ui/index.html`, `internal/api/ui.go` |
| Jobs, grants and deadlines | `internal/job/job.go`, `internal/scheduler/handle.go` |
| Loop and events | `internal/scheduler/scheduler.go`, `internal/scheduler/loop.go` |
| Priority and planning | `internal/scheduler/queue.go`, `internal/scheduler/plan.go` |
| Families and preloads | `internal/scheduler/variant.go`, `internal/scheduler/preload.go` |
| GPU accounting and pressure | `internal/scheduler/telemetry.go`, `internal/scheduler/pressure.go` |
| Eviction | `internal/residency/residency.go` |
| GGUF, memory and offload | `internal/gguf/gguf.go`, `internal/model/estimate.go`, `internal/model/placement.go` |
| Launch identity and persisted peaks | `internal/model/spec.go`, `internal/model/profile.go` |
| Native supervision | `internal/runtime/llamacpp/llamacpp.go`, `internal/runtime/llamacpp/orphans.go` |
| Ports and process names | `internal/portalloc/ports.go`, `internal/procname/procname.go` |
| Device polling | `internal/gpu/gpu.go`, `internal/gpu/nvidia/nvidia.go` |
| CPU fixtures | `internal/gpu/simulation/simulation.go`, `internal/runtime/simulation/simulation.go` |
| Metrics | `internal/metrics/metrics.go` |

## Constraints that matter

- `Scheduler.Run` owns mutable scheduling policy. Workers report events.
  Keep blocking I/O, process waits and GGUF parsing outside planning.
- Every accepted request has one terminal result. Return every delivered
  grant with `StepDone`, including buffered grants after cancellation.
- Keep interactive, background and batch work finite and cancellable.
  Preserve overload responses, queue deadlines and bounded I/O.
- Fail closed on stale telemetry and uncertain native PID attribution.
  Account for external usage. Serialize cold starts and reconcile after changes.
- Never infer process identity from PID alone. Quarantine uncertain exits
  and retain port and VRAM reservations until exit is verified.
- Keep estimation, launch arguments and profile keys tied to one spec.
  Benchmark changes to planning or queue costs before claiming gains.
- Keep authentication ahead of expensive parsing, admin access local
  and errors sanitized. Never automatically replay an inference POST.
- Reuse the Go standard library, existing dependencies and embedded UI.
  Keep queues ephemeral and local persistence small. Avoid infrastructure,
  hosted automation, distributed scheduling and extra front-end tooling.
- Preserve [licensing](LICENSE), upstream attribution and [notices](THIRD_PARTY_NOTICES).
  After dependency changes, review `go.mod`, `go.sum` and `make notices` output.

## Safe development

Use `make smoke` for a disposable simulation. Never assume a default listener
belongs to a test. A plain `serve` or `check` can read real configuration.
Only use explicit simulation settings for routine engineering work.

Repository work does not authorize installation, production service control,
GPU use, real inference, external coordination or changing other applications.
An external GPU allocator remains the authority where one exists. A state
lock and a memory reading cannot grant a lease.

Keep machine names, private paths, addresses, prompts, keys, raw logs,
profiles, registries and session history out of commits and public reports.
Use synthetic examples. Inspect diffs and untracked files before staging.

## Validation and delivery

- Reproduce the issue with a focused test. Reuse the scheduler harness,
  controlled clock, simulated runtimes and existing HTTP fixtures.
- Format changed Go files. Run relevant tests first, then `make verify` for
  behavioral changes. For documentation alone, run `python3 -I scripts/check-docs.py`
  and verify changed examples. Use `make bench` for performance claims.
- Self-review the final diff, including tests and generated files.
  Check `git diff --check` and `git diff --cached --check`.
- Update touched contracts, examples and invariant references together.
  Keep the roadmap short. Use Git for history and the task for work notes.
- The integration branch is `mikoshi`. Confirm the remote head and configured
  Git identity before delivery. Use the operator's GitHub username and
  no-reply address. Keep unrelated changes separate.
- When direct integration is requested, push a normal fast-forward after
  validation and verify the remote SHA. Never bypass protections or rewrite
  published history without explicit authorization. Keep deployment separate.

## Handoff

Give the next reader a short summary in the task, including

- scope, base and final revision, branch and remaining working-tree changes
- behavior changed, affected invariants and the relevant source locations
- checks passed, failed, skipped or unrun and the reason for any gaps
- whether hardware, services or deployment were involved
- unresolved risks and the smallest useful next step, if any

Do not commit the conversation or a generated snapshot of local context.

# How VRAMancer runs a request

One operator runs one daemon on a single Linux host. Trusted applications share one GPU. The two HTTP listeners, scheduler, supervisor and dashboard ship in the same binary. The diagram shows software roles only.

```mermaid
flowchart TB
    Clients["Trusted applications"] -->|Bearer token| API["Inference API"]
    Operator["Local operator"] --> Admin["Admin API · dashboard"]
    API <-->|Jobs and grants| Loop["Scheduler event loop"]
    Admin <-->|State| Loop
    Monitor["GPU monitor"] -->|Samples| Loop
    API -->|Inference| Runtime["llama.cpp or simulator"]
    Loop -->|Start and stop| Runtime
    Loop <-->|Peaks and timings| Profiles[("JSON profiles")]
    classDef core fill:#173d41,stroke:#50c7b0,color:#f1fffc
    class Loop core
```

The monitor and runtime are paired. Production uses `nvidia-smi` and a CUDA server. Simulation uses a synthetic device and in-process HTTP servers. Neither backend grants exclusive GPU ownership.

## Trace a request

1. **Startup.** [main.go](../cmd/vramancer/main.go) validates configuration, takes the state lock and binds both loopback listeners. [Backend selection](../cmd/vramancer/backends.go) pins the NVIDIA monitor and CUDA runtime to one UUID. The scheduler prepares model specs and estimates. Native startup reconciles the child registry before serving.
2. **Admission.** [HTTP routes](../internal/api/server.go) separate inference from administration. [Browser and Host checks](../internal/api/security.go) and bearer authentication precede inference. `inference` in the [proxy](../internal/api/proxy.go) reserves request capacity before [parsing](../internal/api/request.go).
3. **Queue.** [Submit](../internal/scheduler/scheduler.go) creates a [Handle](../internal/scheduler/handle.go) and sends an event. `Run` is the only writer of scheduler policy state. [onSubmit](../internal/scheduler/loop.go) enqueues the job. [Queues](../internal/scheduler/queue.go) are ephemeral. Interactive work gets priority with opportunities for overdue lower classes.
4. **Plan.** [schedule and planJobLimited](../internal/scheduler/plan.go) consider [family variants](../internal/scheduler/variant.go), deadlines, available slots and GPU reconciliation. `planLoad` evaluates fit. `ensureLoaded` applies the decision. [Residency](../internal/residency/residency.go) ranks eviction candidates. [Preloads](../internal/scheduler/preload.go) use the same admission path.
5. **Load.** The loop reserves memory and a [port](../internal/portalloc/ports.go) before a worker calls [Load](../internal/runtime/runtime.go). Load and exit events invalidate older [telemetry](../internal/scheduler/telemetry.go). A fresh sample with per-process attribution is required for a native child.
6. **Execute.** `dispatch` grants a model slot. The proxy performs one upstream POST per step. It streams chat or assembles embedding chunks by input index. `onStepDone` accounts for the grant. A cancelled job may already have a terminal result while outstanding steps release their slots.
7. **Observe.** `buildState` makes a consistent [snapshot](../internal/scheduler/state.go) for the [status command](../cmd/vramancer/status.go) and [embedded dashboard](../internal/api/ui/index.html). [Metrics](../internal/metrics/metrics.go) expose aggregate counters. A snapshot describes the last observation, including its freshness.

## Memory and ownership

`budget = min(device capacity, configured limit if present) − headroom`

`committed = resident charges + in-progress reservations + unattributed device usage`

The [launch spec](../internal/model/spec.go) combines runtime defaults, model arguments and artifact metadata. A cold start reserves the larger of its [estimate](../internal/model/estimate.go) and [recorded peak](../internal/model/profile.go), plus a temporary headroom margin. See [placement](../internal/model/placement.go) and [GGUF metadata](../internal/gguf/gguf.go) for offload and cache assumptions. Persistent peak growth may require evicting another model. External pressure pauses grants when the total exceeds the budget. Sampled peaks can miss short spikes.

## What happens to a model

```mermaid
stateDiagram-v2
    [*] --> Loading : reserve resources
    Loading --> Ready : healthy
    Loading --> [*] : no live child
    Ready --> Draining : eviction or OOM
    Draining --> Stopping : last slot returned
    Ready --> Stopping : shutdown
    Ready --> [*] : verified crash
    Draining --> [*] : verified crash
    Loading --> Quarantined : cleanup uncertain
    Stopping --> Quarantined : exit uncertain
    Stopping --> [*] : exit verified
    Quarantined --> [*] : exit verified
```

[Process supervision](../internal/runtime/llamacpp/llamacpp.go) owns child startup, listener checks, bounded logs and termination. A failed load can return a live instance alongside an error. Keep its reservation until exit. [OOM handling](../internal/scheduler/pressure.go) pauses cold starts. Repeated failures can disable a model.

Shutdown cancels loads, fails queued jobs and bounds draining and child cleanup. A daemon restart discards the queue. The [child registry](../internal/runtime/llamacpp/orphans.go) survives for reconciliation. Unverified live processes require operator review. Profiles are performance hints and never establish process identity.

See [safety invariants](invariants.md) for the corresponding regression tests.

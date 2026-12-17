# Safety invariants

These are the rules to preserve when changing the [request and model lifecycles](architecture.md). Each test is a starting point for regression work. See [development](development.md) for commands. Tests exercise local behavior. Operator responsibilities need separate review.

## Device memory

| ID | Rule and failure prevented | Owner | Regression |
| --- | --- | --- | --- |
| GPU-01 | Block new grants after failed or stale samples and missing native attribution. Old free memory may be gone. | [Reconciliation](../internal/scheduler/telemetry.go) | `TestFailClosedAdmission` |
| GPU-02 | Charge unattributed usage as external. A competing allocation can arrive during loading. | [Planner](../internal/scheduler/plan.go) | `TestExternalDuringColdLoad`, `TestExternalPressurePausesAndResumesResidentWork` |
| GPU-03 | Resolve one full UUID for sampling and CUDA. Ordinals may select different devices. | [Backends](../cmd/vramancer/backends.go) | `TestDeviceSelection` |
| GPU-04 | Reserve before launch and serialize cold starts. Never spend the same space twice. | [Planner](../internal/scheduler/plan.go) | `TestColdStartsSerialized`, `TestReservationsPreventOvercommit` |
| GPU-05 | Honor the larger estimate or trusted peak. A low sample cannot erase earlier demand. Invalidate profiles when launch identity changes. | [Profiles](../internal/model/profile.go), [spec](../internal/model/spec.go) | `TestPeakGrowthWhileResident`, `TestAdmissionInvalidatesStaleProfile` |
| GPU-06 | Keep the reservation through unverified termination. A failed stop may leave the allocation live. | [Lifecycle](../internal/scheduler/loop.go) | `TestQuarantineKeepsColdReservation` |
| GPU-07 | Pause cold starts on OOM, even if the child exits between polls. Avoid a restart loop. | [Pressure](../internal/scheduler/pressure.go) | `TestOOMExitBetweenPolls`, `TestOOMTargetsReporter` |
| GPU-08 | Keep accepted admin loads through eviction and reconciliation. Reject impossible loads before eviction. Missing pins degrade health. | [Preloads](../internal/scheduler/preload.go), [state](../internal/scheduler/plan.go) | `TestAdminEvictionRetainsLoad`, `TestPreloadWaitingAndPermanentFailureLogOnce` |

## Processes and jobs

| ID | Rule and failure prevented | Owner | Regression |
| --- | --- | --- | --- |
| PROC-01 | Lock the state directory before reconciliation so a second daemon cannot interfere. | [Startup](../cmd/vramancer/main.go) | `TestStateAndOrphanIdentity`, `make smoke` |
| PROC-02 | Verify recorded child identity and signal via pidfd. A reused PID may belong to unrelated work. | [Registry](../internal/runtime/llamacpp/orphans.go) | `TestRegistryReapsOrphans`, `TestReconcileExitedBeforeWait` |
| PROC-03 | Drain active work before normal eviction. Hold the port through verified exit to avoid routing to the wrong process. | [Lifecycle](../internal/scheduler/loop.go), [ports](../internal/portalloc/ports.go) | `TestDrainBeforeStop`, `TestFailClosedAdmission` |
| PROC-04 | Match late events to the correct instance or load attempt. Never release replacement slots. | [Event handlers](../internal/scheduler/loop.go) | `TestLateStepDoneAfterInstanceReload`, `TestShutdownStopsLateLoadResult` |
| JOB-01 | Finish each accepted job once, including failure and bounded shutdown. | [Handle](../internal/scheduler/handle.go) | `TestStepErrorFailsJob`, `TestShutdownFailsQueuedAndStopsInstances` |
| JOB-02 | Return each delivered grant exactly once. Cancellation can race with a buffered grant. | [Proxy](../internal/api/proxy.go) | `TestCancelRaceDoesNotLeakSlots`, `TestEmbeddingFailureCancelsSibling` |
| JOB-03 | Recheck cancellation and queue deadlines before dispatch so expired work cannot use a slot. | [Planner](../internal/scheduler/plan.go) | `TestDispatchBoundary`, `TestCancelQueuedAndRunning` |
| JOB-04 | Bound job count, buffered request bytes, embedding items and steps. Reject impossible fits. | [API](../internal/api/server.go), [scheduler](../internal/scheduler/scheduler.go) | `TestAccessAndCapacityBeforeParsing`, `TestBoundedInputs`, `TestQueueCapacityAndImpossibleFamily` |

## HTTP and ownership

| ID | Rule and failure prevented | Owner | Regression or review |
| --- | --- | --- | --- |
| API-01 | Authenticate before parsing untrusted bodies or allocating inference work. | [HTTP handlers](../internal/api/server.go) | `TestAccessAndCapacityBeforeParsing` |
| API-02 | Never replay an ambiguous POST. Validate embedding counts and indices before assembly. | [Proxy](../internal/api/proxy.go) | `TestSingleAttemptAndEmbeddingIntegrity` |
| API-03 | Sanitize errors, including HTTP 200 error envelopes, to keep runtime details private. | [Proxy](../internal/api/proxy.go) | `TestUpstreamErrorSanitized`, `TestMalformedRuntimeSuccess` |
| API-04 | Require a valid stream and a terminal marker. EOF alone cannot establish completion. | [Relay](../internal/api/proxy.go) | `TestStreamUsageAcrossReads`, `TestMalformedRuntimeSuccess` |
| SEC-01 | Bind both surfaces to loopback, separate routes and reject hostile Host and Origin headers. | [Configuration](../internal/config/config.go), [browser checks](../internal/api/security.go) | `TestUnsafeConfiguration`, `TestRejectRebindingHostOnEveryEndpoint`, `make smoke` |
| SEC-02 | Keep credentials, identifying data, state and logs private. Ignore rules cannot protect an explicitly staged file. | [Ignore rules](../.gitignore) | Inspect the entire staged diff and file list. |
| ARCH-01 | One event loop owns policy state. Workers return events to avoid competing writers. | [Run](../internal/scheduler/scheduler.go) | Review mutation sites and run `make race`. |
| ARCH-02 | Only one authority grants GPU use. A state lock cannot exclude outside processes. | [Operating contract](../README.md) | Verify exclusive allocation and handoff on hardware before shared use. |

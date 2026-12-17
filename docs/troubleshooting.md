# Reading scheduler symptoms

Start with `make doctor` for development problems. For a daemon you are authorized to inspect, use `vramancer status --json --addr 127.0.0.1:8081` with the intended admin listener. Never assume a running local service is disposable. A failed query leaves the state unknown. In `--json --watch` mode, a failed read exits with an error on stderr so stdout stays machine-readable.

## Read a snapshot

- Check `healthy`, `mode`, `gpu.ownership` and `gpu.fresh`. Compare `now` with `gpu.snapshot_at` only if a sample exists. Treat missing or stale measurements as unknown. A fresh sample cannot establish an external lease.
- Compare `gpu.budget_mb` with `gpu.committed_mb`, then inspect `gpu.external_mb` and `resident[].vram_mb`. `gpu.reserved_mb` is the loading portion already included in commitments. Compare each charge with `estimate_mb`, the optional saved `peak_mb` and the latest matching PID sample in `gpu.processes`. `gpu.available_mb` is clamped at zero.
- Group `queued` by `class` and inspect `waited_ms` and `waiting_for`. Partially dispatched jobs appear in `running`. Compare `dispatched` and `completed` with `resident[].busy_slots`. Treat null lists as empty.
- Check `pending_loads` for missing pins and automatic loads. Compare `need_mb` including cold margin with `capacity_mb` after other pins. Both appear after the first valid sample. A `model_too_large` result cannot be resolved by waiting for external use to fall.
- Check `disabled_models` and `recent_events`. The event buffer rolls over. `gpu.oom_cooldown_until` is present during the cold-start hold, even when another health problem takes precedence.

State can include local process names, identifiers and addresses. Keep raw JSON and logs private. Share only sanitized symptoms and aggregates.

## Symptom guide

| Symptom | Read-only investigation | Regression or fixture |
| --- | --- | --- |
| Queued despite free memory | Compare the [planner](../internal/scheduler/plan.go) budget, cold margin, peaks, external use and protected models. | `TestExternalDuringColdLoad` |
| Repeated reloads | Look for thrash, crash or eviction events and changes in [launch identity](../internal/model/spec.go). | `TestAdmissionInvalidatesStaleProfile` |
| Model disabled | Check the failure sequence and [breaker](../internal/scheduler/loop.go) before considering any admin action. | `TestCircuitBreaker` |
| Cold starts paused | Compare the cooldown deadline with snapshot time and [OOM handling](../internal/scheduler/pressure.go). | `TestOOMTargetsReporter` |
| Startup lock or orphan refusal | Check for an existing daemon and review [identity checks](../internal/runtime/llamacpp/orphans.go). Never delete the registry or kill by PID alone. | `TestStateAndOrphanIdentity` |
| Quarantined process | Verify exit through the supervisor. Keep reservations held while ownership is uncertain. | `TestQuarantineKeepsColdReservation` |
| Interrupted stream | Inspect [relay validation](../internal/api/proxy.go), cancellation and the terminal marker. Do not replay a POST automatically. | `TestMalformedRuntimeSuccess` |
| Embeddings fail | Check input count, chunk size, response cardinality and duplicate indices. | `TestSingleAttemptAndEmbeddingIntegrity` |
| Degraded dashboard | Check [sample freshness](../internal/scheduler/telemetry.go), attribution, reconciliation and shutdown state. | `TestFailClosedAdmission` |
| Supervisor tests skipped | Check Python and procfs with `make doctor`. Rerun the [focused command](development.md) with `-v`. | `TestLoadHealthStop` |

## Changes that require separate authorization

A diagnosis does not authorize resetting a breaker, unloading a model, stopping processes, replacing files, starting services or acquiring the GPU. See the [operator guide](../README.md) for installation and rollback and the [roadmap](../ROADMAP.md) for outstanding qualification.

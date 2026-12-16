# VRAMancer maintenance roadmap

One operator, one NVIDIA GPU and a native Linux service. Keep the default development path runnable on a CPU-only machine.

## In place

- Bounded priority queues, serialized cold starts and GPU accounting.
- Supervised llama.cpp processes with state locking and exit reconciliation.
- Authenticated inference, local administration, dashboard and JSON status.
- [Agent guide](AGENTS.md), CPU simulation and [local validation](docs/development.md).

## Remaining qualification

These checks require an explicitly authorized hardware window. They are independent of repository validation.

- Verify UUID selection, per-PID accounting and actual load and inference peaks with the intended llama.cpp build, GGUF files, context and concurrency.
- Exercise sustained pressure, cancellation, eviction, crash recovery and clean restart under the installed systemd unit.
- Before any shared use, verify the external allocator's acquisition, renewal, revocation and release contract. The daemon has no automatic lease integration. Keep the GPU exclusively allocated through verified child exit.

Simulation cannot establish hardware fit, physical isolation or service readiness. A sampled peak can miss a short allocation.

## Maintenance policy

Use the current task for active work and Git for history. Change this page only when direction, capabilities or qualification status change. Avoid hosted CI, distributed scheduling, database services, multi-user administration and automatic deployment.

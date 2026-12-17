# VRAMancer

VRAMancer schedules local inference for one homelab operator running several trusted applications on a Linux host with one NVIDIA GPU. It runs your existing llama.cpp server binary against local GGUF files, keeps useful models resident and gives interactive requests priority over background work.

One Go binary contains the HTTP proxy, scheduler, process supervisor, dashboard and Prometheus endpoint. Queues live in memory and disappear on restart. There is no database, model downloader, frontend build or hosted release pipeline.

See the [Mermaid architecture and lifecycle diagrams](docs/architecture.md) for how a request runs. For maintenance, start with the [agent guide](AGENTS.md) and [roadmap](ROADMAP.md).

## Build and try it without a GPU

Use Linux amd64, Git, Make and Go (module minimum 1.26.12, preferred toolchain 1.27.5). Local validation uses Python 3.9+ with pidfd support for development checks and a Python child-process fixture. Race tests also need a C compiler.

```sh
git clone --branch mikoshi https://github.com/redxzeta/VRAMancer.git
cd VRAMancer
make build
bin/vramancer version
bin/vramancer check --config examples/simulation.yaml
```

The [simulation](examples/simulation.yaml) provides a 24 GiB virtual GPU, two chat models and a pinned embedder. It returns synthetic responses. Run the following in one shell, leaving the process in the background for the API examples.

```sh
export VRAMANCER_API_KEY="$(openssl rand -hex 32)"
state="$(mktemp -d)"
bin/vramancer serve --config examples/simulation.yaml --state-dir "$state" &
demo_pid=$!
```

Once the listeners are ready, open the [local dashboard](http://127.0.0.1:8081/admin/ui) or run `bin/vramancer status --watch`. The dashboard shows telemetry age, memory charges, processes, model slots, active requests, queue age and recent events.

## OpenAI-compatible API

Point clients at `http://127.0.0.1:8080/v1` with the same bearer key. The API accepts `GET /v1/models` and JSON POSTs to `/v1/chat/completions`, `/v1/completions` and `/v1/embeddings`. Model capabilities and supported request options depend on the runtime.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $VRAMANCER_API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'X-VRAMancer-Class: interactive' \
  -H 'X-VRAMancer-Max-Wait-Ms: 30000' \
  -d '{"model":"chat","messages":[{"role":"user","content":"Hello"}],"stream":true}'

curl http://127.0.0.1:8080/v1/embeddings \
  -H "Authorization: Bearer $VRAMANCER_API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'X-VRAMancer-Class: background' \
  -d '{"model":"embed","input":["one","two"]}'
```

To stop the demo in the same shell, run `kill -TERM "$demo_pid" && wait "$demo_pid"` and `unset VRAMANCER_API_KEY`.

Use `GET /v1/models` to discover IDs, aliases and families. A direct ID or alias selects that exact model. Only a family accepts `X-VRAMancer-Quality` (`preferred`, `balanced` or `compact`, the default minimum). Image and audio inputs require the corresponding chat capabilities.

Local agents can read [scheduler state](docs/troubleshooting.md) at `GET /admin/state`. Match `X-VRAMancer-Job-Id` to `queued` or `running` when headers arrive. Buffered calls usually return headers only at completion. Queued streams emit comments, then report the selected model and queue time in headers or a comment.

### Priorities and limits

- **Interactive** is the default for chat and short foreground work. **Background** suits indexing. **Batch** normally waits behind background work. The scheduler lets overdue lower-priority work make progress in small steps when slots and memory permit. Running generations drain before eviction.
- Set the class by header, the JSON field `"vramancer":{"class":"batch"}` or a model suffix such as `chat@batch`, in that order of precedence. The default and maximum queue wait is 10 minutes. Zero selects the default. Between chunks the limit applies to waiting without progress. Disconnecting cancels queued and active work.
- The service allows 64 concurrent inference requests, 32 MiB per request and 64 MiB of admitted request bodies in total. Unknown lengths reserve 32 MiB. These are wire sizes. Decoded data, responses and runtime processes use additional memory.
- Embeddings allow 1,024 top-level input elements and 64 chunks, normally 32 items each. Flat token arrays stay together. The proxy checks response count and indices before returning results in input order. Buffered responses are limited to 16 MiB, divided across embedding chunks.
- Overload returns HTTP 429. For 503 responses inspect `error.code`. A `queue_timeout` is temporary. A `model_too_large` needs a smaller footprint or more capacity. A `model_disabled` needs operator attention. The proxy makes one upstream POST attempt per step. Verify the outcome before retrying a disconnected request.
- Streams use llama.cpp’s single-line server-sent events (up to 1 MiB per line). A missing `[DONE]` marker or a runtime error produces a sanitized failure. Queued streams start sending comments after five seconds. Once headers are committed, queue failures are reported in the stream. Active streams have no overall time limit. Runtime headers and idle reads have a five-minute limit and writes have a 30-second deadline.

## Configure NVIDIA inference

Use a modern Linux kernel with pidfds and readable procfs, working NVIDIA drivers, `nvidia-smi` on PATH with per-process memory reporting, an existing CUDA build of `llama-server` and trusted single-file GGUF models. The build must support the generated flags, including `--no-webui` and `--no-mmproj-auto` when no projector is configured.

Copy [config.example.yaml](config.example.yaml) and replace the example paths with absolute paths to existing files. For a 24 GiB GPU, try two on-demand chat models and a small pinned embedder. Remove unused entries.

```yaml
gpu: {device: "nvidia:0", headroom_mb: 1536, poll_interval: 1s}
runtimes:
  llamacpp:
    binary: /opt/llama.cpp/llama-server
    port_range: [41000, 41015]
models:
  chat:
    runtime: llamacpp
    path: /srv/models/chat.gguf
    capabilities: [chat, completion]
    ctx: 8192
    parallel: 2
  alternate:
    runtime: llamacpp
    path: /srv/models/alternate.gguf
    capabilities: [chat]
    ctx: 4096
  embed:
    runtime: llamacpp
    path: /srv/models/embed.gguf
    capabilities: [embedding]
    pinned: true
```

With 24,576 MiB total, 1,536 MiB headroom and a 600 MiB embedder, a single chat model has at most 20,904 MiB for its estimate or recorded peak during a cold start. This allows for the second 1,536 MiB startup margin. External usage lowers that ceiling. Check your files with `models --explain` and measure actual fit before relying on this example.

The number in `nvidia:0` is an `nvidia-smi` index. VRAMancer resolves it to one full GPU UUID at startup and uses that UUID for monitoring, CUDA visibility and profile selection. Recheck the index after hardware changes or a reboot.

`ctx` is the total context pool shared across `parallel` slots. Use a dedicated model with `capabilities: [embedding]` for embeddings. Set `preload: true` to warm a model on startup or `pinned: true` to also protect it from normal eviction. Runtime `default_args` precede model `args`. Specify each option once across both lists, including short and long spellings. Choose either all CPU experts or a count. Only supported controls for GPU layers, CPU experts, KV types, flash attention, threads, Jinja and mmap are accepted. The daemon controls binding, model paths and slot counts.

| Command | Purpose |
| --- | --- |
| `vramancer check --config config.yaml` | Validate settings, files, estimates, GPU telemetry and pinned capacity |
| `vramancer models --config config.yaml --explain` | Inspect model IDs, capabilities, estimated VRAM and offload assumptions |
| `vramancer serve --config config.yaml --state-dir DIR` | Run in the foreground with an exclusive state directory |
| `vramancer status --json` or `vramancer status --watch` | Read the admin listener, configurable with `--addr` or `VRAMANCER_ADDR` |
| `vramancer version` | Print the build identifier |

Without explicit paths the CLI uses `VRAMANCER_CONFIG` or `$XDG_CONFIG_HOME/vramancer/config.yaml`, and `$XDG_STATE_HOME/vramancer` for state. The XDG defaults are `~/.config` and `~/.local/state`.

## Scheduling and ownership

One event loop owns queues, slots, port reservations and VRAM accounting. Workers poll the GPU, start and stop children, and proxy HTTP. A cold start reserves the larger of the startup estimate and the recorded per-process peak, plus a temporary margin equal to `headroom_mb`. The device budget also subtracts headroom from the smaller of device capacity and optional `vram_limit_mb`.

Cold starts run one at a time. The scheduler charges unattributed usage as external and waits for reconciliation after a load or exit. A failed poll or a sample older than two poll intervals (minimum one second) blocks new grants. Missing per-PID attribution for a real child also blocks admission. Each profile includes launch settings, file metadata, runtime and device identity. Restart after replacing files. Estimates and sampled peaks can miss short-lived allocations.

**Run only during an exclusive GPU allocation.** The daemon locks its own state directory. It cannot reserve memory against another program. If an external coordinator manages the GPU, keep it as the sole authority. Obtain its allocation before starting VRAMancer and hold it until shutdown and verified child exit. There is no automatic lease, renewal, revocation or handoff integration. Avoid overlapping other inference servers or training jobs.

### Security and administration

Both listeners require literal loopback addresses. Set `VRAMANCER_API_KEY` to a random token of at least 24 characters without whitespace. The inference listener requires it on every route. The admin listener and individual llama.cpp ports trust local processes. Use a trusted single-operator host. Never forward those ports. If remote clients need access, use an authenticated TLS gateway restricted to the inference routes, preserve bearer authentication and rewrite Host to the loopback address.

The admin listener defaults to `127.0.0.1:8081`. It serves `/health`, `/admin/state`, `/admin/ui` and `/metrics`. POST to `/admin/models/{id}/load`, `/unload` or `/enable` under the same model prefix. Load acceptance is asynchronous. An accepted eviction keeps the load pending through child exit and GPU reconciliation. Check `pending_loads`, `resident` and `recent_events` for the outcome. Health returns 503 until all pinned models are ready. Keep process lists, logs, credentials and state files private.

## Install with systemd

These first-install commands stage files only. Use a dedicated service account with access to the existing GPU devices, runtime, libraries and models. The [unit](deploy/vramancer.service) hides home directories and restricts networking to localhost. Choose files accessible under those restrictions.

```sh
sudo useradd --system --user-group --home-dir /var/lib/vramancer --shell /usr/sbin/nologin vramancer
sudo install -m 0755 bin/vramancer /usr/local/bin/vramancer
sudo install -d -m 0750 -g vramancer /etc/vramancer
sudo install -m 0640 -g vramancer config.example.yaml /etc/vramancer/config.yaml
sudoedit /etc/vramancer/config.yaml
sudo install -m 0600 /dev/null /etc/vramancer/credentials
sudoedit /etc/vramancer/credentials
sudo install -m 0644 deploy/vramancer.service /etc/systemd/system/vramancer.service
sudo -u vramancer /usr/local/bin/vramancer check --config /etc/vramancer/config.yaml
```

Put one assignment in the root-only credentials file, `VRAMANCER_API_KEY=<random-secret>`, replacing the placeholder with a freshly generated value. Keep the key in a private credential store for clients. Systemd creates `/var/lib/vramancer` at startup.

**Activation is separate.** During an authorized exclusive test window, run `sudo systemctl daemon-reload` and `sudo systemctl start vramancer`. Check `vramancer status` and the journal. Before relying on the service, verify GPU index mapping, per-PID accounting, actual cold and sustained peaks at the intended context and concurrency, cancellation, eviction, restart and clean shutdown on the target hardware. Confirm the external owner's handoff and failure behavior before any shared use. Simulation cannot establish these properties.

### Switching to training

1. Pause clients and let long requests finish. Stop the unit with `sudo systemctl stop vramancer` or send SIGTERM to your foreground daemon. Shutdown rejects new work, cancels loads and fails queued work, including unfinished batches with steps still queued. Active steps and child cleanup share a 30-second budget.
2. Check `systemctl show vramancer -p ActiveState -p Result`, the journal, the service cgroup and `nvidia-smi`. Require a clean stop, no remaining managed children and released GPU memory. A timeout, unknown process or unverified exit blocks handoff. Never kill an unrelated process.
3. Follow any external allocator’s handoff rules. After training exits and exclusive access is restored, start VRAMancer again, check health and resume clients. Queued requests do not survive a restart.

### Troubleshooting and rollback

- **Degraded health or stalled queue** — Inspect telemetry age, external use, reservations and quarantine in the dashboard. Check driver visibility as the service user. Reduce context, concurrency or model size if capacity is insufficient.
- **Repeated load failures** — Inspect private child logs under the state directory. Each model log is replaced on launch and capped at 4 MiB. Detected OOMs pause cold starts for 30 seconds. Three failures in five minutes disable the model. Correct the cause before enabling it again.
- **State lock or unresolved child** — Check the existing daemon and service cgroup. Unverified exits retain reservations. Startup refuses to signal recorded processes whose identity cannot be confirmed. Never delete the registry or signal a PID based on its number alone.
- **Upgrade and rollback** — Save the prior binary, unit and configuration privately. Stop the service, verify child exits and back up the quiescent state directory before replacing files. To roll back, stop and verify again, restore the matching files and state, reload systemd and repeat validation before starting. Never restore a live child registry over running processes.

## Local maintenance

Use `make context` for a local checkout summary and `make help` for available commands. `make verify` checks prerequisites, documentation references, vet, uncached tests and focused race tests, then builds the binary and runs an isolated simulation twice. It requires no model files or GPU. `make bench` measures planning and queue costs separately.

See [development recipes](docs/development.md), [safety invariants](docs/invariants.md) and the [JSON troubleshooting guide](docs/troubleshooting.md). Run `make notices` after changing dependencies. Review runtime and dependency changes deliberately. Releases and upstream synchronization are manual.

This fork changes the module, executable, service, configuration and state locations, environment variables, API headers, metrics prefix and authentication requirements. Start with the new example and a fresh state directory. The standalone bench and profile commands were removed. The scheduler learns profiles during managed operation.

Derived from [GridCore](https://github.com/w512/GridCore). Distributed under the [MIT license](LICENSE). Preserve the license and [third-party notices](THIRD_PARTY_NOTICES) when redistributing the binary.

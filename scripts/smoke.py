"""Exercise a disposable CPU-only daemon with the built binary."""
import http.client
import json
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import tempfile
import time


BINARY = Path("bin/vramancer").resolve()


def require(condition, step):
    if not condition:
        raise RuntimeError(step)


def fixture(root):
    # Generate the entire fixture so neither local config nor a modified
    # example can select a hardware backend. JSON is a subset of YAML.
    with socket.socket() as public, socket.socket() as local:
        for sock in public, local:
            sock.bind(("127.0.0.1", 0))
        api, admin = [f"127.0.0.1:{s.getsockname()[1]}" for s in (public, local)]
    start = 20000 + secrets.randbelow(10000)
    models = {}
    for name, mb in (("chat", 14000), ("alternate", 10000), ("embed", 600)):
        embed = name == "embed"
        models[name] = dict(runtime="sim", capabilities=["embedding" if embed else "chat"],
                            simulated_vram_mb=mb, simulated_load_time="15ms", pinned=embed)
    config = dict(server=dict(listen=api, admin_listen=admin),
                  gpu=dict(device="simulation", simulated_total_mb=24576,
                           headroom_mb=1536, poll_interval="50ms"),
                  runtimes=dict(sim=dict(type="simulation", port_range=[start, start + 15],
                                         simulated_request_delay="20ms")),
                  models=models, policy=dict(embedding_chunk_size=32, default_class="interactive"))
    path = root / "simulation.yaml"
    path.write_text(json.dumps(config))
    return [BINARY, "serve", "--config", path, "--state-dir", root], api, admin


def exercise(root, run):
    cmd, api, admin = fixture(root)
    key = secrets.token_hex(32)
    env = {"VRAMANCER_API_KEY": key}

    def request(addr, path, body=None, status=200, auth=False):
        require(child.poll() is None, "simulator exited unexpectedly")
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = "Bearer " + key
        # No environment proxies, redirects or retries.
        conn = http.client.HTTPConnection(addr, timeout=5)
        try:
            data = None if body is None else json.dumps(body)
            conn.request("GET" if data is None else "POST", path, data, headers)
            response = conn.getresponse()
            require(response.status == status, f"{path} returned {response.status}, expected {status}")
            payload = response.read((4 << 20) + 1)
            require(len(payload) <= 4 << 20, f"{path} reply exceeds 4 MiB")
            return payload
        finally:
            conn.close()

    log = root / "startup.log"
    with log.open("wb") as output:
        child = subprocess.Popen(cmd, env=env, stderr=output)
    try:
        # Socket timeouts bound inactivity. Also stop a peer that keeps
        # sending a trickle of bytes without finishing its response.
        signal.alarm(30)
        # Wait for this process to bind both sockets before sending any request.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            require(child.poll() is None, "startup failed before readiness")
            if b"VRAMancer listening" in log.read_bytes():
                state = json.loads(request(admin, "/admin/state"))
                if state["healthy"] and state["gpu"]["ownership"] == "simulation":
                    break
            time.sleep(0.03)
        else:
            raise RuntimeError("simulation readiness timed out")

        other = subprocess.run(cmd, env=env, capture_output=True, timeout=3)
        require(other.returncode and b"lock state" in other.stderr, "state lock")
        request(api, "/v1/models", status=401)
        request(api, "/admin/state", status=404, auth=True)
        request(admin, "/v1/models", status=404)
        require(b"VRAMancer" in request(admin, "/admin/ui"), "dashboard")
        require(b"vramancer_" in request(admin, "/metrics"), "metrics")
        listed = json.loads(request(api, "/v1/models", auth=True))
        require({m["id"] for m in listed["data"]} == {"chat", "alternate", "embed"}, "model list")

        chat = {"model": "chat", "messages": [{"role": "user", "content": "test"}]}
        path = "/v1/chat/completions"
        require(json.loads(request(api, path, chat, auth=True))["choices"], "chat")
        stream = request(api, path, dict(chat, stream=True), auth=True)
        require(stream.count(b"[DONE]") == 1 and b'"choices"' in stream and b'"error"' not in stream, "stream")
        embeddings = request(api, "/v1/embeddings", {"model": "embed", "input": ["x"] * 65}, auth=True)
        require([v["index"] for v in json.loads(embeddings)["data"]] == list(range(65)), "embeddings")
        alternate = request(api, path, dict(chat, model="alternate"), auth=True)
        require(json.loads(alternate)["model"] == "alternate", "model switch")
        raw = subprocess.check_output([BINARY, "status", "--addr", admin, "--json"], env={}, timeout=5)
        state = json.loads(raw)
        require({m["id"] for m in state["resident"]} == {"alternate", "embed"}, "eviction")
        require(any(e["kind"] == "unloaded" and e["subject"] == "chat"
                    for e in state["recent_events"]), "missing unload")
    finally:
        signal.alarm(0)
        child.terminate()
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=3)
            raise RuntimeError("graceful shutdown timed out") from None
    require(child.returncode == 0, "unclean shutdown")
    profiles = json.loads((root / "profiles.json").read_text())
    require(len(profiles) == 3 and all(p["samples"] == run and p["vram_mb"] > 0 for p in profiles),
            "profile persistence across restart")


def interrupted(signum, frame):
    if signum == signal.SIGALRM:
        raise TimeoutError("simulation exceeded 30 seconds")
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGALRM, interrupted)
    with tempfile.TemporaryDirectory(prefix="vramancer-smoke-") as temp:
        for run in (1, 2):
            exercise(Path(temp), run)
            print(f"Simulation {run}/2 passed with clean shutdown")

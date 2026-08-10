#!/usr/bin/env python3
import json
import pathlib
import sys
import time
import urllib.request

port = int(sys.argv[1])
out = pathlib.Path(sys.argv[2])
profile = sys.argv[3] if len(sys.argv) > 3 else "compare"
out.mkdir(parents=True, exist_ok=True)
base = (
    "Explain CPU memory bandwidth, PCIe latency, GPU VRAM capacity, and expert "
    "routing locality in an MoE inference server. Separate prompt prefill from "
    "autoregressive decode and include measurement pitfalls. "
)
if profile == "scan":
    runs = [1]
    sections = 5
elif profile == "compare":
    runs = [1, 2, 3]
    sections = 8
else:
    raise RuntimeError(f"unknown validation profile: {profile}")

summary = []
for run in runs:
    prompt = f"Validation pass {run}.\n" + "\n".join(
        f"Section {section}: {base}" for section in range(1, sections + 1))
    body = {
        "prompt": prompt,
        "n_predict": 64,
        "temperature": 0,
        "seed": 42 + run,
        "cache_prompt": False,
        "return_tokens": True,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read())
    wall = time.monotonic() - started
    content = result.get("content", "")
    predicted = result.get("tokens_predicted", 0)
    timings = result.get("timings") or {}
    tokens = result.get("tokens")
    if (predicted != 64 or timings.get("predicted_n") != 64 or
            not isinstance(tokens, list) or len(tokens) != 64 or
            not all(isinstance(token, int) for token in tokens) or
            len(content.strip()) < 128 or "\x00" in content):
        raise RuntimeError(
            f"request {run} returned incomplete or corrupt decode output")
    (out / f"response-{run}.json").write_text(json.dumps(result, indent=2) + "\n")
    summary.append({
        "request": run,
        "profile": profile,
        "wall_seconds": wall,
        "tokens_evaluated": result.get("tokens_evaluated"),
        "tokens_predicted": predicted,
        "tokens": tokens,
        "content_utf8_hex": content.encode("utf-8").hex(),
        "timings": result.get("timings"),
    })
(out / "request-summary.json").write_text(json.dumps(summary, indent=2) + "\n")

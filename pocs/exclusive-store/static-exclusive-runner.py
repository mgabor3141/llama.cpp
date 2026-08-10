#!/usr/bin/env python3
import json
import pathlib
import sys
import time
import urllib.request

port = int(sys.argv[1])
out = pathlib.Path(sys.argv[2])
selected = sys.argv[3] if len(sys.argv) > 3 else "all"
out.mkdir(parents=True, exist_ok=True)
requests = [
    ("warm-1", "Hi", 24, 4101),
    ("warm-2", "Describe a quiet forest.", 24, 4102),
    ("warm-3", "Write about ocean weather.", 24, 4103),
    ("warm-4", "Explain a simple compiler.", 24, 4104),
    ("baseline", "Compare RAM and VRAM.", 16, 4105),
    ("post-release", "Compare RAM and VRAM.", 16, 4105),
]
if selected == "warm":
    requests = [request for request in requests if request[0].startswith("warm-")]
elif selected in ("baseline", "post-release"):
    requests = [request for request in requests if request[0] == selected]
elif selected != "all":
    raise RuntimeError(f"unknown request profile: {selected}")

summary = []
for name, prompt, n_predict, seed in requests:
    body = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0,
        "seed": seed,
        "cache_prompt": False,
        "return_tokens": True,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=360) as response:
        result = json.loads(response.read())
    wall = time.monotonic() - started
    tokens = result.get("tokens")
    content = result.get("content", "")
    timings = result.get("timings") or {}
    if (result.get("tokens_predicted") != n_predict or
            timings.get("predicted_n") != n_predict or
            not isinstance(tokens, list) or len(tokens) != n_predict or
            "\x00" in content):
        raise RuntimeError(f"{name} response is incomplete")
    (out / f"response-{name}.json").write_text(
        json.dumps(result, indent=2) + "\n")
    summary.append({
        "name": name,
        "wall_seconds": wall,
        "tokens_evaluated": result.get("tokens_evaluated"),
        "tokens_predicted": result.get("tokens_predicted"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_per_second": timings.get("predicted_per_second"),
    })
(out / f"summary-{selected}.json").write_text(
    json.dumps(summary, indent=2) + "\n")

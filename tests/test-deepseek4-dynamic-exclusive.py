#!/usr/bin/env python3
"""Target-only DeepSeek V4 Flash dynamic-exclusive qualification.

Runs identical 4-GPU placement with cache off and dynamic-exclusive enabled.
The caller must place this harness in a no-swap cgroup (the companion shell
wrapper does so). DSpark is intentionally unsupported in this stage.
"""
import argparse, hashlib, json, math, os, pathlib, re, signal, subprocess, threading, time, urllib.request

MIB = 1 << 20
OVERRIDES = (
    r"token_embd\.weight=CUDA1,"
    r"blk\.(30|34|38|42)\.ffn_(gate|up|down)_exps\.weight=CUDA0,"
    r"blk\.(31|35|39)\.ffn_(gate|up|down)_exps\.weight=CUDA1,"
    r"blk\.(32|36|40)\.ffn_(gate|up|down)_exps\.weight=CUDA2,"
    r"blk\.(33|37|41)\.ffn_(gate|up|down)_exps\.weight=CUDA3")


def request(port, path, body=None, timeout=1800):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        payload = response.read()
        return json.loads(payload) if payload else {}


def status(pid):
    result = {}
    for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmSwap:")):
            key, value, _ = line.split()
            result[key[:-1]] = int(value) * 1024
    fields = pathlib.Path(f"/proc/{pid}/stat").read_text().split()
    result["majflt"] = int(fields[11])
    try:
        io_lines = pathlib.Path(f"/proc/{pid}/io").read_text().splitlines()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        io_lines = []
    for line in io_lines:
        if line.startswith("read_bytes:"):
            result["read_bytes"] = int(line.split()[1])
    try:
        rollup = pathlib.Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines()
        result["AnonHugePages"] = next(
            int(line.split()[1]) * 1024 for line in rollup
            if line.startswith("AnonHugePages:"))
    except (FileNotFoundError, PermissionError, ProcessLookupError, StopIteration):
        pass
    return result


def wait_ready(process, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited {process.returncode}")
        try:
            health = request(port, "/health", timeout=2)
            if health:
                return
        except Exception:
            time.sleep(.25)
    raise TimeoutError("server readiness timeout")


def prompt_near(port, target):
    unit = ("Correctness-first MoE authority requires atomic colocated gate, up, and down weights; "
            "an eviction restores and checksums the previous host bundle before reuse. ")
    low, high = 1, target
    best = unit
    best_n = 0
    while low <= high:
        middle = (low + high) // 2
        candidate = unit * middle
        tokens = request(port, "/tokenize", {"content": candidate, "add_special": True})["tokens"]
        count = len(tokens)
        if count <= target:
            best, best_n, low = candidate, count, middle + 1
        else:
            high = middle - 1
    if best_n < target - 64:
        raise RuntimeError(f"could only construct {best_n} tokens for target {target}")
    return best, best_n


def top_logprobs(record):
    probabilities = record.get("completion_probabilities") or []
    if not probabilities:
        return {}
    return {int(item["id"]): float(item["logprob"])
            for item in probabilities[0].get("top_logprobs", [])}


def parse_devices(text):
    result = {}
    pattern = re.compile(
        r"CUDA(\d+) dynamic-exclusive capacity=(\d+) capacity-bytes=(\d+) "
        r"resident=(\d+) queued=(\d+) promotions=(\d+) exchanges=(\d+) "
        r"failures=(\d+) logical-bytes=(\d+) released-bytes=(\d+) residual-bytes=(\d+)")
    for match in pattern.finditer(text):
        values = [int(value) for value in match.groups()]
        result[values[0]] = dict(zip(
            ("capacity", "capacity_bytes", "resident", "queued", "promotions",
             "exchanges", "failures", "logical_bytes", "released_bytes", "residual_bytes"),
            values[1:]))
    return result


def parse_teardown(text):
    values = [tuple(map(int, match)) for match in re.findall(
        r"CUDA(\d+) dynamic-exclusive teardown-attempted=(\d+) teardown-restored=(\d+) "
        r"teardown-failures=(\d+) teardown-device-authoritative=(\d+)", text)]
    return [{"device": v[0], "attempted": v[1], "restored": v[2],
             "failures": v[3], "device_authoritative": v[4]} for v in values]


def run(args, label, dynamic, port):
    out = args.output / label
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0,1,2,3", GGML_CUDA_NO_PINNED="1",
               GGML_CUDA_MOE_CACHE_RESERVE_MB=str(args.reserve_mib),
               GGML_CUDA_MOE_EXCLUSIVE_THP_DISABLE="1")
    env.pop("GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE", None)
    if dynamic:
        env["GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_EXCLUSIVE"] = "1"
    else:
        env.pop("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_EXCLUSIVE", None)
    command = [str(args.server), "-m", str(args.model), "--host", "127.0.0.1",
        "--port", str(port), "--parallel", "1", "--load-mode", "none",
        "--moe-cache", str(args.budget_mib) if dynamic else "off",
        "--n-cpu-moe", "30", "-ot", OVERRIDES, "-ngl", "99", "--fit", "off",
        "-sm", "layer", "-ts", "1,1,1,1", "-c", "8192", "-b", "4096",
        "-ub", "4096", "--no-warmup", "--cache-ram", "0", "--metrics", "-lv", "4"]
    (out / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    samples, stop = [], threading.Event()
    with (out / "server.log").open("wb") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        def sampler():
            while not stop.wait(.05):
                try: samples.append(status(process.pid))
                except (FileNotFoundError, ProcessLookupError): return
        thread = threading.Thread(target=sampler, daemon=True); thread.start()
        try:
            wait_ready(process, port, args.load_timeout)
            prompt, prompt_tokens = prompt_near(port, args.prompt_tokens)
            readiness = status(process.pid)
            completion = request(port, "/completion", {
                "prompt": prompt, "n_predict": 16, "temperature": -1, "seed": 20260811,
                "cache_prompt": False, "return_tokens": True, "n_probs": 64})
            probes = []
            for text in ("Exclusive MoE authority means", "A checksum restore failure must",
                         "GPU bundle colocation prevents", "Post-readiness disk reads indicate"):
                probes.append(request(port, "/completion", {
                    "prompt": text, "n_predict": 1, "temperature": -1, "seed": 20260811,
                    "cache_prompt": False, "return_tokens": True, "n_probs": 64}))
            time.sleep(2)
            finished = status(process.pid)
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try: process.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
            stop.set(); thread.join()
    text = (out / "server.log").read_text(errors="replace")
    if process.returncode != 0:
        raise RuntimeError(f"{label}: server exit {process.returncode}")
    result = {"label": label, "dynamic": dynamic, "prompt_tokens": prompt_tokens,
        "completion_tokens": completion.get("tokens", []), "completion": completion,
        "probes": probes, "read_bytes_delta": (finished.get("read_bytes", 0) - readiness.get("read_bytes", 0)) if "read_bytes" in finished and "read_bytes" in readiness else None,
        "major_fault_delta": finished["majflt"] - readiness["majflt"],
        "peak_rss": max((x.get("VmRSS", 0) for x in samples), default=0),
        "steady_rss": finished.get("VmRSS", 0),
        "peak_swap": max((x.get("VmSwap", 0) for x in samples), default=0),
        "peak_anon_huge_pages": max((x.get("AnonHugePages", 0) for x in samples), default=0),
        "devices": parse_devices(text), "teardown": parse_teardown(text),
        "worker_peak": max([int(v) for v in re.findall(r"worker-peak=(\d+)", text)] or [0])}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def validate(args, off, dynamic):
    errors = []
    if not (args.prompt_tokens - 64 <= off["prompt_tokens"] <= args.prompt_tokens and
            args.prompt_tokens - 64 <= dynamic["prompt_tokens"] <= args.prompt_tokens):
        errors.append("8K prompt construction missed its bound")
    for item in (off, dynamic):
        if item["peak_swap"]: errors.append(f"{item['label']}: swap={item['peak_swap']}")
        if item["read_bytes_delta"]: errors.append(f"{item['label']}: reads={item['read_bytes_delta']}")
        if item["major_fault_delta"]: errors.append(f"{item['label']}: majflt={item['major_fault_delta']}")
    if len(dynamic["devices"]) != 4: errors.append("dynamic: missing four device summaries")
    if sum(v["exchanges"] for v in dynamic["devices"].values()) < 1000:
        errors.append("dynamic: fewer than 1000 exchanges")
    if any(v["capacity"] == 0 or v["failures"] != 0 for v in dynamic["devices"].values()):
        errors.append("dynamic: zero capacity or authority failure")
    if len(dynamic["teardown"]) != 4 or any(
            v["attempted"] != v["restored"] or v["failures"] or v["device_authoritative"]
            for v in dynamic["teardown"]):
        errors.append(f"dynamic: invalid teardown {dynamic['teardown']}")
    if dynamic["worker_peak"] < 2: errors.append("dynamic: independent workers never overlapped")
    if dynamic["steady_rss"] >= off["steady_rss"]: errors.append("dynamic: no RSS reduction")
    numerical = []
    for index, (lhs, rhs) in enumerate(zip(off["probes"], dynamic["probes"])):
        a, b = top_logprobs(lhs), top_logprobs(rhs)
        tokens = lhs.get("tokens", [])
        token = tokens[0] if tokens else None
        delta = abs(a[token] - b[token]) if token in a and token in b else math.inf
        numerical.append({"probe": index, "reference_token": token, "delta": delta,
                          "common": len(set(a) & set(b))})
        if delta > args.logprob_atol: errors.append(f"probe {index}: delta {delta}")
    report = {"revision": args.revision, "greedy_equal": off["completion_tokens"] == dynamic["completion_tokens"],
              "off_tokens": off["completion_tokens"], "dynamic_tokens": dynamic["completion_tokens"],
              "logprob": numerical, "errors": errors}
    (args.output / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    if errors: raise AssertionError("\n".join(errors))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=pathlib.Path, required=True)
    p.add_argument("--server", type=pathlib.Path, required=True)
    p.add_argument("--output", type=pathlib.Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--budget-mib", type=int, default=1024)
    p.add_argument("--reserve-mib", type=int, default=4096)
    p.add_argument("--prompt-tokens", type=int, default=8064)
    p.add_argument("--logprob-atol", type=float, default=.20)
    p.add_argument("--load-timeout", type=int, default=1800)
    p.add_argument("--port", type=int, default=18280)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if os.environ.get("DSPARK_ENABLE") or os.environ.get("GGML_CUDA_DSPARK"):
        raise RuntimeError("DSpark must remain disabled in this stage")
    off = run(args, "cache-off", False, args.port)
    dynamic = run(args, "dynamic", True, args.port + 1)
    print(json.dumps(validate(args, off, dynamic), indent=2))

if __name__ == "__main__": main()

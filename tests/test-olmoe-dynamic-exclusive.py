#!/usr/bin/env python3
"""End-to-end OLMoE dynamic-exclusive validation.

This test needs a real OLMoE Q4_K_M model and is intentionally not part of CTest.
It compares cache-off, 256 MiB, and 512 MiB runs, then validates exchange count,
resident-memory reduction, major faults, disk reads, and swap use.
"""

import argparse
import json
import os
import pathlib
import re
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request

MIB = 1024 * 1024


def proc_status(pid):
    values = {}
    for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmSwap:")):
            key, value, _ = line.split()
            values[key[:-1]] = int(value) * 1024
    stat = pathlib.Path(f"/proc/{pid}/stat").read_text().split()
    values["majflt"] = int(stat[11])
    try:
        io_lines = pathlib.Path(f"/proc/{pid}/io").read_text().splitlines()
    except PermissionError:
        io_lines = []
    for line in io_lines:
        if line.startswith("read_bytes:"):
            values["read_bytes"] = int(line.split()[1])
    return values


def disk_read_bytes():
    sectors = 0
    pattern = re.compile(r"(?:nvme\d+n\d+|sd[a-z]+|vd[a-z]+|xvd[a-z]+)$")
    for line in pathlib.Path("/proc/diskstats").read_text().splitlines():
        fields = line.split()
        if len(fields) > 5 and pattern.fullmatch(fields[2]):
            sectors += int(fields[5])
    return sectors * 512


def request_json(port, path, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read()) if response.length != 0 else {}


def wait_ready(process, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with status {process.returncode}")
        try:
            request_json(port, "/health", timeout=2)
            return
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            time.sleep(0.25)
    raise TimeoutError("server did not become ready")


def max_log_field(text, field):
    values = [int(value) for value in re.findall(rf"{re.escape(field)}(\d+)", text)]
    return max(values, default=0)


def prompts():
    topics = [
        "CPU bandwidth, PCIe latency, GPU capacity, and expert locality",
        "atomic ownership, failure recovery, checksums, and bounded staging",
        "prefill batching, decode routing, cache churn, and reproducibility",
        "resident memory, page decommit, major faults, swap, and disk traffic",
        "concurrency barriers, reader pins, generations, and invalidation",
        "capacity planning, heterogeneous quantization, LRU, and observability",
    ]
    base = (
        "Analyze this systems topic precisely. Separate prompt prefill from decode, "
        "identify confounders, and finish with a prioritized measurement checklist. "
    )
    return [base + (f"Section {i}: {topic}. " * 20) for i, topic in enumerate(topics, 1)]


def run_variant(args, label, budget, port):
    out = args.output / label
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "server.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    env["GGML_CUDA_NO_PINNED"] = "1"
    env.pop("GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE", None)
    if budget is None:
        env.pop("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_EXCLUSIVE", None)
        cache_arg = "off"
    else:
        env["GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_EXCLUSIVE"] = "1"
        cache_arg = str(budget)
    command = [
        str(args.server), "--model", str(args.model), "--host", "127.0.0.1",
        "--port", str(port), "--parallel", "1", "--load-mode", "none",
        "--moe-cache", cache_arg, "--cpu-moe", "-ngl", "99", "-c", "1024", "-b", "256",
        "-ub", "64", "--no-warmup", "-lv", "4",
    ]
    samples = []
    stop_sample = threading.Event()
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        def sample():
            while not stop_sample.wait(0.05):
                try:
                    samples.append(proc_status(process.pid))
                except (FileNotFoundError, ProcessLookupError):
                    return
        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        try:
            wait_ready(process, port, args.load_timeout)
            warmup = {
                "prompt": "Warm up deterministic OLMoE routing and CUDA kernels.",
                "n_predict": 8, "temperature": 0, "seed": 7, "cache_prompt": False,
            }
            request_json(port, "/completion", warmup)
            for index, prompt in enumerate(prompts()):
                request_json(port, "/completion", {
                    "prompt": prompt, "n_predict": 1, "temperature": 0,
                    "seed": 50 + index, "cache_prompt": False,
                })
            time.sleep(0.5)
            measured_start = proc_status(process.pid)
            disk_start = disk_read_bytes()
            responses = []
            for index, prompt in enumerate(prompts()[3:5]):
                result = request_json(port, "/completion", {
                    "prompt": prompt, "n_predict": args.n_predict,
                    "temperature": 0, "seed": 100 + index,
                    "cache_prompt": False,
                })
                responses.append({
                    "content": result.get("content"),
                    "stop_type": result.get("stop_type"),
                    "tokens_evaluated": result.get("tokens_evaluated"),
                    "tokens_predicted": result.get("tokens_predicted"),
                })
            time.sleep(1.0)
            measured_end = proc_status(process.pid)
            disk_end = disk_read_bytes()
            steady = measured_end["VmRSS"]
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            stop_sample.set()
            sampler.join()
    text = log_path.read_text(errors="replace")
    if process.returncode != 0:
        raise RuntimeError(f"{label}: server exited with status {process.returncode}")
    result = {
        "label": label,
        "budget_mib": budget,
        "responses": responses,
        "steady_rss": steady,
        "peak_rss": max((item["VmRSS"] for item in samples if "VmRSS" in item), default=steady),
        "peak_swap": max((item.get("VmSwap", 0) for item in samples), default=0),
        "major_fault_delta": measured_end["majflt"] - measured_start["majflt"],
        "read_bytes_delta": (
            measured_end["read_bytes"] - measured_start["read_bytes"]
            if "read_bytes" in measured_start and "read_bytes" in measured_end else None),
        "disk_read_bytes_delta": disk_end - disk_start,
        "exchanges": max_log_field(text, "exchanges="),
        "released_bytes": max_log_field(text, "released-bytes="),
        "resident_bundles": max_log_field(text, "resident="),
        "failures": max_log_field(text, "failures="),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def validate(results):
    off, small, large = results
    expected = off["responses"]
    errors = []
    for item in (small, large):
        if item["responses"] != expected:
            errors.append(f"{item['label']}: deterministic responses differ from cache-off")
        if item["exchanges"] < 20:
            errors.append(f"{item['label']}: only {item['exchanges']} exchanges")
        if item["failures"] != 0:
            errors.append(f"{item['label']}: {item['failures']} provider failures")
        if item["peak_swap"] != 0:
            errors.append(f"{item['label']}: used {item['peak_swap']} bytes of swap")
        if item["major_fault_delta"] != 0:
            errors.append(f"{item['label']}: {item['major_fault_delta']} major faults after warmup")
        if item["read_bytes_delta"] not in (None, 0):
            errors.append(f"{item['label']}: {item['read_bytes_delta']} process disk-read bytes after warmup")
        if item["read_bytes_delta"] is None and item["disk_read_bytes_delta"] != 0:
            errors.append(f"{item['label']}: {item['disk_read_bytes_delta']} system disk-read bytes after warmup")
        saved = off["steady_rss"] - item["steady_rss"]
        if saved <= 0:
            errors.append(f"{item['label']}: RSS did not fall below cache-off")
        if saved + 64 * MIB < item["released_bytes"] * 0.60:
            errors.append(
                f"{item['label']}: RSS saving {saved} is not proportional to "
                f"{item['released_bytes']} released bytes")
        if item["peak_rss"] > off["peak_rss"] + 256 * MIB:
            errors.append(f"{item['label']}: peak RSS is not bounded by cache-off plus 256 MiB")
    if large["released_bytes"] <= small["released_bytes"]:
        errors.append("512 MiB did not release more host memory than 256 MiB")
    if large["steady_rss"] >= small["steady_rss"]:
        errors.append("512 MiB did not use less steady host RSS than 256 MiB")
    if errors:
        raise AssertionError("\n".join(errors))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--server", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("olmoe-dynamic-results"))
    parser.add_argument("--port", type=int, default=18140)
    parser.add_argument("--n-predict", type=int, default=32)
    parser.add_argument("--load-timeout", type=int, default=180)
    parser.add_argument("--cuda-visible-devices", default="0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = [
        run_variant(args, "cache-off", None, args.port),
        run_variant(args, "dynamic-256", 256, args.port + 1),
        run_variant(args, "dynamic-512", 512, args.port + 2),
    ]
    validate(results)
    summary = {item["label"]: {key: value for key, value in item.items()
        if key != "responses"} for item in results}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

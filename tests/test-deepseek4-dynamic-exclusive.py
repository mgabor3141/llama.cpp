#!/usr/bin/env python3
"""Target-only DeepSeek V4 Flash dynamic-exclusive qualification.

Runs identical four-GPU cache-off and dynamic-exclusive placements. Each server
performs the same full-shape inference warmup before the measured I/O/fault
baseline. The caller must provide a no-swap cgroup. DSpark is intentionally out
of scope.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import shlex
import signal
import subprocess
import threading
import time
import traceback
import urllib.request

MIB = 1 << 20
# Preexisting huge pages at readiness are not attributable to measured
# inference. Qualification permits at most one 2 MiB THP after readiness.
ANON_HUGE_GROWTH_MAX = 2 * MIB
TOKEN_EMBD_OVERRIDE = r"token_embd\.weight=CUDA1,"
EXPERT_OVERRIDES = (
    r"blk\.(30|34|38|42)\.ffn_(gate|up|down)_exps\.weight=CUDA0,"
    r"blk\.(31|35|39)\.ffn_(gate|up|down)_exps\.weight=CUDA1,"
    r"blk\.(32|36|40)\.ffn_(gate|up|down)_exps\.weight=CUDA2,"
    r"blk\.(33|37|41)\.ffn_(gate|up|down)_exps\.weight=CUDA3")


def tensor_overrides(args):
    return EXPERT_OVERRIDES if args.no_token_embd_override else TOKEN_EMBD_OVERRIDE + EXPERT_OVERRIDES
LOGIT_PROMPTS = (
    "Exclusive MoE authority means",
    "A checksum restore failure must",
    "GPU bundle colocation prevents",
    "Post-warmup disk reads indicate",
)


def request(port, path, body=None, timeout=1800):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        payload = response.read()
        return json.loads(payload) if payload else {}


def proc_status(pid):
    result = {}
    for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmSwap:", "AnonHugePages:")):
            key, value, _ = line.split()
            result[key[:-1]] = int(value) * 1024
        elif line.startswith("THP_enabled:"):
            result["THP_enabled"] = int(line.split()[1])
    fields = pathlib.Path(f"/proc/{pid}/stat").read_text().split()
    result.update(minflt=int(fields[9]), majflt=int(fields[11]))
    try:
        io_lines = pathlib.Path(f"/proc/{pid}/io").read_text().splitlines()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        io_lines = []
    for line in io_lines:
        key, value = line.split(":", 1)
        result[key] = int(value.strip())
    try:
        rollup = pathlib.Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines()
        result["AnonHugePages"] = next(
            int(line.split()[1]) * 1024 for line in rollup
            if line.startswith("AnonHugePages:"))
    except (FileNotFoundError, PermissionError, ProcessLookupError, StopIteration):
        pass
    return result


def diskstats():
    values = {}
    pattern = re.compile(r"(?:nvme\d+n\d+|sd[a-z]+|vd[a-z]+|xvd[a-z]+)$")
    for line in pathlib.Path("/proc/diskstats").read_text().splitlines():
        fields = line.split()
        if len(fields) > 9 and pattern.fullmatch(fields[2]):
            values[fields[2]] = {
                "reads_completed": int(fields[3]),
                "sectors_read": int(fields[5]),
                "writes_completed": int(fields[7]),
                "sectors_written": int(fields[9]),
            }
    return values


def fd_evidence(pid):
    result = {}
    root = pathlib.Path(f"/proc/{pid}/fd")
    for entry in sorted(root.iterdir(), key=lambda item: int(item.name)):
        try:
            target = os.readlink(entry)
            info = pathlib.Path(f"/proc/{pid}/fdinfo/{entry.name}").read_text()
            result[entry.name] = {"target": target, "fdinfo": info}
        except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
            continue
    return result


def snapshot(pid, out, prefix):
    proc = pathlib.Path(f"/proc/{pid}")
    for name in ("io", "stat", "status", "maps", "smaps_rollup", "mountinfo"):
        try:
            (out / f"{prefix}-{name}.txt").write_text((proc / name).read_text())
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    try:
        (out / f"{prefix}-cmdline.bin").write_bytes((proc / "cmdline").read_bytes())
        (out / f"{prefix}-exe.txt").write_text(os.readlink(proc / "exe") + "\n")
    except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
        pass
    (out / f"{prefix}-fds.json").write_text(
        json.dumps(fd_evidence(pid), indent=2, sort_keys=True) + "\n")
    (out / f"{prefix}-diskstats.json").write_text(
        json.dumps(diskstats(), indent=2, sort_keys=True) + "\n")
    value = proc_status(pid)
    (out / f"{prefix}-process.json").write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n")
    return value


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * MIB), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_hashes(pid, out):
    exe = pathlib.Path(os.readlink(f"/proc/{pid}/exe")).resolve()
    paths = {exe}
    for line in pathlib.Path(f"/proc/{pid}/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) < 6 or not fields[5].startswith("/"):
            continue
        raw = fields[5].removesuffix(" (deleted)")
        path = pathlib.Path(raw)
        if ".so" in path.name or path.resolve() == exe:
            paths.add(path)
    records = []
    for path in sorted(paths, key=str):
        try:
            resolved = path.resolve(strict=True)
            records.append({"mapped_path": str(path), "resolved_path": str(resolved),
                            "bytes": resolved.stat().st_size,
                            "sha256": sha256(resolved)})
        except (FileNotFoundError, PermissionError, OSError):
            records.append({"mapped_path": str(path), "error": "unhashable"})
    (out / "runtime-file-hashes.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n")
    return records


def wait_ready(process, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited {process.returncode}")
        try:
            if request(port, "/health", timeout=2):
                return
        except Exception:
            time.sleep(.25)
    raise TimeoutError("server readiness timeout")


def prompt_near(port, target):
    unit = ("Correctness-first MoE authority requires atomic colocated gate, up, and down weights; "
            "an eviction restores and compares the previous host bundle before reuse. ")
    low, high = 1, target
    best, best_n = unit, 0
    while low <= high:
        middle = (low + high) // 2
        candidate = unit * middle
        count = len(request(port, "/tokenize", {
            "content": candidate, "add_special": True})["tokens"])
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


def parse_dynamic_path(text):
    result = {}
    fields = (
        "logical_chunks", "packed_waves", "gpu_rows", "gpu_rows_max",
        "transaction_reallocations", "transaction_bytes",
        "transaction_copy_bytes", "prefill_admissions", "prefill_hits",
        "prefill_exchange_skips", "prefill_exchanges", "exchange_d2h_ns",
        "exchange_h2d_ns", "exchange_checksum_ns", "dispatch_ns",
        "collect_ns", "planner_wait_ns", "pin_high_water")
    pattern = re.compile(
        r"CUDA(\d+) dynamic-path logical-chunks=(\d+) packed-waves=(\d+) "
        r"gpu-rows=(\d+) gpu-rows-max=(\d+) transaction-reallocations=(\d+) "
        r"transaction-bytes=(\d+) transaction-copy-bytes=(\d+) "
        r"prefill-admissions=(\d+) prefill-hits=(\d+) "
        r"prefill-exchange-skips=(\d+) prefill-exchanges=(\d+) "
        r"exchange-d2h-ns=(\d+) exchange-h2d-ns=(\d+) "
        r"exchange-checksum-ns=(\d+) dispatch-ns=(\d+) collect-ns=(\d+) "
        r"planner-wait-ns=(\d+) pin-high-water=(\d+)")
    for match in pattern.finditer(text):
        values = [int(value) for value in match.groups()]
        result[values[0]] = dict(zip(fields, values[1:]))
    for value in result.values():
        value["gpu_rows_per_wave"] = (value["gpu_rows"] /
            value["packed_waves"] if value["packed_waves"] else 0.0)
    return result


def parse_teardown(text):
    values = [tuple(map(int, match)) for match in re.findall(
        r"CUDA(\d+) dynamic-exclusive teardown-attempted=(\d+) teardown-restored=(\d+) "
        r"teardown-failures=(\d+) teardown-device-authoritative=(\d+)", text)]
    return [{"device": value[0], "attempted": value[1], "restored": value[2],
             "failures": value[3], "device_authoritative": value[4]}
            for value in values]


def delta(after, before, field):
    if field not in before or field not in after:
        return None
    return after[field] - before[field]


def server_command(args, port, dynamic, context=8192):
    return [str(args.server), "-m", str(args.model), "--host", "127.0.0.1",
        "--port", str(port), "--parallel", "1", "--load-mode", "none",
        "--moe-cache", str(args.budget_mib) if dynamic else "off",
        "--n-cpu-moe", "30", "-ot", tensor_overrides(args), "-ngl", "99", "--fit", "off",
        "-sm", "layer", "-ts", args.tensor_split, "-c", str(context),
        "-b", "4096", "-ub", "4096", "--no-warmup", "--cache-ram", "0",
        "--metrics", "-lv", "4"]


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
    command = server_command(args, port, dynamic)
    (out / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    (out / "command.sh").write_text(shlex.join(command) + "\n")
    (out / "environment.json").write_text(
        json.dumps(env, indent=2, sort_keys=True) + "\n")

    samples, stop = [], threading.Event()
    failure = None
    completion, probes, warmup = {}, [], {}
    readiness = warmed = finished = {}
    readiness_sample_index = 0
    prompt_tokens = 0
    with (out / "server.log").open("wb") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)

        def sampler():
            while not stop.wait(.05):
                try:
                    samples.append(proc_status(process.pid))
                except (FileNotFoundError, ProcessLookupError):
                    return

        thread = threading.Thread(target=sampler, daemon=True)
        thread.start()
        try:
            wait_ready(process, port, args.load_timeout)
            readiness = snapshot(process.pid, out, "readiness")
            readiness_sample_index = len(samples)
            prompt, prompt_tokens = prompt_near(port, args.prompt_tokens)
            # Identical full-shape first-use qualification for both arms. This
            # compiles and executes the 4096-token graph before measurement.
            warmup = request(port, "/completion", {
                "prompt": prompt, "n_predict": 1, "temperature": -1,
                "seed": 20260811, "cache_prompt": False,
                "return_tokens": True, "n_probs": 64}, args.inference_timeout)
            time.sleep(1)
            warmed = snapshot(process.pid, out, "measured-before")
            runtime_hashes(process.pid, out)
            completion = request(port, "/completion", {
                "prompt": prompt, "n_predict": 16, "temperature": -1,
                "seed": 20260811, "cache_prompt": False,
                "return_tokens": True, "n_probs": 64}, args.inference_timeout)
            for text in LOGIT_PROMPTS:
                probes.append(request(port, "/completion", {
                    "prompt": text, "n_predict": 1, "temperature": -1,
                    "seed": 20260811, "cache_prompt": False,
                    "return_tokens": True, "n_probs": 64}, args.inference_timeout))
            time.sleep(2)
            finished = snapshot(process.pid, out, "measured-after")
        except Exception as exc:
            failure = {"type": type(exc).__name__, "message": str(exc),
                       "traceback": traceback.format_exc()}
            (out / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            stop.set()
            thread.join()
    text = (out / "server.log").read_text(errors="replace")
    if failure is None and process.returncode != 0:
        failure = {"type": "ServerExit", "message": f"server exit {process.returncode}"}
    post_ready_samples = samples[readiness_sample_index:] or [readiness]
    post_ready_anon_huge_peak = max(
        (item.get("AnonHugePages", 0) for item in post_ready_samples), default=0)
    result = {
        "label": label, "dynamic": dynamic, "prompt_tokens": prompt_tokens,
        "warmup": warmup, "completion_tokens": completion.get("tokens", []),
        "completion": completion, "probes": probes,
        "first_use_read_bytes_delta": delta(warmed, readiness, "read_bytes"),
        "first_use_major_fault_delta": delta(warmed, readiness, "majflt"),
        "measured_read_bytes_delta": delta(finished, warmed, "read_bytes"),
        "measured_major_fault_delta": delta(finished, warmed, "majflt"),
        "peak_rss": max((item.get("VmRSS", 0) for item in samples), default=0),
        "steady_rss": finished.get("VmRSS", 0),
        "peak_swap": max((item.get("VmSwap", 0) for item in samples), default=0),
        "peak_anon_huge_pages": max(
            (item.get("AnonHugePages", 0) for item in samples), default=0),
        "post_readiness_anon_huge_pages_peak": post_ready_anon_huge_peak,
        "anon_huge_pages_growth_after_readiness": max(
            0, post_ready_anon_huge_peak - readiness.get("AnonHugePages", 0)),
        "readiness": readiness, "measured_before": warmed,
        "measured_after": finished, "devices": parse_devices(text),
        "dynamic_path": parse_dynamic_path(text),
        "warmup_timings": warmup.get("timings", {}),
        "measured_timings": completion.get("timings", {}),
        "teardown": parse_teardown(text),
        "worker_peak": max([int(value) for value in
            re.findall(r"worker-peak=(\d+)", text)] or [0]),
        "returncode": process.returncode, "failure": failure,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if failure is not None:
        raise RuntimeError(f"{label}: {failure['message']}")
    return result


def compare_logit_probes(off, dynamic, atol):
    details, errors = [], []
    for index, (lhs, rhs) in enumerate(zip(off["probes"], dynamic["probes"])):
        a, b = top_logprobs(lhs), top_logprobs(rhs)
        common = set(a) & set(b)
        tokens = lhs.get("tokens", [])
        token = tokens[0] if tokens else None
        reference_delta = abs(a[token] - b[token]) if token in a and token in b else math.inf
        details.append({"probe": index, "reference_token": token,
                        "candidate_token": (rhs.get("tokens") or [None])[0],
                        "reference_greedy_logprob_delta": reference_delta,
                        "common_top_tokens": len(common),
                        "max_common_logprob_delta": max(
                            (abs(a[item] - b[item]) for item in common), default=math.inf)})
        if len(common) < 8:
            errors.append(f"probe {index}: only {len(common)} common top tokens")
        if reference_delta > atol:
            errors.append(f"probe {index}: reference delta {reference_delta} > {atol}")
    return details, errors


def validate_server(args, off, dynamic):
    errors = []
    if not (args.prompt_tokens - 64 <= off["prompt_tokens"] <= args.prompt_tokens and
            args.prompt_tokens - 64 <= dynamic["prompt_tokens"] <= args.prompt_tokens):
        errors.append("8K prompt construction missed its bound")
    for item in (off, dynamic):
        if item["peak_swap"]:
            errors.append(f"{item['label']}: swap={item['peak_swap']}")
        if item["measured_read_bytes_delta"] not in (0, None):
            errors.append(f"{item['label']}: measured reads={item['measured_read_bytes_delta']}")
        if item["measured_read_bytes_delta"] is None:
            errors.append(f"{item['label']}: measured read_bytes unavailable")
        if item["measured_major_fault_delta"] != 0:
            errors.append(f"{item['label']}: measured majflt={item['measured_major_fault_delta']}")
        if item["anon_huge_pages_growth_after_readiness"] > ANON_HUGE_GROWTH_MAX:
            errors.append(
                f"{item['label']}: post-readiness AnonHugePages growth="
                f"{item['anon_huge_pages_growth_after_readiness']}")
        for point in ("readiness", "measured_before", "measured_after"):
            if item[point].get("THP_enabled") != 0:
                errors.append(f"{item['label']}: {point} THP_enabled={item[point].get('THP_enabled')}")
    if len(dynamic["devices"]) != 4:
        errors.append("dynamic: missing four device summaries")
    if any(value["capacity"] == 0 or value["failures"] != 0
           for value in dynamic["devices"].values()):
        errors.append("dynamic: zero capacity or authority failure")
    if len(dynamic["teardown"]) != 4 or any(
            value["attempted"] != value["restored"] or value["failures"] or
            value["device_authoritative"] for value in dynamic["teardown"]):
        errors.append(f"dynamic: invalid teardown {dynamic['teardown']}")
    if dynamic["worker_peak"] < 2:
        errors.append("dynamic: independent workers never overlapped")
    paths = dynamic.get("dynamic_path", {})
    if len(paths) != 4:
        errors.append("dynamic: missing four dynamic-path diagnostics")
    for device, value in paths.items():
        if value["logical_chunks"] <= 0 or value["packed_waves"] <= 0:
            errors.append(f"dynamic CUDA{device}: no planned/packed work")
        if value["gpu_rows_max"] > 64:
            errors.append(f"dynamic CUDA{device}: packed wave exceeded 64 rows")
        if not (0 < value["pin_high_water"] <= 128):
            errors.append(f"dynamic CUDA{device}: invalid pin high-water {value['pin_high_water']}")
        if value["transaction_reallocations"] > value["packed_waves"]:
            errors.append(f"dynamic CUDA{device}: excessive transaction reallocations")
        if value["transaction_copy_bytes"] > value["transaction_bytes"]:
            errors.append(f"dynamic CUDA{device}: superlinear transaction copies")
        if value["prefill_exchanges"] != 0:
            errors.append(f"dynamic CUDA{device}: prefill exchanged a resident bundle")
        if value["prefill_admissions"] <= 0 or value["prefill_hits"] <= 0:
            errors.append(f"dynamic CUDA{device}: missing prefill admission/hit phase")
        for timer in ("dispatch_ns", "collect_ns", "planner_wait_ns"):
            if value[timer] <= 0:
                errors.append(f"dynamic CUDA{device}: missing {timer} timing")
    if dynamic["steady_rss"] >= off["steady_rss"]:
        errors.append("dynamic: no RSS reduction")
    numerical, numerical_errors = compare_logit_probes(off, dynamic, args.logprob_atol)
    errors.extend(numerical_errors)
    report = {
        "revision": args.revision,
        "greedy_equal": off["completion_tokens"] == dynamic["completion_tokens"],
        "off_tokens": off["completion_tokens"],
        "dynamic_tokens": dynamic["completion_tokens"],
        "normalized_logit_tolerance": args.logprob_atol,
        "logit_differentials": numerical,
        "phase_performance": {
            item["label"]: {
                "warmup_prefill": item["warmup_timings"],
                "measured_prefill_and_decode": item["measured_timings"],
            } for item in (off, dynamic)},
        "dynamic_path": paths,
        "first_use_reported_separately": {
            item["label"]: {"read_bytes": item["first_use_read_bytes_delta"],
                            "major_faults": item["first_use_major_fault_delta"]}
            for item in (off, dynamic)},
        "errors": errors,
    }
    (args.output / "server-qualification.json").write_text(
        json.dumps(report, indent=2) + "\n")
    if errors:
        raise AssertionError("\n".join(errors))
    return report


def exclusive_env(args, dynamic):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0,1,2,3", GGML_CUDA_NO_PINNED="1",
               GGML_CUDA_MOE_CACHE_RESERVE_MB=str(args.reserve_mib),
               GGML_CUDA_MOE_EXCLUSIVE_THP_DISABLE="1")
    env.pop("GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE", None)
    if dynamic:
        env["GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_EXCLUSIVE"] = "1"
    else:
        env.pop("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_EXCLUSIVE", None)
    return env


def run_perplexity(args, label, dynamic):
    out = args.output / f"ppl-{label}"
    out.mkdir(parents=True, exist_ok=True)
    corpus = args.output / "canonical-perplexity-corpus.txt"
    if not corpus.exists():
        sections = [
            "Authority belongs to exactly one location and every transition is transactional.",
            "A restored expert is compared byte for byte before host authority is published.",
            "Warmup disk traffic is reported separately from measured inference traffic.",
            "Fair dispatch gives a waiting planner a turn before a draining worker reacquires.",
        ]
        corpus.write_text("\n\n".join((section + " ") * 96 for section in sections) + "\n")
    command = [str(args.perplexity), "--model", str(args.model), "--file", str(corpus),
        "--chunks", "3", "-c", "512", "-b", "512", "-ub", "512",
        "--load-mode", "none", "--moe-cache", str(args.budget_mib) if dynamic else "off",
        "--n-cpu-moe", "30", "-ot", tensor_overrides(args), "-ngl", "99", "--fit", "off",
        "-sm", "layer", "-ts", args.tensor_split, "-lv", "4"]
    env = exclusive_env(args, dynamic)
    (out / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    (out / "environment.json").write_text(json.dumps(env, indent=2, sort_keys=True) + "\n")
    completed = subprocess.run(command, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, timeout=args.perplexity_timeout)
    (out / "perplexity.log").write_text(completed.stdout)
    if completed.returncode != 0:
        raise RuntimeError(f"ppl-{label}: exit {completed.returncode}")
    matches = re.findall(r"(?:Final estimate: )?PPL\s*=\s*([0-9.eE+-]+)", completed.stdout)
    if not matches:
        raise RuntimeError(f"ppl-{label}: no perplexity result")
    result = {"label": label, "dynamic": dynamic, "perplexity": float(matches[-1]),
              "devices": parse_devices(completed.stdout),
              "teardown": parse_teardown(completed.stdout)}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def validate_perplexity(args, off, dynamic):
    relative = abs(dynamic["perplexity"] - off["perplexity"]) / off["perplexity"]
    errors = []
    if relative > args.perplexity_relative_tolerance:
        errors.append(f"perplexity relative delta {relative} > {args.perplexity_relative_tolerance}")
    if len(dynamic["devices"]) != 4 or any(
            value["failures"] for value in dynamic["devices"].values()):
        errors.append("perplexity dynamic authority statistics invalid")
    if len(dynamic["teardown"]) != 4 or any(
            value["attempted"] != value["restored"] or value["failures"] or
            value["device_authoritative"] for value in dynamic["teardown"]):
        errors.append(f"perplexity teardown invalid {dynamic['teardown']}")
    report = {"off": off["perplexity"], "dynamic": dynamic["perplexity"],
              "relative_delta": relative,
              "relative_tolerance": args.perplexity_relative_tolerance,
              "errors": errors}
    (args.output / "perplexity-qualification.json").write_text(
        json.dumps(report, indent=2) + "\n")
    if errors:
        raise AssertionError("\n".join(errors))
    return report


def run_long_context(args):
    label = "dynamic-context-262144"
    out = args.output / label
    out.mkdir(parents=True, exist_ok=True)
    env = exclusive_env(args, True)
    env["GGML_CUDA_MOE_CACHE_RESERVE_MB"] = str(args.long_reserve_mib)
    command = [str(args.server), "-m", str(args.model), "--host", "127.0.0.1",
        "--port", str(args.port + 2), "--parallel", "1", "--load-mode", "none",
        "--moe-cache", str(args.long_budget_mib), "--n-cpu-moe", "30",
        "-ot", tensor_overrides(args), "-ngl", "99", "--fit", "off", "-sm", "layer",
        "-ts", args.long_tensor_split, "-c", "262144", "-b", "4096",
        "-ub", "4096", "--no-warmup", "--cache-ram", "0", "--metrics", "-lv", "4"]
    (out / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    (out / "command.sh").write_text(shlex.join(command) + "\n")
    (out / "environment.json").write_text(json.dumps(env, indent=2, sort_keys=True) + "\n")
    samples, stop = [], threading.Event()
    failure = None
    points, counts = {}, {}
    result_10k, result_250k = {}, {}
    readiness_sample_index = 0
    with (out / "server.log").open("wb") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)

        def sampler():
            while not stop.wait(.05):
                try:
                    samples.append(proc_status(process.pid))
                except (FileNotFoundError, ProcessLookupError):
                    return

        thread = threading.Thread(target=sampler, daemon=True)
        thread.start()
        try:
            wait_ready(process, args.port + 2, args.long_load_timeout)
            points["readiness"] = snapshot(process.pid, out, "readiness")
            readiness_sample_index = len(samples)
            warm_prompt, counts["warmup"] = prompt_near(args.port + 2, 8064)
            prompt_10k, counts["prefill_10k"] = prompt_near(args.port + 2, 10000)
            prompt_250k, counts["prefill_250k"] = prompt_near(args.port + 2, 250000)
            request(args.port + 2, "/completion", {
                "prompt": warm_prompt, "n_predict": 1, "temperature": -1,
                "seed": 20260811, "cache_prompt": False,
                "return_tokens": True}, args.long_inference_timeout)
            time.sleep(1)
            points["before_10k"] = snapshot(process.pid, out, "before-10k")
            runtime_hashes(process.pid, out)
            result_10k = request(args.port + 2, "/completion", {
                "prompt": prompt_10k, "n_predict": 1, "temperature": -1,
                "seed": 20260811, "cache_prompt": False,
                "return_tokens": True}, args.long_inference_timeout)
            points["after_10k"] = snapshot(process.pid, out, "after-10k")
            result_250k = request(args.port + 2, "/completion", {
                "prompt": prompt_250k, "n_predict": 1, "temperature": -1,
                "seed": 20260811, "cache_prompt": False,
                "return_tokens": True}, args.long_inference_timeout)
            points["after_250k"] = snapshot(process.pid, out, "after-250k")
            (out / "responses.json").write_text(json.dumps({
                "prefill_10k": result_10k, "prefill_250k": result_250k}, indent=2) + "\n")
        except Exception as exc:
            failure = {"type": type(exc).__name__, "message": str(exc),
                       "traceback": traceback.format_exc()}
            (out / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            stop.set()
            thread.join()
    text = (out / "server.log").read_text(errors="replace")
    teardown = parse_teardown(text)
    devices = parse_devices(text)
    errors = []
    if failure:
        errors.append(failure["message"])
    required = ("before_10k", "after_10k", "after_250k")
    if all(name in points for name in required):
        for start, end, name in (("before_10k", "after_10k", "10k"),
                                 ("after_10k", "after_250k", "250k")):
            if delta(points[end], points[start], "read_bytes") != 0:
                errors.append(f"{name}: measured reads={delta(points[end], points[start], 'read_bytes')}")
            if delta(points[end], points[start], "majflt") != 0:
                errors.append(f"{name}: measured major faults={delta(points[end], points[start], 'majflt')}")
        if any(points[name].get("THP_enabled") != 0
               for name in ("readiness",) + required):
            errors.append("long context: THP opt-out absent")
    if max((item.get("VmSwap", 0) for item in samples), default=0) != 0:
        errors.append("long context: swap used")
    post_ready_samples = samples[readiness_sample_index:] or [points.get("readiness", {})]
    post_ready_anon_peak = max(
        (item.get("AnonHugePages", 0) for item in post_ready_samples), default=0)
    anon_growth = max(0, post_ready_anon_peak -
        points.get("readiness", {}).get("AnonHugePages", 0))
    if anon_growth > ANON_HUGE_GROWTH_MAX:
        errors.append(f"long context: post-readiness AnonHugePages growth={anon_growth}")
    if len(devices) != 4 or any(value["failures"] for value in devices.values()):
        errors.append("long context: invalid authority statistics")
    if len(teardown) != 4 or any(value["attempted"] != value["restored"] or
            value["failures"] or value["device_authoritative"] for value in teardown):
        errors.append(f"long context: invalid teardown {teardown}")
    report = {"context": 262144, "ubatch": 4096, "token_counts": counts,
              "cache_budget_mib": args.long_budget_mib,
              "reserve_mib": args.long_reserve_mib,
              "tensor_split": args.long_tensor_split,
              "points": points, "devices": devices, "teardown": teardown,
              "dynamic_path": parse_dynamic_path(text),
              "timings": {"prefill_10k": result_10k.get("timings", {}),
                          "prefill_250k": result_250k.get("timings", {})},
              "anon_huge_pages_growth_after_readiness": anon_growth,
              "peak_rss": max((item.get("VmRSS", 0) for item in samples), default=0),
              "peak_swap": max((item.get("VmSwap", 0) for item in samples), default=0),
              "errors": errors, "passed": not errors}
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    if errors:
        raise AssertionError("\n".join(errors))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--server", type=pathlib.Path, required=True)
    parser.add_argument("--perplexity", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--budget-mib", type=int, default=1024)
    parser.add_argument("--reserve-mib", type=int, default=4096)
    parser.add_argument("--tensor-split", default="1,1,1,1")
    parser.add_argument("--prompt-tokens", type=int, default=8064)
    parser.add_argument("--no-token-embd-override", action="store_true",
                        help="omit only token_embd.weight=CUDA1; retain expert overrides")
    parser.add_argument("--logprob-atol", type=float, default=.20)
    parser.add_argument("--perplexity-relative-tolerance", type=float, default=.02)
    parser.add_argument("--load-timeout", type=int, default=2400)
    parser.add_argument("--inference-timeout", type=int, default=3600)
    parser.add_argument("--perplexity-timeout", type=int, default=3600)
    parser.add_argument("--long-budget-mib", type=int, default=768)
    parser.add_argument("--long-reserve-mib", type=int, default=6144)
    parser.add_argument("--long-tensor-split", default="1,1,1,1")
    parser.add_argument("--long-load-timeout", type=int, default=3600)
    parser.add_argument("--long-inference-timeout", type=int, default=21600)
    parser.add_argument("--skip-long", action="store_true",
                        help="run only the 8K server and quality stages")
    parser.add_argument("--port", type=int, default=18280)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if os.environ.get("DSPARK_ENABLE") or os.environ.get("GGML_CUDA_DSPARK"):
        raise RuntimeError("DSpark must remain disabled in this stage")
    off = run(args, "cache-off", False, args.port)
    dynamic = run(args, "dynamic", True, args.port + 1)
    server_report = validate_server(args, off, dynamic)
    ppl_off = run_perplexity(args, "cache-off", False)
    ppl_dynamic = run_perplexity(args, "dynamic", True)
    ppl_report = validate_perplexity(args, ppl_off, ppl_dynamic)
    long_report = None if args.skip_long else run_long_context(args)
    report = {"revision": args.revision, "server": server_report,
              "perplexity": ppl_report, "long_context": long_report,
              "passed": True}
    (args.output / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

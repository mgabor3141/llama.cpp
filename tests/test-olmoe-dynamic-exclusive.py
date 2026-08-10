#!/usr/bin/env python3
"""End-to-end no-mmap OLMoE dynamic-exclusive validation.

This hardware test runs cache-off and two repeats of 256/512 MiB dynamic mode.
It retains greedy token IDs and reports (rather than suppresses) divergence. Hard
quality gates use fixed-prompt top-logprob tolerances and optional perplexity;
a small CPU/CUDA accumulation difference may legitimately change an argmax.
"""

import argparse
import json
import math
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


def dynamic_teardown_metrics(text):
    matches = re.findall(
        r"dynamic-exclusive teardown-attempted=(\d+) teardown-restored=(\d+) "
        r"teardown-failures=(\d+) teardown-device-authoritative=(\d+)", text)
    if not matches:
        return None
    values = [tuple(int(value) for value in match) for match in matches]
    return {
        "summaries": len(values),
        "attempted": sum(value[0] for value in values),
        "restored": sum(value[1] for value in values),
        "failures": sum(value[2] for value in values),
        "device_authoritative": sum(value[3] for value in values),
    }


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
    # Keep the hardware gate bounded while still forcing hundreds of exchanges
    # in the 256 MiB arm.
    return [base + (f"Section {i}: {topic}. " * 3) for i, topic in enumerate(topics, 1)]


def generation_prompts():
    # The second prompt is intentionally retained from the reviewer schedule:
    # it has exposed a close-logit greedy split after token 22 while all
    # authority/checksum and quality gates remained healthy.
    return [
        prompts()[3],
        ("Analyze this systems topic precisely. Separate prompt prefill from decode, "
         "identify confounders, and finish with a prioritized measurement checklist. "
         + ("Section 5: concurrency barriers, reader pins, generations, and invalidation. " * 20)),
    ]


def logit_prompts():
    return [
        "The primary invariant of an exclusive expert cache is",
        "In one sentence, PCIe transfer latency matters because",
        "A transactional output buffer prevents",
        "The safest response to lost weight authority is",
    ]


def response_record(result):
    return {
        "content": result.get("content"),
        "tokens": result.get("tokens", []),
        "completion_probabilities": result.get("completion_probabilities", []),
        "stop_type": result.get("stop_type"),
        "tokens_evaluated": result.get("tokens_evaluated"),
        "tokens_predicted": result.get("tokens_predicted"),
    }


def exclusive_env(args, budget):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    env["GGML_CUDA_NO_PINNED"] = "1"
    env.pop("GGML_CUDA_MOE_EXPERT_STORE_STATIC_EXCLUSIVE", None)
    if budget is None:
        env.pop("GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_EXCLUSIVE", None)
    else:
        env["GGML_CUDA_MOE_EXPERT_STORE_DYNAMIC_EXCLUSIVE"] = "1"
    return env


def run_variant(args, label, budget, port):
    out = args.output / label
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "server.log"
    env = exclusive_env(args, budget)
    cache_arg = "off" if budget is None else str(budget)
    command = [
        str(args.server), "--model", str(args.model), "--host", "127.0.0.1",
        "--port", str(port), "--parallel", "1", "--load-mode", "none",
        "--moe-cache", cache_arg, "--cpu-moe", "-ngl", "99", "--fit", "off",
        "-c", "1024", "-b", "256", "-ub", "64", "--no-warmup", "-lv", "4",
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
            request_json(port, "/completion", {
                "prompt": "Warm up deterministic OLMoE routing and CUDA kernels.",
                "n_predict": 8, "temperature": -1, "seed": 7,
                "cache_prompt": False, "return_tokens": True,
            })
            for index, prompt in enumerate(prompts()):
                request_json(port, "/completion", {
                    "prompt": prompt, "n_predict": 1, "temperature": -1,
                    "seed": 50 + index, "cache_prompt": False,
                    "return_tokens": True,
                })
            time.sleep(0.5)
            measured_start = proc_status(process.pid)
            disk_start = disk_read_bytes()
            responses = []
            for index, prompt in enumerate(generation_prompts()):
                result = request_json(port, "/completion", {
                    "prompt": prompt, "n_predict": args.n_predict,
                    "temperature": -1, "seed": 100 + index,
                    "cache_prompt": False, "return_tokens": True,
                    "n_probs": args.n_probs,
                })
                responses.append(response_record(result))
            probes = []
            for prompt in logit_prompts():
                probes.append(response_record(request_json(port, "/completion", {
                    "prompt": prompt, "n_predict": 1, "temperature": -1,
                    "seed": 404, "cache_prompt": False,
                    "return_tokens": True, "n_probs": args.n_probs,
                })))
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
        "command": command,
        "responses": responses,
        "logit_probes": probes,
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
        "dynamic_teardown": dynamic_teardown_metrics(text),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def top_logprobs(probe):
    probabilities = probe.get("completion_probabilities") or []
    if not probabilities:
        return {}
    values = probabilities[0].get("top_logprobs", [])
    return {int(item["id"]): float(item["logprob"]) for item in values}


def compare_logit_probes(reference, candidate, atol):
    details = []
    errors = []
    for index, (expected, actual) in enumerate(zip(
            reference["logit_probes"], candidate["logit_probes"])):
        lhs = top_logprobs(expected)
        rhs = top_logprobs(actual)
        common = sorted(set(lhs) & set(rhs))
        max_abs = max((abs(lhs[token] - rhs[token]) for token in common), default=math.inf)
        reference_tokens = expected.get("tokens", [])
        reference_token = reference_tokens[0] if reference_tokens else None
        reference_token_delta = (
            abs(lhs[reference_token] - rhs[reference_token])
            if reference_token in lhs and reference_token in rhs else math.inf)
        details.append({
            "probe": index,
            "reference_token": reference_tokens,
            "candidate_token": actual.get("tokens", []),
            "common_top_tokens": len(common),
            "max_abs_top_logprob": max_abs,
            "reference_greedy_logprob_delta": reference_token_delta,
        })
        if len(common) < min(8, max(1, len(lhs) // 4)):
            errors.append(f"probe {index}: only {len(common)} common top-logit tokens")
        # Tail ordering among the requested top-N is reported but is too
        # sensitive to accumulated CPU/CUDA rounding to be a correctness gate.
        # Gate the reference greedy token's normalized logit; a close runner-up
        # may still cross it and produce an honestly reported token divergence.
        if reference_token_delta > atol:
            errors.append(
                f"probe {index}: reference greedy normalized-logit delta "
                f"{reference_token_delta:.6g} > {atol}")
    return details, errors


def token_divergence(reference, candidate):
    details = []
    for index, (lhs, rhs) in enumerate(zip(reference["responses"], candidate["responses"])):
        a = lhs.get("tokens", [])
        b = rhs.get("tokens", [])
        first = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), None)
        if first is None and len(a) != len(b):
            first = min(len(a), len(b))
        details.append({
            "response": index,
            "equal": a == b,
            "first_divergent_index": first,
            "reference_tokens": a,
            "candidate_tokens": b,
        })
    return details


def run_perplexity_variant(args, label, budget, corpus):
    if args.perplexity is None:
        return None
    out = args.output / f"ppl-{label}"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "perplexity.log"
    cache_arg = "off" if budget is None else str(budget)
    command = [
        str(args.perplexity), "--model", str(args.model), "--file", str(corpus),
        "--chunks", "3", "-c", "128", "-b", "128", "-ub", "64",
        "--load-mode", "none", "--moe-cache", cache_arg, "--cpu-moe",
        "-ngl", "99", "--fit", "off", "-lv", "4",
    ]
    completed = subprocess.run(
        command, env=exclusive_env(args, budget), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, timeout=args.perplexity_timeout)
    log_path.write_text(completed.stdout)
    if completed.returncode != 0:
        raise RuntimeError(f"ppl-{label}: exited with status {completed.returncode}")
    matches = re.findall(r"(?:Final estimate: )?PPL\s*=\s*([0-9.eE+-]+)", completed.stdout)
    if not matches:
        raise RuntimeError(f"ppl-{label}: could not parse perplexity")
    result = {
        "label": label,
        "budget_mib": budget,
        "perplexity": float(matches[-1]),
        "failures": max_log_field(completed.stdout, "failures="),
        "dynamic_teardown": dynamic_teardown_metrics(completed.stdout),
        "managed_gpu_rows": max_log_field(completed.stdout, "managed-gpu="),
        "command": command,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def validate(args, results, perplexities):
    off = results[0]
    dynamic = results[1:]
    errors = []
    numerical = {}
    divergences = {}
    for item in dynamic:
        probe_details, probe_errors = compare_logit_probes(
            off, item, args.logprob_atol)
        numerical[item["label"]] = probe_details
        errors.extend(f"{item['label']}: {error}" for error in probe_errors)
        divergences[item["label"]] = token_divergence(off, item)
        if item["exchanges"] < 20:
            errors.append(f"{item['label']}: only {item['exchanges']} exchanges")
        teardown = item.get("dynamic_teardown")
        if teardown is None:
            errors.append(f"{item['label']}: dynamic teardown summary is absent")
        elif (teardown["summaries"] != 1 or teardown["attempted"] <= 0 or
              teardown["restored"] != teardown["attempted"] or
              teardown["failures"] != 0 or
              teardown["device_authoritative"] != 0):
            errors.append(f"{item['label']}: invalid dynamic teardown {teardown}")
        if item["failures"] != 0:
            errors.append(f"{item['label']}: failures={item['failures']}")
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

    by_budget = {budget: [item for item in dynamic if item["budget_mib"] == budget]
                 for budget in (256, 512)}
    if min(item["released_bytes"] for item in by_budget[512]) <= max(
            item["released_bytes"] for item in by_budget[256]):
        errors.append("512 MiB repeats did not consistently release more host memory than 256 MiB")
    if max(item["steady_rss"] for item in by_budget[512]) >= min(
            item["steady_rss"] for item in by_budget[256]):
        errors.append("512 MiB repeats did not consistently use less steady host RSS than 256 MiB")

    ppl_report = {}
    if perplexities:
        off_ppl = perplexities[0]["perplexity"]
        for item in perplexities:
            relative = abs(item["perplexity"] - off_ppl) / off_ppl
            ppl_report[item["label"]] = {
                "perplexity": item["perplexity"],
                "relative_delta_from_off": relative,
            }
            teardown = item.get("dynamic_teardown")
            if item["failures"]:
                errors.append(f"ppl-{item['label']}: provider failure")
            if item is not perplexities[0] and (
                    teardown is None or teardown["summaries"] != 1 or
                    teardown["attempted"] <= 0 or
                    teardown["restored"] != teardown["attempted"] or
                    teardown["failures"] != 0 or
                    teardown["device_authoritative"] != 0):
                errors.append(f"ppl-{item['label']}: invalid dynamic teardown {teardown}")
            if item is not perplexities[0] and item["managed_gpu_rows"] <= 0:
                errors.append(f"ppl-{item['label']}: no GPU-authoritative rows exercised")
            if item is not perplexities[0] and relative > args.perplexity_relative_tolerance:
                errors.append(
                    f"ppl-{item['label']}: relative delta {relative:.6g} > "
                    f"{args.perplexity_relative_tolerance}")
    report = {
        "exact_generation_is_gate": False,
        "greedy_divergence": divergences,
        "normalized_logit_tolerance": args.logprob_atol,
        "normalized_logit_differentials": numerical,
        "perplexity": ppl_report,
    }
    (args.output / "quality-report.json").write_text(json.dumps(report, indent=2) + "\n")
    if errors:
        raise AssertionError("\n".join(errors))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--server", type=pathlib.Path, required=True)
    parser.add_argument("--perplexity", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("olmoe-dynamic-results"))
    parser.add_argument("--port", type=int, default=18140)
    parser.add_argument("--n-predict", type=int, default=32)
    parser.add_argument("--n-probs", type=int, default=64)
    parser.add_argument("--logprob-atol", type=float, default=0.15)
    parser.add_argument("--perplexity-relative-tolerance", type=float, default=0.02)
    parser.add_argument("--load-timeout", type=int, default=180)
    parser.add_argument("--perplexity-timeout", type=int, default=900)
    parser.add_argument("--cuda-visible-devices", default="0")
    parser.add_argument("--dynamic-repeats", type=int, default=2,
                        help="dynamic runs per budget (use 1 for a short teardown gate)")
    parser.add_argument("--reuse-server-results", action="store_true",
                        help="reuse existing per-variant result.json files and rerun quality/PPL gates")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.dynamic_repeats < 1 or args.dynamic_repeats > 26:
        parser.error("--dynamic-repeats must be in 1..26")
    variants = [("cache-off", None)]
    for budget in (256, 512):
        for repeat in range(args.dynamic_repeats):
            variants.append((f"dynamic-{budget}-{chr(ord('a') + repeat)}", budget))
    if args.reuse_server_results:
        results = [json.loads((args.output / label / "result.json").read_text())
                   for label, _ in variants]
    else:
        results = [run_variant(args, label, budget, args.port + index)
                   for index, (label, budget) in enumerate(variants)]
    perplexities = []
    if args.perplexity:
        corpus = args.output / "perplexity-corpus.txt"
        corpus.write_text("\n\n".join(prompts()) + "\n")
        for label, budget in (("cache-off", None), ("dynamic-256", 256), ("dynamic-512", 512)):
            perplexities.append(run_perplexity_variant(args, label, budget, corpus))
    quality = validate(args, results, perplexities)
    summary = {
        "runs": [{key: value for key, value in item.items()
                  if key not in ("responses", "logit_probes")} for item in results],
        "quality": quality,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

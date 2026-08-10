#!/usr/bin/env python3
import json
import pathlib
import sys

pressure_dir = pathlib.Path(sys.argv[1])
full_dir = pathlib.Path(sys.argv[2])
off_scan_dir = pathlib.Path(sys.argv[3])
off_compare_dir = pathlib.Path(sys.argv[4])
out_path = pathlib.Path(sys.argv[5])


def load_summary(directory, expected):
    path = directory / "request-summary.json"
    rows = json.loads(path.read_text())
    rates = [row["timings"]["prompt_per_second"] for row in rows]
    if len(rows) != expected or any(rate <= 0 for rate in rates):
        raise RuntimeError(f"invalid prefill timings in {path}")
    return rows, rates


def assert_exact(reference_dir, candidate_dir, runs):
    for run in runs:
        reference = json.loads((reference_dir / f"response-{run}.json").read_text())
        candidate = json.loads((candidate_dir / f"response-{run}.json").read_text())
        if reference.get("tokens") != candidate.get("tokens"):
            raise RuntimeError(
                f"token mismatch: {candidate_dir.name} versus {reference_dir.name}, run {run}")
        reference_bytes = reference.get("content", "").encode("utf-8")
        candidate_bytes = candidate.get("content", "").encode("utf-8")
        if reference_bytes != candidate_bytes:
            raise RuntimeError(
                f"byte mismatch: {candidate_dir.name} versus {reference_dir.name}, run {run}")


_, pressure_rates = load_summary(pressure_dir, 1)
_, full_rates = load_summary(full_dir, 3)
_, off_scan_rates = load_summary(off_scan_dir, 1)
_, off_compare_rates = load_summary(off_compare_dir, 3)
assert_exact(off_scan_dir, pressure_dir, [1])
assert_exact(off_compare_dir, full_dir, [1, 2, 3])

averages = {
    "pressure_256_scan": pressure_rates[0],
    "off_scan": off_scan_rates[0],
    "full_4096": sum(full_rates) / len(full_rates),
    "off_compare": sum(off_compare_rates) / len(off_compare_rates),
}
result = {
    "pressure_256_scan_prompt_tokens_per_second": pressure_rates,
    "cache_off_scan_prompt_tokens_per_second": off_scan_rates,
    "full_4096_prompt_tokens_per_second": full_rates,
    "cache_off_compare_prompt_tokens_per_second": off_compare_rates,
    "averages": averages,
    "pressure_scan_over_off": averages["pressure_256_scan"] / averages["off_scan"],
    "full_over_off": averages["full_4096"] / averages["off_compare"],
    "correctness_gate": (
        "pressure scan and all three full-cache comparison runs have "
        "byte-identical UTF-8 content and identical token IDs versus cache-off"
    ),
}
out_path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, sort_keys=True))

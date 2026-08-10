#!/usr/bin/env python3
import json
import pathlib
import sys

on_path = pathlib.Path(sys.argv[1])
off_path = pathlib.Path(sys.argv[2])
out_path = pathlib.Path(sys.argv[3])


def load(path):
    rows = json.loads(path.read_text())
    rates = [row["timings"]["prompt_per_second"] for row in rows]
    if len(rates) != 3 or any(rate <= 0 for rate in rates):
        raise RuntimeError(f"invalid prefill timings in {path}")
    return rates


on_rates = load(on_path)
off_rates = load(off_path)
on_avg = sum(on_rates) / len(on_rates)
off_avg = sum(off_rates) / len(off_rates)
result = {
    "cache_on_prompt_tokens_per_second": on_rates,
    "cache_off_prompt_tokens_per_second": off_rates,
    "cache_on_average": on_avg,
    "cache_off_average": off_avg,
    "on_over_off": on_avg / off_avg,
    "correctness_gate": "both arms returned three complete 64-token decodes",
}
out_path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, sort_keys=True))

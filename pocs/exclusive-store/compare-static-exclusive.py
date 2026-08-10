#!/usr/bin/env python3
import json
import pathlib
import sys

static_dir = pathlib.Path(sys.argv[1])
off_dir = pathlib.Path(sys.argv[2])
out = pathlib.Path(sys.argv[3])

responses = {
    "static-before": json.loads((static_dir / "response-baseline.json").read_text()),
    "static-after": json.loads((static_dir / "response-post-release.json").read_text()),
    "cache-off-before": json.loads((off_dir / "response-baseline.json").read_text()),
    "cache-off-after": json.loads((off_dir / "response-post-release.json").read_text()),
}
reference = responses["cache-off-before"]
comparisons = {}
for name, response in responses.items():
    tokens_equal = response.get("tokens") == reference.get("tokens")
    bytes_equal = response.get("content", "").encode() == reference.get("content", "").encode()
    comparisons[name] = {
        "tokens_equal": tokens_equal,
        "utf8_bytes_equal": bytes_equal,
    }
    if not tokens_equal or not bytes_equal:
        raise RuntimeError(
            f"{name} differs from cache-off fixture reference; "
            "static-exclusive arithmetic divergence is not accepted")

result = {
    "byte_token_exact_static_before_after_and_cache_off": True,
    "tokens": len(reference["tokens"]),
    "reference": "cache-off fixture output",
    "comparisons": comparisons,
}
out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, sort_keys=True))

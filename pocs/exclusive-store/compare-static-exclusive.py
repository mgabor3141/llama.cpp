#!/usr/bin/env python3
import json
import pathlib
import sys

static_dir = pathlib.Path(sys.argv[1])
off_dir = pathlib.Path(sys.argv[2])
out = pathlib.Path(sys.argv[3])
before = json.loads((static_dir / "response-baseline.json").read_text())
after = json.loads((static_dir / "response-post-release.json").read_text())
tokens_equal = before.get("tokens") == after.get("tokens")
bytes_equal = before.get("content", "").encode() == after.get("content", "").encode()
if not tokens_equal or not bytes_equal:
    raise RuntimeError("static output differs before versus after host release")
# The cache-off arm is retained as a complete inference and no-I/O control.
off = json.loads((off_dir / "response-post-release.json").read_text())
if len(off.get("tokens") or []) != len(after.get("tokens") or []):
    raise RuntimeError("cache-off control is incomplete")
result = {
    "byte_token_exact_before_after_release": True,
    "tokens": len(after["tokens"]),
    "tokens_equal": tokens_equal,
    "utf8_bytes_equal": bytes_equal,
    "reference": "same static provider and residency before host decommit",
}
out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, sort_keys=True))

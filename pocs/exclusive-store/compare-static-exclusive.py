#!/usr/bin/env python3
import json
import pathlib
import sys

static_dir = pathlib.Path(sys.argv[1])
off_dir = pathlib.Path(sys.argv[2])
out = pathlib.Path(sys.argv[3])
result = {"byte_token_exact": True, "requests": {}}
for name in ("warm-1", "warm-2", "warm-3", "warm-4", "post-release"):
    actual = json.loads((static_dir / f"response-{name}.json").read_text())
    expected = json.loads((off_dir / f"response-{name}.json").read_text())
    tokens_equal = actual.get("tokens") == expected.get("tokens")
    bytes_equal = actual.get("content", "").encode() == expected.get("content", "").encode()
    if not tokens_equal or not bytes_equal:
        raise RuntimeError(f"{name} differs from cache-off")
    result["requests"][name] = {
        "tokens": len(actual["tokens"]),
        "tokens_equal": tokens_equal,
        "utf8_bytes_equal": bytes_equal,
    }
out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, sort_keys=True))

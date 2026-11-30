#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model="${INKLING_MODEL:-$HOME/Models/Inkling/Inkling-2-Mini-UD-IQ3_XXS.gguf}"
binary="${APEX_CANDIDATE:-./target/release/hydra_apex}"
tokens="${APEX_BENCH_TOKENS:-64}"
prompt="${APEX_BENCH_PROMPT:-Explain quantum mechanics:}"
results="$(mktemp -d ./apex-depth.XXXXXXXX)"
printf 'Results %s\n' "$results"
for passes in 1 2; do
    "$binary" "$model" --ctx 32 --self-test-state --apex-core-passes "$passes" \
        --apex-legacy-down >"$results/state-$passes.log" 2>&1 || { cat "$results/state-$passes.log"; exit 1; }
    tail -1 "$results/state-$passes.log"
done
for passes in 3 2 1; do
    log="$results/depth-$passes.log"
    "$binary" "$model" --ctx 256 --apex-core-passes "$passes" --apex-legacy-down --apex-profile \
        --temp 0 --tokenizer assets/inkling-tokenizer.json --text "$prompt" --n "$tokens" >"$log" 2>&1 \
        || { tail -10 "$log"; exit 1; }
    grep -E 'generated |generation |APEX GPU decode' "$log"
done
python3 - "$results" "$tokens" <<'PY'
from pathlib import Path
import re
import sys

directory = Path(sys.argv[1])
requested = int(sys.argv[2])
full = None
for passes in (3, 2, 1):
    log = (directory / f"depth-{passes}.log").read_text()
    ids = re.findall(r"^token \d+ = (\d+) ", log, re.M)
    result = re.search(r"generated (\d+) token IDs; decode loop ([\d.]+)s", log)
    if result is None or int(result[1]) != len(ids) or len(ids) < 2 or float(result[2]) <= 0:
        raise SystemExit(f"Invalid result for {passes} core passes")
    count = len(ids)
    rate = (count - 1) / float(result[2])
    if passes == 3:
        full = ids
    mode = "full depth" if passes == 3 else "reduced depth, approximate"
    verdict = "20 tok/s reached" if requested >= 32 and count == requested and rate >= 20 else "below target or short output"
    print(f"{passes} passes ({mode}): {rate:.3f} tok/s, {count} generated tokens, "
          f"matches full-depth token sequence={ids == full}, {verdict}")
PY

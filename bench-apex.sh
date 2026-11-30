#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model="${INKLING_MODEL:-$HOME/Models/Inkling/Inkling-2-Mini-UD-IQ3_XXS.gguf}"
candidate="${APEX_CANDIDATE:-./target/release/hydra_apex}"
reference=./target/release/hydra_apex_baseline
[[ -x "$reference" ]] || reference=./target/release/hydra_nexus
baseline="${APEX_BASELINE:-$reference}"
tokens="${APEX_BENCH_TOKENS:-64}"
prompt="${APEX_BENCH_PROMPT:-Explain quantum mechanics:}"
results="$(mktemp -d ./apex-bench.XXXXXXXX)"
printf 'Results %s\n' "$results"
on_exit() {
    code=$?
    if (( code != 0 )); then
        printf 'Check or benchmark failed (exit %s)\n' "$code"
        if [[ -n "${log:-}" ]]; then tail -12 "$log"; fi
    fi
}
trap on_exit EXIT
log="$results/gpu.log"
"$candidate" "$model" --ctx 128 --self-test-gpu >"$log" 2>&1
tail -1 "$log"
log="$results/parity.log"
"$candidate" "$model" --ctx 32 --self-test-apex --apex-grouped-moe >"$log" 2>&1
tail -1 "$log"
log="$results/state.log"
"$candidate" "$model" --ctx 32 --self-test-state --apex-grouped-moe >"$log" 2>&1
tail -1 "$log"
args=("$model" --ctx 256 --temp 0 --tokenizer assets/inkling-tokenizer.json --text "$prompt" --n "$tokens")
run() {
    local label="$1"
    shift
    log="$results/$label.log"
    printf 'Running %s\n' "$label"
    "$1" "${args[@]}" "${@:2}" --logits "$results/$label.json" >"$log" 2>&1
    grep -E 'generation |APEX EXPERT REUSE|NEXUS SPEC|APEX GPU decode' "$log"
}
run baseline "$baseline"
run single "$candidate" --apex-profile
run separate-down "$candidate" --apex-legacy-down --apex-profile
if [[ "${APEX_TUNE:-0}" == 1 ]]; then
    HYDRA_APEX_GROUPS=2 run groups2 "$candidate" --apex-legacy-down --apex-profile
    HYDRA_APEX_GROUPS=8 run groups8 "$candidate" --apex-legacy-down --apex-profile
else
    run grouped "$candidate" --apex-grouped-moe --speculate 8 --apex-profile
fi
repack_mib="${APEX_REPACK_MIB:-768}"
if [[ "$repack_mib" != 0 ]]; then
    log="$results/repack-parity.log"
    if "$candidate" "$model" --ctx 32 --apex-repack-mib "$repack_mib" --self-test-apex >"$log" 2>&1; then
        run repacked "$candidate" --apex-repack-mib "$repack_mib"
    else
        printf 'Repack unavailable or failed parity
'
        tail -5 "$log"
    fi
fi
python3 - "$results" "$tokens" <<'PY'
import json
import math
import pathlib
import re
import sys

directory = pathlib.Path(sys.argv[1])
requested = int(sys.argv[2])

def check_run(label):
    log = (directory / f"{label}.log").read_text()
    ids = list(map(int, re.findall(r"^token \d+ = (\d+) ", log, re.M)))
    elapsed = re.search(r"generated (\d+) token IDs; decode loop ([\d.]+)s", log)
    if elapsed is None or int(elapsed[1]) != len(ids) or len(ids) < 2 or float(elapsed[2]) <= 0:
        raise SystemExit(f"Invalid decode result for {label}")
    logits = json.loads((directory / f"{label}.json").read_text())
    if len(logits) != 200058 or not all(map(math.isfinite, logits)):
        raise SystemExit(f"Invalid logits for {label}")
    return ids, (len(ids) - 1) / float(elapsed[2]), logits

expected, base_rate, base_logits = check_run("baseline")
best = None
had_mismatch = False
for label in ("single", "separate-down", "groups2", "groups8", "grouped", "repacked"):
    if not (directory / f"{label}.log").is_file():
        continue
    ids, rate, logits = check_run(label)
    if ids != expected:
        print(f"{label}: rejected, generated token IDs differ from baseline")
        had_mismatch = True
        continue
    error = math.sqrt(sum((a - b) ** 2 for a, b in zip(logits, base_logits))
                      / max(sum(b*b for b in base_logits), 1e-30))
    if error >= 2e-4:
        print(f"{label}: rejected, prefill relative L2 mismatch {error:.3e}")
        had_mismatch = True
        continue
    qualifies = len(ids) == requested and requested >= 32 and rate >= 20
    print(f"{label}: {rate:.3f} tok/s ({rate / base_rate:.2f}x), {len(ids)} matching tokens, prefill L2 {error:.2e}")
    if qualifies:
        best = max(best or (0, ""), (rate, label))
if best:
    print(f"20 tok/s reached by {best[1]} at {best[0]:.3f} tok/s on this workload")
else:
    print("20 tok/s pending")
if had_mismatch:
    raise SystemExit("One or more configurations failed output parity")
PY

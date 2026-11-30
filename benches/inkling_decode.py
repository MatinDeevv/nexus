#!/usr/bin/env python3
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "assets/inkling-tokenizer.json"
MODEL = Path.home() / "Models/Inkling/Inkling-2-Mini-UD-IQ3_XXS.gguf"
BINARY = ROOT / "target/release/hydra_apex"
PROMPTS = [
    ("physics", "Explain quantum mechanics:", "0"),
    ("math", "Write a paragraph about the history of mathematics:", "0"),
    ("reasoning", "<|message_system|><|content_text|>Thinking effort level: 0.99<|end_message|><|message_user|><|content_text|>Find the least positive integer divisible by 2 through 12. Explain your reasoning.<|end_message|>", "1"),
]


def swap_counts():
    vm = subprocess.check_output(["vm_stat"], text=True)
    return tuple(int(re.search(rf"^{field}:\s*(\d+)", vm, re.M)[1]) for field in ("Swapins", "Swapouts"))


def run(args, logs, name, mode, prompt, temp, count, check=False):
    binary = args.reference if mode == "reference" else args.binary
    log = logs / (name + ".log")
    logits = logs / (name + ".json")
    cmd = [str(binary), str(args.model), "--tokenizer", str(TOKENIZER), "--text", prompt,
           "--n", str(count), "--ctx", str(max(count + 128, 256)), "--temp", temp,
           "--min-p", "0", "--seed", "42", "--apex-core-passes", "3",
           "--apex-graph", "--apex-profile", "--logits", str(logits)]
    if not args.fused_down:
        cmd += ["--apex-legacy-down"]
    if mode in ("packed", "packed-concurrent", "fused-cache"):
        cmd += ["--apex-packed-quant"]
    if mode in ("concurrent", "packed-concurrent", "fused-cache"):
        cmd += ["--apex-concurrent-projections"]
    if mode in ("hypercache", "shared-hypercache", "fused-cache"):
        cmd += ["--hypercache"]
    if mode == "fused-cache":
        cmd += ["--apex-graph-controller-fusion"]
    if mode in ("wide", "wide-paired"):
        cmd += ["--apex-fast"]
    if mode == "table":
        cmd += ["--apex-graph-iq-table"]
    if mode in ("shared", "shared-hypercache"):
        cmd += ["--shared-prefix"]
    if mode in ("paired", "shared", "shared-hypercache", "wide-paired"):
        cmd += ["--speculate", "2"]
    if check:
        cmd += ["--check-graph-pair"]
    before = swap_counts()
    with log.open("w") as f:
        status = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                env={**os.environ, "HYDRA_APEX_GROUPS": str(args.groups)}).returncode
    page_delta = tuple(after-old for after, old in zip(swap_counts(), before))
    trace = log.read_text()
    if status:
        raise ValueError(f"{name} failed ({status}). {trace[-1200:]}")
    if check:
        if "PASS paired full-vocabulary replay" not in trace:
            raise ValueError(f"{name} did not execute the verification check")
        if mode in ("shared", "shared-hypercache") and "PASS shared-prefix full-vocabulary replay" not in trace:
            raise ValueError(f"{name} did not execute the shared-prefix check")
        return
    rows = re.findall(r"^token (\d+) = (\d+) logit=([-+.\deE]+)$", trace, re.M)
    timing = re.search(r"generated (\d+) token IDs; decode loop ([\d.]+)s", trace)
    if not timing or [int(r[0]) for r in rows] != list(range(1, len(rows)+1)) or int(timing[1]) != len(rows):
        raise ValueError(f"{name} invalid token accounting")
    if len(rows) < 2 or float(timing[2]) <= 0:
        raise ValueError(f"{name} insufficient decode samples")
    scores = json.loads(logits.read_text())
    if len(scores) != 200058 or not all(map(math.isfinite, scores)):
        raise ValueError(f"{name} invalid prefill logits")
    throughput = (len(rows)-1) / float(timing[2])
    print(f"{name} {throughput:.3f} t/s, {len(rows)-1} timed tokens, swap delta {page_delta}", flush=True)
    return [int(r[1]) for r in rows], scores, throughput, not any(page_delta)


def compare(base, other):
    if base[0] != other[0]:
        raise ValueError("generated token IDs differ")
    x, y = base[1], other[1]
    rel = math.sqrt(sum((a-b)**2 for a,b in zip(x,y))/max(sum(a*a for a in x), 1e-30))
    if rel >= 2e-4 or max(abs(a-b) for a,b in zip(x,y)) >= .01:
        raise ValueError(f"prefill parity failed, relative L2 {rel}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--binary", type=Path, default=BINARY)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--groups", type=int, choices=[2, 4, 8], default=2)
    p.add_argument("--prompt", choices=[item[0] for item in PROMPTS])
    p.add_argument("--target", type=float, default=50)
    p.add_argument("--fused-down", action="store_true")
    p.add_argument("--modes", nargs="+", choices=[
        "single", "paired", "table", "hypercache", "shared", "shared-hypercache",
        "packed", "concurrent", "packed-concurrent", "fused-cache", "wide", "wide-paired",
    ], default=["single", "packed", "concurrent"])
    a = p.parse_args()
    if a.tokens < 32 or a.tokens > 896 or a.rounds < 1:
        p.error("use 32..896 tokens and at least one round")
    if not math.isfinite(a.target) or a.target <= 0:
        p.error("--target must be a positive finite number")
    a.reference, a.binary, a.model = (path.resolve(strict=True) for path in (a.reference,a.binary,a.model))
    logs = Path(tempfile.mkdtemp(prefix="inkling-decode-", dir=os.environ.get("NEXUS_BENCH_DIR")))
    print(f"Benchmark logs {logs}", flush=True)
    modes = list(dict.fromkeys(a.modes))
    passed_rates = {m: [] for m in modes}
    prompts = [item for item in PROMPTS if a.prompt is None or a.prompt == item[0]]
    for label, prompt, temp in prompts:
        ref = run(a, logs, label+"-warm-reference", "reference", prompt, temp, 8)
        for mode in modes.copy():
            try:
                if mode in ("paired", "shared", "shared-hypercache", "wide-paired") and label==PROMPTS[0][0]:
                    run(a, logs, mode+"-parity", mode, prompt, "0", 1, check=True)
                compare(ref, run(a, logs, label+"-warm-"+mode, mode, prompt, temp, 8))
            except ValueError as error:
                print(f"Rejected {mode}: {error}", flush=True)
                modes.remove(mode)
        rates = {mode: [] for mode in ["reference", *modes]}
        observed = {mode: [] for mode in rates}
        for i in range(a.rounds):
            order = ["reference", *modes]
            offset = i % len(order)
            results = {}
            for m in order[offset:]+order[:offset]:
                try:
                    results[m] = run(a, logs, f"{label}-{i}-{m}", m, prompt, temp, a.tokens)
                except ValueError as error:
                    if m == "reference":
                        raise
                    print(f"Rejected {m}: {error}", flush=True)
                    modes.remove(m)
            for m, result in results.items():
                try:
                    compare(results["reference"], result)
                except ValueError as error:
                    print(f"Rejected {m}: {error}", flush=True)
                    modes.remove(m)
                    continue
                if len(result[0]) == a.tokens:
                    observed[m].append(result[2])
                    if result[3]:
                        rates[m].append(result[2])
        medians = {m:statistics.median(rates[m]) for m in ["reference",*modes] if len(rates[m]) == a.rounds}
        summaries = {m: round(statistics.median(observed[m]), 3)
                     for m in ["reference", *modes] if observed[m]}
        print(f"{label} observed medians {summaries}", flush=True)
        print(f"{label} qualified medians {medians}", flush=True)
        for m in modes.copy():
            if "reference" not in medians or m not in medians:
                print(f"Unqualified {m} on {label}: insufficient complete swap-free runs", flush=True)
            elif m != "single" and medians[m] <= medians["reference"]:
                print(f"Rejected {m}: did not beat reference on {label}", flush=True)
                modes.remove(m)
            else:
                passed_rates[m].append(medians[m])
    qualified = [m for m in modes if len(passed_rates[m]) == len(prompts) and min(passed_rates[m]) >= a.target and a.rounds >= 3]
    scope = a.prompt or "all prompts"
    print(f"{a.target:g} t/s qualified on {scope}: {qualified}" if qualified
          else f"{a.target:g} t/s unverified on {scope}", flush=True)


if __name__ == "__main__":
    main()

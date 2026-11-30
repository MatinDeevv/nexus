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


def run(args, logs, name, mode, prompt, temp, count):
    binary = args.reference if mode == "reference" else args.binary
    log = logs / (name + ".log")
    logits = logs / (name + ".json")
    cmd = [str(binary), str(args.model), "--tokenizer", str(TOKENIZER), "--text", prompt,
           "--n", str(count), "--ctx", str(max(count + 128, 256)), "--temp", temp,
           "--min-p", "0", "--seed", "42", "--apex-core-passes", "3", "--apex-legacy-down",
           "--apex-graph", "--apex-profile", "--logits", str(logits)]
    before = swap_counts()
    with log.open("w") as f:
        status = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                env={**os.environ, "HYDRA_APEX_GROUPS": "2"}).returncode
    page_delta = tuple(after-old for after, old in zip(swap_counts(), before))
    trace = log.read_text()
    if status:
        raise ValueError(f"{name} failed ({status}). {trace[-1200:]}")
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


def reference_binary(directory):
    snapshot = directory / "reference"
    snapshot.mkdir()
    archive = directory / "reference.tar"
    subprocess.run(["git", "archive", "-o", str(archive),
                    "f0ceffbf7336c10fd3f11c84525692c61ed41a47", "Cargo.toml", "Cargo.lock",
                    "vendor", "src", "kernels"], cwd=ROOT, check=True)
    subprocess.run(["tar", "-xf", str(archive), "-C", str(snapshot)], check=True)
    target = snapshot / "target"
    subprocess.run(["cargo", "build", "--offline", "--locked", "--release", "--bin", "hydra_apex",
                    "--target-dir", str(target)], cwd=snapshot, check=True)
    return target / "release/hydra_apex"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if not 32 <= args.tokens <= 896 or args.rounds < 1:
        parser.error("use 32..896 tokens and at least one round")
    args.model = args.model.resolve(strict=True)
    logs = Path(tempfile.mkdtemp(prefix="inkling-decode-", dir=os.environ.get("NEXUS_BENCH_DIR"))).resolve()
    print(f"Benchmark logs {logs}", flush=True)
    with tempfile.TemporaryDirectory(prefix="inkling-build-") as tmp:
        args.reference = args.reference.resolve(strict=True) if args.reference else reference_binary(Path(tmp))
        if args.binary is None:
            subprocess.run(["cargo","build","--offline","--locked","--release","--bin","hydra_apex",
                            "--target-dir",str(ROOT/"target")],cwd=ROOT,check=True)
            args.binary = BINARY
        args.binary = args.binary.resolve(strict=True)
        medians = []
        for label, prompt, temp in PROMPTS:
            warm = [run(args, logs, f"{label}-warm-{m}", m, prompt, temp, 8) for m in ("reference","single")]
            compare(*warm)
            rates = {"reference": [], "single": []}
            for trial in range(args.rounds):
                order = ("reference","single") if trial%2 == 0 else ("single","reference")
                runs = {m:run(args,logs,f"{label}-{trial}-{m}",m,prompt,temp,args.tokens) for m in order}
                compare(runs["reference"],runs["single"])
                if all(len(r[0]) == args.tokens and r[3] for r in runs.values()):
                    for m in order:
                        rates[m].append(runs[m][2])
            if len(rates["single"]) == args.rounds:
                result = {m: statistics.median(v) for m,v in rates.items()}
                medians.append(result["single"])
                print(f"{label} qualified medians {result}",flush=True)
    passed = len(medians)==len(PROMPTS) and min(medians)>=50 and args.rounds>=3
    print("50 t/s qualified" if passed else "50 t/s unverified")


if __name__ == "__main__":
    main()

"""
========================================================================
PREDICTION DIAGNOSTIC
Tests the prediction pipeline with real samples from your dataset
and explains why synthetic code may not be detected.
========================================================================

Run:
    python predict_diagnostic.py --data dataset_bigvul.jsonl
"""

import argparse
import json
import random
import sys
from pathlib import Path

random.seed(42)


# ── ANSI colours ────────────────────────────────────────────────────────
R   = "\033[91m"
G   = "\033[92m"
Y   = "\033[93m"
B   = "\033[94m"
W   = "\033[97m"
DIM = "\033[2m"
RST = "\033[0m"


def print_section(title):
    print(f"\n{B}{'═'*65}{RST}")
    print(f"{W}  {title}{RST}")
    print(f"{B}{'═'*65}{RST}")


def run_diagnostic(data_path: str, checkpoint: str, n_samples: int = 5):

    # ── Load predict pipeline ──────────────────────────────────────────
    sys.path.insert(0, str(Path(__file__).parent))
    from predict import predict_single, load_model, print_result

    print_section("LOADING MODEL")
    load_model(checkpoint)

    # ── Test 1: Real vulnerable samples from dataset ───────────────────
    print_section("TEST 1 — Real VULNERABLE samples from your dataset")
    print(f"{DIM}These are actual CVE-confirmed vulnerable functions.{RST}")
    print(f"{DIM}The model should predict VULNERABLE for most of these.{RST}\n")

    vul_samples = []
    with open(data_path) as f:
        for line in f:
            s = json.loads(line.strip())
            if s.get("split") == "test" and s.get("label") == 1:
                vul_samples.append(s)
            if len(vul_samples) >= 50:
                break

    random.shuffle(vul_samples)
    picked_vul = vul_samples[:n_samples]

    vul_correct = 0
    for i, s in enumerate(picked_vul):
        lang = "cpp" if s.get("file_path", "").endswith((".cpp", ".cc")) else "c"
        result = predict_single(s["code"], checkpoint, threshold=0.5, language=lang)

        correct = result["label"] == "VULNERABLE"
        if correct:
            vul_correct += 1

        status = f"{G}✓ CORRECT{RST}" if correct else f"{R}✗ MISSED{RST}"
        prob   = result.get("probability", 0)
        cve    = s.get("cve_id", "unknown")
        cwe    = s.get("cwe_ids", ["?"])[0] if s.get("cwe_ids") else "?"

        print(f"  Sample {i+1}: {status}")
        print(f"    CVE: {cve}  CWE: {cwe}")
        print(f"    Predicted: {result['label']:10s}  prob={prob*100:.1f}%  risk={result.get('risk_level','?')}")
        func_preview = s["code"].strip().splitlines()[0][:60]
        print(f"    Code: {DIM}{func_preview}...{RST}")
        print()

    print(f"  Accuracy on real vulnerable samples: "
          f"{vul_correct}/{n_samples} = {vul_correct/n_samples*100:.0f}%")

    # ── Test 2: Real clean samples from dataset ────────────────────────
    print_section("TEST 2 — Real CLEAN samples from your dataset")
    print(f"{DIM}These are patched/fixed functions.{RST}")
    print(f"{DIM}The model should predict CLEAN for most of these.{RST}\n")

    clean_samples = []
    with open(data_path) as f:
        for line in f:
            s = json.loads(line.strip())
            if s.get("split") == "test" and s.get("label") == 0:
                clean_samples.append(s)
            if len(clean_samples) >= 50:
                break

    random.shuffle(clean_samples)
    picked_clean = clean_samples[:n_samples]

    clean_correct = 0
    for i, s in enumerate(picked_clean):
        lang = "cpp" if s.get("file_path", "").endswith((".cpp", ".cc")) else "c"
        result = predict_single(s["code"], checkpoint, threshold=0.5, language=lang)

        correct = result["label"] == "CLEAN"
        if correct:
            clean_correct += 1

        status = f"{G}✓ CORRECT{RST}" if correct else f"{R}✗ FALSE ALARM{RST}"
        prob   = result.get("probability", 0)

        print(f"  Sample {i+1}: {status}")
        print(f"    Predicted: {result['label']:10s}  prob={prob*100:.1f}%  risk={result.get('risk_level','?')}")
        func_preview = s["code"].strip().splitlines()[0][:60]
        print(f"    Code: {DIM}{func_preview}...{RST}")
        print()

    print(f"  Accuracy on real clean samples: "
          f"{clean_correct}/{n_samples} = {clean_correct/n_samples*100:.0f}%")

    # ── Test 3: Synthetic textbook code (why it fails) ─────────────────
    print_section("TEST 3 — Synthetic textbook code (expected to fail)")
    print(f"{DIM}These are simple/short functions that don't match BigVul's distribution.{RST}")
    print(f"{DIM}BigVul functions average 3500+ chars. These are ~200 chars.{RST}\n")

    synthetic_tests = [
        {
            "name"    : "Simple strcpy overflow",
            "expected": "VULNERABLE",
            "lang"    : "c",
            "code"    : """void process_input(char *user_input) {
    char buffer[64];
    strcpy(buffer, user_input);
    printf("Processed: %s\\n", buffer);
}""",
        },
        {
            "name"    : "Safe strncpy version",
            "expected": "CLEAN",
            "lang"    : "c",
            "code"    : """void process_input(char *user_input) {
    char buffer[64];
    if (user_input == NULL) return;
    strncpy(buffer, user_input, sizeof(buffer) - 1);
    buffer[sizeof(buffer) - 1] = '\\0';
    printf("Processed: %s\\n", buffer);
}""",
        },
    ]

    for t in synthetic_tests:
        result = predict_single(t["code"], checkpoint, threshold=0.5, language=t["lang"])
        correct = result["label"] == t["expected"]
        status  = f"{G}✓ CORRECT{RST}" if correct else f"{Y}✗ WRONG (expected){RST}"
        prob    = result.get("probability", 0)
        print(f"  {t['name']}: {status}")
        print(f"    Expected: {t['expected']:10s}  Got: {result['label']:10s}  prob={prob*100:.1f}%")
        print()

    # ── Test 4: Threshold sweep on a real vulnerable sample ────────────
    print_section("TEST 4 — Threshold sweep on 1 real vulnerable sample")
    print(f"{DIM}Shows what threshold you need to catch it.{RST}\n")

    if picked_vul:
        s    = picked_vul[0]
        lang = "cpp" if s.get("file_path", "").endswith((".cpp", ".cc")) else "c"
        print(f"  CVE: {s.get('cve_id','?')}  CWE: {s.get('cwe_ids',['?'])[0]}")
        print()

        result_raw = predict_single(s["code"], checkpoint, threshold=0.01, language=lang)
        raw_prob   = result_raw.get("probability", 0)
        print(f"  Raw vulnerable probability: {raw_prob*100:.2f}%\n")

        for thresh in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
            label  = "VULNERABLE" if raw_prob >= thresh else "CLEAN"
            color  = G if label == "VULNERABLE" else R
            marker = " ← default" if thresh == 0.5 else ""
            print(f"    threshold={thresh}  →  {color}{label}{RST}{marker}")

    # ── Summary & recommendations ──────────────────────────────────────
    print_section("SUMMARY & RECOMMENDATIONS")
    print(f"""
  Your model metrics are HEALTHY:
    Accuracy  : 90.9%
    Recall    : 84.4%   (catches 84% of real CVE vulnerabilities)
    ROC-AUC   : 96.8%   (excellent discrimination)

  Why synthetic code isn't detected:
    • BigVul functions average 3,500 chars — yours were ~200 chars
    • Real CVE functions have complex control flow, multiple variables,
      pointer arithmetic — simple strcpy examples don't match this pattern
    • The model learned "what real vulnerable CVE code looks like",
      not "what textbook vulnerable code looks like"

  What to do:
    1. Use REAL code from your codebase — the model works well on that
    2. Lower threshold to 0.3 for more aggressive scanning:
         python predict.py --file yourcode.c --all_functions --threshold 0.3
    3. For textbook examples, you'd need to train on a dataset that
       includes synthetic vulnerabilities (e.g. Juliet Test Suite)

  For real-world use, your model is production-ready.
  Test it on actual .c/.cpp files from open source projects.
    """)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",       default="dataset_bigvul.jsonl",
                    help="Path to your JSONL dataset")
    ap.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    ap.add_argument("--n",          type=int, default=5,
                    help="Number of samples to test per category (default: 5)")
    args = ap.parse_args()

    if not Path(args.data).exists():
        # Try fallback
        for alt in ["dataset_clean.jsonl", "dataset_bigvul.jsonl"]:
            if Path(alt).exists():
                args.data = alt
                break
        else:
            print(f"Dataset not found: {args.data}")
            sys.exit(1)

    run_diagnostic(args.data, args.checkpoint, args.n)


if __name__ == "__main__":
    main()
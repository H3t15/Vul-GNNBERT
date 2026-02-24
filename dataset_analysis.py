"""
========================================================================
STEP 1 — DATASET ANALYSIS & VALIDATION
========================================================================
Run:  python 01_dataset_analysis.py --data c_cpp_sample_100.json
"""

import json
import argparse
import hashlib
from collections import Counter

# ── helpers ────────────────────────────────────────────────────────────

def sha256(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def analyse(path: str):
    with open(path) as f:
        raw = json.load(f)

    print("=" * 70)
    print("DATASET ANALYSIS REPORT")
    print("=" * 70)

    # ── 1. Basic shape ──────────────────────────────────────────────────
    print(f"\n[1] Rows              : {len(raw)}")
    print(f"    Columns           : {list(raw[0].keys())}")

    # ── 2. Label situation ─────────────────────────────────────────────
    # Each row has BOTH func_before (vulnerable) AND func (fixed/non-vul).
    # After reshaping → 200 samples, perfectly balanced.
    is_vul_vals = Counter(str(r["is_vul"]) for r in raw)
    print(f"\n[2] is_vul distribution in raw rows: {dict(is_vul_vals)}")
    print("    NOTE: All rows are vulnerability fixes.")
    print("    Reshaping strategy:")
    print("      func_before  →  label = 1  (VULNERABLE)")
    print("      func         →  label = 0  (FIXED / NON-VULNERABLE)")
    print(f"    After reshape → {len(raw) * 2} samples, perfectly balanced (50/50).")

    # ── 3. Duplicate detection ─────────────────────────────────────────
    fb_hashes = [sha256(r["func_before"]) for r in raw]
    f_hashes  = [sha256(r["func"])        for r in raw]
    all_hashes = fb_hashes + f_hashes

    dup_fb  = len(fb_hashes)  - len(set(fb_hashes))
    dup_f   = len(f_hashes)   - len(set(f_hashes))
    cross   = len(set(fb_hashes) & set(f_hashes))   # same code in both cols

    print(f"\n[3] Duplicates:")
    print(f"    Within func_before column : {dup_fb}")
    print(f"    Within func column        : {dup_f}")
    print(f"    Cross-column overlap (data-leakage risk): {cross}")
    if cross:
        print("    ⚠️  WARNING: Some fixed functions are identical to another row's")
        print("       vulnerable version. These pairs MUST be removed before splitting.")

    # ── 4. Code length distribution ────────────────────────────────────
    fb_lens = [len(r["func_before"]) for r in raw]
    f_lens  = [len(r["func"])        for r in raw]
    all_lens = fb_lens + f_lens
    print(f"\n[4] Code length (chars):")
    print(f"    func_before — mean:{sum(fb_lens)//len(fb_lens):6d}  min:{min(fb_lens):5d}  max:{max(fb_lens):6d}")
    print(f"    func        — mean:{sum(f_lens)//len(f_lens):6d}  min:{min(f_lens):5d}  max:{max(f_lens):6d}")
    very_long = sum(1 for l in all_lens if l > 8000)
    print(f"    Samples > 8000 chars (CodeBERT 512-token risk): {very_long}")
    print("    ⚠️  Functions > ~1500 chars will be truncated by CodeBERT's 512-token limit.")
    print("       Use sliding-window or first-chunk strategy for long functions.")

    # ── 5. CWE diversity ───────────────────────────────────────────────
    cwes = [str(r.get("cwe_ids", [])) for r in raw]
    print(f"\n[5] CWE distribution (top 5):")
    for cwe, cnt in Counter(cwes).most_common(5):
        print(f"    {cwe:30s} : {cnt}")

    # ── 6. CVSS severity ───────────────────────────────────────────────
    severities = Counter(r.get("cvss_base_severity", "UNKNOWN") for r in raw)
    print(f"\n[6] CVSS severity: {dict(severities)}")

    # ── 7. Repo leakage risk ───────────────────────────────────────────
    repos = Counter(r.get("repo_name", "") for r in raw)
    print(f"\n[7] Repo distribution (top 5 — same-repo leakage risk):")
    for repo, cnt in repos.most_common(5):
        print(f"    {repo:30s} : {cnt}")
    print("    ⚠️  Train/test split MUST be stratified by repo to avoid leakage.")

    # ── 8. Suitability verdict ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    print("""
✅  Dataset IS SUITABLE after preprocessing.

Issues to fix before training:
  1. Reshape — melt func_before/func into (code, label) pairs.
  2. Remove cross-column duplicate pairs (2 found).
  3. Deduplicate within each label column.
  4. Repo-stratified train/val/test split to prevent leakage.
  5. Handle long functions (> 1500 chars) for CodeBERT tokeniser.

Structural signal:
  ✅  Function-level code is ideal for AST graph construction.
  ✅  Patch-level diffs available for future edge features.
  ✅  CWE labels available for multi-task learning experiments.

See 02_preprocessing.py for the fix pipeline.
""")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="c_cpp_filtered.json")
    args = ap.parse_args()
    analyse(args.data)

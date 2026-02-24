"""
========================================================================
BigVul Adapter — Downloads BigVul from HuggingFace and converts it
to the same JSONL format used by the pipeline (05_train.py / 06_evaluate.py).
========================================================================

Schema difference:
  Your dataset   → func_before (vul) + func (fixed) per row, is_vul always True
  BigVul         → func_before (the code), vul = 0 or 1, already one row per sample

Run:
    python bigvul_adapter.py --subset 20000 --out dataset_bigvul.jsonl

Arguments:
    --subset    Number of samples to use (0 = full 217k dataset)
                Recommended for RTX 3050: 20000 to 30000
    --out       Output JSONL path
    --seed      Random seed for reproducible subsetting

Install:
    pip install datasets pandas
"""

import argparse
import json
import hashlib
import random
from collections import defaultdict


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def load_bigvul(subset: int, seed: int, out_path: str):
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Run: pip install datasets")

    print("Downloading BigVul from HuggingFace (bstee615/bigvul)...")
    print("First download ~253 MB and cached locally after that.\n")

    ds = load_dataset("bstee615/bigvul", trust_remote_code=True)
    print(f"Raw rows — train:{len(ds['train'])}  val:{len(ds['validation'])}  test:{len(ds['test'])}")

    def convert_split(hf_split, split_name: str, n_samples: int) -> list:
        samples = []
        seen_hashes = set()

        for row in hf_split:
            code  = (row.get("func_before") or "").strip()
            label = int(row.get("vul", 0))

            if not code:
                continue

            h = sha256(code)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            lang_raw = row.get("lang", "C")
            lang     = "cpp" if ("C++" in lang_raw or "cpp" in lang_raw.lower()) else "c"

            samples.append({
                "code"               : code,
                "label"              : label,
                "split"              : split_name,
                "cve_id"             : row.get("CVE ID", "") or "",
                "cwe_ids"            : [row.get("CWE ID", "")] if row.get("CWE ID") else [],
                "repo_name"          : row.get("project", "") or "",
                "commit_hash"        : row.get("commit_id", "") or "",
                "func_name"          : "",
                "file_path"          : f"_.{lang}",   # used for lang detection in pipeline
                "cvss_base_score"    : None,
                "cvss_base_severity" : "",
            })

        # Stratified subsample to keep 50/50 balance
        if n_samples > 0 and len(samples) > n_samples:
            vul   = [s for s in samples if s["label"] == 1]
            clean = [s for s in samples if s["label"] == 0]
            random.shuffle(vul)
            random.shuffle(clean)
            half  = n_samples // 2
            vul   = vul[:half]
            clean = clean[:half]
            samples = vul + clean
            random.shuffle(samples)

        v = sum(s["label"] == 1 for s in samples)
        c = sum(s["label"] == 0 for s in samples)
        print(f"  [{split_name:5s}] {len(samples):6d} samples  (vul={v}, clean={c})")
        return samples

    random.seed(seed)
    n_train = int(subset * 0.70) if subset > 0 else 0
    n_val   = int(subset * 0.15) if subset > 0 else 0
    n_test  = (subset - n_train - n_val) if subset > 0 else 0

    all_samples  = []
    all_samples += convert_split(ds["train"],      "train", n_train)
    all_samples += convert_split(ds["validation"], "val",   n_val)
    all_samples += convert_split(ds["test"],       "test",  n_test)

    # Remove cross-leakage (same code marked as both vul and clean across splits)
    label_map = defaultdict(set)
    for s in all_samples:
        label_map[sha256(s["code"])].add(s["label"])
    leaked      = {h for h, labels in label_map.items() if len(labels) > 1}
    before      = len(all_samples)
    all_samples = [s for s in all_samples if sha256(s["code"]) not in leaked]
    if before - len(all_samples):
        print(f"Cross-leakage removed: {before - len(all_samples)} samples")

    with open(out_path, "w") as f:
        for s in all_samples:
            f.write(json.dumps(s) + "\n")

    total   = len(all_samples)
    n_tr    = sum(1 for s in all_samples if s["split"] == "train")
    n_va    = sum(1 for s in all_samples if s["split"] == "val")
    n_te    = sum(1 for s in all_samples if s["split"] == "test")
    vp      = sum(s["label"] == 1 for s in all_samples) / total * 100 if total else 0

    print(f"\nWritten {total} samples to {out_path}")
    print(f"  train={n_tr}  val={n_va}  test={n_te}")
    print(f"  Balance: {vp:.1f}% vulnerable / {100-vp:.1f}% clean")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=20000)
    ap.add_argument("--out",    default="dataset_bigvul.jsonl")
    ap.add_argument("--seed",   type=int, default=42)
    args = ap.parse_args()
    load_bigvul(args.subset, args.seed, args.out)
    print(f"\nNext steps:")
    print(f"  python 05_train.py --data {args.out} --epochs 20 --batch 4 --grad_accum 8 --fp16")
    print(f"  python 06_evaluate.py --data {args.out} --checkpoint checkpoints/best_model.pt")

if __name__ == "__main__":
    main()
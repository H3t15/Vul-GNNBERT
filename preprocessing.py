"""
========================================================================
STEP 2 — DATA PREPROCESSING PIPELINE
========================================================================
Cleans, deduplicates, relabels and writes graph-ready JSONL.

Run:
    python 02_preprocessing.py \
        --data c_cpp_sample_100.json \
        --out  dataset_clean.jsonl
"""

import json
import hashlib
import argparse
import random
from typing import List, Dict, Tuple

random.seed(42)

# ── utilities ──────────────────────────────────────────────────────────

def sha256(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def normalize_code(code: str) -> str:
    """Light normalisation — strip trailing whitespace per line, unify newlines."""
    lines = code.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    lines = [l.rstrip() for l in lines]
    return "\n".join(lines).strip()


# ── reshape ────────────────────────────────────────────────────────────

def reshape(raw: List[Dict]) -> List[Dict]:
    """
    Melt each row into TWO samples:
      func_before → label 1 (vulnerable)
      func        → label 0 (fixed / non-vulnerable)
    """
    out = []
    for row in raw:
        meta = {
            "cve_id"           : row.get("cve_id",      ""),
            "cwe_ids"          : row.get("cwe_ids",      []),
            "repo_name"        : row.get("repo_name",    ""),
            "commit_hash"      : row.get("commit_hash",  ""),
            "func_name"        : row.get("func_name",    ""),
            "cvss_base_score"  : row.get("cvss_base_score", None),
            "cvss_base_severity": row.get("cvss_base_severity", ""),
        }
        out.append({"code": normalize_code(row["func_before"]), "label": 1, **meta})
        out.append({"code": normalize_code(row["func"]),        "label": 0, **meta})
    return out


# ── deduplication ─────────────────────────────────────────────────────

def deduplicate(samples: List[Dict]) -> Tuple[List[Dict], int]:
    """Remove exact duplicates (by code hash). Returns (clean, n_removed)."""
    seen = {}
    clean = []
    for s in samples:
        h = sha256(s["code"])
        if h not in seen:
            seen[h] = True
            clean.append(s)
    return clean, len(samples) - len(clean)


# ── cross-contamination removal ───────────────────────────────────────

def remove_cross_leakage(samples: List[Dict]) -> Tuple[List[Dict], int]:
    """
    If the SAME code appears as both label=1 and label=0, the model can
    learn nothing useful from it. Remove ALL occurrences of such codes.
    """
    from collections import defaultdict
    label_map = defaultdict(set)
    for s in samples:
        label_map[sha256(s["code"])].add(s["label"])

    leaked = {h for h, labels in label_map.items() if len(labels) > 1}
    clean  = [s for s in samples if sha256(s["code"]) not in leaked]
    return clean, len(samples) - len(clean)


# ── train / val / test split ───────────────────────────────────────────

def repo_stratified_split(
    samples: List[Dict],
    val_ratio: float = 0.10,
    test_ratio: float = 0.15,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Split by repo so the same repo cannot appear in both train and test.
    Within each repo bucket, samples are randomly assigned.

    Strategy:
      - Sort repos by count (descending).
      - Assign repos greedily to test / val buckets until quota filled.
      - Everything else → train.
    """
    from collections import defaultdict

    repo_buckets: Dict[str, List[Dict]] = defaultdict(list)
    for s in samples:
        repo_buckets[s["repo_name"]].append(s)

    repos_sorted = sorted(repo_buckets, key=lambda r: len(repo_buckets[r]), reverse=True)
    total = len(samples)
    test_quota = int(total * test_ratio)
    val_quota  = int(total * val_ratio)

    test_repos, val_repos, train_repos = set(), set(), set()
    test_count, val_count = 0, 0

    for repo in repos_sorted:
        n = len(repo_buckets[repo])
        if test_count < test_quota:
            test_repos.add(repo)
            test_count += n
        elif val_count < val_quota:
            val_repos.add(repo)
            val_count += n
        else:
            train_repos.add(repo)

    # edge case: if all repos go to test/val, put largest back in train
    if not train_repos:
        biggest = repos_sorted[0]
        test_repos.discard(biggest)
        val_repos.discard(biggest)
        train_repos.add(biggest)

    train, val, test = [], [], []
    for repo, bucket in repo_buckets.items():
        random.shuffle(bucket)
        if repo in test_repos:
            test.extend(bucket)
        elif repo in val_repos:
            val.extend(bucket)
        else:
            train.extend(bucket)

    # If dataset is tiny (< 50 samples), fall back to random split
    if not train:
        random.shuffle(samples)
        n_test = max(1, int(total * test_ratio))
        n_val  = max(1, int(total * val_ratio))
        test  = samples[:n_test]
        val   = samples[n_test:n_test + n_val]
        train = samples[n_test + n_val:]

    return train, val, test


# ── main ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="c_cpp_sample_100.json")
    ap.add_argument("--out",  default="dataset_clean.jsonl")
    ap.add_argument("--val_ratio",  type=float, default=0.10)
    ap.add_argument("--test_ratio", type=float, default=0.15)
    args = ap.parse_args()

    # 1. Load
    with open(args.data) as f:
        raw = json.load(f)
    print(f"Loaded {len(raw)} raw rows → {len(raw)*2} initial samples after reshape.")

    # 2. Reshape
    samples = reshape(raw)

    # 3. Deduplication
    samples, n_dup = deduplicate(samples)
    print(f"Removed {n_dup} exact duplicates. Remaining: {len(samples)}")

    # 4. Cross-leakage removal
    samples, n_leak = remove_cross_leakage(samples)
    print(f"Removed {n_leak} cross-leakage samples. Remaining: {len(samples)}")

    # 5. Split
    train, val, test = repo_stratified_split(samples, args.val_ratio, args.test_ratio)
    print(f"\nSplit summary:")
    print(f"  Train : {len(train):4d}  (vul={sum(s['label']==1 for s in train)}, "
          f"clean={sum(s['label']==0 for s in train)})")
    print(f"  Val   : {len(val):4d}  (vul={sum(s['label']==1 for s in val)}, "
          f"clean={sum(s['label']==0 for s in val)})")
    print(f"  Test  : {len(test):4d}  (vul={sum(s['label']==1 for s in test)}, "
          f"clean={sum(s['label']==0 for s in test)})")

    # 6. Write JSONL with split tag
    out_path = args.out
    with open(out_path, "w") as f:
        for split_name, split_data in [("train", train), ("val", val), ("test", test)]:
            for s in split_data:
                s["split"] = split_name
                f.write(json.dumps(s) + "\n")

    print(f"\n✅  Written to {out_path}")
    print("Each line: {code, label, split, cve_id, cwe_ids, repo_name, ...}")


if __name__ == "__main__":
    main()

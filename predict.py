"""
========================================================================
PREDICTION PIPELINE
Vulnerability classifier using trained GNN + CodeBERT model
========================================================================

3 ways to use this script:

  1. Predict a single function (paste inline):
       python predict.py --code "int foo(char *p) { strcpy(buf, p); }"

  2. Predict from a .c / .cpp file:
       python predict.py --file path/to/myfile.c

  3. Predict all functions in a file (auto-splits by function):
       python predict.py --file path/to/myfile.c --all_functions

  4. Batch predict from a .jsonl or .json file:
       python predict.py --batch samples.jsonl

  5. Interactive mode (type/paste code and get instant results):
       python predict.py --interactive
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import time
from pathlib import Path

import torch
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════════════
#  Globals / constants
# ══════════════════════════════════════════════════════════════════════

DEFAULT_CHECKPOINT = "checkpoints/best_model.pt"
DEFAULT_THRESHOLD  = 0.5     # probability above which → VULNERABLE

# ANSI colours (Windows 10+ supports these in cmd/Anaconda Prompt)
R  = "\033[91m"   # red
G  = "\033[92m"   # green
Y  = "\033[93m"   # yellow
B  = "\033[94m"   # blue/accent
W  = "\033[97m"   # white
DIM= "\033[2m"
RST= "\033[0m"


# ══════════════════════════════════════════════════════════════════════
#  Model loader (cached — loaded once per process)
# ══════════════════════════════════════════════════════════════════════

_model_cache     = {}
_tokenizer_cache = {}


def load_model(checkpoint_path: str = DEFAULT_CHECKPOINT):
    """Load model and tokenizer, cache in memory after first call."""
    if checkpoint_path in _model_cache:
        return _model_cache[checkpoint_path], _tokenizer_cache[checkpoint_path]

    from model import HybridVulnerabilityClassifier, CodeBERTTokenizerHelper

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not Path(checkpoint_path).exists():
        print(f"{R}ERROR:{RST} Checkpoint not found: {checkpoint_path}")
        print(f"  Train the model first:  python train.py --data dataset_bigvul.jsonl ...")
        sys.exit(1)

    print(f"{DIM}Loading model from {checkpoint_path} ...{RST}", end=" ", flush=True)
    t0 = time.time()

    model = HybridVulnerabilityClassifier().to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tok = CodeBERTTokenizerHelper()

    _model_cache    [checkpoint_path] = (model, device)
    _tokenizer_cache[checkpoint_path] = tok

    print(f"{G}done{RST} ({time.time()-t0:.1f}s)  [{device}]")
    return (model, device), tok


# ══════════════════════════════════════════════════════════════════════
#  Core prediction function
# ══════════════════════════════════════════════════════════════════════

def predict_single(
    code            : str,
    checkpoint_path : str   = DEFAULT_CHECKPOINT,
    threshold       : float = DEFAULT_THRESHOLD,
    language        : str   = "c",
) -> dict:
    """
    Predict vulnerability for a single code snippet.

    Returns a dict:
        label      : "VULNERABLE" | "CLEAN"
        probability: float  (probability of being vulnerable)
        confidence : float  (how far from 0.5 threshold)
        risk_level : "HIGH" | "MEDIUM" | "LOW"
        inference_ms: float
    """
    from graph_construction import code_to_pyg
    from torch_geometric.data import Batch

    (model, device), tok = load_model(checkpoint_path)

    t0 = time.time()

    # ── Graph path ──────────────────────────────────────────────────
    try:
        graph = code_to_pyg(code.strip(), label=0, language=language)
        batch = Batch.from_data_list([graph]).to(device)
    except Exception as e:
        return {
            "label"        : "ERROR",
            "probability"  : None,
            "confidence"   : None,
            "risk_level"   : "UNKNOWN",
            "error"        : f"Graph construction failed: {e}",
            "inference_ms" : 0,
        }

    # ── CodeBERT path ────────────────────────────────────────────────
    enc = tok.encode_batch([code], device=device)

    # ── Forward pass ─────────────────────────────────────────────────
    with torch.no_grad():
        logits = model(
            input_ids      = enc["input_ids"],
            attention_mask = enc["attention_mask"],
            x              = batch.x,
            edge_index     = batch.edge_index,
            batch          = batch.batch,
        )
        probs     = F.softmax(logits, dim=-1)[0]
        vul_prob  = probs[1].item()
        clean_prob= probs[0].item()

    elapsed_ms = (time.time() - t0) * 1000

    # ── Risk level ───────────────────────────────────────────────────
    if vul_prob >= 0.80:
        risk = "HIGH"
    elif vul_prob >= 0.60:
        risk = "MEDIUM"
    elif vul_prob >= threshold:
        risk = "LOW"
    else:
        risk = "SAFE"

    return {
        "label"        : "VULNERABLE" if vul_prob >= threshold else "CLEAN",
        "probability"  : round(vul_prob,  6),
        "clean_prob"   : round(clean_prob,6),
        "confidence"   : round(abs(vul_prob - 0.5) * 2, 4),   # 0=uncertain, 1=certain
        "risk_level"   : risk,
        "inference_ms" : round(elapsed_ms, 1),
        "ast_nodes"    : batch.num_nodes,
    }


def predict_batch(
    samples         : list[dict],
    checkpoint_path : str   = DEFAULT_CHECKPOINT,
    threshold       : float = DEFAULT_THRESHOLD,
) -> list[dict]:
    """
    Predict vulnerability for a list of samples.
    Each sample must have: {"code": str, "language": str (optional)}
    Returns list of result dicts (same as predict_single).
    """
    results = []
    total   = len(samples)
    for i, s in enumerate(samples):
        code = s.get("code") or s.get("func_before") or s.get("func") or ""
        lang = s.get("language", s.get("lang", "c")).lower()
        lang = "cpp" if ("c++" in lang or "cpp" in lang) else "c"

        print(f"  [{i+1:4d}/{total}]", end=" ", flush=True)
        result = predict_single(code, checkpoint_path, threshold, lang)
        result["sample_id"] = s.get("id", s.get("cve_id", str(i)))
        result["func_name"] = s.get("func_name", "")
        results.append(result)

        color = R if result["label"] == "VULNERABLE" else G
        print(f"{color}{result['label']:10s}{RST}  "
              f"prob={result['probability']:.4f}  "
              f"risk={result['risk_level']:6s}  "
              f"({result['inference_ms']}ms)")

    return results


# ══════════════════════════════════════════════════════════════════════
#  Pretty printer
# ══════════════════════════════════════════════════════════════════════

def print_result(result: dict, code: str = "", func_name: str = ""):
    """Print a nicely formatted prediction result to the terminal."""
    label    = result.get("label", "ERROR")
    prob     = result.get("probability")
    risk     = result.get("risk_level", "UNKNOWN")
    conf     = result.get("confidence")
    nodes    = result.get("ast_nodes", "?")
    ms       = result.get("inference_ms", "?")
    error    = result.get("error")

    # Color by verdict
    if label == "VULNERABLE":
        color  = R
        icon   = "⚠ "
        bar_ch = "█"
    elif label == "CLEAN":
        color  = G
        icon   = "✓ "
        bar_ch = "█"
    else:
        color  = Y
        icon   = "? "
        bar_ch = "?"

    width = 58
    print()
    print(f"{B}{'─'*width}{RST}")
    if func_name:
        print(f"{W}  Function : {B}{func_name}{RST}")
    if code:
        preview = code.strip().splitlines()[0][:55]
        print(f"{W}  Code     : {DIM}{preview}...{RST}")
    print(f"{B}{'─'*width}{RST}")

    print(f"  {W}Verdict  :{RST}  {color}{icon}{label}{RST}")

    if error:
        print(f"  {R}Error    :{RST}  {error}")
        return

    # Probability bar
    if prob is not None:
        filled = int(prob * 30)
        bar    = bar_ch * filled + "░" * (30 - filled)
        print(f"  {W}Vuln prob:{RST}  [{color}{bar}{RST}]  {prob*100:.2f}%")
        clean_bar  = "█" * int(result['clean_prob'] * 30)
        clean_bar += "░" * (30 - len(clean_bar))
        print(f"  {W}Safe prob:{RST}  [{G}{clean_bar}{RST}]  {result['clean_prob']*100:.2f}%")

    # Risk badge
    risk_colors = {"HIGH": R, "MEDIUM": Y, "LOW": Y, "SAFE": G, "UNKNOWN": DIM}
    rc = risk_colors.get(risk, DIM)
    print(f"  {W}Risk     :{RST}  {rc}{risk}{RST}")

    if conf is not None:
        conf_bar = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
        print(f"  {W}Confidence:[{conf_bar}]  {conf*100:.1f}%{RST}")

    print(f"  {DIM}AST nodes: {nodes}   Inference: {ms}ms{RST}")
    print(f"{B}{'─'*width}{RST}")
    print()


# ══════════════════════════════════════════════════════════════════════
#  Function splitter (for --all_functions mode)
# ══════════════════════════════════════════════════════════════════════

def extract_functions_from_file(filepath: str) -> list[dict]:
    """
    Very lightweight C/C++ function extractor using Tree-Sitter.
    Falls back to whole-file prediction if extraction fails.
    """
    try:
        from graph_construction import _get_parser
        lang = "cpp" if filepath.endswith((".cpp", ".cc", ".cxx")) else "c"
        parser = _get_parser(lang)

        code = Path(filepath).read_text(encoding="utf-8", errors="replace")
        tree = parser.parse(code.encode("utf-8", errors="replace"))
        root = tree.root_node

        functions = []
        for node in root.children:
            if node.type == "function_definition":
                func_code = code[node.start_byte : node.end_byte]
                # Try to get function name
                name = ""
                for child in node.children:
                    if child.type == "function_declarator":
                        for c2 in child.children:
                            if c2.type == "identifier":
                                name = code[c2.start_byte : c2.end_byte]
                                break
                    if name:
                        break
                functions.append({"code": func_code, "func_name": name, "language": lang})

        if not functions:
            # Fallback: treat whole file as one snippet
            functions = [{"code": code, "func_name": Path(filepath).name, "language": lang}]

        return functions

    except Exception as e:
        code = Path(filepath).read_text(encoding="utf-8", errors="replace")
        lang = "cpp" if filepath.endswith((".cpp", ".cc", ".cxx")) else "c"
        return [{"code": code, "func_name": Path(filepath).name, "language": lang}]


# ══════════════════════════════════════════════════════════════════════
#  Interactive mode
# ══════════════════════════════════════════════════════════════════════

def interactive_mode(checkpoint_path: str, threshold: float):
    print(f"\n{B}{'═'*60}{RST}")
    print(f"{W}  GNN + CodeBERT Vulnerability Detector — Interactive Mode{RST}")
    print(f"{B}{'═'*60}{RST}")
    print(f"{DIM}  Paste C/C++ code and press Enter twice to predict.")
    print(f"  Type 'quit' or 'exit' to stop.")
    print(f"  Type 'threshold X' to change threshold (default: {threshold}){RST}\n")

    # Pre-load model
    load_model(checkpoint_path)

    while True:
        print(f"{B}Paste code (blank line to submit):{RST}")
        lines = []
        try:
            while True:
                line = input()
                if line.lower() in ("quit", "exit"):
                    print(f"\n{DIM}Goodbye.{RST}\n")
                    return
                if line.lower().startswith("threshold "):
                    try:
                        threshold = float(line.split()[1])
                        print(f"{G}Threshold set to {threshold}{RST}\n")
                        lines = []
                        break
                    except ValueError:
                        print(f"{R}Invalid threshold. Use e.g.: threshold 0.3{RST}")
                        lines = []
                        break
                if line == "" and lines:
                    break
                lines.append(line)
        except (EOFError, KeyboardInterrupt):
            print(f"\n{DIM}Goodbye.{RST}\n")
            return

        if not lines:
            continue

        code = "\n".join(lines)
        lang = "cpp" if any(kw in code for kw in ["::", "std::", "cout", "cin", "->",
                                                    "template", "class ", "namespace"]) else "c"
        result = predict_single(code, checkpoint_path, threshold, lang)
        print_result(result, code=code)


# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Predict vulnerability in C/C++ code using GNN + CodeBERT",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument("--code",          type=str,   default=None,
                    help="Inline code string to predict")
    ap.add_argument("--file",          type=str,   default=None,
                    help="Path to a .c or .cpp file")
    ap.add_argument("--all_functions", action="store_true",
                    help="Extract and predict every function in the file individually")
    ap.add_argument("--batch",         type=str,   default=None,
                    help="Path to .jsonl or .json file with {code, ...} entries")
    ap.add_argument("--interactive",   action="store_true",
                    help="Interactive mode — paste code and get instant results")
    ap.add_argument("--checkpoint",    type=str,   default=DEFAULT_CHECKPOINT,
                    help=f"Path to model checkpoint (default: {DEFAULT_CHECKPOINT})")
    ap.add_argument("--threshold",     type=float, default=DEFAULT_THRESHOLD,
                    help="Probability threshold for VULNERABLE label (default: 0.5)\n"
                         "Lower = more sensitive (catches more, more false alarms)\n"
                         "Recommended for security use: 0.3")
    ap.add_argument("--lang",          type=str,   default="auto",
                    choices=["auto", "c", "cpp"],
                    help="Language hint (default: auto-detect)")
    ap.add_argument("--output",        type=str,   default=None,
                    help="Save results to this JSON file")
    args = ap.parse_args()

    # ── Interactive mode ───────────────────────────────────────────────
    if args.interactive:
        interactive_mode(args.checkpoint, args.threshold)
        return

    results = []

    # ── Single inline code ─────────────────────────────────────────────
    if args.code:
        lang = args.lang if args.lang != "auto" else "c"
        result = predict_single(args.code, args.checkpoint, args.threshold, lang)
        print_result(result, code=args.code)
        results.append(result)

    # ── From file ──────────────────────────────────────────────────────
    elif args.file:
        if not Path(args.file).exists():
            print(f"{R}File not found: {args.file}{RST}")
            sys.exit(1)

        if args.all_functions:
            print(f"\nExtracting functions from {args.file} ...")
            functions = extract_functions_from_file(args.file)
            print(f"Found {len(functions)} function(s). Predicting...\n")
            for fn in functions:
                lang = fn.get("language", "c")
                if args.lang != "auto":
                    lang = args.lang
                result = predict_single(fn["code"], args.checkpoint, args.threshold, lang)
                print_result(result, code=fn["code"], func_name=fn.get("func_name", ""))
                result["func_name"] = fn.get("func_name", "")
                results.append(result)

            # Summary table
            vul_count = sum(1 for r in results if r["label"] == "VULNERABLE")
            print(f"{B}{'─'*58}{RST}")
            print(f"  SUMMARY: {len(functions)} functions analysed")
            print(f"  {R}VULNERABLE : {vul_count}{RST}")
            print(f"  {G}CLEAN      : {len(functions) - vul_count}{RST}")
            if functions:
                high = sum(1 for r in results if r.get("risk_level") == "HIGH")
                if high:
                    print(f"  {R}HIGH RISK  : {high}{RST}  ← inspect these first")
            print(f"{B}{'─'*58}{RST}\n")

        else:
            code = Path(args.file).read_text(encoding="utf-8", errors="replace")
            lang = "cpp" if args.file.endswith((".cpp",".cc",".cxx")) else "c"
            if args.lang != "auto":
                lang = args.lang
            result = predict_single(code, args.checkpoint, args.threshold, lang)
            print_result(result, code=code[:200], func_name=args.file)
            results.append(result)

    # ── Batch from JSONL/JSON ──────────────────────────────────────────
    elif args.batch:
        if not Path(args.batch).exists():
            print(f"{R}File not found: {args.batch}{RST}")
            sys.exit(1)

        samples = []
        with open(args.batch) as f:
            content = f.read().strip()
            if content.startswith("["):
                samples = json.loads(content)
            else:
                for line in content.splitlines():
                    if line.strip():
                        samples.append(json.loads(line))

        print(f"\nBatch predicting {len(samples)} samples...\n")
        results = predict_batch(samples, args.checkpoint, args.threshold)

        # Batch summary
        vul   = sum(1 for r in results if r["label"] == "VULNERABLE")
        clean = sum(1 for r in results if r["label"] == "CLEAN")
        avg_p = sum(r["probability"] for r in results if r["probability"]) / max(len(results),1)
        print(f"\n{B}{'═'*50}{RST}")
        print(f"  BATCH SUMMARY")
        print(f"{B}{'─'*50}{RST}")
        print(f"  Total samples : {len(results)}")
        print(f"  {R}Vulnerable    : {vul}  ({vul/len(results)*100:.1f}%){RST}")
        print(f"  {G}Clean         : {clean}  ({clean/len(results)*100:.1f}%){RST}")
        print(f"  Avg vuln prob : {avg_p*100:.2f}%")
        print(f"{B}{'═'*50}{RST}\n")

    else:
        ap.print_help()
        print(f"\n{Y}Examples:{RST}")
        print('  python predict.py --interactive')
        print('  python predict.py --code "void foo(char *p) {{ strcpy(buf, p); }}"')
        print('  python predict.py --file mycode.c --all_functions')
        print('  python predict.py --batch samples.jsonl --output results.json')
        return

    # ── Save output if requested ───────────────────────────────────────
    if args.output and results:
        # Remove non-serializable entries
        clean_results = []
        for r in results:
            clean_results.append({k: v for k, v in r.items()
                                   if isinstance(v, (str, int, float, bool, type(None)))})
        with open(args.output, "w") as f:
            json.dump(clean_results, f, indent=2)
        print(f"{G}Results saved → {args.output}{RST}")


if __name__ == "__main__":
    main()
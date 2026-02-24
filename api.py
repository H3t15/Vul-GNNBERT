"""
========================================================================
FLASK API — Vulnerability Prediction Backend
========================================================================
Exposes the GNN + CodeBERT model as a REST API your website can call.

Install:
    pip install flask flask-cors

Run:
    python api.py

Endpoints:
    POST /predict          — predict single code snippet
    POST /predict/batch    — predict multiple snippets
    GET  /health           — health check
    GET  /model/info       — model metadata

Your website sends:
    POST /predict
    Content-Type: application/json
    {"code": "void foo(...) { ... }", "language": "c", "threshold": 0.5}

Returns:
    {"label": "VULNERABLE", "probability": 0.87, "risk_level": "HIGH", ...}
"""

import json
import os
import sys
import time
import logging
from pathlib import Path
from functools import lru_cache

from flask import Flask, request, jsonify
from flask_cors import CORS

# ── Logging ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("vuln-api")

app = Flask(__name__)
CORS(app)   # allow requests from any origin (your website's domain)

# ── Config ─────────────────────────────────────────────────────────────
CHECKPOINT    = os.getenv("CHECKPOINT_PATH", "checkpoints/best_model.pt")
DEFAULT_THRESH= float(os.getenv("DEFAULT_THRESHOLD", "0.5"))
MAX_CODE_LEN  = 50_000   # chars — reject absurdly large inputs
MODEL_LOADED  = False


# ══════════════════════════════════════════════════════════════════════
#  Model loader (lazy — loads on first request, cached after that)
# ══════════════════════════════════════════════════════════════════════

_model   = None
_device  = None
_tok     = None


def get_model():
    global _model, _device, _tok, MODEL_LOADED
    if _model is not None:
        return _model, _device, _tok

    import torch
    from model import HybridVulnerabilityClassifier, CodeBERTTokenizerHelper

    if not Path(CHECKPOINT).exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT}\n"
            "Train the model first: python train.py ..."
        )

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Loading model on {_device} ...")
    t0 = time.time()

    _model = HybridVulnerabilityClassifier().to(_device)
    ckpt   = torch.load(CHECKPOINT, map_location=_device)
    _model.load_state_dict(ckpt["state_dict"])
    _model.eval()
    _tok   = CodeBERTTokenizerHelper()

    MODEL_LOADED = True
    log.info(f"Model ready in {time.time()-t0:.1f}s  (device={_device})")
    return _model, _device, _tok


# ══════════════════════════════════════════════════════════════════════
#  Core prediction logic
# ══════════════════════════════════════════════════════════════════════

def _detect_language(code: str, hint: str = "auto") -> str:
    """Auto-detect C vs C++ from code content."""
    if hint in ("c", "cpp"):
        return hint
    cpp_keywords = ["::", "std::", "cout", "cin", "template",
                    "class ", "namespace", "->", "#include <iostream>",
                    "nullptr", "auto ", "vector<"]
    return "cpp" if any(kw in code for kw in cpp_keywords) else "c"


def _risk_level(prob: float, threshold: float) -> str:
    if prob >= 0.80:   return "HIGH"
    if prob >= 0.60:   return "MEDIUM"
    if prob >= threshold: return "LOW"
    return "SAFE"


def run_prediction(code: str, language: str = "auto",
                   threshold: float = DEFAULT_THRESH) -> dict:
    """
    Full pipeline:
        raw code string
          → Tree-Sitter AST graph  (structural features)
          → CodeBERT tokens        (semantic features)
          → GNN + BERT → fusion → classifier
          → prediction dict
    """
    import torch
    import torch.nn.functional as F
    from graph_construction import code_to_pyg
    from torch_geometric.data import Batch

    code     = code.strip()
    language = _detect_language(code, language)

    model, device, tok = get_model()

    t0 = time.time()

    # ── Step 1: Build AST graph ────────────────────────────────────────
    try:
        graph = code_to_pyg(code, label=0, language=language)
        batch = Batch.from_data_list([graph]).to(device)
    except Exception as e:
        return {
            "success"     : False,
            "error"       : f"AST parsing failed: {str(e)}",
            "label"       : "ERROR",
            "probability" : None,
        }

    # ── Step 2: Tokenise for CodeBERT ─────────────────────────────────
    enc = tok.encode_batch([code], device=device)

    # ── Step 3: Model forward pass ────────────────────────────────────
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
        safe_prob = probs[0].item()

    elapsed_ms = round((time.time() - t0) * 1000, 1)

    return {
        "success"      : True,
        "label"        : "VULNERABLE" if vul_prob >= threshold else "CLEAN",
        "probability"  : round(vul_prob,  4),
        "clean_prob"   : round(safe_prob, 4),
        "confidence"   : round(abs(vul_prob - 0.5) * 2, 4),
        "risk_level"   : _risk_level(vul_prob, threshold),
        "threshold"    : threshold,
        "language"     : language,
        "ast_nodes"    : int(batch.num_nodes),
        "inference_ms" : elapsed_ms,
        "device"       : str(device),
    }


def extract_functions(code: str, language: str) -> list:
    """Split file into individual functions using Tree-Sitter."""
    try:
        from graph_construction import _get_parser
        parser = _get_parser(language)
        tree   = parser.parse(code.encode("utf-8", errors="replace"))
        root   = tree.root_node

        functions = []
        for node in root.children:
            if node.type == "function_definition":
                func_code = code[node.start_byte : node.end_byte]
                name = ""
                for child in node.children:
                    if child.type == "function_declarator":
                        for c2 in child.children:
                            if c2.type == "identifier":
                                name = code[c2.start_byte : c2.end_byte]
                                break
                    if name:
                        break
                functions.append({"func_name": name, "code": func_code})

        return functions if functions else [{"func_name": "whole_file", "code": code}]
    except Exception:
        return [{"func_name": "whole_file", "code": code}]


# ══════════════════════════════════════════════════════════════════════
#  API Routes
# ══════════════════════════════════════════════════════════════════════

@app.route("/health", methods=["GET"])
def health():
    """Health check — your frontend can ping this to check if API is up."""
    return jsonify({
        "status"      : "ok",
        "model_loaded": MODEL_LOADED,
        "checkpoint"  : CHECKPOINT,
    })


@app.route("/model/info", methods=["GET"])
def model_info():
    """Return model metadata."""
    ckpt_exists = Path(CHECKPOINT).exists()
    info = {
        "checkpoint"    : CHECKPOINT,
        "checkpoint_ok" : ckpt_exists,
        "default_threshold": DEFAULT_THRESH,
        "supported_languages": ["c", "cpp", "auto"],
        "max_code_length": MAX_CODE_LEN,
    }
    if ckpt_exists:
        import torch
        ckpt = torch.load(CHECKPOINT, map_location="cpu")
        info["trained_epoch"] = ckpt.get("epoch", "unknown")
        info["val_loss"]      = round(ckpt.get("val_loss", 0), 4)
    return jsonify(info)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict vulnerability for a single code snippet.

    Request body (JSON):
        {
            "code"      : "void foo(...) { ... }",   REQUIRED
            "language"  : "c" | "cpp" | "auto",      optional, default "auto"
            "threshold" : 0.5,                        optional, default 0.5
            "split_functions": false                  optional — split file into functions
        }

    Response:
        {
            "success"     : true,
            "label"       : "VULNERABLE" | "CLEAN",
            "probability" : 0.87,        (probability of being vulnerable)
            "clean_prob"  : 0.13,
            "confidence"  : 0.74,        (0=uncertain, 1=certain)
            "risk_level"  : "HIGH" | "MEDIUM" | "LOW" | "SAFE",
            "threshold"   : 0.5,
            "language"    : "c",
            "ast_nodes"   : 203,
            "inference_ms": 312.4,
            "device"      : "cuda"
        }
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"success": False, "error": "Request body must be JSON"}), 400

    code = data.get("code", "").strip()
    if not code:
        return jsonify({"success": False, "error": "Missing required field: code"}), 400
    if len(code) > MAX_CODE_LEN:
        return jsonify({"success": False,
                        "error": f"Code too long ({len(code)} chars). Max: {MAX_CODE_LEN}"}), 400

    language  = data.get("language", "auto")
    threshold = float(data.get("threshold", DEFAULT_THRESH))
    threshold = max(0.01, min(0.99, threshold))   # clamp to valid range
    split     = bool(data.get("split_functions", False))

    try:
        if split:
            lang = _detect_language(code, language)
            functions = extract_functions(code, lang)
            results   = []
            for fn in functions:
                r = run_prediction(fn["code"], language, threshold)
                r["func_name"] = fn["func_name"]
                results.append(r)

            vul_count = sum(1 for r in results if r.get("label") == "VULNERABLE")
            return jsonify({
                "success"    : True,
                "mode"       : "multi_function",
                "total"      : len(results),
                "vulnerable" : vul_count,
                "clean"      : len(results) - vul_count,
                "results"    : results,
            })
        else:
            result = run_prediction(code, language, threshold)
            log.info(f"predict  label={result['label']}  "
                     f"prob={result['probability']:.3f}  "
                     f"lang={result['language']}  "
                     f"nodes={result['ast_nodes']}  "
                     f"ms={result['inference_ms']}")
            return jsonify(result)

    except FileNotFoundError as e:
        return jsonify({"success": False, "error": str(e)}), 503
    except Exception as e:
        log.exception("Prediction error")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Predict vulnerability for multiple code snippets at once.

    Request body (JSON):
        {
            "samples": [
                {"code": "...", "language": "c",   "id": "func1"},
                {"code": "...", "language": "cpp", "id": "func2"}
            ],
            "threshold": 0.5
        }
    """
    data = request.get_json(silent=True)
    if not data or "samples" not in data:
        return jsonify({"success": False, "error": "Missing field: samples"}), 400

    samples   = data["samples"]
    threshold = float(data.get("threshold", DEFAULT_THRESH))

    if not isinstance(samples, list) or len(samples) == 0:
        return jsonify({"success": False, "error": "samples must be a non-empty list"}), 400
    if len(samples) > 100:
        return jsonify({"success": False, "error": "Max 100 samples per batch"}), 400

    results = []
    for s in samples:
        code = s.get("code", "").strip()
        if not code:
            results.append({"success": False, "error": "empty code", "id": s.get("id")})
            continue
        r       = run_prediction(code, s.get("language", "auto"), threshold)
        r["id"] = s.get("id", "")
        results.append(r)

    vul = sum(1 for r in results if r.get("label") == "VULNERABLE")
    return jsonify({
        "success"    : True,
        "total"      : len(results),
        "vulnerable" : vul,
        "clean"      : len(results) - vul,
        "results"    : results,
    })


# ══════════════════════════════════════════════════════════════════════
#  Startup
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host",      default="0.0.0.0",  help="Host (default: 0.0.0.0)")
    ap.add_argument("--port",      default=5000, type=int, help="Port (default: 5000)")
    ap.add_argument("--preload",   action="store_true",
                    help="Load model at startup instead of on first request")
    ap.add_argument("--debug",     action="store_true")
    args = ap.parse_args()

    if args.preload:
        log.info("Pre-loading model...")
        get_model()

    log.info(f"Starting API server on http://{args.host}:{args.port}")
    log.info(f"Checkpoint : {CHECKPOINT}")
    log.info(f"Threshold  : {DEFAULT_THRESH}")
    log.info("")
    log.info("Endpoints:")
    log.info("  GET  /health")
    log.info("  GET  /model/info")
    log.info("  POST /predict")
    log.info("  POST /predict/batch")

    app.run(host=args.host, port=args.port, debug=args.debug)
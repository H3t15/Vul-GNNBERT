"""
========================================================================
GRAPH CONSTRUCTION  (Tree-Sitter AST -> PyG Data)
========================================================================
Compatible with ALL tree-sitter versions (0.20 - 0.24+).

Run standalone test:
    python graph_construction.py

Install (recommended pinned versions):
    pip uninstall tree-sitter tree-sitter-c tree-sitter-cpp -y
    pip install "tree-sitter==0.21.3" "tree-sitter-c==0.21.4" "tree-sitter-cpp==0.22.3"
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional, Dict, List

import torch
from torch_geometric.data import Data


# ======================================================================
#  Tree-Sitter version-agnostic setup
# ======================================================================
#
#  tree-sitter has broken its Python API multiple times:
#
#  Version  | language() returns       | How to build Parser
#  ---------|--------------------------|------------------------------
#  0.20.x   | raw grammar capsule      | Parser(); p.set_language(Language(cap,name))
#  0.21.x   | raw grammar capsule      | Parser(Language(cap))
#  0.22.x   | raw grammar capsule      | Parser(Language(cap, name))
#  0.23.x+  | READY Language object    | Parser(lang)
#
#  KEY DIAGNOSTIC: repr() of the capsule tells you which case you have:
#    "tree_sitter.Language" in repr  ->  already a Language, use directly
#    anything else                   ->  raw grammar, must wrap in Language()
#
# ======================================================================


def _build_language(raw):
    """
    Given whatever tree_sitter_c.language() returns, produce a usable
    Language object for constructing a Parser.

    Case A: raw is already a complete Language object
            (capsule repr contains "tree_sitter.Language")
            -> return it directly, no wrapping

    Case B: raw is a raw grammar capsule
            -> wrap in Language(raw, name) or Language(raw)
    """
    from tree_sitter import Language

    # Detect case A
    if "tree_sitter.Language" in repr(raw):
        return raw          # already usable, do NOT double-wrap

    # Case B: raw grammar — try Language(raw, name) first (0.22.x)
    try:
        return Language(raw, "c")
    except TypeError:
        pass

    # Fallback: Language(raw) — 0.21.x
    try:
        return Language(raw)
    except TypeError:
        pass

    raise RuntimeError(
        "Cannot construct a tree-sitter Language object.\n"
        "Fix:\n"
        "  pip uninstall tree-sitter tree-sitter-c tree-sitter-cpp -y\n"
        "  pip install tree-sitter==0.21.3 tree-sitter-c==0.21.4 tree-sitter-cpp==0.22.3"
    )


def _make_parser(lang):
    """
    Create a Parser configured for `lang` and VERIFY it actually works
    by parsing a trivial snippet. This catches silent failures where
    Parser(lang) succeeds but the language is not bound (tree-sitter 0.21.x).

    Correct order for 0.21.3:
      Parser()  +  set_language(lang)   <- primary
      Parser(lang)                      <- fallback (0.22.x / 0.23.x)
      Parser()  +  .language = lang     <- fallback (some 0.23.x builds)
    """
    from tree_sitter import Parser

    test_code = b"int x = 0;"

    def _try(p) -> bool:
        """Return True if this parser can actually parse C."""
        try:
            tree = p.parse(test_code)
            # A valid parse has no errors and produces at least one node
            return tree.root_node is not None and not tree.root_node.has_error
        except Exception:
            return False

    # Form 1: Parser() + set_language()  ->  tree-sitter 0.21.x (CORRECT for 0.21.3)
    try:
        p = Parser()
        p.set_language(lang)
        if _try(p):
            return p
    except Exception:
        pass

    # Form 2: Parser(lang)  ->  0.22.x / 0.23.x
    try:
        p = Parser(lang)
        if _try(p):
            return p
    except Exception:
        pass

    # Form 3: Parser() + .language = lang  ->  some 0.23.x builds
    try:
        p = Parser()
        p.language = lang
        if _try(p):
            return p
    except Exception:
        pass

    raise RuntimeError(
        "Could not create a working tree-sitter Parser.\n"
        "Fix:\n"
        "  pip uninstall tree-sitter tree-sitter-c tree-sitter-cpp -y\n"
        "  pip install tree-sitter==0.21.3 tree-sitter-c==0.21.4 tree-sitter-cpp==0.22.3"
    )


# Module-level parser cache (built once, reused across calls)
_PARSER_CACHE: Dict[str, object] = {}


def _get_parser(language: str):
    """Return a cached Parser for 'c' or 'cpp'."""
    if not _PARSER_CACHE:
        try:
            import tree_sitter_c
            import tree_sitter_cpp
        except ImportError:
            raise ImportError("Run: pip install tree-sitter-c tree-sitter-cpp")

        c_lang   = _build_language(tree_sitter_c.language())
        cpp_lang = _build_language(tree_sitter_cpp.language())

        _PARSER_CACHE["c"]   = _make_parser(c_lang)
        _PARSER_CACHE["cpp"] = _make_parser(cpp_lang)

    return _PARSER_CACHE[language]


# ======================================================================
#  Node type vocabulary
# ======================================================================

_NODE_TYPES = [
    "UNK",
    "function_definition", "parameter_declaration", "declaration",
    "struct_specifier", "enum_specifier", "typedef_declaration",
    "compound_statement", "if_statement", "else_clause",
    "for_statement", "while_statement", "do_statement",
    "return_statement", "break_statement", "continue_statement",
    "expression_statement", "labeled_statement", "goto_statement",
    "switch_statement", "case_statement",
    "binary_expression", "unary_expression", "assignment_expression",
    "call_expression", "subscript_expression", "field_expression",
    "cast_expression", "conditional_expression", "comma_expression",
    "pointer_expression",
    "identifier", "number_literal", "string_literal", "char_literal",
    "null", "true", "false",
    "type_identifier", "primitive_type", "sized_type_specifier",
    "pointer_declarator", "array_declarator",
    "comment", "ERROR",
]
NODE2IDX: Dict[str, int] = {t: i for i, t in enumerate(_NODE_TYPES)}
VOCAB_SIZE = len(_NODE_TYPES)


def node_type_to_idx(node_type: str) -> int:
    return NODE2IDX.get(node_type, 0)


# ======================================================================
#  Graph data structure
# ======================================================================

MAX_NODES = 512


@dataclass
class ASTGraph:
    node_types: List[int] = field(default_factory=list)
    src_edges:  List[int] = field(default_factory=list)
    dst_edges:  List[int] = field(default_factory=list)
    num_nodes:  int = 0


# ======================================================================
#  AST traversal
# ======================================================================

def _traverse(node, graph: ASTGraph, parent_idx: Optional[int]):
    if graph.num_nodes >= MAX_NODES:
        return
    idx = graph.num_nodes
    graph.node_types.append(node_type_to_idx(node.type))
    graph.num_nodes += 1
    if parent_idx is not None:
        graph.src_edges.extend([parent_idx, idx])
        graph.dst_edges.extend([idx, parent_idx])
    for child in node.children:
        if graph.num_nodes >= MAX_NODES:
            break
        _traverse(child, graph, parent_idx=idx)


def _add_sibling_edges(node, graph: ASTGraph, node_map: Dict):
    children = [c for c in node.children if not c.is_named or c.child_count > 0]
    ids = [node_map.get(id(c)) for c in children]
    ids = [i for i in ids if i is not None and i < MAX_NODES]
    for a, b in zip(ids, ids[1:]):
        graph.src_edges.extend([a, b])
        graph.dst_edges.extend([b, a])
    for child in node.children:
        _add_sibling_edges(child, graph, node_map)


# ======================================================================
#  Public API
# ======================================================================

def build_ast_graph(code: str, language: str = "c") -> ASTGraph:
    """Parse C/C++ code with Tree-Sitter and return an ASTGraph."""
    parser = _get_parser(language)
    tree = parser.parse(code.encode("utf-8", errors="replace"))
    root = tree.root_node

    graph = ASTGraph()
    _traverse(root, graph, parent_idx=None)

    # Second pass for sibling edges
    node_map: Dict[int, int] = {}
    counter = [0]

    def _map(n):
        if counter[0] >= MAX_NODES:
            return
        node_map[id(n)] = counter[0]
        counter[0] += 1
        for c in n.children:
            _map(c)

    _map(root)
    _add_sibling_edges(root, graph, node_map)
    return graph


def ast_graph_to_pyg(graph: ASTGraph, label: int) -> Data:
    """Convert ASTGraph to torch_geometric Data."""
    x = torch.tensor(graph.node_types, dtype=torch.long).unsqueeze(1)
    if graph.src_edges:
        edge_index = torch.tensor([graph.src_edges, graph.dst_edges], dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    y = torch.tensor([label], dtype=torch.long)
    return Data(x=x, edge_index=edge_index, y=y, num_nodes=graph.num_nodes)


def code_to_pyg(code: str, label: int, language: str = "c") -> Data:
    return ast_graph_to_pyg(build_ast_graph(code, language), label)


def build_pyg_dataset(jsonl_path: str, split: str = "train") -> List[Data]:
    dataset, errors = [], 0

    def _detect_lang(s):
        return "cpp" if s.get("file_path", "").endswith((".cpp", ".cc", ".cxx")) else "c"

    with open(jsonl_path) as f:
        for line in f:
            s = json.loads(line.strip())
            if s.get("split") != split:
                continue
            try:
                data = code_to_pyg(s["code"], s["label"], _detect_lang(s))
                data.raw_code = s["code"]
                data.cve_id   = s.get("cve_id", "")
                dataset.append(data)
            except Exception:
                errors += 1

    print(f"[Graph Build] split={split} -> {len(dataset)} samples  ({errors} errors)")
    return dataset


# ======================================================================
#  Self-test
# ======================================================================

if __name__ == "__main__":
    import importlib.metadata

    print("-" * 55)
    print("Tree-sitter version info:")
    for pkg in ("tree-sitter", "tree-sitter-c", "tree-sitter-cpp"):
        try:
            v = importlib.metadata.version(pkg)
            print(f"  {pkg:28s}: {v}")
        except Exception:
            print(f"  {pkg:28s}: (version unknown)")
    print("-" * 55)

    import tree_sitter_c as _tsc
    raw = _tsc.language()
    already = "tree_sitter.Language" in repr(raw)
    print(f"\ntree_sitter_c.language() -> {repr(raw)[:70]}")
    print(f"Is pre-built Language object: {already}")
    print(f"Strategy: {'use capsule directly' if already else 'wrap in Language()'}")

    sample = """
    int vulnerable_func(char *input) {
        char buf[64];
        int len = strlen(input);
        if (len > 64) { strcpy(buf, input); }
        return 0;
    }
    """

    print("\nBuilding AST graph...")
    try:
        graph = build_ast_graph(sample, language="c")
        data  = ast_graph_to_pyg(graph, label=1)
        print(f"  Nodes   : {data.num_nodes}")
        print(f"  Edges   : {data.edge_index.shape[1]}")
        print(f"  x shape : {data.x.shape}")
        print(f"  y       : {data.y}")
        print("\n  Graph construction OK")
        print("  Next step: python model.py")
    except Exception as e:
        print(f"\n  FAILED: {e}")
        print("\nTry reinstalling:")
        print("  pip uninstall tree-sitter tree-sitter-c tree-sitter-cpp -y")
        print("  pip install tree-sitter==0.21.3 tree-sitter-c==0.21.4 tree-sitter-cpp==0.22.3")
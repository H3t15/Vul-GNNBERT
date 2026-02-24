"""
========================================================================
STEP 4 — HYBRID MODEL: CodeBERT + GNN
========================================================================
Architecture overview:
  ┌─────────────────────────────────────┐
  │  Raw Code                           │
  │     ├── CodeBERT Encoder            │  semantic path
  │     │     └── [CLS] embedding 768d  │
  │     └── Tree-Sitter AST             │
  │           └── GNN (GAT/GCN)         │  structural path
  │                 └── graph embedding  │
  │                                     │
  │  Fusion: concat → MLP → sigmoid     │
  └─────────────────────────────────────┘
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATConv, GCNConv, global_mean_pool, global_max_pool
from transformers import AutoModel, AutoTokenizer


# ── Constants ──────────────────────────────────────────────────────────

CODEBERT_MODEL = "microsoft/codebert-base"
VOCAB_SIZE = 46        # AST node type vocab from graph_construction.py
NODE_EMBD   = 64       # node embedding dimension
GNN_HIDDEN  = 128
GNN_OUT     = 256
CODEBERT_DIM = 768
FUSION_HIDDEN = 256
NUM_CLASSES  = 2


# ── 1. GNN Branch ──────────────────────────────────────────────────────

class ASTGNNEncoder(nn.Module):
    """
    2-layer Graph Attention Network (GAT) over AST.
    
    Input : batch of PyG Data with x = node type indices (N, 1)
    Output: graph-level embedding (B, GNN_OUT)
    """

    def __init__(
        self,
        vocab_size : int = VOCAB_SIZE,
        node_embd  : int = NODE_EMBD,
        hidden_dim : int = GNN_HIDDEN,
        out_dim    : int = GNN_OUT,
        heads      : int = 4,
        dropout    : float = 0.2,
    ):
        super().__init__()
        self.node_emb = nn.Embedding(vocab_size, node_embd, padding_idx=0)
        # GAT layer 1: (node_embd) → (hidden_dim)
        self.gat1 = GATConv(
            in_channels=node_embd,
            out_channels=hidden_dim // heads,
            heads=heads,
            dropout=dropout,
            concat=True,   # output dim = hidden_dim
        )
        # GAT layer 2: (hidden_dim) → (out_dim // heads * heads)
        self.gat2 = GATConv(
            in_channels=hidden_dim,
            out_channels=out_dim // heads,
            heads=heads,
            dropout=dropout,
            concat=True,
        )
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout)

        self._out_dim = out_dim  # actual: out_dim (heads already collapsed)

    @property
    def out_dim(self):
        return self._out_dim

    def forward(self, x, edge_index, batch):
        # x: (N, 1) long tensor of node type indices
        x = self.node_emb(x.squeeze(-1))          # (N, node_embd)
        x = self.gat1(x, edge_index)               # (N, hidden_dim)
        x = self.bn1(x)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.gat2(x, edge_index)               # (N, out_dim)
        x = self.bn2(x)
        x = F.elu(x)

        # Readout: concat of mean and max pooling
        x_mean = global_mean_pool(x, batch)        # (B, out_dim)
        x_max  = global_max_pool(x,  batch)        # (B, out_dim)
        return torch.cat([x_mean, x_max], dim=-1)  # (B, out_dim * 2)


# ── 2. CodeBERT Branch ─────────────────────────────────────────────────

class CodeBERTEncoder(nn.Module):
    """
    Wraps microsoft/codebert-base.
    
    Input : (input_ids, attention_mask) — (B, L)
    Output: [CLS] token embedding      — (B, 768)
    
    By default the first 6 layers are frozen to reduce VRAM usage on
    consumer GPUs. Set freeze_layers=0 to fine-tune all layers.
    """

    def __init__(self, freeze_layers: int = 8):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(CODEBERT_MODEL)

        # Freeze first N transformer layers
        if freeze_layers > 0:
            modules_to_freeze = [
                self.encoder.embeddings,
                *self.encoder.encoder.layer[:freeze_layers],
            ]
            for m in modules_to_freeze:
                for p in m.parameters():
                    p.requires_grad = False

        self.out_dim = self.encoder.config.hidden_size  # 768

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]   # [CLS]


# ── 3. Fusion + Classifier ─────────────────────────────────────────────

class HybridVulnerabilityClassifier(nn.Module):
    """
    Hybrid GNN + CodeBERT vulnerability classifier.
    
    Forward signature:
        input_ids       : (B, seq_len)     — CodeBERT tokens
        attention_mask  : (B, seq_len)
        x               : (N_total, 1)     — batched graph node types
        edge_index      : (2, E_total)     — batched graph edges
        batch           : (N_total,)       — node → graph mapping
        
    Returns:
        logits : (B, 2)
    """

    def __init__(
        self,
        freeze_codebert_layers: int = 8,
        gnn_out_dim           : int = GNN_OUT,
        fusion_hidden         : int = FUSION_HIDDEN,
        dropout               : float = 0.3,
    ):
        super().__init__()

        self.gnn       = ASTGNNEncoder(out_dim=gnn_out_dim)
        self.codebert  = CodeBERTEncoder(freeze_layers=freeze_codebert_layers)

        gnn_feat_dim  = gnn_out_dim * 2       # mean + max pool
        bert_feat_dim = self.codebert.out_dim  # 768
        fusion_in_dim = gnn_feat_dim + bert_feat_dim

        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, fusion_hidden),
            nn.LayerNorm(fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, fusion_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden // 2, NUM_CLASSES),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.fusion.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        input_ids     : torch.Tensor,
        attention_mask: torch.Tensor,
        x             : torch.Tensor,
        edge_index    : torch.Tensor,
        batch         : torch.Tensor,
    ) -> torch.Tensor:
        # Structural path
        gnn_feat  = self.gnn(x, edge_index, batch)        # (B, gnn_out * 2)
        # Semantic path
        bert_feat = self.codebert(input_ids, attention_mask)  # (B, 768)
        # Fusion
        combined  = torch.cat([gnn_feat, bert_feat], dim=-1)  # (B, gnn_out*2 + 768)
        logits    = self.fusion(combined)                  # (B, 2)
        return logits

    def predict_proba(self, *args, **kwargs) -> torch.Tensor:
        """Return class probabilities (B, 2)."""
        with torch.no_grad():
            logits = self.forward(*args, **kwargs)
            return torch.softmax(logits, dim=-1)


# ── 4. Tokeniser helper ────────────────────────────────────────────────

class CodeBERTTokenizerHelper:
    """
    Wraps AutoTokenizer for CodeBERT.
    
    Long functions (> 512 tokens) are handled with a sliding window:
    we take the FIRST window only (beginning of function is typically
    most informative for vulnerability classification).
    """

    MAX_LEN = 512

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(CODEBERT_MODEL)

    def encode_batch(
        self,
        codes      : list[str],
        device     : torch.device = torch.device("cpu"),
    ) -> dict:
        enc = self.tok(
            codes,
            padding       ="max_length",
            truncation    =True,
            max_length    =self.MAX_LEN,
            return_tensors="pt",
        )
        return {k: v.to(device) for k, v in enc.items()}


# ── Quick sanity check ─────────────────────────────────────────────────

if __name__ == "__main__":
    from torch_geometric.data import Batch, Data

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Fake a tiny batch of 2 graphs
    def _fake_data(n_nodes=10, n_edges=18, label=1):
        x = torch.randint(0, VOCAB_SIZE, (n_nodes, 1))
        ei = torch.randint(0, n_nodes, (2, n_edges))
        return Data(x=x, edge_index=ei, y=torch.tensor([label]))

    batch = Batch.from_data_list([_fake_data(10, 18, 1), _fake_data(15, 22, 0)])
    batch = batch.to(device)

    codes = ["int foo() { return 0; }", "void bar(char *p) { *p = 0; }"]

    tok = CodeBERTTokenizerHelper()
    enc = tok.encode_batch(codes, device=device)

    model = HybridVulnerabilityClassifier().to(device)
    logits = model(
        input_ids      = enc["input_ids"],
        attention_mask = enc["attention_mask"],
        x              = batch.x,
        edge_index     = batch.edge_index,
        batch          = batch.batch,
    )
    print(f"Logits shape: {logits.shape}")  # (2, 2)
    print("✅  Model forward pass OK")

    total_params = sum(p.numel() for p in model.parameters())
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params     : {total_params:,}")
    print(f"Trainable params : {trainable:,}")

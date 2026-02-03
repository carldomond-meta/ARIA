#!/usr/bin/env python3
"""
ARIA: Adaptive Ranking with Infini-Attention

Dual-head architecture for code quality prediction with Test-Time Training (TTT)
and Infini-Attention memory for scaling to 700+ solutions.

Architecture:
    ┌──────────────────┐
    │ PRETRAINED       │
    │ ENCODER          │
    └────────┬─────────┘
             │
        ┌────┴────┐
        │ MEMORY  │  ← Infini-Attention (O(d²) scaling)
        └────┬────┘
             │
        ┌────┴────┐
        │ FUSION  │
        └────┬────┘
             │
    ┌────────┼────────┐
    ▼                 ▼
┌───────┐        ┌───────┐
│RANKING│        │  MSE  │
│ HEAD  │        │ HEAD  │
└───────┘        └───────┘

- Ranking head: For candidate selection (which solution is better?)
- MSE head: For score prediction (what score will this achieve?)

Usage:
    python aria.py --base_dir /path/to/data --eval_task denoising --sequential
"""

import argparse
import copy
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.optim import AdamW
except ImportError:
    print("ERROR: PyTorch required. pip install torch")
    sys.exit(1)

# Import data loader and metrics
sys.path.insert(0, str(Path(__file__).parent.parent))
import importlib.util

loader_path = Path(__file__).parent.parent / "data" / "loader.py"
spec = importlib.util.spec_from_file_location("loader", loader_path)
loader_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader_module)
load_all_runs = loader_module.load_all_runs

metrics_path = Path(__file__).parent.parent / "eval" / "metrics.py"
spec = importlib.util.spec_from_file_location("metrics", metrics_path)
metrics_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics_module)
ranking_accuracy = metrics_module.ranking_accuracy
mse_metric = metrics_module.mse
spearman_correlation = metrics_module.spearman_correlation


# Data directories
DATA_DIRS = [
    "1june_rpc_replay_tree_15workers_15agents",
    "1june_rpc_replay_tree_13workers_15agents",
    "4june_rpc_replay_tree_11workers_15agents",
    "4june_rpc_replay_tree_7workers_15agents",
    "rpc_replay_tree_15workers_15agents",
    "rpc_replay_tree_11workers_15agents",
    "rpc_replay_tree_9workers_15agents",
    "rpc_replay_tree_7workers_15agents",
]


# =============================================================================
# MODELS
# =============================================================================


class SimpleMLP(nn.Module):
    """Simple MLP encoder for code embeddings."""

    def __init__(self, vocab_size=50000, embed_dim=256, hidden_dim=512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.encoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.output_dim = hidden_dim

    def forward(self, input_ids, attention_mask=None):
        embedded = self.embedding(input_ids)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (embedded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        else:
            pooled = embedded.mean(dim=1)
        return self.encoder(pooled)


class LinearAttentionMemory(nn.Module):
    """
    Infini-Attention memory module.

    Enables O(d²) scaling instead of O(N²) by computing K @ V first,
    producing a fixed-size memory matrix independent of sequence length.
    """

    def __init__(self, d_model, n_heads=8, dropout=0.1, decay=0.7):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.decay = decay
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.beta = nn.Parameter(torch.zeros(n_heads))
        self.dropout = nn.Dropout(dropout)
        self.memory = None
        self.z = None

    def reset_memory(self):
        self.memory = None
        self.z = None

    def _feature_map(self, x):
        return F.elu(x) + 1

    def _update_memory(self, K, V):
        sigma_K = self._feature_map(K)
        delta_M = torch.einsum("bhnd,bhnv->bhdv", sigma_K, V)
        delta_z = sigma_K.sum(dim=2)
        if self.memory is None:
            self.memory = delta_M
            self.z = delta_z
        else:
            self.memory = self.decay * self.memory + delta_M
            self.z = self.decay * self.z + delta_z

    def _retrieve_from_memory(self, Q):
        if self.memory is None:
            return torch.zeros_like(Q)
        sigma_Q = self._feature_map(Q)
        retrieved = torch.einsum("bhnd,bhdv->bhnv", sigma_Q, self.memory)
        normalizer = torch.einsum("bhnd,bhd->bhn", sigma_Q, self.z).unsqueeze(-1) + 1e-6
        return retrieved / normalizer

    def forward(self, x, update_memory=True, use_memory=True):
        batch, seq_len, _ = x.shape
        Q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(x).view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(x).view(batch, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        local_attn = F.softmax(torch.matmul(Q, K.transpose(-2, -1)) / (self.d_head**0.5), dim=-1)
        local_out = torch.matmul(self.dropout(local_attn), V)

        if use_memory and self.memory is not None:
            memory_out = self._retrieve_from_memory(Q)
            gate = torch.sigmoid(self.beta).view(1, -1, 1, 1)
            output = gate * memory_out + (1 - gate) * local_out
        else:
            output = local_out

        if update_memory:
            self._update_memory(K, V)

        return self.out_proj(output.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model))


class DualHeadModel(nn.Module):
    """
    Dual-head architecture for ranking and MSE prediction.

    Shared encoder + memory backbone with specialized heads:
    - Ranking head: Optimized with ranking loss for candidate selection
    - MSE head: Optimized with MSE loss for score prediction
    """

    def __init__(self, encoder, encoder_dim=512, n_heads=8, segment_size=50, head_hidden=256, decay=0.7):
        super().__init__()
        self.encoder = encoder
        self.encoder_dim = encoder_dim
        self.segment_size = segment_size
        self.memory = LinearAttentionMemory(encoder_dim, n_heads, decay=decay)
        self.fusion = nn.Sequential(nn.Linear(encoder_dim * 2, encoder_dim), nn.ReLU(), nn.Dropout(0.1))
        self.ranking_head = nn.Sequential(nn.Linear(encoder_dim, head_hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(head_hidden, 1))
        self.mse_head = nn.Sequential(nn.Linear(encoder_dim, head_hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(head_hidden, 1))

    def encode(self, input_ids, attention_mask):
        return self.encoder(input_ids, attention_mask)

    def build_memory(self, context_input_ids, context_attention_mask):
        self.memory.reset_memory()
        with torch.no_grad():
            context_embeddings = self.encode(context_input_ids, context_attention_mask)
            N = context_embeddings.size(0)
            for start in range(0, N, self.segment_size):
                end = min(start + self.segment_size, N)
                segment = context_embeddings[start:end].unsqueeze(0)
                self.memory(segment, update_memory=True, use_memory=False)

    def _get_fused(self, input_ids, attention_mask):
        query_emb = self.encode(input_ids, attention_mask)
        memory_context = self.memory(query_emb.unsqueeze(1), update_memory=False, use_memory=True).squeeze(1)
        return self.fusion(torch.cat([query_emb, memory_context], dim=-1))

    def forward(self, input_ids, attention_mask, head="ranking"):
        fused = self._get_fused(input_ids, attention_mask)
        if head == "ranking":
            return self.ranking_head(fused).squeeze(-1)
        return self.mse_head(fused).squeeze(-1)

    def forward_both(self, input_ids, attention_mask):
        fused = self._get_fused(input_ids, attention_mask)
        return self.ranking_head(fused).squeeze(-1), self.mse_head(fused).squeeze(-1)

    def clone_for_ttt(self):
        return copy.deepcopy(self)


# =============================================================================
# DATA
# =============================================================================


def format_node_input(node):
    parts = []
    if node.plan:
        parts.append(f"# Plan\n{node.plan}")
    if node.code:
        parts.append(f"# Code\n{node.code[:8000]}")
    return "\n\n".join(parts)


def simple_tokenize(text, vocab_size=50000, max_length=2048):
    tokens = [ord(c) % vocab_size for c in text[:max_length]]
    return torch.tensor(tokens + [0] * (max_length - len(tokens)))


def prepare_data(nodes):
    input_ids = torch.stack([simple_tokenize(format_node_input(n)) for n in nodes])
    attention_mask = (input_ids != 0).long()
    targets = torch.tensor([n.metric for n in nodes], dtype=torch.float32)
    return input_ids, attention_mask, targets


def create_split(nodes, holdout_fraction, seed):
    np.random.seed(seed)
    indices = np.random.permutation(len(nodes))
    holdout_size = int(len(nodes) * holdout_fraction)
    return [nodes[i] for i in indices[holdout_size:]], [nodes[i] for i in indices[:holdout_size]]


def load_data(base_dir, dir_list):
    task_nodes = defaultdict(list)
    for dir_name in dir_list:
        dir_path = Path(base_dir) / dir_name
        if not dir_path.exists():
            continue
        try:
            tasks = load_all_runs(str(dir_path))
            for task_name, task in tasks.items():
                if task.all_valid_nodes:
                    task_nodes[task_name].extend(task.all_valid_nodes)
        except Exception:
            pass
    return dict(task_nodes)


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================


def ranking_loss(predictions, targets, margin=0.1):
    n = predictions.size(0)
    if n < 2:
        return predictions.sum() * 0.0
    pred_i, pred_j = predictions.unsqueeze(1), predictions.unsqueeze(0)
    target_i, target_j = targets.unsqueeze(1), targets.unsqueeze(0)
    valid_pairs = target_i < target_j
    if not valid_pairs.any():
        return predictions.sum() * 0.0
    diff = pred_j - pred_i
    loss = F.relu(margin - diff)
    return (loss * valid_pairs.float()).sum() / valid_pairs.float().sum()


def mse_loss(predictions, targets):
    return F.mse_loss(predictions, targets)


# =============================================================================
# TRAINING
# =============================================================================


def pretrain_encoder(task_nodes, epochs, batch_size, lr, device):
    """Pretrain encoder on multi-task data using ranking loss."""
    all_examples = [(n, n.metric) for nodes in task_nodes.values() for n in nodes]

    class PretrainModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = SimpleMLP()
            self.head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))
        def forward(self, input_ids, attention_mask):
            return self.head(self.encoder(input_ids, attention_mask)).squeeze(-1)

    model = PretrainModel().to(device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=lr)
    n = len(all_examples)

    for epoch in range(epochs):
        indices = np.random.permutation(n)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, n, batch_size):
            batch_idx = indices[i:i + batch_size]
            batch = [all_examples[j] for j in batch_idx]
            input_ids = torch.stack([simple_tokenize(format_node_input(b[0])) for b in batch]).to(device)
            attention_mask = (input_ids != 0).long().to(device)
            metrics = torch.tensor([b[1] for b in batch], dtype=torch.float32).to(device)
            loss = ranking_loss(model(input_ids, attention_mask), metrics)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        print(f"  Pretrain epoch {epoch+1}/{epochs}: loss={epoch_loss/max(n_batches,1):.4f}")

    return model.encoder


def ttt_adapt(model, context_ids, context_mask, context_targets, ttt_steps, mse_steps, lr, batch_size, device):
    """
    Sequential TTT adaptation:
    1. Train encoder/memory/fusion with ranking loss (full ttt_steps)
    2. Train only MSE head (additional mse_steps)
    """
    adapted = model.clone_for_ttt().to(device)
    adapted.build_memory(context_ids.to(device), context_mask.to(device))
    n = context_ids.size(0)

    # Phase 1: Ranking
    for param in adapted.mse_head.parameters():
        param.requires_grad = False
    adapted.train()
    optimizer = AdamW([p for p in adapted.parameters() if p.requires_grad], lr=lr)

    for _ in range(ttt_steps):
        idx = torch.arange(n) if n <= batch_size else torch.randperm(n)[:batch_size]
        preds = adapted(context_ids[idx].to(device), context_mask[idx].to(device), head="ranking")
        loss = ranking_loss(preds, context_targets[idx].to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Phase 2: MSE head only
    for param in adapted.parameters():
        param.requires_grad = False
    for param in adapted.mse_head.parameters():
        param.requires_grad = True
    optimizer = AdamW(adapted.mse_head.parameters(), lr=lr)

    for _ in range(mse_steps):
        idx = torch.arange(n) if n <= batch_size else torch.randperm(n)[:batch_size]
        preds = adapted(context_ids[idx].to(device), context_mask[idx].to(device), head="mse")
        loss = mse_loss(preds, context_targets[idx].to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    adapted.eval()
    return adapted


# =============================================================================
# MAIN
# =============================================================================


def run_aria(base_dir, eval_task="denoising", pretrain_epochs=10, ttt_steps=100, mse_steps=50,
             lr=1e-3, decay=0.7, seed=42, skip_pretrain=False, device=None):
    """Run ARIA: Adaptive Ranking with Infini-Attention."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("ARIA: Adaptive Ranking with Infini-Attention")
    print("=" * 60)
    print(f"Device: {device}, Decay: {decay}, TTT steps: {ttt_steps}, MSE steps: {mse_steps}")

    # Load data
    print("\nLoading data...")
    all_task_nodes = load_data(base_dir, DATA_DIRS)
    pretrain_tasks = {k: v for k, v in all_task_nodes.items() if eval_task.lower() not in k.lower()}
    eval_nodes = [n for k, v in all_task_nodes.items() if eval_task.lower() in k.lower() for n in v]

    print(f"  Pretrain: {len(pretrain_tasks)} tasks, {sum(len(v) for v in pretrain_tasks.values())} nodes")
    print(f"  Eval: {len(eval_nodes)} nodes")

    # Prepare eval data
    context, holdout = create_split(eval_nodes, 0.2, seed)
    context_ids, context_mask, context_targets = prepare_data(context)
    holdout_ids, holdout_mask, _ = prepare_data(holdout)
    targets_np = np.array([n.metric for n in holdout])
    target_min, target_max = targets_np.min(), targets_np.max()
    targets_norm = (targets_np - target_min) / (target_max - target_min) if target_max > target_min else np.zeros_like(targets_np)

    # Pretrain or random init
    if skip_pretrain:
        print("\nUsing random initialization...")
        encoder = SimpleMLP()
    else:
        print("\nPretraining encoder...")
        encoder = pretrain_encoder(pretrain_tasks, pretrain_epochs, 32, 1e-4, device)

    # Create and adapt model
    print("\nRunning TTT adaptation...")
    model = DualHeadModel(copy.deepcopy(encoder), decay=decay)
    adapted = ttt_adapt(model, context_ids, context_mask, context_targets, ttt_steps, mse_steps, lr, 8, device)

    # Evaluate
    print("\nEvaluating...")
    adapted.eval()
    with torch.no_grad():
        rank_preds, mse_preds = adapted.forward_both(holdout_ids.to(device), holdout_mask.to(device))
        rank_preds, mse_preds = rank_preds.cpu().numpy(), mse_preds.cpu().numpy()

    def normalize(p):
        return (p - p.min()) / (p.max() - p.min()) if p.max() > p.min() else np.zeros_like(p)

    results = {
        "ranking_head": {
            "ranking": ranking_accuracy(rank_preds, targets_np),
            "spearman": spearman_correlation(rank_preds, targets_np),
            "mse": mse_metric(normalize(rank_preds), targets_norm),
        },
        "mse_head": {
            "ranking": ranking_accuracy(mse_preds, targets_np),
            "spearman": spearman_correlation(mse_preds, targets_np),
            "mse": mse_metric(normalize(mse_preds), targets_norm),
        },
    }

    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"\nRanking Head: {results['ranking_head']['ranking']*100:.1f}% ranking, {results['ranking_head']['mse']:.4f} MSE")
    print(f"MSE Head:     {results['mse_head']['ranking']*100:.1f}% ranking, {results['mse_head']['mse']:.4f} MSE")
    print(f"\nUse ranking_head for candidate selection, mse_head for score prediction.")

    return results


def main():
    parser = argparse.ArgumentParser(description="ARIA: Adaptive Ranking with Infini-Attention")
    parser.add_argument("--base_dir", type=str, required=True, help="Base directory containing data")
    parser.add_argument("--eval_task", type=str, default="denoising", help="Task to evaluate on")
    parser.add_argument("--pretrain_epochs", type=int, default=10)
    parser.add_argument("--ttt_steps", type=int, default=100, help="TTT steps for ranking training")
    parser.add_argument("--mse_steps", type=int, default=50, help="Additional steps for MSE head")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--decay", type=float, default=0.7, help="Memory decay parameter")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_pretrain", action="store_true", help="Skip pretraining, use random init")
    args = parser.parse_args()

    run_aria(
        base_dir=args.base_dir,
        eval_task=args.eval_task,
        pretrain_epochs=args.pretrain_epochs,
        ttt_steps=args.ttt_steps,
        mse_steps=args.mse_steps,
        lr=args.lr,
        decay=args.decay,
        seed=args.seed,
        skip_pretrain=args.skip_pretrain,
    )


if __name__ == "__main__":
    main()

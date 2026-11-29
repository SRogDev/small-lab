"""Tiny Shakespeare from scratch — nanoGPT-style tiny transformer.

A complete, minimal training cycle for practice: download Tiny Shakespeare,
tokenize it at character level, train a small decoder-only transformer from
random initialization, evaluate it, and sample text from it.

Data: Tiny Shakespeare (~1 MB of Shakespeare's plays).
  Source: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
  License: public domain — William Shakespeare died in 1616; this file is
  the standard copy used by Karpathy's nanoGPT.

Model: decoder-only transformer, character-level, modern Llama-style
recipe — the lab's canonical baseline. Two sizes are trained under the
same budget so their validation losses can be compared:
  small: 4 layers, 4 heads, 128-dim, ~0.80M parameters
  big:   6 layers, 6 heads, 192-dim, ~2.67M parameters

Baseline architecture (the reference every future architecture in this
repo is compared against):
  - decoder-only, pre-norm blocks
  - causal multi-head attention (MHA) with RoPE on q and k
  - RMSNorm (no mean-centering, no bias) instead of LayerNorm
  - SwiGLU MLP (gated, SiLU) with hidden dim from the Llama rule
    round_up(2/3 * 4 * n_embd) to a multiple of 8
  - no learned position embeddings (RoPE carries position)
  - no biases anywhere; tied input/output embeddings

Usage (from the repository root):
  python experiments/tiny-shakespeare-from-scratch/train.py --steps 2000
  python experiments/tiny-shakespeare-from-scratch/train.py --steps 30 --device cpu
"""

import argparse
import json
import math
import random
import tempfile
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
DATA_LICENSE = "public domain (William Shakespeare, d. 1616; via Karpathy char-rnn)"

CONFIGS = {
    "small": {"n_layer": 4, "n_head": 4, "n_embd": 128, "block_size": 128, "dropout": 0.0},
    "big": {"n_layer": 6, "n_head": 6, "n_embd": 192, "block_size": 128, "dropout": 0.0},
}

# Training hyperparameters (same for both sizes).
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MIN_LEARNING_RATE = 1e-4
WARMUP_STEPS = 100
WEIGHT_DECAY = 0.1
EVAL_BATCHES = 100
EVAL_EVERY = 250
SAMPLE_PROMPTS = ["ROMEO:", "To be, or not to be,"]


def download_data(data_dir: Path) -> Path:
    """Download Tiny Shakespeare (once) and print its source and license."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "input.txt"
    print(f"data source: {DATA_URL}")
    print(f"data license: {DATA_LICENSE}")
    if not path.exists():
        print(f"downloading to {path} ...")
        with urllib.request.urlopen(DATA_URL, timeout=120) as response:
            path.write_bytes(response.read())
    text = path.read_text()
    assert len(text) > 100_000, f"downloaded file suspiciously small: {len(text)} chars"
    print(f"data: {len(text):,} characters")
    return path


class CharTokenizer:
    """Character-level tokenizer: the vocabulary is the set of characters."""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


def split_data(text: str, train_frac: float = 0.90, val_frac: float = 0.05):
    """Contiguous splits: train, then validation, then test (never tuned on)."""
    n = len(text)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return text[:train_end], text[train_end:val_end], text[val_end:]


def get_batch(ids: torch.Tensor, block_size: int, batch_size: int, device: str):
    """Random (input, target) pairs; the target is the input shifted by one."""
    starts = torch.randint(0, len(ids) - block_size - 1, (batch_size,))
    x = torch.stack([ids[s : s + block_size] for s in starts])
    y = torch.stack([ids[s + 1 : s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)


def swiglu_hidden_dim(n_embd: int, multiple_of: int = 8) -> int:
    """Llama rule: hidden = round_up(2/3 * 4 * n_embd) to a multiple of 8.

    A SwiGLU MLP has 3 matrices where a GELU MLP has 2, so this smaller
    hidden dim keeps the parameter count almost identical to a GELU MLP
    with hidden dim 4 * n_embd.
    """
    hidden = int(2 * 4 * n_embd / 3)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama-style).

    No mean-centering, no bias — a single weight vector, initialized to
    ones, scales the RMS-normalized input.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def build_rope_cos_sin(seq_len: int, head_dim: int, base: float = 10_000.0):
    """RoPE cos/sin tables of shape (seq_len, head_dim), GPT-NeoX convention.

    Frequencies are paired as [f_0 .. f_{d/2-1}, f_0 .. f_{d/2-1}] so they
    match rotate_half below.
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32)
    angles = positions[:, None] * inv_freq[None, :]
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Apply rotary position embeddings to q and k.

    cos/sin have shape (seq, head_dim); q/k have shape
    (batch, heads, seq, head_dim).
    """
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    return q, k


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (MHA) with RoPE on q and k."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        cos, sin = build_rope_cos_sin(block_size, self.head_dim)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        qkv = self.qkv(x).view(batch, seq, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, k, self.rope_cos[:seq], self.rope_sin[:seq])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(batch, seq, -1)
        return self.resid_dropout(self.proj(y))


class SwiGLU(nn.Module):
    """Gated MLP: SiLU(gate(x)) * up(x), then down. Llama-style, no biases."""

    def __init__(self, n_embd: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.gate = nn.Linear(n_embd, hidden_dim, bias=False)
        self.up = nn.Linear(n_embd, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    """One transformer block: pre-norm attention, then pre-norm SwiGLU MLP."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.norm1 = RMSNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.norm2 = RMSNorm(n_embd)
        self.mlp = SwiGLU(n_embd, swiglu_hidden_dim(n_embd), dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TinyTransformer(nn.Module):
    """Decoder-only transformer, modern Llama-style recipe, tied embeddings.

    The lab's canonical baseline: token embeddings only (positions come
    from RoPE), pre-norm blocks (RMSNorm -> causal MHA with RoPE ->
    RMSNorm -> SwiGLU MLP), no biases anywhere, final RMSNorm before the
    tied lm_head.
    """

    def __init__(
        self,
        vocab_size: int,
        n_layer: int,
        n_head: int,
        n_embd: int,
        block_size: int,
        dropout: float,
    ):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.norm_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        # Weight tying: the output head reuses the input embedding matrix.
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(self, x: torch.Tensor, targets: torch.Tensor | None = None):
        h = self.token_embedding(x)
        for block in self.blocks:
            h = block(h)
        logits = self.lm_head(self.norm_f(h))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]), targets[:, 1:].reshape(-1)
            )
        return logits, loss


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def estimate_loss(model, ids, block_size, batch_size, device, n_batches=EVAL_BATCHES):
    """Mean cross-entropy over random batches from one split."""
    model.eval()
    total = 0.0
    for _ in range(n_batches):
        xb, yb = get_batch(ids, block_size, batch_size, device)
        _, loss = model(xb, yb)
        total += loss.item()
    model.train()
    return total / n_batches


def get_lr(step: int, total_steps: int) -> float:
    """Linear warmup, then cosine decay to MIN_LEARNING_RATE."""
    if step < WARMUP_STEPS:
        return LEARNING_RATE * step / max(1, WARMUP_STEPS)
    progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LEARNING_RATE + cosine * (LEARNING_RATE - MIN_LEARNING_RATE)


@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens, temperature, device="cpu"):
    """Sample text after a prompt, one token at a time."""
    model.eval()
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        window = ids[:, -model.block_size :]
        logits, _ = model(window)
        probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, next_id], dim=1)
    model.train()
    return tok.decode(ids[0].tolist())


def train_one_model(
    name, cfg, train_ids, val_ids, test_ids, tok, device, steps, seed, eval_batches=EVAL_BATCHES
):
    """Train one size from scratch and return its measured record."""
    torch.manual_seed(seed)
    random.seed(seed)
    model = TinyTransformer(vocab_size=tok.vocab_size, **cfg).to(device)
    params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.95),
        weight_decay=WEIGHT_DECAY,
        fused=(device == "cuda"),
    )
    block_size = cfg["block_size"]
    init_train = estimate_loss(model, train_ids, block_size, BATCH_SIZE, device, eval_batches)
    init_val = estimate_loss(model, val_ids, block_size, BATCH_SIZE, device, eval_batches)
    print(f"[{name}] params={params:,} init train_loss={init_train:.4f} val_loss={init_val:.4f}")
    print(f"[{name}] untrained baseline (ln vocab): {math.log(tok.vocab_size):.4f}")

    started = time.time()
    for step in range(1, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = get_lr(step, steps)
        xb, yb = get_batch(train_ids, block_size, BATCH_SIZE, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % EVAL_EVERY == 0 or step == steps:
            train_loss = estimate_loss(
                model, train_ids, block_size, BATCH_SIZE, device, eval_batches
            )
            val_loss = estimate_loss(model, val_ids, block_size, BATCH_SIZE, device, eval_batches)
            print(
                f"[{name}] step {step}/{steps} train_loss={train_loss:.4f} val_loss={val_loss:.4f}"
            )
    duration = time.time() - started
    test_loss = estimate_loss(
        model, test_ids, block_size, BATCH_SIZE, device, n_batches=2 * eval_batches
    )
    samples = {p: generate(model, tok, p, 300, 0.8, device) for p in SAMPLE_PROMPTS}
    for prompt, text in samples.items():
        print(f"[{name}] sample after {prompt!r}:\n{text}\n---")
    record = {
        "name": name,
        "config": cfg,
        "parameters": params,
        "steps": steps,
        "batch_size": BATCH_SIZE,
        "init_train_loss": init_train,
        "init_val_loss": init_val,
        "final_train_loss": train_loss,
        "final_val_loss": val_loss,
        "test_loss": test_loss,
        "duration_s": round(duration, 1),
        "samples": samples,
    }
    print(f"[{name}] done: val_loss={val_loss:.4f} test_loss={test_loss:.4f} in {duration:.0f}s")
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train a tiny transformer from scratch.")
    parser.add_argument("--steps", type=int, default=2000, help="training steps per model")
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=EVAL_BATCHES,
        help="batches per loss estimate (lower for CPU smoke runs)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--data-dir", default=None, help="where to cache the downloaded text")
    parser.add_argument("--results-dir", default=None, help="where to write results.json")
    args = parser.parse_args(argv)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = (
        Path(args.data_dir)
        if args.data_dir
        else Path(tempfile.gettempdir()) / "small-lab" / "tiny-shakespeare"
    )
    results_dir = Path(args.results_dir) if args.results_dir else Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"torch: {torch.__version__} | device: {device}")
    if device == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)} ({torch.cuda.device_count()} device(s))")
    path = download_data(data_dir)
    text = path.read_text()
    tok = CharTokenizer(text)
    train_text, val_text, test_text = split_data(text)
    print(f"vocab: {tok.vocab_size} characters")
    print(f"tokens: train={len(train_text):,} val={len(val_text):,} test={len(test_text):,}")

    device_ids = {
        split: torch.tensor(tok.encode(part), dtype=torch.long)
        for split, part in [("train", train_text), ("val", val_text), ("test", test_text)]
    }
    records = {}
    for name, cfg in CONFIGS.items():
        records[name] = train_one_model(
            name,
            cfg,
            device_ids["train"],
            device_ids["val"],
            device_ids["test"],
            tok,
            device,
            args.steps,
            args.seed,
            args.eval_batches,
        )
    summary = {
        "seed": args.seed,
        "steps_per_model": args.steps,
        "batch_size": BATCH_SIZE,
        "torch_version": torch.__version__,
        "device": device,
        "models": records,
    }
    (results_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY_JSON: " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

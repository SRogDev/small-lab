"""CPU smoke tests for experiments/tiny-shakespeare-from-scratch/train.py.

Hermetic: no network, no data download, no real credentials. The training
script under test is loaded by path; nothing here imports the lab package.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

EXPERIMENT_DIR = (
    Path(__file__).resolve().parents[2] / "experiments" / "tiny-shakespeare-from-scratch"
)
SCRIPT = EXPERIMENT_DIR / "train.py"

TINY_TEXT = "To be, or not to be, that is the question.\n" * 20


def load_script():
    spec = importlib.util.spec_from_file_location("tiny_train", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def tt():
    return load_script()


def test_tokenizer_roundtrip(tt):
    tok = tt.CharTokenizer(TINY_TEXT)
    assert tok.vocab_size == len(set(TINY_TEXT))
    assert tok.decode(tok.encode("To be, or not")) == "To be, or not"


def test_data_split_sizes_and_no_overlap(tt):
    train, val, test = tt.split_data(TINY_TEXT, train_frac=0.9, val_frac=0.05)
    assert len(train) + len(val) + len(test) == len(TINY_TEXT)
    assert len(val) > 0 and len(test) > 0
    # Contiguous, non-overlapping splits: concatenation restores the text.
    assert train + val + test == TINY_TEXT


def test_model_forward_shape(tt):
    tok = tt.CharTokenizer(TINY_TEXT)
    model = tt.TinyTransformer(vocab_size=tok.vocab_size, **tt.CONFIGS["small"])
    x = torch.randint(0, tok.vocab_size, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, tok.vocab_size)
    assert loss is not None and loss.dim() == 0
    assert torch.isfinite(loss)


def test_parameter_counts(tt):
    small = tt.TinyTransformer(vocab_size=65, **tt.CONFIGS["small"])
    big = tt.TinyTransformer(vocab_size=65, **tt.CONFIGS["big"])
    small_n = tt.count_parameters(small)
    big_n = tt.count_parameters(big)
    # Same two sizes as the nanoGPT version (within ~2%): SwiGLU's hidden
    # dim follows the Llama 2/3 rule, so the counts land almost identical.
    assert small_n == 800_000
    assert big_n == 2_669_184
    assert big_n > small_n


def test_swiglu_hidden_dim_follows_llama_rule(tt):
    """Llama rule: hidden = round_up(2/3 * 4 * n_embd) to a multiple of 8."""
    assert tt.swiglu_hidden_dim(128) == 344
    assert tt.swiglu_hidden_dim(192) == 512


def test_rope_identity_at_position_zero(tt):
    torch.manual_seed(0)
    head_dim = 16
    seq = 8
    q = torch.randn(2, 4, seq, head_dim)
    k = torch.randn(2, 4, seq, head_dim)
    cos, sin = tt.build_rope_cos_sin(seq, head_dim)
    q2, k2 = tt.apply_rope(q, k, cos, sin)
    # At position 0 the rotation angle is 0, so q and k are unchanged.
    assert torch.allclose(q2[:, :, 0, :], q[:, :, 0, :])
    assert torch.allclose(k2[:, :, 0, :], k[:, :, 0, :])


def test_rope_preserves_vector_norms(tt):
    torch.manual_seed(0)
    head_dim = 16
    seq = 8
    q = torch.randn(2, 4, seq, head_dim)
    k = torch.randn(2, 4, seq, head_dim)
    cos, sin = tt.build_rope_cos_sin(seq, head_dim)
    q2, k2 = tt.apply_rope(q, k, cos, sin)
    # A rotation is orthogonal: it must not change vector norms.
    assert torch.allclose(q.norm(dim=-1), q2.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k.norm(dim=-1), k2.norm(dim=-1), atol=1e-5)


def test_rmsnorm_output_rms_is_one(tt):
    torch.manual_seed(0)
    norm = tt.RMSNorm(32)
    x = torch.randn(4, 10, 32) * 5
    y = norm(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5)


def test_model_has_no_layernorm_position_embedding_or_bias(tt):
    tok = tt.CharTokenizer(TINY_TEXT)
    model = tt.TinyTransformer(vocab_size=tok.vocab_size, **tt.CONFIGS["small"])
    assert not hasattr(model, "position_embedding")
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in model.modules())
    assert all(m.bias is None for m in model.modules() if isinstance(m, torch.nn.Linear))
    assert any(isinstance(m, tt.RMSNorm) for m in model.modules())
    assert any(isinstance(m, tt.SwiGLU) for m in model.modules())


def test_causality_with_rope(tt):
    torch.manual_seed(0)
    tok = tt.CharTokenizer(TINY_TEXT)
    model = tt.TinyTransformer(vocab_size=tok.vocab_size, **tt.CONFIGS["small"])
    model.eval()
    x = torch.randint(0, tok.vocab_size, (1, 16))
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % tok.vocab_size
    with torch.no_grad():
        logits, _ = model(x)
        logits2, _ = model(x2)
    # Changing the last token must not change earlier positions' logits.
    assert torch.allclose(logits[:, :-1, :], logits2[:, :-1, :], atol=1e-6)


def test_loss_decreases_on_tiny_batch(tt):
    torch.manual_seed(0)
    tok = tt.CharTokenizer(TINY_TEXT)
    ids = torch.tensor(tok.encode(TINY_TEXT), dtype=torch.long)
    model = tt.TinyTransformer(vocab_size=tok.vocab_size, **tt.CONFIGS["small"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        xb, yb = tt.get_batch(ids, block_size=32, batch_size=8, device="cpu")
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_generate_produces_text(tt):
    torch.manual_seed(0)
    tok = tt.CharTokenizer(TINY_TEXT)
    model = tt.TinyTransformer(vocab_size=tok.vocab_size, **tt.CONFIGS["small"])
    out = tt.generate(model, tok, prompt="To be", max_new_tokens=20, temperature=1.0)
    assert out.startswith("To be")
    assert len(out) == len("To be") + 20
    assert all(ch in tok.chars for ch in out)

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
    assert 500_000 < small_n < 1_500_000
    assert 2_000_000 < big_n < 3_500_000
    assert big_n > small_n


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

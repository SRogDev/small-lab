"""Tests for scripts/kaggle_smoke.py.

Hermetic: no network, no real credentials. The script under test is loaded
from scripts/ by path; nothing here imports the research package.
"""

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "kaggle_smoke.py"


def load_script():
    spec = importlib.util.spec_from_file_location("kaggle_smoke", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def ks():
    return load_script()


def test_build_smoke_notebook_has_cuda_checks(ks):
    nb = ks.build_smoke_notebook()
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 1
    source = "".join(nb["cells"][0]["source"])
    assert "torch.cuda.is_available()" in source
    assert "nvidia-smi" in source
    assert "device_count" in source


def test_build_push_body_requests_private_gpu_kernel(ks):
    nb = ks.build_smoke_notebook()
    body = ks.build_push_body("gpu-smoke-test", nb)
    assert body["newTitle"] == "gpu-smoke-test"
    assert body["language"] == "python"
    assert body["kernelType"] == "notebook"
    assert body["isPrivate"] is True
    assert body["enableGpu"] is True
    assert body["enableInternet"] is False
    parsed = json.loads(body["text"])
    assert parsed["nbformat"] == 4


def test_load_credentials_from_env(ks, monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    monkeypatch.setenv("KAGGLE_KEY", "secret-key")
    username, key = ks.load_credentials()
    assert (username, key) == ("someone", "secret-key")


def test_load_credentials_from_kaggle_json(ks, tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    kaggle_dir = tmp_path / ".kaggle"
    kaggle_dir.mkdir()
    (kaggle_dir / "kaggle.json").write_text(
        json.dumps({"username": "file-user", "key": "file-key"})
    )
    username, key = ks.load_credentials(home=tmp_path)
    assert (username, key) == ("file-user", "file-key")


def test_load_credentials_missing_raises(ks, tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    with pytest.raises(ValueError, match="kaggle.json"):
        ks.load_credentials(home=tmp_path)


def test_verdict_from_log_detects_real_gpu(ks):
    log = [
        {"stream_name": "stdout", "data": "torch: 2.11.0+cu130\n"},
        {"stream_name": "stdout", "data": "cuda available: True\n"},
        {"stream_name": "stdout", "data": "device count: 2\n"},
        {"stream_name": "stdout", "data": "device name: Tesla T4\n"},
    ]
    assert ks.verdict_from_log(log) == (True, "Tesla T4")


def test_verdict_from_log_detects_cpu_fallback(ks):
    log = "torch: 2.11.0+cpu\ncuda available: False\n"
    assert ks.verdict_from_log(log) == (False, None)


def test_dry_run_does_not_touch_network(ks, monkeypatch, capsys):
    def _boom(*args, **kwargs):
        raise AssertionError("network touched during dry run")

    monkeypatch.setattr(ks.urllib.request, "urlopen", _boom)
    assert ks.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "enableGpu" in out

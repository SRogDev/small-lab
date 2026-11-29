"""Verify Kaggle GPU access by pushing a tiny private kernel.

Usage:
    python scripts/kaggle_smoke.py               # push, wait, print verdict
    python scripts/kaggle_smoke.py --dry-run     # print the push payload only

Credentials come from the environment (KAGGLE_USERNAME / KAGGLE_KEY) or from
~/.kaggle/kaggle.json — the standard Kaggle API token file. They are never
read from this repository and must never be committed to it. See
docs/kaggle.md for how to create the token.

Standard library only; no new dependencies.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API_BASE = "https://www.kaggle.com/api/v1"

SMOKE_SOURCE = [
    "import subprocess\n",
    "import torch\n",
    "\n",
    "print('torch:', torch.__version__)\n",
    "print('cuda available:', torch.cuda.is_available())\n",
    "print('device count:', torch.cuda.device_count())\n",
    "for i in range(torch.cuda.device_count()):\n",
    "    print('device name:', torch.cuda.get_device_name(i))\n",
    "print(subprocess.run(\n",
    "    ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'],\n",
    "    capture_output=True, text=True).stdout)\n",
]


def build_smoke_notebook() -> dict:
    """One-cell notebook: print torch/CUDA facts and nvidia-smi output."""
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {"language_info": {"name": "python"}},
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": SMOKE_SOURCE,
            }
        ],
    }


def build_push_body(title: str, notebook: dict) -> dict:
    """Kaggle kernels/push payload: private GPU notebook, no internet."""
    return {
        "newTitle": title,
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": True,
        "enableInternet": False,
        "text": json.dumps(notebook),
    }


def load_credentials(env=None, home: Path | None = None) -> tuple[str, str]:
    """Return (username, key) from env vars, else ~/.kaggle/kaggle.json."""
    env = os.environ if env is None else env
    username = env.get("KAGGLE_USERNAME")
    key = env.get("KAGGLE_KEY")
    if username and key:
        return username, key
    kaggle_json = (Path.home() if home is None else home) / ".kaggle" / "kaggle.json"
    if kaggle_json.is_file():
        data = json.loads(kaggle_json.read_text())
        if data.get("username") and data.get("key"):
            return data["username"], data["key"]
    raise ValueError(
        "No Kaggle credentials: set KAGGLE_USERNAME/KAGGLE_KEY or create "
        "~/.kaggle/kaggle.json (Kaggle -> Settings -> API -> Create New Token). "
        "See docs/kaggle.md."
    )


def _request(method: str, path: str, key: str, payload: dict | None = None) -> dict:
    """One JSON call to the Kaggle API, Bearer-authenticated with the key."""
    url = API_BASE + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {key}")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Kaggle API {method} {path} failed: HTTP {exc.code}") from exc


def push_kernel(body: dict, key: str) -> str:
    """Push the kernel; return its ref, e.g. /code/<user>/<slug>."""
    return _request("POST", "/kernels/push", key, body)["ref"]


def kernel_status(username: str, slug: str, key: str) -> str:
    return _request("GET", f"/kernels/status?userName={username}&kernelSlug={slug}", key)["status"]


def kernel_output(username: str, slug: str, key: str) -> dict:
    return _request("GET", f"/kernels/output?userName={username}&kernelSlug={slug}", key)


def wait_for_completion(
    username: str, slug: str, key: str, timeout: int = 600, interval: int = 30
) -> str:
    """Poll the kernel status until it completes, errors, or times out."""
    deadline = time.time() + timeout
    while True:
        status = kernel_status(username, slug, key)
        if status in ("complete", "error"):
            return status
        if time.time() >= deadline:
            return "timeout"
        time.sleep(interval)


def verdict_from_log(log) -> tuple[bool, str | None]:
    """Parse a kernel log into (cuda_available, device_name)."""
    if isinstance(log, list):
        text = "".join(entry.get("data", "") for entry in log)
    else:
        text = str(log)
    cuda = "cuda available: True" in text
    device = None
    for line in text.splitlines():
        if line.startswith("device name:"):
            device = line.split(":", 1)[1].strip()
            break
    return cuda, device


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Push a GPU smoke-test kernel to Kaggle.")
    parser.add_argument("--title", default="gpu-smoke-test", help="kernel title")
    parser.add_argument("--dry-run", action="store_true", help="print payload, push nothing")
    parser.add_argument("--timeout", type=int, default=600, help="seconds to wait for completion")
    parser.add_argument("--poll-interval", type=int, default=30, help="seconds between polls")
    args = parser.parse_args(argv)

    body = build_push_body(args.title, build_smoke_notebook())
    if args.dry_run:
        print(json.dumps(body, indent=2))
        return 0

    try:
        username, key = load_credentials()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    ref = push_kernel(body, key)
    slug = ref.rsplit("/", 1)[-1]
    print(f"pushed {ref}, waiting for completion...")
    status = wait_for_completion(username, slug, key, args.timeout, args.poll_interval)
    if status != "complete":
        print(f"kernel did not complete (status: {status})")
        return 1
    cuda, device = verdict_from_log(kernel_output(username, slug, key).get("log", ""))
    if cuda:
        print(f"GPU: YES — {device or 'unknown device'}")
        return 0
    print("GPU: NO — kernel ran on CPU (no CUDA)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

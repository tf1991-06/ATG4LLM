"""Fetch missing public Qwen3.5-0.8B inputs and verify all five files.

Run python bootstrap.py before training. Use --direct for HTTPS without the
Hub client, or --check-only to verify an existing installation offline.
Existing files are never silently replaced. No model code is executed.
"""

import argparse
import hashlib
import os
import ssl
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"
REPO = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
ENDPOINT = "https://huggingface.co"
WEIGHTS = "model.safetensors-00001-of-00001.safetensors"
# Local names and SHA-256 of the exact files used in the experiment. Pin the
# digests here even for small Git files without a SHA-256 in the Hub metadata.
FILES = {
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
    "model.safetensors.index.json": "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "model.safetensors": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
}


SIZES = {
    "config.json": 2907,
    "model.safetensors-00001-of-00001.safetensors": 1746942600,
    "model.safetensors.index.json": 50900,
    "tokenizer.json": 12807982,
    "tokenizer_config.json": 16709,
}


def manifest():
    MODEL.mkdir(exist_ok=True)
    for local, digest in FILES.items():
        remote = WEIGHTS if local == "model.safetensors" else local
        yield local, remote, SIZES[remote], digest


def verify(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"{path}: expected a file of {size:,} bytes")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"{path}: SHA-256 mismatch, expected {digest}, got {actual}")


class HTTPSOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("Refusing an insecure download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def direct_download(remote, target, size):
    url = f"{ENDPOINT}/{REPO}/resolve/{REVISION}/{remote}"
    opener = build_opener(HTTPSOnly(), HTTPSHandler(context=ssl.create_default_context()))
    request = Request(url, headers={"Accept-Encoding": "identity"})
    with opener.open(request, timeout=120) as response, target.open("xb") as out:
        if response.status != 200:
            raise ValueError(f"Unexpected HTTP status {response.status}")
        total = 0
        while chunk := response.read(2**20):
            total += len(chunk)
            if total > size:
                raise ValueError(f"{remote}: download exceeds the expected size")
            out.write(chunk)


def fetch(dest, remote, size, digest, direct):
    # Stage on the same filesystem. Only publish verified bytes, including
    # when the Hub client succeeds but returns a corrupt or incomplete file.
    with TemporaryDirectory(dir=MODEL, prefix=".bootstrap-") as temp:
        candidate = None
        if not direct:
            try:
                from huggingface_hub import hf_hub_download

                result = hf_hub_download(
                    repo_id=REPO,
                    filename=remote,
                    revision=REVISION,
                    endpoint=ENDPOINT,
                    token=False,
                    local_dir=temp,
                )
                verify(Path(result), size, digest)
                candidate = Path(result)
            except Exception as exc:
                print(f"Hub client failed ({type(exc).__name__}), trying HTTPS.", file=sys.stderr)
        if candidate is None:
            candidate = Path(temp) / "direct.part"
            direct_download(remote, candidate, size)
            verify(candidate, size, digest)
        candidate.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--direct", action="store_true", help="use HTTPS without the Hub client")
    modes.add_argument("--check-only", action="store_true", help="verify files without downloading")
    args = parser.parse_args()
    offline = args.check_only or os.getenv("HF_HUB_OFFLINE", "").upper() in {
        "1",
        "TRUE",
        "ON",
        "YES",
    }
    for local, remote, size, digest in manifest():
        path = MODEL / local
        if path.exists() or path.is_symlink():
            verify(path, size, digest)
        elif offline:
            raise FileNotFoundError(f"Missing offline input: {path}")
        else:
            print(f"Downloading {remote} ({size:,} bytes)", flush=True)
            fetch(path, remote, size, digest, args.direct)
        print(f"Verified {local}  {digest}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Bootstrap failed: {exc}") from exc

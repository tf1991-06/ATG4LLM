"""Verified, one-shard-at-a-time Qwen3.5 downloads (standard library).

    python fetch_weights.py 4B 1 /path/to/model-1.safetensors --workers 4

No extra copy is made. The temporary .part file lives next to the destination.
The public Hugging Face revisions and LFS digests are pinned below. Shard
numbers start at 1.
"""

import argparse
import hashlib
import http.client
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

PIN = {
    "2B": (
        "15852e8c16360a2fea060d615a32b45270f8a8fc",
        [
            (
                4548221488,
                "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1",
            )
        ],
    ),
    "4B": (
        "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        [
            (
                5329398688,
                "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
            ),
            (
                3990429408,
                "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
            ),
        ],
    ),
    "9B": (
        "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        [
            (
                5276436216,
                "db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e",
            ),
            (
                5335161512,
                "31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330",
            ),
            (
                5368717440,
                "7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec",
            ),
            (
                3325995712,
                "b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6",
            ),
        ],
    ),
}


def info(model, shard):
    m = str(model).upper().removesuffix("B") + "B"
    rev, parts = PIN[m]
    if not 1 <= shard <= len(parts):
        raise ValueError(f"invalid {m} shard {shard}")
    name = f"model.safetensors-{shard:05d}-of-{len(parts):05d}.safetensors"
    return (
        f"https://huggingface.co/Qwen/Qwen3.5-{m}/resolve/{rev}/{name}",
        *parts[shard - 1],
    )


class HTTPSOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("non-HTTPS redirect refused")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def chunks(model, shard, begin=0, end=None, *, block=2**22, retries=5):
    """Yield original bytes of half-open interval [begin, end), resuming on errors."""
    url, size, _ = info(model, shard)
    if end is None:
        end = size
    if not 0 <= begin < end <= size or block < 1:
        raise ValueError("invalid interval or read size")
    client = build_opener(HTTPSOnly())
    attempts = 0
    while begin < end:
        try:
            headers = {"Accept-Encoding": "identity"}
            partial = begin != 0 or end != size
            if partial:
                headers["Range"] = f"bytes={begin}-{end - 1}"
            req = Request(url, headers=headers)
            with client.open(req, timeout=180) as response:
                if response.status == 206:
                    if (
                        response.headers.get("Content-Range")
                        != f"bytes {begin}-{end - 1}/{size}"
                    ):
                        raise OSError("origin returned wrong byte range")
                elif response.status != 200 or partial:
                    raise OSError("origin did not honor byte range")
                while begin < end:
                    b = response.read(min(block, end - begin))
                    if not b:
                        raise EOFError(f"short read at {begin}")
                    begin += len(b)
                    yield b
        except (OSError, EOFError, http.client.HTTPException) as exc:
            attempts += 1
            if attempts > retries:
                raise
            print(
                f"{model} shard {shard}, retry {attempts} at {begin}: {type(exc).__name__}",
                flush=True,
            )
            time.sleep(min(10, 2**attempts))


def verify(model, shard, path):
    _, size, digest = info(model, shard)
    path = Path(path)
    if path.stat().st_size != size:
        raise ValueError(f"{path} has the wrong length")
    with path.open("rb") as f:
        h = hashlib.file_digest(f, "sha256")
    if h.hexdigest() != digest:
        raise ValueError(f"{path} did not match the pinned SHA-256 digest")
    return path


def download(model, shard, path, workers=4):
    """Download one shard, verify SHA-256, and return its Path. Existing files are checked."""
    _, size, digest = info(model, shard)
    path = Path(path)
    if path.exists():
        return verify(model, shard, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free < size:
        raise OSError("insufficient free disk space")
    tmp = path.with_name(path.name + ".part")
    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")

    def write(worker):
        start, stop = size * worker // workers, size * (worker + 1) // workers
        with tmp.open("r+b", buffering=0) as f:
            f.seek(start)
            for b in chunks(model, shard, start, stop):
                if f.write(b) != len(b):
                    raise OSError("short disk write")
                if f.tell() % (128 * 2**20) < len(b):
                    print(
                        model,
                        shard,
                        worker,
                        f.tell() - start,
                        "/",
                        stop - start,
                        flush=True,
                    )
            assert f.tell() == stop

    with tmp.open("xb") as f:
        f.truncate(size)
    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(write, range(workers)))
        verify(model, shard, tmp)
        os.link(tmp, path)
        print(model, shard, "verified", digest, flush=True)
        return path
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=tuple(PIN))
    p.add_argument("shard", type=int)
    p.add_argument("path", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        print(verify(args.model, args.shard, args.path))
    else:
        download(args.model, args.shard, args.path, args.workers)

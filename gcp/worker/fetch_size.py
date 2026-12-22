"""Download public data and safetensors by pinned revision, with byte-level checks."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(url, path, expected):
    if not path.exists():
        tmp = path.with_name(path.name + ".download")
        subprocess.run(
            ["curl", "-q", "--proto", "=https", "--proto-redir", "=https",
             "--fail", "--location", "--silent", "--show-error",
             "--retry", "3", "--retry-max-time", "600", "--connect-timeout", "30",
             "--speed-time", "90", "--speed-limit", "1024", "--max-time", "900",
             "--output", str(tmp), url],
            check=True,
            timeout=1200,
        )
        if digest(tmp) != expected:
            raise ValueError("SHA256 mismatch: " + str(path))
        tmp.replace(path)
    elif digest(path) != expected:
        raise ValueError("SHA256 mismatch: " + str(path))


def fetch(size):
    from safetensors import safe_open
    root = Path("m" + size)
    md = json.loads((root / "meta.json").read_text())
    base = f"https://huggingface.co/{md['id']}/resolve/{md['sha']}/"
    mapping = {}
    for item in md["siblings"]:
        name = item["rfilename"]
        if name.endswith(".safetensors"):
            print("Verifying shard", name, flush=True)
            get(base + name, root / name, item["lfs"]["sha256"])
            # Rebuild the index from the exact verified files, never from main.
            with safe_open(root / name, framework="pt") as shard:
                for key in shard.keys():
                    if key in mapping:
                        raise ValueError("Duplicate tensor in model")
                    mapping[key] = name
    if not mapping or not (root / "config.json").is_file():
        raise ValueError("Incomplete model")
    (root / "index.json").write_text(json.dumps({"weight_map": mapping}))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        fetch(arg)

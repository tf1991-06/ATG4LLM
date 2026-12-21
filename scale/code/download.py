from pathlib import Path
import json, sys
from urllib.request import urlopen
from fetch_weights import download, PIN

for name in sys.argv[1:]:
    rev, shards = PIN[name]
    dest = Path(__file__).resolve().parents[1] / "checkpoints" / name
    dest.mkdir(exist_ok=True, parents=True)
    for src, path in [
        ("config.json", "config.json"),
        ("model.safetensors.index.json", "map.json"),
    ]:
        if name == "2B" and path == "map.json":
            continue
        with urlopen(
            f"https://huggingface.co/Qwen/Qwen3.5-{name}/resolve/{rev}/{src}"
        ) as response:
            data = response.read()
        json.loads(data)
        (dest / path).write_bytes(data)
    for i in range(1, len(shards) + 1):
        download(name, i, dest / ("full.bin" if name == "2B" else f"part{i}.bin"))

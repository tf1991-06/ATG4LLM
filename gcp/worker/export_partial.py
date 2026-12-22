"""Atomic, bounded exports without input text, model weights, cache or raw logs."""
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

SIZES = ("0.8", "2", "4", "9")
ROUTE = r"d[012]_(?:SNQ|NQS|QSN)_[A-E]"
TABLES = ("summary", "by_order", "by_draw", "by_route", "contrasts", "acquisition",
          "discordant", "output_counts", "output_counts_by_route", "checks", "status")


def safe_log(source):
    """Return event names and exception types only. Do not include arbitrary messages."""
    out = []
    with source.open(errors="replace") as stream:
        for line in stream:
            event = re.match(
                r"(?:[0-9]{2}:[0-9]{2}:[0-9]{2} )?(?:Starting [0-9.]+B|Failed [0-9.]+B"
                r"|Verifying shard|finished " + ROUTE + r"|block [012] (?:SNQ|NQS|QSN) [23] [0-9]{1,2}"
                r"|teachers [012] [0-9]{1,2}|PCA complete|check|Token hashes match"
                r"|peak CUDA allocated GiB [0-9.]+|done m[0-9.]+)\b", line,
            )
            error = re.match(r"(?:[A-Za-z_]+\.)*[A-Za-z_]+(?:Error|Exception|Expired):", line)
            if event or error:
                out.append((event or error).group(0))
    return "\n".join(out[-400:]) + "\n"


def export():
    out = Path("ATG_results.zip")
    tmp = out.with_suffix(".part")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
        def add(path):
            if path.is_file() and not path.is_symlink():
                archive.write(path)

        def log(path):
            if path.is_file() and not path.is_symlink():
                archive.writestr(str(path), safe_log(path))

        for size in SIZES:
            root = Path("m" + size)
            add(root / "check" / "initial.json")
            log(root / "execution.log")
            for score in sorted((root / "scores").glob("*.npz")):
                tag = score.stem
                if re.fullmatch(ROUTE, tag):
                    # The score is committed after all associated per-route files.
                    add(score)
                    add(root / "logs" / (tag + ".csv"))
                    add(root / "logs" / (tag + "_targets.npy"))
                    add(root / "check" / (tag + ".json"))
        for directory in ("analysis", "analysis/interim"):
            for table in TABLES:
                add(Path(directory) / (table + ".csv"))
        for name in ("PLAN.md", "PLAN.sha256", "completed.txt"):
            add(Path(name))
        log(Path("worker.log"))
    tmp.replace(out)


if __name__ == "__main__":
    export()

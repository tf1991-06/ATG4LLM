"""Validate one complete GPU run. Only re-serialized aggregate data may leave GCS."""
import csv
import io
import itertools
import math
from pathlib import Path
import stat
import zipfile

MIB = 1 << 20
DEPTH = {"0.8B": 24, "2B": 24, "4B": 32, "9B": 32}
ARMS = "ABCDE"
PAIRS = ("DA", "DB", "DC", "EA", "EB", "EC", "ED", "BA", "CA", "CB")
SCORES = {
    f"m{s[:-1]}/scores/d{d}_{order}_{arm}.npz"
    for s, d, order, arm in itertools.product(DEPTH, range(3), ("SNQ", "NQS", "QSN"), ARMS)
}


def require(ok):
    if not ok:
        # Don't copy arbitrary guest-supplied strings into public Actions logs.
        raise ValueError("Incomplete or inconsistent experimental results")


def validate_zip(z):
    files = z.infolist()
    names = set(z.namelist())
    require(len(files) == len(names) <= 4096)
    require(sum(f.file_size for f in files) <= 128 * MIB)
    for f in files:
        require(f.filename == f.orig_filename and not f.filename.startswith("/"))
        require("\\" not in f.filename and ".." not in f.filename.split("/"))
        require(not stat.S_ISLNK(f.external_attr >> 16) and not f.flag_bits & 1)
        require(f.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED))
    require({p for p in names if p.endswith(".npz") or "/scores/" in p} == SCORES)
    require(z.testzip() is None)
    for name in SCORES:
        # Never extract, unpickle or run guest data. The worker checks array contents.
        require(0 < z.getinfo(name).file_size <= MIB)
        with zipfile.ZipFile(io.BytesIO(z.read(name))) as score:
            require(len(score.infolist()) <= 64 and sum(x.file_size for x in score.infolist()) <= MIB)
            require(all(x.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        and not x.flag_bits & 1 for x in score.infolist()))
            require(all(score.getinfo(field + ".npy").file_size > 0
                        for field in ("before", "after", "new_full", "new_choice")))
            require(score.testzip() is None)


def table(z, name, keys, expected, numbers, ranges, keep=lambda row: True):
    """Only keys from the fixed experiment design and bounded numbers can pass."""
    path = "analysis/" + name + ".csv"
    require(z.getinfo(path).file_size <= 2 * MIB)
    reader = csv.DictReader(io.StringIO(z.read(path).decode("utf-8")), strict=True)
    fields = reader.fieldnames or []
    require(len(set(fields)) == len(fields) and set(keys + numbers) <= set(fields))
    result = {}
    for raw in reader:
        require(None not in raw and None not in raw.values())
        if not keep(raw):
            continue
        key = tuple(raw[k] for k in keys)
        require(key in expected and key not in result)
        row = dict(zip(keys, key))
        for field in numbers:
            lo, hi = ranges.get(field, (-100.0000001, 100.0000001))
            x = float(raw[field])
            require(math.isfinite(x) and lo <= x <= hi)
            if isinstance(lo, int) and isinstance(hi, int):
                require(x.is_integer())
                x = int(x)
            row[field] = x
        result[key] = row
    require(set(result) == expected)
    return result


def aggregates(z):
    arms = set(itertools.product(DEPTH, ARMS))
    pairs = {(s, a, b) for s in DEPTH for a, b in PAIRS}
    tasks = {(*key, m) for key in pairs for m in ("new_full", "new_choice")}
    flags = dict.fromkeys("ready matched equiv improved worse improved40 worse40".split(), (0, 1))
    rate = (0., 100.0000001)
    status = table(z, "status", ["size"], {(s,) for s in DEPTH},
                   "files ready checks matched largest_gap outer90".split(),
                   dict(flags, files=(45, 45), ready=(1, 1), checks=(0, 20),
                        largest_gap=rate, outer90=rate))
    rates = "new_full new_choice before after ret".split()
    summary = table(z, "summary", ["size", "method"], arms, rates + ["drop"],
                    dict.fromkeys(rates, rate))
    checks = table(z, "checks", ["size", "method"], arms,
                   "steps budget_bytes samples match_top match_probes max_rel".split(),
                   dict(steps=(432, 576), budget_bytes=(9216, 12288), samples=(24, 24),
                        match_top=(0, 24), match_probes=(0, 72), max_rel=(0., .002)))
    acq = table(z, "acquisition", ["size", "method", "ref", "metric"], tasks,
                "diff lo90 hi90 exact_lo90 exact_hi90 equiv".split(), flags)
    ret = table(z, "contrasts", ["size", "method", "ref", "metric"],
                {(*key, "ret") for key in pairs},
                "diff lo_adj hi_adj lo40 hi40 n_valid matched improved worse improved40 worse40".split(),
                dict(flags, n_valid=(0, 10000)), keep=lambda r: r["metric"] == "ret")

    for (s, m), row in summary.items():
        require(abs(row["drop"] - row["before"] + row["after"]) < 1e-8)
        check = checks[s, m]
        require(check["budget_bytes"] == DEPTH[s] * 32 * 3 * 4 and check["steps"] == 18 * DEPTH[s])
    for (s, m, ref, metric), row in {**acq, **ret}.items():
        require(abs(summary[s, m][metric] - summary[s, ref][metric] - row["diff"]) < 1e-8)
        if metric == "ret":
            require(row["lo40"] <= row["lo_adj"] <= row["hi_adj"] <= row["hi40"])
            require(row["matched"] == status[(s,)]["matched"])
            valid = row["matched"] and row["n_valid"] == 10000
            for suffix, interval in (("", "_adj"), ("40", "40")):
                require(row["improved" + suffix] == (valid and row["lo" + interval] > 1e-10))
                require(row["worse" + suffix] == (valid and row["hi" + interval] < -1e-10))
        else:
            require(row["lo90"] <= row["hi90"] and row["exact_lo90"] <= row["exact_hi90"])
            bounds = (row["lo90"], row["hi90"], row["exact_lo90"], row["exact_hi90"])
            require(row["equiv"] == (max(map(abs, bounds)) <= 1 + 1e-12))
    for (s,), row in status.items():
        passed = sum(a["equiv"] for a in acq.values() if a["size"] == s)
        require(row["checks"] == passed and row["matched"] == (passed == 20))
    return dict(status=status, summary=summary, checks=checks, acquisition=acq, contrasts=ret)


def verify(archive: bytes, public_dir: Path | None) -> None:
    require(0 < len(archive) <= 32 * MIB)
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            validate_zip(z)
            reports = aggregates(z)
    except Exception:
        raise ValueError("Invalid GPU result archive") from None
    if public_dir is not None:
        public_dir.mkdir(parents=True, exist_ok=True)
        require(not public_dir.is_symlink() and not any(public_dir.iterdir()))
        for name, rows in reports.items():
            with (public_dir / (name + ".csv")).open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
                writer.writeheader()
                writer.writerows(rows.values())

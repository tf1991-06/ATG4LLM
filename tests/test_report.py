"""In-memory fixtures for the runner's private ZIP / public CSV boundary."""
import csv
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile, ZIP_DEFLATED

from gcp import report


def zip_bytes(files):
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def fixture():
    # These stand-ins exercise container validation only. No numpy deserialization.
    archive = zip_bytes({key + ".npy": b"mock" for key in ("before", "after", "new_full", "new_choice")})
    files = {name: archive for name in report.SCORES}
    files["worker.log"] = "DO_NOT_PUBLISH"
    status, summary, checks, acq, ret = [], [], [], [], []
    for size, depth in report.DEPTH.items():
        matched = int(size != "4B")
        status.append(dict(size=size, files=45, ready=1, checks=20*matched, matched=matched,
                           largest_gap=0, outer90=2-matched))
        for arm in "ABCDE":
            summary.append(dict(size=size, method=arm, new_full=50, new_choice=55, before=80,
                                after=50, ret=60, drop=30, ignored="=DO_NOT_PUBLISH()"))
            checks.append(dict(size=size, method=arm, steps=18*depth, budget_bytes=384*depth,
                               samples=24, match_top=24, match_probes=72, max_rel=.000001))
        for a, b in report.PAIRS:
            base = dict(size=size, method=a, ref=b, diff=0)
            for metric in ("new_full", "new_choice"):
                acq.append(dict(**base, metric=metric, lo90=-1, hi90=2-matched,
                                exact_lo90=-1, exact_hi90=1, equiv=matched))
            ret.append(dict(**base, metric="ret", lo_adj=-2, hi_adj=2, lo40=-3, hi40=3,
                            matched=matched, improved=0, worse=0, improved40=0, worse40=0, n_valid=10000))
    ret.append(dict(ret[0], metric="ret_full", lo_adj="nan"))
    for name, rows in dict(summary=summary, status=status, checks=checks,
                           acquisition=acq, contrasts=ret).items():
        stream = StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        files["analysis/" + name + ".csv"] = stream.getvalue()
    return files


class ReportTest(unittest.TestCase):
    def test_private_and_public(self):
        data = zip_bytes(fixture())
        report.verify(data, None)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "public"
            report.verify(data, path)
            expected = {"status": 4, "summary": 20, "checks": 20, "acquisition": 80, "contrasts": 40}
            self.assertEqual(set(path.iterdir()), {path / (x + ".csv") for x in expected})
            for f in path.iterdir():
                csv_text = f.read_text()
                self.assertNotIn("DO_NOT_PUBLISH", csv_text)
                self.assertNotIn("ret_full", csv_text)
                self.assertEqual(len(list(csv.DictReader(StringIO(csv_text)))), expected[f.stem])
            # Never publish into a directory containing unrelated files.
            with self.assertRaises(ValueError):
                report.verify(data, path)

    def test_incomplete_or_unsafe(self):
        files = fixture()
        for name, change in (
            ("m2/scores/d0_SNQ_A.npz", None),
            ("m9/scores/d0_NQS_B.npz", b""),
            ("m9/scores/d0_NQS_X.npz", b"unexpected"),
            ("analysis/summary.csv", None),
            ("analysis/summary.csv", files["analysis/summary.csv"].replace("50", "=1+1")),
            ("analysis/summary.csv", files["analysis/summary.csv"].replace("50", "nan")),
            ("analysis/status.csv", files["analysis/status.csv"].replace("45", "44")),
            ("analysis/checks.csv", files["analysis/checks.csv"].replace("9216", "9217")),
            ("analysis/contrasts.csv", files["analysis/contrasts.csv"].replace("ret,", "other,")),
            ("analysis/acquisition.csv", files["analysis/acquisition.csv"].replace("new_full", "new_choice")),
            ("../escape", b"x"),
        ):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                bad = files.copy()
                if change is None:
                    del bad[name]
                else:
                    bad[name] = change
                dest = Path(tmp) / "public"
                with self.assertRaises(ValueError):
                    report.verify(zip_bytes(bad), dest)
                self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()

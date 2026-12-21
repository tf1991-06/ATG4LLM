"""Independent regression checks from aggregate data, with no model download."""

import csv
import math
from pathlib import Path

from wiki_summary import summarize

BASE = Path(__file__).resolve().parent
DATA = BASE / "reference"
CORE = BASE.parent / "experiment" / "reference"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check():
    controls = [
        r for r in read(CORE / "comparison_plan.csv") if r["criterion"] == "same_gain_equal"
    ]
    assert len(controls) == 2 and all(
        int(r["train"]) == 231 and math.isclose(float(r["norm"]), 4.149188977775509)
        for r in controls
    )
    records = read(DATA / "mask_summary.csv")
    assert len(records) == 42
    for part in ("new", "previous"):
        for key in ("primary", "same_gain_equal", "230"):
            g = {r["mask"]: r for r in records if r["part"] == part and r["criterion"] == key}
            for item in ("positions", "eligible", "retained_off", "retained_on"):
                assert sum(int(g[k][item]) for k in ["unk", "number", "exclude_markers"]) == int(
                    g["all"][item]
                )
    g = {
        r["mask"]: r
        for r in records
        if r["part"] == "new" and r["criterion"] == "same_gain_equal"
    }

    def difference(k):
        return int(g[k]["retained_on"]) - int(g[k]["retained_off"])

    assert [difference(k) for k in ("all", "unk", "number", "exclude_markers")] == [
        45,
        57,
        0,
        -12,
    ]
    assert int(g["all"]["sweep_better"]) == 40 and int(g["exclude_markers"]["sweep_better"]) == 26
    budgets = read(DATA / "budgets.csv")
    assert len(budgets) == 112 and len({r["groups"] for r in budgets}) == 82
    changes = []
    for k in range(1, 29):
        sub = {r["method"]: r for r in budgets if int(r["k"]) == k}
        assert len(sub) == 4
        a, b = sub["log_rank"], sub["product"]
        if a["groups"] != b["groups"]:
            changes.append(int(b["sst"]) - int(a["sst"]))
        if k == 4:
            assert a["groups"] == b["groups"] == "0 1 2 21"
            assert sub["perimeter"]["groups"] == sub["none"]["groups"] == "0 1 2 3"
            assert (b["sst"], b["kept"]) == ("769", "848")
    assert (
        len(changes) == 9
        and sum(v > 0 for v in changes) == 4
        and sum(v == 0 for v in changes) == 3
    )
    fmt = {r["model"]: r for r in read(DATA / "format.csv")}
    assert (fmt["base"]["forced_pair"], fmt["local"]["em4"]) == ("744", "697")
    wiki = summarize(DATA / "wikilines.csv")
    assert math.isclose(wiki[0]["diff"], -800 / 1173)
    assert round(wiki[2]["diff"], 2) == 4.63 and wiki[2]["lo"] > 0
    print(
        "Validated matching, 42 marker rows, 112 budget rows, format controls and WikiText-2 results."
    )


if __name__ == "__main__":
    check()

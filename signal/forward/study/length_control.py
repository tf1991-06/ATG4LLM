"""Exploratory check of task routing at exactly 14 observed body tokens.

Run from the study root. Inputs are the saved verify lengths and pre-fitted
route scores only. No refit, calibration or threshold search is performed.
Length refers to tokenizer IDs in the clipped body, excluding the common
prompt and answer suffix. It is neither a word count nor the full source
length. The subset is fixed at evaluation. Its class mix can differ by task.
"""
from shared import R, np, resample, means, summary, save


def main():
    with np.load("cache/verify.npz", allow_pickle=False) as verify:
        lengths = verify["length"].reshape(3, -1)
    assert lengths.shape == (3, 256) and np.all((5 <= lengths) & (lengths <= 14))
    eligible = lengths == 14
    mask = np.broadcast_to(eligible[:, None, :], (3, 3, 256))
    blk, w = resample()
    estimates = {}
    details = {}
    with np.load(R / "routes.npz", allow_pickle=False) as z:
        keys = [k for k in z.files if not k.endswith("_thr")]
        assert len(keys) == 23
        for key in keys:
            scores = z[key]  # training draw, true task, input, predicted task
            assert scores.shape == (3, 3, 256, 3) and np.isfinite(scores).all()
            hit = (scores.argmax(-1) == np.arange(3)[None, :, None]).transpose(1, 0, 2)
            estimates[key] = means(hit, blk, w, mask)
            info = {}
            for task, label in enumerate("SNQ"):
                correct = int((hit[task] & mask[task]).sum())
                count = int(mask[task].sum())
                info[label + "_items"] = int(eligible[task].sum())
                info[label + "_decisions"] = count
                info[label + "_correct"] = correct
                info[label + "_accuracy"] = 100 * correct / count
            assert np.isclose(estimates[key][0], np.mean([info[t+"_accuracy"] for t in "SNQ"]))
            details[key] = info
    assert np.allclose(estimates["length"], 100/3)
    rows = []
    for key in keys:
        row = summary("routing_14_tokens", key, estimates[key], estimates["rank"], "rank")
        rows.append({**row, **details[key]})
    save("length_control.csv", rows)
    for t, k, eligible_t in zip("SNQ", (2, 4, 4), eligible):
        print(t, int(eligible_t.sum()), "by class", eligible_t.reshape(-1,k).sum(0).tolist())
    for row in rows:
        print(row['method'], *(round(row[x], 3) for x in (
            'mean','diff','diff_lo','diff_hi','S_accuracy','N_accuracy','Q_accuracy')))


if __name__ == "__main__":
    main()

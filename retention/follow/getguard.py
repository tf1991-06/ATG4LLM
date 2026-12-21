import getdata as g
import numpy as np
from matched import LAST, collect, dump, init, log, prepare, torch
from protection import protection

if __name__ == "__main__":
    init()
    with torch.inference_mode():
        seq = protection()
        log("guard", len(seq))
        w = prepare("plain")
        res, x = collect(
            w,
            [s[:-1] for s in seq],
            [(i, j) for i in range(len(seq)) for j in range(16)],
        )
        h = torch.addmm(res, x, w[LAST].T)
        dump(g.CACHE / "guard.pt", {"h": h, "x": x})
        np.save(
            g.OUT / "guard_sha.npy",
            [g.hashlib.sha256(str(s).encode()).hexdigest() for s in seq],
        )
        log("guards done", len(h))

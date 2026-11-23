"""Extend a 61-input walk checkpoint with the t-2 action (MICRODUCK_PREV_ACTION=1, obs 61-74) as an equivalent net:
zero first-layer weights for the new inputs, their normalizer stats copied from the t-1 action's (obs 34-47), Adam
first moments zero-padded, second moments copied from the t-1 action's columns. The extended net's actions equal the original's for any input.

    cd train && .venv/bin/python -m xl_duck_md.extend_obs IN.pt OUT.pt
"""
import sys
import torch

LAST = slice(34, 48)


def extend(ck):
    a = ck["actor_state_dict"]
    w = a["mlp.0.weight"]
    assert w.shape[1] == 61, w.shape
    a["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], 14, dtype=w.dtype)], 1)
    for k in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
        a[k] = torch.cat([a[k], a[k][:, LAST]], 1)
    for st in ck["optimizer_state_dict"]["state"].values():
        if st["exp_avg"].shape == w.shape:
            # first moment 0; second moment = the t-1 action columns': with v = 0 Adam's first steps on the new weights
            # run ~6x lr each (walk_prev12v's first try collapsed in its first two updates, surrogate 0.08 / 0.27)
            st["exp_avg"] = torch.cat([st["exp_avg"], torch.zeros(w.shape[0], 14, dtype=w.dtype)], 1)
            st["exp_avg_sq"] = torch.cat([st["exp_avg_sq"], st["exp_avg_sq"][:, LAST]], 1)
    return ck


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    ck = torch.load(src, map_location="cpu", weights_only=False)
    torch.save(extend(ck), dst)
    print(f"{src} -> {dst}: actor input 61 -> 75")

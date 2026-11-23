"""int8 versions of a policy, for a microcontroller (ESP32: 520 KB SRAM, the float32 actor is 790 KB).

    w8    int8 weights (symmetric, one scale per output row), float activations: 4x smaller, ~float behaviour
    w8a8  also int8 layer inputs (symmetric, one scale per layer from float rollouts), int32 accumulate: integer MACs

QActor is the torch module of either (obs -> action, normalizer inside), used by play-style rollouts and exported to
ONNX by export_web --int8 (round/clamp ops, so the browser runs the same arithmetic).
"""
import numpy as np
import torch

from xl_duck_md.play import Policy  # play_mujoco.Policy (play.py puts train/ on the path)

# commands the activation ranges are calibrated on (float policy, from standing, 5 s each)
CALIB_CMDS = [(0.1, 0, 0), (0.2, 0, 0), (0.3, 0, 0), (0.4, 0, 0), (0, 0, 0.5), (0, 0, -0.5), (0.3, 0, 0.5), (0, 0, 0)]


def q8(x, scale):
    return torch.clamp(torch.round(x / scale), -127, 127)


def calibrate(ckpt, task):
    """Per-layer input scale: 99.99th percentile of |input| over float-policy rollouts, / 127."""
    from xl_duck_md.play import Robot
    pol, rob = Policy(ckpt), Robot(task)
    lins = [m for m in pol.mlp if isinstance(m, torch.nn.Linear)]
    seen = [[] for _ in lins]
    hooks = [l.register_forward_pre_hook(lambda m, a, i=i: seen[i].append(a[0].abs().flatten())) for i, l in enumerate(lins)]
    for cmd in CALIB_CMDS:
        rob.reset("stand")
        for _ in range(250):
            rob.step(pol, np.array(cmd, float))
    for h in hooks:
        h.remove()
    return [float(torch.quantile(torch.cat(s)[:2_000_000], 0.9999)) / 127 for s in seen]


class QActor(torch.nn.Module):
    def __init__(self, ckpt, mode, act_scales=None):
        super().__init__()
        pol = Policy(ckpt)
        self.mode = mode
        self.register_buffer("mean", pol.mean.clone())
        self.register_buffer("den", pol.std.clone() + 1e-2)
        lins = [m for m in pol.mlp if isinstance(m, torch.nn.Linear)]
        self.n = len(lins)
        for i, lin in enumerate(lins):
            ws = lin.weight.data.abs().amax(1, keepdim=True) / 127
            self.register_buffer(f"wq{i}", q8(lin.weight.data, ws))           # int8 values held in float
            self.register_buffer(f"ws{i}", ws.T.contiguous())
            self.register_buffer(f"b{i}", lin.bias.data.clone())
            if mode == "w8a8":
                self.register_buffer(f"as{i}", torch.tensor(act_scales[i]))

    def forward(self, obs):
        x = (obs - self.mean) / self.den
        for i in range(self.n):
            wq, ws, b = getattr(self, f"wq{i}"), getattr(self, f"ws{i}"), getattr(self, f"b{i}")
            if self.mode == "w8a8":
                a = getattr(self, f"as{i}")
                x = (q8(x, a) @ wq.T) * (a * ws) + b
            else:
                x = (x @ wq.T) * ws + b
            if i < self.n - 1:
                x = torch.nn.functional.elu(x)
        return x


class QPolicy:
    """Policy-compatible callable (obs -> action numpy) around a QActor."""

    def __init__(self, ckpt, mode, act_scales=None):
        self.actor = QActor(ckpt, mode, act_scales).eval()

    @torch.no_grad()
    def __call__(self, obs):
        return self.actor(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy()


def w8_ckpt(src, dst):
    """Checkpoint copy with every actor Linear (walk MLP and the MICRODUCK_CENET estimator) rounded to int8 weights,
    one scale per output row (= w8, the firmware's planned format), stored back as float: any gate runs on it unchanged.
    Returns the largest relative weight change."""
    ck = torch.load(src, map_location="cpu", weights_only=False)
    a, worst = ck["actor_state_dict"], 0.0
    for k, w in a.items():
        if k.endswith(".weight") and w.dim() == 2:
            s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
            a[k] = q8(w, s) * s
            worst = max(worst, float((a[k] - w).abs().max() / w.abs().max()))
    torch.save(ck, dst)
    return worst


if __name__ == "__main__":   # python -m xl_duck_md.quant SRC.pt DST.pt
    import sys
    print(f"w8 copy -> {sys.argv[2]}, max weight change {w8_ckpt(sys.argv[1], sys.argv[2]):.4f} of the row max")

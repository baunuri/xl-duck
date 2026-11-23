"""MICRODUCK_CENET estimator (tasks/cenet.py): a plain checkpoint extends to an equivalent estimator net, the optimizer
state follows its parameters, the estimator trains, and play.Policy's history path reproduces the training model."""
import sys
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage

from xl_duck_md.tasks.cenet import HIST, CenetMLPModel, PpoWithCenet

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from play_mujoco import Policy  # noqa: E402

N, D, A = 64, 61, 14
DIST = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}


def _obs():
    return TensorDict({"actor": torch.randn(N, D), "critic": torch.randn(N, 70),
                       "estimator": torch.randn(N, HIST + 1, D), "est_vel": torch.randn(N, 3) * 0.2}, batch_size=[N])


def _alg(latent):
    torch.manual_seed(0)
    obs = _obs()
    groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = CenetMLPModel(obs, groups, "actor", A, hidden_dims=(32, 32), obs_normalization=True,
                          distribution_cfg=dict(DIST), cenet_latent_dim=latent)
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=(32,), obs_normalization=True)
    return PpoWithCenet(actor, critic, RolloutStorage("rl", N, 4, obs, [A], "cpu")), obs


def _plain_ckpt(obs):
    torch.manual_seed(1)
    groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = MLPModel(obs, groups, "actor", A, hidden_dims=(32, 32), obs_normalization=True, distribution_cfg=dict(DIST))
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=(32,), obs_normalization=True)
    actor.update_normalization(obs)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()))
    (actor(obs).sum() + critic(obs).sum()).backward()
    opt.step()
    return actor, {"actor_state_dict": actor.state_dict(), "critic_state_dict": critic.state_dict(),
                   "optimizer_state_dict": opt.state_dict()}


def test_extend_plain_is_equivalent():
    for latent in (0, 16):
        alg, obs = _alg(latent)
        plain, ck = _plain_ckpt(obs)
        alg.load(ck, None, True)
        assert torch.allclose(alg.actor(obs), plain(obs), atol=1e-6)
        st = alg.optimizer.state_dict()["state"]
        w = alg.actor.mlp[0].weight
        i = next(k for k, p in enumerate(list(alg.actor.parameters()) + list(alg.critic.parameters())) if p is w)
        assert st[i]["exp_avg_sq"].shape == w.shape and (st[i]["exp_avg_sq"][:, D:] > 0).all()
        alg.optimizer.step()   # the re-indexed state is usable


def test_estimator_trains():
    alg, obs = _alg(16)
    frames = alg.actor.norm_frames(obs["estimator"])
    v = frames[:, -1, :3].detach()   # a learnable target
    first = None
    for _ in range(200):
        loss, parts = alg.actor.cenet.loss(frames, v, 0.5, 10.0)
        alg.cenet_optimizer.zero_grad(); loss.backward(); alg.cenet_optimizer.step()
        first = first or parts["cenet_vel_mse"].item()
    assert parts["cenet_vel_mse"].item() < 0.2 * first


def test_play_policy_matches_model(tmp_path):
    alg, obs = _alg(16)
    alg.actor.update_normalization(obs)
    torch.save({"actor_state_dict": alg.actor.state_dict()}, tmp_path / "m.pt")
    pol = Policy(str(tmp_path / "m.pt"))
    seq = [np.random.randn(D).astype(np.float32) for _ in range(8)]
    seq[0][34:48] = 0   # episode start: history backfilled
    for o in seq:
        a = pol(o)
    hist = torch.stack([torch.as_tensor(o) for o in ([seq[0]] * HIST + seq)[-(HIST + 1):]])[None]
    td = TensorDict({"actor": torch.as_tensor(seq[-1])[None], "estimator": hist}, batch_size=[1])
    assert np.allclose(a, alg.actor(td)[0].detach().numpy(), atol=1e-5)


if __name__ == "__main__":   # the venv has no pytest: python tests/test_cenet.py
    import tempfile
    test_extend_plain_is_equivalent(); test_estimator_trains()
    with tempfile.TemporaryDirectory() as d:
        test_play_policy_matches_model(Path(d))
    print("ok")

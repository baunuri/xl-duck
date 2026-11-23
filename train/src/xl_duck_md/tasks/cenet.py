"""XL-DUCK (MICRODUCK_CENET=vel|full), 2026-11-08: a DreamWaQ-style estimator (arXiv 2301.10602) in front of the actor.

An encoder reads the last H=5 actor-obs frames (env group "estimator": every actor term with a 6-frame history,
frame-major (N, 6, D)) and outputs
  * v_hat (3): body linear velocity, trained by MSE against the sim's true one (group "est_vel");
  * (full only) z (16): the latent MEAN of a beta-VAE whose decoder predicts the NEXT frame.
The actor reads [normalized obs, v_hat, z]. Ported from ~/code/a1-dreamwaq (cenet.py / refmatch.py) with its fixes:
  * the actor gets the latent MEAN, never a sample (a sample makes PPO's recomputed ratio see latent noise; on the
    A1 the sampled-z run collapsed),
  * v_hat / z are detached into the actor (the estimator learns only from its own loss),
  * free bits on the KL (0.5 nat / dim) so the posterior cannot collapse onto the prior (the A1's beta ran away),
  * next-frame target from the 6th frame: window frames[1:6] -> policy, frames[0:5] -> loss with target frames[5].
Frames are normalized with the actor's own obs normalizer (its stats are the per-frame stats). The estimator trains
in its own pass after each PPO update, own Adam (the distill.py BC pattern).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, EmpiricalNormalization
from mjlab.rl import RslRlModelCfg

from xl_duck_md.tasks.symmetry import PpoWithSymmetryCfg

HIST = 5          # frames the encoder reads (the env group holds HIST + 1)
VEL = 3
FREE_NATS = 0.5
SIGMA_MIN, SIGMA_MAX = 1e-4, 5.0


class CENet(nn.Module):
    def __init__(self, frame_dim: int, latent_dim: int = 0, hidden=(128, 64)):
        super().__init__()
        self.frame_dim, self.latent_dim = frame_dim, latent_dim
        self.encoder = nn.Sequential(nn.Linear(frame_dim * HIST, hidden[0]), nn.ELU(),
                                     nn.Linear(hidden[0], hidden[1]), nn.ELU())
        self.vel_head = nn.Linear(hidden[1], VEL)
        if latent_dim:
            self.fc_mu = nn.Linear(hidden[1], latent_dim)
            self.fc_sigma = nn.Linear(hidden[1], latent_dim)
            self.decoder = nn.Sequential(nn.Linear(latent_dim, 64), nn.ELU(), nn.Linear(64, 128), nn.ELU(),
                                         nn.Linear(128, frame_dim))

    @property
    def out_dim(self) -> int:
        return VEL + self.latent_dim

    def encode(self, window: torch.Tensor):
        """window (B, HIST, D) normalized, oldest first -> v_hat, mu, sigma (None without a latent)."""
        f = self.encoder(window.flatten(1))
        if not self.latent_dim:
            return self.vel_head(f), None, None
        sigma = nn.functional.softplus(self.fc_sigma(f)).clamp(SIGMA_MIN, SIGMA_MAX)
        return self.vel_head(f), self.fc_mu(f), sigma

    def policy_features(self, frames: torch.Tensor) -> torch.Tensor:
        """frames (B, HIST+1, D) normalized -> [v_hat, mu] from the window ending at the current frame."""
        v, mu, _ = self.encode(frames[:, 1:])
        return v if mu is None else torch.cat([v, mu], -1)

    def loss(self, frames: torch.Tensor, v_true: torch.Tensor, beta: float, vel_w: float):
        """Window ending one frame back predicts the current frame (= the paper's next-frame target, shifted)."""
        v, mu, sigma = self.encode(frames[:, :-1])
        mse_v = nn.functional.mse_loss(v, v_true)
        out = {"cenet_vel_mse": mse_v}
        total = vel_w * mse_v
        if mu is not None:
            recon = self.decoder(mu + sigma * torch.randn_like(sigma))
            mse_r = nn.functional.mse_loss(recon, frames[:, -1])
            kl = 0.5 * (mu.pow(2) + sigma.pow(2) - 1.0 - 2.0 * sigma.log())
            total = total + mse_r + beta * kl.clamp(min=FREE_NATS).sum(-1).mean()
            out |= {"cenet_recon_mse": mse_r, "cenet_kl": kl.sum(-1).mean()}
        return total, out


class CenetMLPModel(MLPModel):
    """MLPModel whose MLP input is [normalized obs, v_hat (, z)]; the estimator reads obs[est_group]."""

    def __init__(self, obs: TensorDict, obs_groups, obs_set, output_dim, *, cenet_latent_dim: int = 0,
                 est_group: str = "estimator", **kwargs):
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.est_group = est_group
        frames = obs[est_group]
        assert frames.dim() == 3 and frames.shape[1] == HIST + 1 and frames.shape[2] == self.obs_dim, \
            f"estimator group {tuple(frames.shape)} != (N, {HIST + 1}, {self.obs_dim})"
        self.cenet = CENet(self.obs_dim, cenet_latent_dim)
        # rebuild the MLP for the wider input (the parent sized it for the obs alone)
        self.mlp = MLP(self.obs_dim + self.cenet.out_dim, self.mlp[-1].out_features,
                       kwargs.get("hidden_dims", (256, 256, 256)), kwargs.get("activation", "elu"))
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp)
        # the estimator's outputs get their own running normalizer, like the obs: raw v_hat is ~0.15 m/s against ~1 for
        # every normalized obs, and walk_cenet_full / _vel (2026-11-09) barely used it (zero-init columns learn ~5x slower)
        self.feat_normalizer = EmpiricalNormalization(self.cenet.out_dim) if self.obs_normalization else nn.Identity()
        print(f"[cenet] actor input {self.obs_dim} + {self.cenet.out_dim} (v_hat{' + z ' + str(cenet_latent_dim) if cenet_latent_dim else ''})")

    def norm_frames(self, frames: torch.Tensor) -> torch.Tensor:
        return self.obs_normalizer(frames.flatten(0, 1)).view_as(frames)

    def get_latent(self, obs, masks=None, hidden_state=None):
        x = super().get_latent(obs, masks, hidden_state)
        with torch.no_grad():
            feat = self.cenet.policy_features(self.norm_frames(obs[self.est_group]))
        return torch.cat([x, self.feat_normalizer(feat)], -1)

    def update_normalization(self, obs) -> None:
        super().update_normalization(obs)
        if self.obs_normalization:
            with torch.no_grad():
                self.feat_normalizer.update(self.cenet.policy_features(self.norm_frames(obs[self.est_group])))


@dataclass
class CenetModelCfg(RslRlModelCfg):
    class_name: str = "xl_duck_md.tasks.cenet.CenetMLPModel"
    cenet_latent_dim: int = 0


def default_cenet_cfg() -> dict:
    return {"learning_rate": 1e-3, "epochs": 5, "mini_batches": 4, "beta": 0.5, "vel_w": 10.0, "vel_group": "est_vel"}


@dataclass
class PpoWithCenetCfg(PpoWithSymmetryCfg):
    cenet_cfg: dict = field(default_factory=default_cenet_cfg)
    class_name: str = "xl_duck_md.tasks.cenet.PpoWithCenet"


class PpoWithCenet(PPO):
    def __init__(self, actor, critic, storage, *args, cenet_cfg: dict | None = None, **kwargs):
        super().__init__(actor, critic, storage, *args, **kwargs)
        self.cenet_cfg = cenet_cfg or default_cenet_cfg()
        self.cenet_optimizer = torch.optim.Adam(self.actor.cenet.parameters(), lr=self.cenet_cfg["learning_rate"])

    def update(self) -> dict[str, float]:
        loss_dict = super().update()   # clears the storage's step counter only; the rollout is still there
        c = self.cenet_cfg
        obs = self.storage.observations.flatten(0, 1)
        frames, v_true = obs[self.actor.est_group], obs[c["vel_group"]]
        n = frames.shape[0]
        sums: dict[str, float] = {}
        steps = 0
        for _ in range(c["epochs"]):
            perm = torch.randperm(n, device=frames.device)
            for sel in perm.chunk(c["mini_batches"]):
                with torch.no_grad():
                    f = self.actor.norm_frames(frames[sel])
                loss, parts = self.actor.cenet.loss(f, v_true[sel], c["beta"], c["vel_w"])
                self.cenet_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.cenet.parameters(), self.max_grad_norm)
                self.cenet_optimizer.step()
                for k, v in parts.items():
                    sums[k] = sums.get(k, 0.0) + v.item()
                steps += 1
        loss_dict.update({k: v / steps for k, v in sums.items()})
        return loss_dict

    def _extend_plain(self, ck: dict) -> None:
        """Resume from a plain (estimator-less) checkpoint as an equivalent net: zero first-layer weights for the
        estimator inputs, the fresh estimator's own init, the PPO Adam state re-indexed around the estimator's
        parameters (they sit in the actor's parameter list but never get a PPO gradient). New columns: first moment 0,
        second moment = the row's mean over the old columns (a zero one makes Adam's first steps huge, extend_obs.py)."""
        a = ck["actor_state_dict"]
        w = a["mlp.0.weight"]
        extra = self.actor.mlp[0].in_features - w.shape[1]
        a["mlp.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], extra)], 1)
        a.update({k: v.detach().cpu() for k, v in self.actor.state_dict().items() if k not in a})   # estimator, its normalizer
        params = list(self.actor.parameters()) + list(self.critic.parameters())
        cen = {id(p) for p in self.actor.cenet.parameters()}
        new_idx = [i for i, p in enumerate(params) if id(p) not in cen]
        opt = ck["optimizer_state_dict"]
        assert len(opt["param_groups"][0]["params"]) == len(new_idx), "checkpoint optimizer does not match the net"
        opt["state"] = {new_idx[int(i)]: st for i, st in opt["state"].items()}
        opt["param_groups"][0]["params"] = list(range(len(params)))
        st = opt["state"][next(i for i, p in enumerate(params) if p is self.actor.mlp[0].weight)]
        st["exp_avg"] = torch.cat([st["exp_avg"], st["exp_avg"].new_zeros(w.shape[0], extra)], 1)
        st["exp_avg_sq"] = torch.cat([st["exp_avg_sq"], st["exp_avg_sq"].mean(1, keepdim=True).expand(-1, extra)], 1)
        print(f"[cenet] extended a plain checkpoint: actor input {w.shape[1]} -> {w.shape[1] + extra}, estimator fresh")

    def save(self) -> dict:
        d = super().save()
        d["cenet_optimizer_state_dict"] = self.cenet_optimizer.state_dict()
        return d

    def load(self, loaded_dict, load_cfg, strict):
        if not any(k.startswith("cenet.") for k in loaded_dict["actor_state_dict"]):
            self._extend_plain(loaded_dict)
        r = super().load(loaded_dict, load_cfg, strict)
        if "cenet_optimizer_state_dict" in loaded_dict and (load_cfg is None or load_cfg.get("optimizer")):
            self.cenet_optimizer.load_state_dict(loaded_dict["cenet_optimizer_state_dict"])
        return r


CENET_MODE = os.environ.get("MICRODUCK_CENET", "")   # "" off, "vel" = v_hat only, "full" = v_hat + 16-d latent

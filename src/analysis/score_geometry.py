"""Score-based geometry of a point cloud, used by notebooks/09_latent_geometry.ipynb.

A small MLP is trained by denoising score matching with a variance-exploding
noise schedule (Song et al. 2021, arXiv:2011.13456). At noise level sigma,
Gamma(x) = I + sigma^2 grad s(x) = Cov[x0 | x] / sigma^2 approximates the
projector onto the tangent space, so its trace estimates the local dimension.

Adapted from code written by a member of this team for another project
(imd-neuro-template).
"""

import math

import numpy as np
import torch
from torch import nn


class VESchedule:
    """Geometric noise schedule sigma(t) = sigma_min (sigma_max / sigma_min)^t, t in [0, 1]."""

    def __init__(self, sigma_min, sigma_max):
        self.sigma_min, self.sigma_max = float(sigma_min), float(sigma_max)
        self.log_ratio = math.log(self.sigma_max / self.sigma_min)

    def sigma(self, t):
        return self.sigma_min * torch.exp(t * self.log_ratio)

    def g(self, t):
        """Diffusion coefficient of the forward SDE dx = g(t) dW, so that Var = sigma(t)^2."""
        return self.sigma(t) * math.sqrt(2 * self.log_ratio)


class NoisePredictor(
    nn.Module
):  # this class is a neural network that predicts the noise added to the data
    """eps_hat(x, sigma): MLP on [x, embedding(log sigma)]."""

    def __init__(self, dim, hidden=256, depth=4, emb_dim=64):
        super().__init__()  # needed
        self.noise_emb = nn.Sequential(
            nn.Linear(1, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )
        layers, width = [], dim + emb_dim  # initialize layers and width for the MLP
        for _ in range(depth):  # repeat 4 times to create the MLP layers
            layers += [nn.Linear(width, hidden), nn.SiLU()]
            width = hidden
        layers.append(nn.Linear(width, dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, sigma):
        emb = self.noise_emb(torch.log(sigma)[:, None])
        return self.net(torch.cat([x, emb], dim=1))


def score(model, x, sigma):
    """Score of the noisy density: s(x, sigma) = -eps_hat / sigma. sigma: float or tensor (batch,)."""
    if not torch.is_tensor(sigma) or sigma.ndim == 0:
        sigma = x.new_full((x.shape[0],), float(sigma))
    return -model(x, sigma) / sigma[:, None]


def train(
    model, X, schedule, steps=20_000, batch=1024, lr=1e-3, seed=0, log_every=1000
):
    """Denoising score matching: minimise E || eps_hat(x + sigma eps, sigma) - eps ||^2,
    with t ~ U(0, 1) (sigma log-uniform). X: (N, d) array. Returns the loss every log_every steps."""
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    X = torch.as_tensor(X, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    history, running = [], 0.0
    model.train()
    for step in range(steps):
        x0 = X[
            torch.randint(len(X), (batch,), generator=gen)
        ]  # 1024 clean points drawn from Z
        t = torch.rand(batch, generator=gen)  # a random time per point
        sigma = schedule.sigma(t)  # random noise level per point
        eps = torch.randn(
            x0.shape, generator=gen
        )  # random noise added to the clean points
        loss = (
            (model(x0 + sigma[:, None] * eps, sigma) - eps) ** 2
        ).mean()  # loss = mean squared error between the predicted noise and the true noise
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running += loss.item()
        if (step + 1) % log_every == 0:
            history.append(running / log_every)
            running = 0.0
    model.eval()
    return np.array(history)


@torch.no_grad()
def sample_reverse_sde(
    model, schedule, n, dim, steps=1000, t_end=0.0, seed=0, snapshot_sigmas=None
):
    """Euler-Maruyama on the reverse SDE dx = -g^2 s dt + g dW_bar, from t=1 to t_end.
    t_end=0 stops at sigma_min. Returns (n, dim).
    snapshot_sigmas: optional list of noise levels; then also returns {sigma: (n, dim)}, the points
    at the first step where the noise level has come down to sigma (sigma_max = the starting noise)."""
    gen = torch.Generator().manual_seed(seed)
    x = schedule.sigma_max * torch.randn(n, dim, generator=gen)
    times = torch.linspace(1.0, t_end, steps + 1)
    snapshots = {}

    def record(sigma_now):
        for s in snapshot_sigmas or []:
            if s not in snapshots and sigma_now <= s * (1 + 1e-6):
                snapshots[s] = x.numpy().copy()

    record(float(schedule.sigma(times[0])))
    for i in range(steps):
        t, dt = times[i], times[i] - times[i + 1]
        g = schedule.g(t)
        x = x + g**2 * score(model, x, schedule.sigma(t)) * dt
        if i < steps - 1:  # no noise at the last step
            x = x + g * torch.sqrt(dt) * torch.randn(x.shape, generator=gen)
        record(float(schedule.sigma(times[i + 1])))
    if snapshot_sigmas is None:
        return x.numpy()
    return x.numpy(), snapshots


def score_and_gamma(model, x, sigma, clip=True, batch=2048):
    """Score s(x) and Gamma(x) = I + sigma^2 J_s(x) at each point, J_s by autograd (torch.func.jacrev).

    x: (n, d) array. Returns s (n, d) and Gamma (n, d, d), symmetrised.
    clip: Gamma is a covariance / sigma^2, so its eigenvalues are in [0, 1] in theory; the network gives a
    few slightly outside, which make the Laplacian non-positive with high-degree bases -> clip them."""
    sig = torch.tensor([float(sigma)])

    def f(y):  # one point (d,) -> score (d,)
        return score(model, y[None], sig)[0]

    jac = torch.func.vmap(torch.func.jacrev(f))  # (n, d) -> (n, d, d)
    S, G = [], []
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(x[i : i + batch], dtype=torch.float32)
        J = jac(xb).detach().numpy()
        with torch.no_grad():
            S.append(score(model, xb, float(sigma)).numpy())
        Gb = np.eye(x.shape[1]) + sigma**2 * J
        G.append((Gb + Gb.swapaxes(1, 2)) / 2)
    S, G = np.concatenate(S), np.concatenate(G)
    if clip:
        w, V = np.linalg.eigh(G)
        G = np.einsum("nia,na,nja->nij", V, np.clip(w, 0.0, 1.0), V)
    return S, G

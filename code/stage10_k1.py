"""Stage 10, kill test K1 (pre-registered in RESEARCH_NOTES.md, 2026-11-07): does a variational
world latent, decoded through the contact layer, identify the floor friction coefficient from the
first 10 random-action steps in a new world?

Hopper-v5 with a per-world friction coefficient mu ~ U[0.4, 1.4] on every geom. 50 training worlds
and 20 held-out worlds, 400 random-action steps each (resets inside a world keep its mu). One GRU
encoder q(z | last 10 transitions), z in R^4, and two decoders trained from scratch:
  l3z   v' = layer(v_free + residual(s, a, z), mu(z))   the stage 10 world model
  z     v' = v_free + residual(s, a, z)                 no layer (ablation)
Pass (pre-registered): on the held-out worlds, Spearman rho between E[mu(z)] at the first full window
(after 10 steps) and the true mu is >= 0.8 for l3z. For the no-layer model mu(z) has no role in the
loss, so a linear probe from E[z] to mu (fitted on the training worlds) is reported for both.
GPU: queue only. Writes results/stage10_k1.json."""
import json
import pathlib
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

from exploit_test import DEV, mlp
from exploit_test2 import Task, collect_random
from mbrl_compare import FreePath
from robot_torch import ContactLayer

H, ZDIM, EPOCHS, BATCH, KL_WEIGHT = 10, 4, 30, 256, 1e-3
MU_LO, MU_HI = 0.4, 1.4


class FrictionTask(Task):
    """Hopper whose floor friction coefficient is a per-world parameter."""

    def set_mu(self, mu):
        self.u.model.geom_friction[:, 0] = mu  # MuJoCo takes the max over the pair, so set all geoms


def worlds(task, n, rng, steps=400):
    """n worlds with random mu; returns per-world arrays (obs, act, nxt) and the mu list."""
    out, mus = [], []
    for _ in range(n):
        mu = float(rng.uniform(MU_LO, MU_HI))
        task.set_mu(mu)
        rows = collect_random(task, steps, rng)
        out.append(tuple(np.array(x, dtype=np.float32) for x in zip(*rows)))
        mus.append(mu)
    return out, np.array(mus)


class Encoder(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.gru = nn.GRU(2 * obs_dim + act_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2 * ZDIM)

    def forward(self, win):  # win: (B, H, 2*obs+act), already normalised
        _, h = self.gru(win)
        m, ls = self.head(h[0]).chunk(2, -1)
        return m, ls.clamp(-6, 2)


class WorldModel(nn.Module):
    """Known free motion + learned residual conditioned on z, optionally through the contact layer
    with the cone's friction coefficient taken from z."""

    def __init__(self, obs_dim, act_dim, use_layer):
        super().__init__()
        self.enc = Encoder(obs_dim, act_dim)
        self.res = mlp(obs_dim + act_dim + ZDIM, obs_dim)
        self.mu_head = nn.Linear(ZDIM, 1)
        self.use_layer = use_layer
        for name, dim in [("xm", obs_dim + act_dim), ("xs", obs_dim + act_dim), ("rm", obs_dim), ("rs", obs_dim),
                          ("dm", obs_dim), ("ds", obs_dim), ("wm", 2 * obs_dim + act_dim), ("ws", 2 * obs_dim + act_dim)]:
            self.register_buffer(name, torch.zeros(dim))

    def mu(self, z):
        return MU_LO - 0.2 + (MU_HI - MU_LO + 0.4) * torch.sigmoid(self.mu_head(z)).squeeze(-1)  # [0.2, 1.6]

    def predict(self, obs, act, z, free, layer):
        x = (torch.cat([obs, act, z], -1) - torch.cat([self.xm, torch.zeros(ZDIM, device=obs.device)])) \
            / torch.cat([self.xs, torch.ones(ZDIM, device=obs.device)])
        target = free + self.res(x) * self.rs + self.rm
        if self.use_layer:
            return layer(obs, act, target, mu=self.mu(z))
        return target


def make_windows(world, task):
    """Transition features and windows of the last H transitions for every t >= H-1."""
    obs, act, nxt = world
    feat = np.concatenate([obs, act, nxt - obs], 1)
    idx = np.arange(H - 1, len(obs))
    win = np.stack([feat[t - H + 1:t + 1] for t in idx])  # (N, H, F)
    return obs[idx], act[idx], nxt[idx], win


def fit(model, layer, free, train_worlds, task, rng, log):
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)
    parts = [make_windows(w, task) for w in train_worlds]
    obs, act, nxt, win = (t(np.concatenate(p)) for p in zip(*parts))
    with torch.no_grad():
        f = torch.cat([free(obs[i:i + 4096], act[i:i + 4096]) for i in range(0, len(obs), 4096)])
    x = torch.cat([obs, act], -1)
    r, d = nxt - f, nxt - obs
    model.xm, model.xs = x.mean(0), x.std(0) + 1e-6
    model.rm, model.rs = r.mean(0), r.std(0) + 1e-6
    model.dm, model.ds = d.mean(0), d.std(0) + 1e-6
    wflat = win.reshape(-1, win.shape[-1])
    model.wm, model.ws = wflat.mean(0), wflat.std(0) + 1e-6
    winn = (win - model.wm) / model.ws
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    n = len(obs)
    for ep in range(EPOCHS):
        perm = torch.randperm(n, device=DEV)
        tot, t0 = 0.0, time.time()
        for b in range(0, n, BATCH):
            j = perm[b:b + BATCH]
            m, ls = model.enc(winn[j])
            z = m + torch.randn_like(m) * ls.exp()
            pred = model.predict(obs[j], act[j], z, f[j], layer)
            nll = (((pred - nxt[j]) / model.ds) ** 2).mean()
            kl = 0.5 * (m ** 2 + (2 * ls).exp() - 2 * ls - 1).sum(-1).mean()
            loss = nll + KL_WEIGHT * kl
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            tot += float(nll) * len(j)
        log(f"  epoch {ep} nll {tot / n:.4f} kl {float(kl):.3f} ({time.time() - t0:.0f}s)")


@torch.no_grad()
def infer(model, world, task):
    """E[mu(z)] and E[z] at the first full window (after H steps) and averaged over all windows."""
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)
    _, _, _, win = make_windows(world, task)
    m, _ = model.enc((t(win) - model.wm) / model.ws)
    mu = model.mu(m)
    return float(mu[0]), float(mu.mean()), m[0].cpu().numpy(), m.mean(0).cpu().numpy()


def probe(z_train, mu_train, z_test):
    """Linear probe from E[z] to mu, fitted on the training worlds (least squares with a bias)."""
    A = np.concatenate([z_train, np.ones((len(z_train), 1))], 1)
    w = np.linalg.lstsq(A, mu_train, rcond=None)[0]
    return np.concatenate([z_test, np.ones((len(z_test), 1))], 1) @ w


def main():
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    task = FrictionTask("Hopper-v5")
    task.env.reset(seed=0)
    t0 = time.time()
    train_w, mu_train = worlds(task, 50, rng)
    test_w, mu_test = worlds(task, 20, rng)
    log(f"data: 50 train worlds, 20 held-out worlds, {sum(len(w[0]) for w in train_w)} train transitions "
        f"({time.time() - t0:.0f}s); mu range {MU_LO}-{MU_HI}")
    free = FreePath(task.env)
    layer = ContactLayer(task.env, fista_iters=50, k_contacts=4, slots=(0,))  # the stage 5b Hopper layer
    report = {"H": H, "zdim": ZDIM, "epochs": EPOCHS, "kl_weight": KL_WEIGHT, "mu_train": mu_train.tolist(),
              "mu_test": mu_test.tolist(), "models": {}}
    for name, use_layer in [("l3z", True), ("z", False)]:
        torch.manual_seed(1)
        model = WorldModel(task.obs_dim, task.act_dim, use_layer).to(DEV)
        log(f"== {name} (layer={use_layer})")
        t1 = time.time()
        fit(model, layer, free, train_w, task, rng, log)
        tr = [infer(model, w, task) for w in train_w]
        te = [infer(model, w, task) for w in test_w]
        mu_first, mu_avg = np.array([x[0] for x in te]), np.array([x[1] for x in te])
        z_first_tr, z_first_te = np.array([x[2] for x in tr]), np.array([x[2] for x in te])
        z_avg_tr, z_avg_te = np.array([x[3] for x in tr]), np.array([x[3] for x in te])
        rho_first = float(spearmanr(mu_first, mu_test)[0])
        rho_avg = float(spearmanr(mu_avg, mu_test)[0])
        rho_probe_first = float(spearmanr(probe(z_first_tr, mu_train, z_first_te), mu_test)[0])
        rho_probe_avg = float(spearmanr(probe(z_avg_tr, mu_train, z_avg_te), mu_test)[0])
        rho_train = float(spearmanr(np.array([x[0] for x in tr]), mu_train)[0])
        res = {"rho_mu_first_window": rho_first, "rho_mu_all_windows": rho_avg,
               "rho_probe_first_window": rho_probe_first, "rho_probe_all_windows": rho_probe_avg,
               "rho_mu_first_window_train": rho_train,
               "rmse_mu_first_window": float(np.sqrt(np.mean((mu_first - mu_test) ** 2))),
               "mu_hat_first_window": mu_first.round(3).tolist(), "minutes": round((time.time() - t1) / 60, 1)}
        report["models"][name] = res
        log(f"  {name}: rho(E[mu(z)], mu) first window {rho_first:.3f}, all windows {rho_avg:.3f}; "
            f"linear probe first {rho_probe_first:.3f}, all {rho_probe_avg:.3f}; train first {rho_train:.3f}; "
            f"rmse {res['rmse_mu_first_window']:.3f}; {res['minutes']} min")
    report["K1_pass"] = bool(report["models"]["l3z"]["rho_mu_first_window"] >= 0.8)
    log(f"K1 {'PASS' if report['K1_pass'] else 'FAIL'}: l3z rho first window = "
        f"{report['models']['l3z']['rho_mu_first_window']:.3f} (bar 0.8)")
    report["log"] = lines
    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("results/stage10_k1.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

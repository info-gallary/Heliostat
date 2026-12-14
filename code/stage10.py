"""Stage 10: a variational world latent and a policy trained through the contact layer
(pre-registered in RESEARCH_NOTES.md, 2026-11-07). Hopper-v5 with a per-episode floor friction
coefficient mu ~ U[0.4, 1.4].

Methods, all MBPO-style (SAC trained on real transitions plus short rollouts of a learned model
started from real states; same budget, same planner-free protocol):
  mbpo      black-box 3-member ensemble; the policy sees s                       (the standard)
  mbpo_z    known free motion + residual(s, a, z), GRU latent, no layer; policy sees (s, E[z])
  mbpo_l3z  as mbpo_z, with the contact layer and the cone's friction coefficient mu(z)   (ours)
Score: mean real return of the last 10 evaluation episodes. T3: Spearman(E[mu(z)], mu) over the
evaluation episodes. GPU; queue only. Writes results/stage10/Hopper-v5_{method}_seed{seed}.json.
--smoke runs a 5-minute version of the whole loop to catch code errors."""
import argparse
import collections
import copy
import json
import pathlib
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

from exploit_test import DEV, Ensemble, mlp, train
from mbrl_compare import FreePath
from robot_torch import ContactLayer
from stage10_k1 import H, KL_WEIGHT, MU_HI, MU_LO, ZDIM, Encoder, FrictionTask

EVAL_MUS = [0.45, 0.7, 0.9, 1.1, 1.35]  # one evaluation episode per value, fixed for every method and seed
CFG = dict(total=60000, warmup=5000, retrain=2000, epochs=8, rollout_every=250, rollouts=10000,
           k_start=1, k_end=5, updates_per_step=10, batch=256, real_frac=0.05, eval_every=2000,
           model_capacity=400000, gamma=0.99, tau=0.005, lr=3e-4)
SMOKE = dict(total=5600, warmup=5000, retrain=200, epochs=1, rollout_every=100, rollouts=2000, k_start=1,
             k_end=3, updates_per_step=2, batch=256, real_frac=0.05, eval_every=300, model_capacity=50000,
             gamma=0.99, tau=0.005, lr=3e-4)


# ----------------------------------------------------------------------------- world models
class LatentEnsemble(nn.Module):
    """Known free motion plus n learned residual heads conditioned on a GRU latent z of the last H
    transitions; optionally through the contact layer with the cone's friction coefficient mu(z)."""

    def __init__(self, obs_dim, act_dim, n, use_layer):
        super().__init__()
        self.enc = Encoder(obs_dim, act_dim)
        self.heads = nn.ModuleList(mlp(obs_dim + act_dim + ZDIM, obs_dim) for _ in range(n))
        self.mu_head = nn.Linear(ZDIM, 1)
        self.use_layer = use_layer
        F = 2 * obs_dim + act_dim
        for name, dim in [("xm", obs_dim + act_dim), ("xs", obs_dim + act_dim), ("rm", obs_dim), ("rs", obs_dim),
                          ("dm", obs_dim), ("ds", obs_dim), ("wm", F), ("ws", F)]:
            self.register_buffer(name, torch.zeros(dim) if name.endswith("m") else torch.ones(dim))

    def mu(self, z):
        return MU_LO - 0.2 + (MU_HI - MU_LO + 0.4) * torch.sigmoid(self.mu_head(z)).squeeze(-1)

    def encode(self, win):
        m, ls = self.enc((win - self.wm) / self.ws)
        return m, ls

    def predict(self, obs, act, z, free, layer, member):
        x = torch.cat([(torch.cat([obs, act], -1) - self.xm) / self.xs, z], -1)
        target = free + self.heads[member](x) * self.rs + self.rm
        return layer(obs, act, target, mu=self.mu(z)) if self.use_layer else target


def fit_latent(model, layer, free, obs, act, nxt, win, epochs, log):
    """ELBO over all heads: Gaussian NLL on normalised state deltas + KL to N(0, I)."""
    with torch.no_grad():
        f = torch.cat([free(obs[i:i + 4096], act[i:i + 4096]) for i in range(0, len(obs), 4096)])
    x, r, d = torch.cat([obs, act], -1), nxt - f, nxt - obs
    model.xm, model.xs = x.mean(0), x.std(0) + 1e-6
    model.rm, model.rs = r.mean(0), r.std(0) + 1e-6
    model.dm, model.ds = d.mean(0), d.std(0) + 1e-6
    wf = win.reshape(-1, win.shape[-1])
    model.wm, model.ws = wf.mean(0), wf.std(0) + 1e-6
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    n = len(obs)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        tot = 0.0
        for b in range(0, n, 256):
            j = perm[b:b + 256]
            m, ls = model.encode(win[j])
            z = m + torch.randn_like(m) * ls.exp()
            nll = sum((((model.predict(obs[j], act[j], z, f[j], layer, h) - nxt[j]) / model.ds) ** 2).mean()
                      for h in range(len(model.heads))) / len(model.heads)
            kl = 0.5 * (m ** 2 + (2 * ls).exp() - 2 * ls - 1).sum(-1).mean()
            loss = nll + KL_WEIGHT * kl
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            tot += float(nll) * len(j)
    log(f"    model nll {tot / n:.4f} kl {float(kl):.3f}")


# ----------------------------------------------------------------------------- SAC
class Actor(nn.Module):
    def __init__(self, inp, act_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inp, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2 * act_dim))

    def forward(self, x, deterministic=False, with_logp=True):
        m, ls = self.net(x).chunk(2, -1)
        ls = ls.clamp(-5, 2)
        u = m if deterministic else m + torch.randn_like(m) * ls.exp()
        a = torch.tanh(u)
        if not with_logp:
            return a, None
        logp = (-0.5 * ((u - m) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp = logp - (2 * (np.log(2) - u - nn.functional.softplus(-2 * u))).sum(-1)
        return a, logp


class Critic(nn.Module):
    def __init__(self, inp, act_dim):
        super().__init__()
        mk = lambda: nn.Sequential(nn.Linear(inp + act_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
        self.q1, self.q2 = mk(), mk()

    def forward(self, x, a):
        xa = torch.cat([x, a], -1)
        return self.q1(xa).squeeze(-1), self.q2(xa).squeeze(-1)


class SAC:
    def __init__(self, inp, act_dim, cfg):
        self.actor, self.critic = Actor(inp, act_dim).to(DEV), Critic(inp, act_dim).to(DEV)
        self.target = copy.deepcopy(self.critic)
        self.log_alpha = torch.zeros((), device=DEV, requires_grad=True)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=cfg["lr"])
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=cfg["lr"])
        self.opt_al = torch.optim.Adam([self.log_alpha], lr=cfg["lr"])
        self.gamma, self.tau, self.ent = cfg["gamma"], cfg["tau"], -float(act_dim)

    @torch.no_grad()
    def act(self, x, deterministic=False):
        return self.actor(x, deterministic, with_logp=False)[0]

    def update(self, x, a, r, x2, done):
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, lp2 = self.actor(x2)
            q1t, q2t = self.target(x2, a2)
            y = r + self.gamma * (1 - done) * (torch.minimum(q1t, q2t) - alpha * lp2)
        q1, q2 = self.critic(x, a)
        lc = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
        self.opt_c.zero_grad()
        lc.backward()
        self.opt_c.step()
        an, lp = self.actor(x)
        q1n, q2n = self.critic(x, an)
        la = (alpha * lp - torch.minimum(q1n, q2n)).mean()
        self.opt_a.zero_grad()
        la.backward()
        self.opt_a.step()
        lal = -(self.log_alpha * (lp.detach() + self.ent)).mean()
        self.opt_al.zero_grad()
        lal.backward()
        self.opt_al.step()
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.target.parameters()):
                pt.mul_(1 - self.tau).add_(self.tau * p)


# ----------------------------------------------------------------------------- buffers
class Buffer:
    """Fixed-capacity GPU ring buffer of named tensors."""

    def __init__(self, capacity, shapes):
        self.cap, self.n, self.i = capacity, 0, 0
        self.data = {k: torch.zeros((capacity, *s), device=DEV) for k, s in shapes.items()}

    def add(self, **rows):
        b = len(next(iter(rows.values())))
        idx = (self.i + torch.arange(b, device=DEV)) % self.cap
        for k, v in rows.items():
            self.data[k][idx] = v
        self.i, self.n = (self.i + b) % self.cap, min(self.n + b, self.cap)

    def sample(self, b):
        j = torch.randint(0, self.n, (b,), device=DEV)
        return {k: v[j] for k, v in self.data.items()}

    def all(self):
        return {k: v[:self.n] for k, v in self.data.items()}


class History:
    """Zero-padded window of the last H transition features of the current real episode."""

    def __init__(self, F):
        self.F, self.q = F, collections.deque(maxlen=H)

    def reset(self):
        self.q.clear()

    def push(self, obs, act, nxt):
        self.q.append(np.concatenate([obs, act, nxt - obs]).astype(np.float32))

    def window(self):
        w = np.zeros((H, self.F), dtype=np.float32)
        if self.q:
            w[-len(self.q):] = np.stack(self.q)
        return torch.as_tensor(w, device=DEV)


# ----------------------------------------------------------------------------- run
def run(method, seed, cfg, smoke=False):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    task = FrictionTask("Hopper-v5")
    task.env.reset(seed=seed)
    od, ad = task.obs_dim, task.act_dim
    F = 2 * od + ad
    latent = method != "mbpo"
    free = FreePath(task.env) if latent else None
    layer = ContactLayer(task.env, fista_iters=50, k_contacts=4, slots=(0,)) if method == "mbpo_l3z" else None
    model = (LatentEnsemble(od, ad, 3, use_layer=layer is not None) if latent else Ensemble(3, od, ad)).to(DEV)
    sac = SAC(od + ZDIM, ad, cfg)
    real = Buffer(cfg["total"], dict(obs=(od,), act=(ad,), rew=(), nxt=(od,), done=(), win=(H, F), z=(ZDIM,), mu=()))
    fake = Buffer(cfg["model_capacity"], dict(obs=(od,), act=(ad,), rew=(), nxt=(od,), done=(), z=(ZDIM,)))
    hist = History(F)
    lines, t_start = [], time.time()

    def log(s):
        print(f"Hopper-v5 {method} seed {seed}: {s}", flush=True)
        lines.append(s)

    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)

    @torch.no_grad()
    def zbar(win):
        if not latent or real.n < cfg["warmup"]:
            return torch.zeros(ZDIM, device=DEV)
        return model.encode(win[None])[0][0]

    def new_episode(mu=None):
        mu = float(rng.uniform(MU_LO, MU_HI)) if mu is None else mu
        task.set_mu(mu)
        hist.reset()
        return task.reset(), mu

    @torch.no_grad()
    def rollouts(k):
        """Short model rollouts from real states; member chosen per rollout; stop at termination."""
        s = real.sample(cfg["rollouts"])
        o, z = s["obs"], s["z"]
        alive = torch.ones(len(o), dtype=torch.bool, device=DEV)
        members = torch.randint(0, 3, (len(o),), device=DEV)
        for _ in range(k):
            x = torch.cat([o, z], -1)
            a = sac.act(x)
            if latent:
                f = free(o, a)
                nxt = torch.stack([model.predict(o, a, z, f, layer, h) for h in range(3)])
            else:
                nxt = model.step_all(o, a)
            nxt = nxt[members, torch.arange(len(o), device=DEV)]
            r = task.reward(nxt, a)
            d = ~task.healthy(nxt)
            keep = alive
            fake.add(obs=o[keep], act=a[keep], rew=r[keep], nxt=nxt[keep], done=d[keep].float(), z=z[keep])
            alive = alive & ~d
            if not alive.any():
                break
            o = nxt

    def retrain():
        data = real.all()
        if latent:
            fit_latent(model, layer, free, data["obs"], data["act"], data["nxt"], data["win"], cfg["epochs"], log)
        else:
            train(model, data["obs"].cpu().numpy(), data["act"].cpu().numpy(), data["nxt"].cpu().numpy(),
                  epochs=cfg["epochs"], rng=rng)

    @torch.no_grad()
    def evaluate():
        rets, mus, mu_hat = [], [], []
        for mu in EVAL_MUS:
            o, _ = new_episode(mu)
            ret, done, length, zs = 0.0, False, 0, []
            while not done and length < 1000:
                z = zbar(hist.window())
                a = sac.act(torch.cat([t(o), z])[None], deterministic=True)[0].cpu().numpy().astype(np.float64)
                o1, done = task.step(a)
                ret += float(task.reward(torch.as_tensor(o1), torch.as_tensor(a)))
                hist.push(o, a, o1)
                if latent and length >= H - 1:
                    zs.append(float(model.mu(zbar(hist.window())[None])[0]))
                o, length = o1, length + 1
            rets.append(ret), mus.append(mu), mu_hat.append(float(np.mean(zs)) if zs else float("nan"))
        return rets, mus, mu_hat

    # Warm-up with uniform random actions.
    o, mu = new_episode()
    length = 0
    for step in range(cfg["total"]):
        if step == cfg["warmup"]:
            retrain()
            log(f"warm-up done, {step} steps, {time.time() - t_start:.0f}s")
        elif step > cfg["warmup"] and step % cfg["retrain"] == 0:
            retrain()
        win = hist.window()
        z = zbar(win)
        if step < cfg["warmup"]:
            a = rng.uniform(-1, 1, ad)
        else:
            a = sac.act(torch.cat([t(o), z])[None])[0].cpu().numpy().astype(np.float64)
        o1, done = task.step(a)
        r = float(task.reward(torch.as_tensor(o1), torch.as_tensor(a)))
        real.add(obs=t(o)[None], act=t(a)[None], rew=t([r]), nxt=t(o1)[None], done=t([float(done)]), win=win[None],
                 z=z[None], mu=t([mu]))
        hist.push(o, a, o1)
        o, length = o1, length + 1
        if done or length >= 1000:
            o, mu = new_episode()
            length = 0
        if step >= cfg["warmup"]:
            if step % cfg["rollout_every"] == 0:
                frac = (step - cfg["warmup"]) / max(1, cfg["total"] - cfg["warmup"])
                k = int(round(cfg["k_start"] + frac * (cfg["k_end"] - cfg["k_start"])))
                rollouts(k)
            nr = max(1, int(cfg["batch"] * cfg["real_frac"]))
            for _ in range(cfg["updates_per_step"]):
                br, bf = real.sample(nr), fake.sample(cfg["batch"] - nr)
                cat = lambda key: torch.cat([br[key], bf[key]])
                x, x2 = torch.cat([cat("obs"), cat("z")], -1), torch.cat([cat("nxt"), cat("z")], -1)
                sac.update(x, cat("act"), cat("rew"), x2, cat("done"))
            if step % cfg["eval_every"] == 0:
                rets, mus, mu_hat = evaluate()
                evals.append({"step": step, "returns": rets, "mus": mus, "mu_hat": mu_hat,
                              "seconds": round(time.time() - t_start)})
                log(f"step {step}: eval return {np.mean(rets):.1f} (per mu {[round(x) for x in rets]}), "
                    f"mu_hat {[round(x, 2) for x in mu_hat]}, {evals[-1]['seconds']}s")
                o, mu = new_episode()  # evaluation used the simulator; start a fresh training episode
                length = 0
    rets, mus, mu_hat = evaluate()
    evals.append({"step": cfg["total"], "returns": rets, "mus": mus, "mu_hat": mu_hat,
                  "seconds": round(time.time() - t_start)})
    last = [r for e in evals[-2:] for r in e["returns"]]
    allm = [(m, h) for e in evals for m, h in zip(e["mus"], e["mu_hat"]) if np.isfinite(h)]
    rho = float(spearmanr(*zip(*allm))[0]) if latent and len(allm) > 3 else None
    result = {"env": "Hopper-v5", "method": method, "seed": seed, "cfg": cfg, "evals": evals,
              "score_last10": float(np.mean(last)), "rho_mu_eval": rho,
              "total_seconds": round(time.time() - t_start), "log": lines}
    log(f"done: score (last 10 eval episodes) {result['score_last10']:.1f}, rho(mu_hat, mu) {rho}, "
        f"{result['total_seconds'] / 60:.0f} min")
    out = pathlib.Path("results/stage10")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"Hopper-v5_{method}_seed{seed}{'_smoke' if smoke else ''}.json").write_text(json.dumps(result, indent=1))
    return result


evals = []

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=["mbpo", "mbpo_z", "mbpo_l3z"])
    p.add_argument("--seeds", type=int, nargs="+", default=[10])
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    for seed in a.seeds:
        for method in a.methods:
            evals = []
            out = pathlib.Path(f"results/stage10/Hopper-v5_{method}_seed{seed}{'_smoke' if a.smoke else ''}.json")
            if out.exists():
                continue
            run(method, seed, SMOKE if a.smoke else CFG, smoke=a.smoke)

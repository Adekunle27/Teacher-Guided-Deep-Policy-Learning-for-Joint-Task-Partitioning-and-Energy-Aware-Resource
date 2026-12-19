#!/usr/bin/env python3
"""run_experiments.py -- multi-seed, fair comparison on environment_v2 (no torch needed).

MDP (centralised single agent, parameter-shared across devices):
  * one slot = N sequential decisions (random device order); the agent picks that device's action
    (x_L,x_E,x_C) x tx power x local CPU level  -> |A| = 66*4*4 = 1056
  * state (11-d): type one-hot(4), size, cycles/bit, path-loss(dB, normalised), #devices already offloading
    at this EN, #active co-channel interferers so far, progress in slot
  * actions change later states (EN load / interference accumulate)  => genuine MDP, horizon N
  * reward (per transition, 'team'): -(w1*Tbar/Tref + w2*Ebar/Eref) of the finished slot  (matches the objective)
          ('own'): -(w1*T_k/Tref + w2*E_k/Eref) of that device
  * Tref/Eref = mean of the uniform-random policy on separate calibration instances.
Fairness: every method is evaluated on the SAME held-out instances (layouts never used in training).

Usage:
  python run_experiments.py --scenarios 1 2 3 4 --seeds 10 --episodes 800 --out results/results.csv
  python run_experiments.py --scenarios 2 --seeds 10 --variants dqn ddqn dqn_lat dqn_eng dqn_norep dqn_notarget
"""
import argparse, os, time, csv
import numpy as np
from environment_v2 import MECEnvV2, TYPES

# ------------------------------------------------------------------ action table
STEP = 0.25   # coarse partition grid (15 options) -> |A| = 15*4*4 = 240; use 0.1 for the 1056-action version
PARTS = [(round(a, 2), round(b, 2)) for a in np.arange(0, 1.001, STEP) for b in np.arange(0, 1.001, STEP) if a + b <= 1 + 1e-9]
P_LEV = [.25, .5, .75, 1.0]
F_LEV = [.25, .5, .75, 1.0]


def build_actions(pmax, fmax):
    rows = []
    for a, b in PARTS:
        for p in P_LEV:
            for f in F_LEV:
                rows.append((a, b, max(0.0, 1 - a - b), p * pmax, f * fmax))
    return np.array(rows)


class Slot:
    """One slot = N sequential decisions on a fixed instance."""

    def __init__(self, env, tasks, rng):
        self.env, self.t, self.N = env, tasks, env.N
        self.order = rng.permutation(self.N)
        self.k = 0
        self.act = np.zeros((self.N, 5)); self.act[:, 0] = 1.0       # default: undecided = local, not transmitting
        self.decided = np.zeros(self.N, bool)
        e = env
        self.dmax = e.c["sizes_kb"]["video"][e.sc] * 8192.0
        self.pl_db = e.c["pl_a"] + e.c["pl_b"] * np.log10(np.maximum(e.d_own, e.c["d_min"]))

    def state(self):
        n = self.order[self.k]; e = self.env; m = e.assoc[n]
        off = self.decided & (self.act[:, 1] > 0)
        same_en = (e.assoc == m)
        load = np.sum(off & same_en) / 10.0
        co = np.sum(self.decided & ((self.act[:, 1] + self.act[:, 2]) > 0) & e.co_mask[:, n]) / e.M
        s = np.zeros(SD, np.float32)
        s[self.t["kind"][n]] = 1.0
        s[4] = self.t["d"][n] / self.dmax
        s[5] = self.t["rho"][n] / 500.0
        s[6] = (self.pl_db[n] - 60.0) / 60.0
        s[7] = load; s[8] = co; s[9] = self.k / self.N
        s[10] = np.sum(self.decided & same_en) / max(e.L[m], 1.0)
        # engineered features: the quantities the optimal split actually depends on (log-ratios, full-task times)
        c = e.c; d, rho = self.t["d"][n], self.t["rho"][n]
        snr = c["p_max_w"] * e.g_all[n, m] / e.sigma2
        R = c["B"] * np.log2(1 + snr) / e.share[n]
        t_loc = d * rho / c["f_local_max"]
        t_tx = d / R
        t_ec = d * rho / (c["c_edge"] / (1 + np.sum(off & same_en)))
        t_cl = d / c["c_wire"] + d * rho / c["c_cloud"]
        e_tx = c["p_max_w"] * t_tx; e_loc = c["kappa"] * c["f_local_max"] ** 2 * d * rho
        lg = lambda x: float(np.clip(np.log10(x + 1e-12), -3, 3) / 3)
        s[11] = lg(t_tx / t_loc); s[12] = lg((t_tx + t_ec) / t_loc); s[13] = lg((t_tx + t_cl) / t_loc)
        s[14] = lg(e_tx / e_loc); s[15] = float(np.clip(10 * np.log10(snr + 1e-12) / 60.0, -1, 2))
        return s

    def step(self, a_vec):
        n = self.order[self.k]
        self.act[n] = a_vec; self.decided[n] = True
        self.k += 1
        return self.k >= self.N

    def finish(self):
        A = self.act
        return self.env.evaluate(self.t, A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4])


SD = 16   # state dimension (11 basic + 5 engineered time/energy ratio features)

# ------------------------------------------------------------------ NumPy DQN
class MLP:
    def __init__(self, sizes, rng):
        self.W = [rng.normal(0, np.sqrt(2 / i), (i, o)).astype(np.float32) for i, o in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(o, np.float32) for o in sizes[1:]]
        self.m = [np.zeros_like(w) for w in self.W] + [np.zeros_like(b) for b in self.b]
        self.v = [np.zeros_like(w) for w in self.W] + [np.zeros_like(b) for b in self.b]
        self.t = 0

    def forward(self, x, cache=False):
        hs = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0)
            hs.append(x)
        return (x, hs) if cache else x

    def train_step(self, x, a, y, lr):
        q, hs = self.forward(x, True)
        B = len(x)
        g = np.zeros_like(q)
        err = q[np.arange(B), a] - y
        g[np.arange(B), a] = 2 * err / B   # MSE gradient
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = hs[i].T @ g; gb[i] = g.sum(0)
            if i > 0:
                g = (g @ self.W[i].T) * (hs[i] > 0)
        grads = gW + gb; params = self.W + self.b
        nrm = np.sqrt(sum((q_ ** 2).sum() for q_ in grads)); sc = min(1.0, 10.0 / (nrm + 1e-9))
        self.t += 1
        for j, (p_, g_) in enumerate(zip(params, grads)):
            g_ = g_ * sc
            self.m[j] = .9 * self.m[j] + .1 * g_; self.v[j] = .999 * self.v[j] + .001 * g_ ** 2
            p_ -= lr * (self.m[j] / (1 - .9 ** self.t)) / (np.sqrt(self.v[j] / (1 - .999 ** self.t)) + 1e-8)
        return float(np.mean(err ** 2))

    def copy_from(self, o):
        self.W = [w.copy() for w in o.W]; self.b = [b.copy() for b in o.b]


class DQN:
    def __init__(self, nA, rng, double=False, replay=True, target=True, lr=1e-3, gamma=.95, batch=64, buf=50000, tk=500):
        self.rng, self.nA, self.double, self.replay, self.target = rng, nA, double, replay, target
        self.q = MLP([SD, 128, 128, nA], rng); self.qt = MLP([SD, 128, 128, nA], rng); self.qt.copy_from(self.q)
        self.lr, self.gamma, self.batch, self.cap, self.tk = lr, gamma, batch, buf, tk
        self.S = np.zeros((buf, SD), np.float32); self.S2 = np.zeros((buf, SD), np.float32)
        self.A = np.zeros(buf, int); self.R = np.zeros(buf, np.float32); self.D = np.zeros(buf, np.float32)
        self.n = 0; self.ptr = 0; self.steps = 0

    def act(self, s, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(self.nA))
        return int(np.argmax(self.q.forward(s[None])[0]))

    def push(self, s, a, r, s2, d):
        i = self.ptr
        self.S[i], self.A[i], self.R[i], self.S2[i], self.D[i] = s, a, r, s2, d
        self.ptr = (i + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def learn(self):
        if self.n < self.batch:
            return
        if self.replay:
            idx = self.rng.integers(0, self.n, self.batch)
        else:                                            # ablation: no replay = learn from the most recent transitions only
            idx = (self.ptr - 1 - np.arange(self.batch)) % self.cap
        s, a, r, s2, d = self.S[idx], self.A[idx], self.R[idx], self.S2[idx], self.D[idx]
        tn = self.qt if self.target else self.q
        if self.double:
            a2 = np.argmax(self.q.forward(s2), 1)
            nxt = tn.forward(s2)[np.arange(self.batch), a2]
        else:
            nxt = tn.forward(s2).max(1)
        y = r + self.gamma * (1 - d) * nxt
        self.q.train_step(s, a, y, self.lr)
        self.steps += 1
        if self.target and self.steps % self.tk == 0:
            self.qt.copy_from(self.q)


# ------------------------------------------------------------------ helpers
def make_instance(scen, layout_seed, task_seed, N, cfg):
    env = MECEnvV2(N=N, scenario=scen, seed=task_seed, layout_seed=layout_seed, cfg=cfg)
    return env, env.new_tasks()


def run_slot(env, tasks, chooser, rng):
    s = Slot(env, tasks, rng); done = False
    while not done:
        a = chooser(s.state()); done = s.step(ACTS[a])
    return s


def eval_policy(instances, chooser_factory, rng):
    T, E = [], []
    for env, tasks in instances:
        ch = chooser_factory(env, tasks)
        s = run_slot(env, tasks, ch, rng)
        r = s.finish(); T.append(r["Tm"]); E.append(r["Em"])
    return float(np.mean(T)), float(np.mean(E))


def eval_static(instances, vecs_fn):
    T, E = [], []
    for env, tasks in instances:
        v = vecs_fn(env, tasks)
        r = env.evaluate(tasks, *v); T.append(r["Tm"]); E.append(r["Em"])
    return float(np.mean(T)), float(np.mean(E))


def cost(T, E, ref, w):
    return w[0] * T / ref[0] + w[1] * E / ref[1]


# ------------------------------------------------------------------ learners
def train_agent(variant, scen, seed, episodes, N, cfg, ref, w):
    rng = np.random.default_rng(1000 + seed)
    flags = dict(double=variant.startswith("ddqn"), replay="norep" not in variant, target="notarget" not in variant)
    ww = w
    if variant.endswith("_lat"): ww = (1.0, 0.0)
    if variant.endswith("_eng"): ww = (0.0, 1.0)
    ag = DQN(len(ACTS), rng, gamma=GAMMA, lr=LR, batch=BATCH, **flags)
    for ep in range(episodes):
        eps = max(EPS_MIN, 1.0 - ep / (EPS_FRAC * episodes))
        env, tasks = make_instance(scen, 100000 + 1000 * seed + int(rng.integers(0, 200)), int(rng.integers(1 << 30)), N, cfg)
        slot = Slot(env, tasks, rng); S, A = [], []
        done = False
        while not done:
            s = slot.state(); a = ag.act(s, eps); S.append(s); A.append(a); done = slot.step(ACTS[a])
        r = slot.finish()
        if "_own" in variant:
            rew = -(ww[0] * r["T"] / ref[0] + ww[1] * r["E"] / ref[1])
            rew = np.clip(rew, -3.0, 0.0)          # per-device cost can have heavy tails; clip for stable MSE targets
            R = [rew[slot.order[k]] for k in range(N)]
        else:
            R = [-(ww[0] * r["Tm"] / ref[0] + ww[1] * r["Em"] / ref[1])] * N
        S.append(np.zeros(SD, np.float32))
        for k in range(N):
            ag.push(S[k], A[k], R[k], S[k + 1], 1.0 if k == N - 1 else 0.0)
            if k % UPD == UPD - 1: ag.learn()
    return ag


def train_ql(scen, seed, episodes, N, cfg, ref, w):
    rng = np.random.default_rng(2000 + seed)
    Q = np.zeros((4 * 4 * 3, len(ACTS)))

    def sidx(s):
        return int(np.argmax(s[:4])) * 12 + min(3, int(s[7] * 10 / 3)) * 3 + min(2, int((s[6] + 1) * 1.5))
    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (0.6 * episodes))
        env, tasks = make_instance(scen, 100000 + 1000 * seed + int(rng.integers(0, 200)), int(rng.integers(1 << 30)), N, cfg)
        slot = Slot(env, tasks, rng); S, A = [], []; done = False
        while not done:
            si = sidx(slot.state())
            a = int(rng.integers(len(ACTS))) if rng.random() < eps else int(np.argmax(Q[si]))
            S.append(si); A.append(a); done = slot.step(ACTS[a])
        r = slot.finish(); R = -(w[0] * r["Tm"] / ref[0] + w[1] * r["Em"] / ref[1])
        for k in range(N):
            nxt = 0.0 if k == N - 1 else Q[S[k + 1]].max()
            Q[S[k], A[k]] += 0.1 * (R + 0.95 * nxt - Q[S[k], A[k]])
    return Q, sidx


def ga_vectors(env, tasks, rng, pop=30, gens=40):
    N = env.N
    def fit(g):
        A = ACTS[g]; r = env.evaluate(tasks, A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4]); return r["Tm"], r["Em"]
    P = rng.integers(0, len(ACTS), (pop, N)); best = None
    for _ in range(gens):
        sc = np.array([cost(*fit(g), REF, W) for g in P])
        o = np.argsort(sc); P = P[o]; best = P[0].copy()
        nxt = [P[0], P[1]]
        while len(nxt) < pop:
            i, j = (rng.integers(0, pop // 2, 2))
            cut = rng.integers(1, N); child = np.concatenate([P[i][:cut], P[j][cut:]])
            m = rng.random(N) < 0.05; child[m] = rng.integers(0, len(ACTS), m.sum()); nxt.append(child)
        P = np.array(nxt)
    A = ACTS[best]
    return [A[:, i] for i in range(5)]


# ------------------------------------------------------------------ main
def main():
    global ACTS, REF, W, GAMMA, LR, EPS_FRAC, EPS_MIN, UPD, BATCH
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, nargs="+", default=[2])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--N", type=int, default=50)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval_on", default="test", choices=["test", "tune"])
    ap.add_argument("--gamma", type=float, default=0.0)   # chosen on validation instances (--eval_on tune)
    ap.add_argument("--upd", type=int, default=2, help="learn every k env steps")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eps_frac", type=float, default=0.6)
    ap.add_argument("--eps_min", type=float, default=0.05)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--w1", type=float, default=0.5)
    ap.add_argument("--variants", nargs="*", default=["dqn_own", "ddqn_own"])
    ap.add_argument("--baselines", nargs="+", default=["random", "local", "edge", "cloud", "bestfixed", "ga", "ql"])
    ap.add_argument("--test_base", type=int, default=10000)
    ap.add_argument("--n_eval_layouts", type=int, default=10)
    ap.add_argument("--out", default="results/results.csv")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. c_edge=1e10 B=1e6")
    ap.add_argument("--label", default=None, help="value written in the scenario column (sweep point name)")
    ap.add_argument("--algo_suffix", default="")
    a = ap.parse_args()
    W = (a.w1, 1 - a.w1); GAMMA = a.gamma; LR = a.lr; EPS_FRAC = a.eps_frac; EPS_MIN = a.eps_min; UPD = a.upd; BATCH = a.batch
    cfg = {k: float(v) for k, v in (kv.split('=') for kv in a.set)}
    c0 = MECEnvV2(N=a.N, cfg=cfg).c
    ACTS = build_actions(c0["p_max_w"], c0["f_local_max"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    rows = []
    for scen in a.scenarios:
        # held-out evaluation set (layout seeds 10000+, never used for training) shared by ALL methods and seeds
        inst = [make_instance(scen, a.test_base + l, 777 + 10 * l + t, a.N, cfg) for l in range(a.n_eval_layouts) for t in range(2)]
        calib = [make_instance(scen, 5000 + l, 99 + l, a.N, cfg) for l in range(10)]
        rc = np.random.default_rng(12345)
        def rand_vecs(env, tasks, rr=rc):
            A = ACTS[rr.integers(0, len(ACTS), env.N)]; return [A[:, i] for i in range(5)]
        Tr, Er = eval_static(calib, rand_vecs); REF = (Tr, Er)
        print(f"[Sc{scen}] reference (random policy): T_ref={Tr*1e3:.1f} ms  E_ref={Er*1e3:.2f} mJ", flush=True)
        tune = [make_instance(scen, 6000 + l, 55 + l, a.N, cfg) for l in range(10)]
        if a.eval_on == 'tune':
            inst = [make_instance(scen, 7000 + l, 333 + l, a.N, cfg) for l in range(20)]   # validation set, disjoint from test
        for seed in range(a.seed_start, a.seed_start + a.seeds):
            t0 = time.time(); rng = np.random.default_rng(seed)
            def add(name, T, E):
                rows.append((name + a.algo_suffix, a.label or f"Sc-{['I','II','III','IV'][scen-1]}", seed, T * 1e3, E * 1e3, cost(T, E, REF, W)))
            pm, fm = c0["p_max_w"], c0["f_local_max"]
            if "random" in a.baselines:
                rr = np.random.default_rng(seed)
                def rv(e, t):
                    A_ = ACTS[rr.integers(0, len(ACTS), e.N)]; return [A_[:, i] for i in range(5)]
                add("Random", *eval_static(inst, rv))
            for nm, (xl, xe, xc) in dict(local=(1, 0, 0), edge=(0, 1, 0), cloud=(0, 0, 1)).items():
                if nm in a.baselines:
                    add({"local": "Local-only", "edge": "Edge-only", "cloud": "Cloud-only"}[nm],
                        *eval_static(inst, lambda e, t: e.action_to_vectors((xl, xe, xc, pm, fm))))
            if "bestfixed" in a.baselines:                                   # tuned on separate 'tune' instances, no eval leakage
                sc_ = [cost(*eval_static(tune, lambda e, t, k=k: [np.full(e.N, v) for v in ACTS[k]]), REF, W) for k in range(len(ACTS))]
                k = int(np.argmin(sc_)); add("Best-fixed action", *eval_static(inst, lambda e, t: [np.full(e.N, v) for v in ACTS[k]]))
            if "ga" in a.baselines:
                add("GA (per-instance)", *eval_static(inst[:10], lambda e, t: ga_vectors(e, t, rng)))
            if "ql" in a.baselines:
                Q, sidx = train_ql(scen, seed, a.episodes, a.N, cfg, REF, W)
                add("Q-learning", *eval_policy(inst, lambda e, t: (lambda s: int(np.argmax(Q[sidx(s)]))), rng))
            for v in a.variants:
                ag = train_agent(v, scen, seed, a.episodes, a.N, cfg, REF, W)
                lab = {"dqn_own": "DQN", "ddqn_own": "Double DQN", "dqn": "DQN (team reward)", "ddqn": "Double DQN (team reward)"}.get(v, v)
                add(lab, *eval_policy(inst, lambda e, t: (lambda s: int(np.argmax(ag.q.forward(s[None])[0]))), rng))
            print(f"  seed {seed} done in {time.time()-t0:.0f}s", flush=True)
    with open(a.out, "w", newline="") as f:
        w_ = csv.writer(f); w_.writerow(["algorithm", "scenario", "seed", "latency_ms", "energy_mj", "cost"]); w_.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

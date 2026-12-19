#!/usr/bin/env python3
"""Optimiser-guided policy learning.
teacher: coordinate descent over per-device actions on a realised instance (near-GA quality, ~2 s/instance)
student: MLP policy on the SAME observable per-device sequential state used by the DQN, trained by cross-entropy
         (and later usable as a demonstration-pretrained initialisation for DQN, cf. DQfD).
Usage:
  python imitation.py gen  --n 60 --offset 0 --out data/d0.npz [--set B=1e6] [--N 50]
  python imitation.py eval --data data/d0.npz data/d1.npz --epochs 40 [--set ...]
"""
import argparse, glob, os, time
import numpy as np
import run_experiments as R
from run_experiments import MLP, Slot, make_instance, build_actions, cost, eval_static
from environment_v2 import MECEnvV2


def vecs(idx):
    A = R.ACTS[idx]; return [A[:, i] for i in range(5)]


def teacher(env, tasks, k0, W, REF, rng, sweeps=2):
    N = env.N; idx = np.full(N, k0)
    J = lambda ix: cost(*(lambda r: (r["Tm"], r["Em"]))(env.evaluate(tasks, *vecs(ix))), REF, W)
    for _ in range(sweeps):
        for n in rng.permutation(N):
            best, bj = idx[n], J(idx)
            for a in range(len(R.ACTS)):
                idx[n] = a; j = J(idx)
                if j < bj - 1e-12: bj, best = j, a
            idx[n] = best
    return idx


def setup(a):
    cfg = {k: float(v) for k, v in (kv.split('=') for kv in a.set)}
    c0 = MECEnvV2(N=a.N, cfg=cfg).c
    R.ACTS = build_actions(c0["p_max_w"], c0["f_local_max"])
    scen = 2
    calib = [make_instance(scen, 5000 + l, 99 + l, a.N, cfg) for l in range(10)]
    rc = np.random.default_rng(12345)
    def rv(env, t):
        A_ = R.ACTS[rc.integers(0, len(R.ACTS), env.N)]; return [A_[:, i] for i in range(5)]
    R.REF = eval_static(calib, rv); w1 = getattr(a, 'w1', 0.5); R.W = (w1, 1 - w1)
    tune = [make_instance(scen, 6000 + l, 55 + l, a.N, cfg) for l in range(10)]
    sc = [cost(*eval_static(tune, lambda e, t, k=k: [np.full(e.N, v) for v in R.ACTS[k]]), R.REF, R.W) for k in range(len(R.ACTS))]
    return cfg, scen, int(np.argmin(sc))


def record(env, tasks, idx, rng):
    slot = Slot(env, tasks, rng); S, A = [], []
    for _ in range(env.N):
        n = slot.order[slot.k]; S.append(slot.state()); A.append(idx[n]); slot.step(R.ACTS[idx[n]])
    return S, A


def train_ce(X, Y, nA, epochs, rng, lr=1e-3, bs=128):
    net = MLP([R.SD, 256, 256, nA], rng)
    for ep in range(epochs):
        p = rng.permutation(len(X))
        for i in range(0, len(X), bs):
            b = p[i:i + bs]; x, y = X[b], Y[b]
            q, hs = net.forward(x, True)
            e = np.exp(q - q.max(1, keepdims=True)); sm = e / e.sum(1, keepdims=True)
            g = sm; g[np.arange(len(b)), y] -= 1; g /= len(b)
            gW, gb = [None] * len(net.W), [None] * len(net.W)
            for l in reversed(range(len(net.W))):
                gW[l] = hs[l].T @ g; gb[l] = g.sum(0)
                if l > 0: g = (g @ net.W[l].T) * (hs[l] > 0)
            net.t += 1; params = net.W + net.b; grads = gW + gb
            for j, (p_, g_) in enumerate(zip(params, grads)):
                net.m[j] = .9 * net.m[j] + .1 * g_; net.v[j] = .999 * net.v[j] + .001 * g_ ** 2
                p_ -= lr * (net.m[j] / (1 - .9 ** net.t)) / (np.sqrt(net.v[j] / (1 - .999 ** net.t)) + 1e-8)
    return net


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--offset", type=int, default=0); ap.add_argument("--out", default="data/d.npz")
    ap.add_argument("--data", nargs="*", default=[]); ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--N", type=int, default=50); ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--w1", type=float, default=0.5)
    a = ap.parse_args(); cfg, scen, k0 = setup(a); rng = np.random.default_rng(a.seed)
    if a.mode == "gen":
        t0 = time.time(); XS, YS = [], []; IDX = []; OFFS = []
        for i in range(a.n):
            env, tasks = make_instance(scen, 200000 + a.offset + i, 31 * (a.offset + i) + 7, a.N, cfg)
            idx = teacher(env, tasks, k0, R.W, R.REF, rng)
            S, A = record(env, tasks, idx, rng); XS += S; YS += A; IDX.append(idx.copy()); OFFS.append(a.offset + i)
            if time.time() - t0 > 250: print("time cap after", i + 1); break
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        np.savez(a.out, X=np.array(XS, np.float32), Y=np.array(YS), IDX=np.array(IDX), OFFS=np.array(OFFS)); print("saved", len(YS), "samples", time.time() - t0, "s")
    else:
        d = [np.load(f) for f in a.data]; X = np.concatenate([x["X"] for x in d]); Y = np.concatenate([x["Y"] for x in d])
        print("train samples", len(Y)); net = train_ce(X, Y, len(R.ACTS), a.epochs, rng)
        val = [make_instance(scen, 7000 + l, 333 + l, a.N, cfg) for l in range(20)]
        def pol(env, tasks):
            s = Slot(env, tasks, rng); done = False
            while not done: done = s.step(R.ACTS[int(np.argmax(net.forward(s.state()[None])[0]))])
            r = s.finish(); return r["Tm"], r["Em"]
        T, E = zip(*[pol(e, t) for e, t in val]); T, E = np.mean(T), np.mean(E)
        bf = eval_static(val, lambda e, t: [np.full(e.N, v) for v in R.ACTS[k0]])
        tt = [teacher(e, t, k0, R.W, R.REF, rng) for e, t in val[:6]]
        tr = [e.evaluate(t, *vecs(i)) for (e, t), i in zip(val[:6], tt)]
        print(f"imitation: T={T*1e3:.0f} E={E*1e3:.0f} cost={cost(T,E,R.REF,R.W):.3f} | best-fixed cost={cost(*bf,R.REF,R.W):.3f} | teacher(6 inst) cost={np.mean([cost(r['Tm'],r['Em'],R.REF,R.W) for r in tr]):.3f}")


if __name__ == "__main__":
    main()

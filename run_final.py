#!/usr/bin/env python3
"""Final evaluation of the optimiser-guided policy ("TG-DQN-IL") vs baselines on 20 held-out test layouts x 2 task draws.
Training data: teacher demonstrations from data/<tag>*.npz (instances 50 samples each, layouts disjoint from test).
Seeds: each seed bootstraps 2/3 of the demonstration instances (with replacement) and uses a different network init.
Usage: python run_final.py --data data/d0.npz data/d1.npz data/d2.npz --label default --seeds 5 --out results3/default.csv [--set B=1e6] [--N 20]
"""
import argparse, csv, os, time
import numpy as np
import run_experiments as R
import imitation as I
import dagger as D
from run_experiments import Slot, make_instance, cost, eval_static


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+"); ap.add_argument("--label", default="default"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--ens", type=int, default=3); ap.add_argument("--N", type=int, default=50); ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--w1", type=float, default=0.5); ap.add_argument("--dagger", type=int, default=0); ap.add_argument("--kappa", type=float, default=3.0); ap.add_argument("--test_base", type=int, default=30000); ap.add_argument("--out", default="results3/out.csv"); ap.add_argument("--no_teacher", action="store_true")
    a = ap.parse_args(); cfg, scen, k0 = I.setup(a)
    d = [np.load(f) for f in a.data]; X = np.concatenate([x["X"] for x in d]); Y = np.concatenate([x["Y"] for x in d])
    nI = len(Y) // a.N
    if a.dagger:
        IDX = np.concatenate([x['IDX'] for x in d]); OFFS = np.concatenate([x['OFFS'] for x in d])
    test = [make_instance(scen, a.test_base + l, 777 + 10 * l + t, a.N, cfg) for l in range(20) for t in range(2)]
    rows = []; ACT = R.ACTS
    def add(name, seed, T, E): rows.append((name, a.label, seed, T * 1e3, E * 1e3, cost(T, E, R.REF, R.W)))
    if not a.no_teacher:
        rng = np.random.default_rng(99); tt = []
        for e, t in test:
            ix = I.teacher(e, t, k0, R.W, R.REF, rng); r = e.evaluate(t, *I.vecs(ix)); tt.append((r["Tm"], r["Em"]))
        add("Optimiser (coord. descent, per-instance)", 0, *np.mean(tt, 0))
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        rr = np.random.default_rng(seed)
        def rv(e, t):
            A_ = ACT[rr.integers(0, len(ACT), e.N)]; return [A_[:, i] for i in range(5)]
        add("Random", seed, *eval_static(test, rv))
        for nm, v in dict(local=(1, 0, 0), edge=(0, 1, 0), cloud=(0, 0, 1)).items():
            c0 = test[0][0].c
            add({"local": "Local-only", "edge": "Edge-only", "cloud": "Cloud-only"}[nm], seed, *eval_static(test, lambda e, t: e.action_to_vectors((*v, c0["p_max_w"], c0["f_local_max"]))))
        add("Best-fixed action", seed, *eval_static(test, lambda e, t: [np.full(e.N, x) for x in ACT[k0]]))
        add("GA (per-instance)", seed, *eval_static(test, lambda e, t: R.ga_vectors(e, t, rng)))
        # student: bootstrap of demonstration instances
        nets = []
        if a.dagger:
            pick = rng.permutation(nI)[: int(nI * 2 / 3)]; idx = np.concatenate([np.arange(p * a.N, (p + 1) * a.N) for p in pick])
            nets = D.train_dagger(X[idx], Y[idx], IDX[pick], OFFS[pick], a.N, cfg, scen, rng, rounds=a.dagger, ens=a.ens, epochs=a.epochs, nA=len(ACT))
        for _k in range(0 if a.dagger else a.ens):                       # ensemble: each member sees its own bootstrap of demonstration instances
            pick = rng.integers(0, nI, int(nI * 2 / 3)); idx = np.concatenate([np.arange(p * a.N, (p + 1) * a.N) for p in pick])
            nets.append(I.train_ce(X[idx], Y[idx], len(ACT), a.epochs, rng))
        def logits(x):
            z = [n_.forward(x) for n_ in nets]; z = [q - q.max(1, keepdims=True) for q in z]
            return np.mean([np.exp(q) / np.exp(q).sum(1, keepdims=True) for q in z], 0)
        T, E = [], []
        for e, t in test:
            s = Slot(e, t, rng); done = False
            while not done: done = s.step(ACT[D.choose(s, logits, a.kappa)])
            r = s.finish(); T.append(r["Tm"]); E.append(r["Em"])
        add("Teacher-guided policy (proposed)", seed, np.mean(T), np.mean(E))
        print("seed", seed, "done", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["algorithm", "scenario", "seed", "latency_ms", "energy_mj", "cost"]); w.writerows(rows)
    print("wrote", a.out)

if __name__ == "__main__":
    main()

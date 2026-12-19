"""Component ablations of the teacher-guided policy (default setting, fresh test layouts 30000+, 5 seeds)."""
import argparse, csv, numpy as np
import run_experiments as R, imitation as I, dagger as D
from run_experiments import Slot, make_instance, cost
ap = argparse.ArgumentParser(); ap.add_argument("--variants", nargs="+"); ap.add_argument("--out"); ap.add_argument("--seeds", type=int, default=5)
a = ap.parse_args()
class A: N = 50; set = []
cfg, scen, k0 = I.setup(A()); N = 50
d = [np.load(f"data/u_def_{o}.npz") for o in (0, 40)]
X = np.concatenate([x["X"] for x in d]); Y = np.concatenate([x["Y"] for x in d]); nI = len(Y) // N
test = [make_instance(scen, 30000 + l, 777 + 10 * l + t, N, cfg) for l in range(20) for t in range(2)]
VAR = {  # name: (ensemble, kappa, zero-engineered-features, n_instances)
    "Full (ens=3, mask, features)": (3, 3.0, False, 80), "No safety mask": (3, 0.0, False, 80),
    "Single network": (1, 3.0, False, 80), "No engineered features": (3, 3.0, True, 80),
    "20 demo instances": (3, 3.0, False, 20), "40 demo instances": (3, 3.0, False, 40)}
rows = []
for name in a.variants:
    ens, kap, nofeat, ninst = VAR[name]
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed); nets = []
        pool = rng.permutation(nI)[:ninst]
        for _ in range(ens):
            pick = rng.choice(pool, int(len(pool) * 2 / 3), replace=True); idx = np.concatenate([np.arange(p * N, (p + 1) * N) for p in pick])
            Xi = X[idx].copy()
            if nofeat: Xi[:, 11:] = 0
            nets.append(I.train_ce(Xi, Y[idx], len(R.ACTS), 60, rng))
        base = D.make_predict(nets)
        pred = (lambda x: base(np.concatenate([x[:, :11], np.zeros_like(x[:, 11:])], 1))) if nofeat else base
        T, E = [], []
        for e, t in test:
            s = Slot(e, t, rng); done = False
            while not done: done = s.step(R.ACTS[D.choose(s, pred, kap)])
            r = s.finish(); T.append(r["Tm"]); E.append(r["Em"])
        rows.append((name, "ablation", seed, np.mean(T) * 1e3, np.mean(E) * 1e3, cost(np.mean(T), np.mean(E), R.REF, R.W)))
    print(name, "done", flush=True)
with open(a.out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["algorithm", "scenario", "seed", "latency_ms", "energy_mj", "cost"]); w.writerows(rows)

"""DAgger-style aggregation: roll out the CURRENT student, label every visited state with the teacher's action
for that device on that instance, aggregate, retrain."""
import numpy as np
import run_experiments as R, imitation as I
from run_experiments import Slot, make_instance

def rollout_labels(env, tasks, idx, predict, rng, beta=0.0):
    s = Slot(env, tasks, rng); S, A = [], []; done = False
    while not done:
        n = s.order[s.k]; st = s.state(); S.append(st); A.append(idx[n])
        a = idx[n] if rng.random() < beta else int(np.argmax(predict(st[None])[0]))
        done = s.step(R.ACTS[a])
    return S, A

def make_predict(nets):
    def f(x):
        z = [n_.forward(x) for n_ in nets]; z = [q - q.max(1, keepdims=True) for q in z]
        return np.mean([np.exp(q) / np.exp(q).sum(1, keepdims=True) for q in z], 0)
    return f

def train_dagger(X, Y, IDX, OFFS, N, cfg, scen, rng, rounds=2, ens=1, epochs=60, nA=None, beta0=0.0, max_inst=40):
    nets = [I.train_ce(X, Y, nA, epochs, rng) for _ in range(ens)]
    XA, YA = [X], [Y]
    for r in range(rounds):
        pred = make_predict(nets); xs, ys = [], []
        for j in rng.choice(len(OFFS), min(max_inst, len(OFFS)), replace=False):
            env, tasks = make_instance(scen, 200000 + int(OFFS[j]), 31 * int(OFFS[j]) + 7, N, cfg)
            S, A = rollout_labels(env, tasks, IDX[j], pred, rng); xs += S; ys += A
        XA.append(np.array(xs, np.float32)); YA.append(np.array(ys))
        Xc, Yc = np.concatenate(XA), np.concatenate(YA)
        nets = [I.train_ce(Xc, Yc, nA, epochs, rng) for _ in range(ens)]
    return nets


def feasible_mask(slot, kappa=3.0):
    """Safety layer using only quantities the controller observes: drop actions whose estimated completion time
    (current co-channel interference, edge load so far) exceeds kappa x the full-speed local execution time."""
    e = slot.env; c = e.c; n = slot.order[slot.k]; m = e.assoc[n]; A = R.ACTS
    d, rho = slot.t["d"][n], slot.t["rho"][n]
    act = slot.decided & ((slot.act[:, 1] + slot.act[:, 2]) > 0)
    interf = float(np.sum(slot.act[act, 3] * e.g_all[act, m] * e.co_mask[act, n])) if act.any() else 0.0
    xL, xE, xC, p, f = A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4]
    rate = c["B"] * np.log2(1 + p * e.g_all[n, m] / (interf + e.sigma2)) / e.share[n]
    t_tx = (xE + xC) * d / rate
    n_act = np.sum(slot.decided & (slot.act[:, 1] > 0) & (e.assoc == m)) + (xE > 0)
    t_L = xL * d * rho / f
    t_E = t_tx + xE * d * rho / (c["c_edge"] / np.maximum(n_act, 1))
    t_C = t_tx + xC * d / c["c_wire"] + xC * d * rho / c["c_cloud"]
    T = np.maximum.reduce([t_L, t_E, t_C])
    ok = T <= kappa * d * rho / c["f_local_max"]
    if not ok.any():
        ok = T <= T.min() * 1.0001
    return ok


def choose(slot, predict, kappa=3.0):
    pr = predict(slot.state()[None])[0]
    if kappa:
        pr = np.where(feasible_mask(slot, kappa), pr, -1.0)
    return int(np.argmax(pr))

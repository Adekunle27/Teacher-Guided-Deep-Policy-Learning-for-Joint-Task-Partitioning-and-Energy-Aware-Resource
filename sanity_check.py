"""Prints what the corrected model gives for simple policies. Run before any training."""
import numpy as np
from environment_v2 import MECEnvV2
for sc in (1, 2, 4):
    env = MECEnvV2(scenario=sc, seed=1); tk = env.new_tasks(); N = env.N
    pm = env.c["p_max_w"]; f = env.c["f_local_max"]
    pol = {"local": (1, 0, 0), "edge": (0, 1, 0), "cloud": (0, 0, 1), "30/40/30": (.3, .4, .3)}
    out = []
    for k, (a, b, g) in pol.items():
        r = env.evaluate(tk, *env.action_to_vectors((a, b, g, pm, f)))
        out.append(f"{k}: T={r['Tm']*1e3:8.1f} ms E={r['Em']*1e3:8.2f} mJ")
    r = env.evaluate(tk, *env.action_to_vectors((0, 1, 0, pm, f)))
    print(f"Sc{sc} | median rate {np.median(r['rate'])/1e6:.2f} Mbit/s | devices/EN {env.L.astype(int)} | " + " | ".join(out))

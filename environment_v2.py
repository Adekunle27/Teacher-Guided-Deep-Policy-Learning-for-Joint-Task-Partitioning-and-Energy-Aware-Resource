import numpy as np

DEFAULT = dict(
    area=600.0, M=5, Nc=10, B=2e6,          # 20 MHz LTE carrier / 10 channels (3GPP TS 36.101/36.104)
    n0_dbm_hz=-174.0, noise_figure_db=5.0,  # thermal noise; BS receiver NF (3GPP TR 36.814 assumptions)
    pl_a=22.7 + 26 * 0.30103, pl_b=36.7, d_min=10.0,   # 3GPP/ITU UMi NLOS: PL=22.7+26log10(fc)+36.7log10(d), fc=2 GHz, d in m, d>=10 m
    # original thesis model (unsourced): --set pl_a=37 pl_b=30 d_min=1
    p_max_w=10 ** ((23 - 30) / 10),
    f_local_max=1e9, c_edge=20e9, c_cloud=100e9, c_wire=1e9,
    kappa=1e-27,
    cycles_per_bit=dict(text=100, image=200, audio=300, video=500),
    sizes_kb=dict(text=[256, 512, 768, 1024], image=[512, 1024, 1536, 2048],
                  audio=[768, 1536, 2304, 3072], video=[1024, 2048, 3072, 4096]),
    queue_model=False, q_edge_per_user=1e-4, q_cloud=2e-4,   # heuristic load-proportional wait if enabled
)
TYPES = ["text", "image", "audio", "video"]


class MECEnvV2:
    def __init__(self, N=50, scenario=1, seed=0, cfg=None, layout_seed=None):
        self.c = {**DEFAULT, **(cfg or {})}
        self.N, self.M, self.Nc, self.sc = N, self.c["M"], self.c["Nc"], scenario - 1
        self.rng = np.random.default_rng(seed)                       # task randomness
        lay = np.random.default_rng(seed if layout_seed is None else layout_seed)
        A = self.c["area"]
        self.en = lay.uniform(0, A, (self.M, 2)); self.dev = lay.uniform(0, A, (N, 2))
        self.D_all = np.linalg.norm(self.dev[:, None] - self.en[None], axis=2)   # (N, M)
        self.assoc = self.D_all.argmin(1)
        self.d_own = self.D_all[np.arange(N), self.assoc]
        # channel assignment: round-robin inside each EN; share factor k_n for TDMA when L_m > Nc
        self.ch = np.zeros(N, int); self.share = np.ones(N)
        for m in range(self.M):
            idx = np.where(self.assoc == m)[0]
            for r, n in enumerate(idx):
                self.ch[n] = r % self.Nc
            for n in idx:
                self.share[n] = np.sum(self.ch[idx] == self.ch[n])
        self.co_mask = (self.assoc[:, None] != self.assoc[None, :]) & (self.ch[:, None] == self.ch[None, :])
        self.L = np.bincount(self.assoc, minlength=self.M).astype(float)
        self.g_all = 10 ** (-(self.c["pl_a"] + self.c["pl_b"] * np.log10(np.maximum(self.D_all, self.c["d_min"]))) / 10)
        self.sigma2 = 10 ** ((self.c["n0_dbm_hz"] + self.c["noise_figure_db"] - 30) / 10) * self.c["B"]

    def new_tasks(self):
        kind = self.rng.integers(0, 4, self.N)
        d = np.array([self.c["sizes_kb"][TYPES[k]][self.sc] * 1024 * 8 for k in kind], float)
        rho = np.array([self.c["cycles_per_bit"][TYPES[k]] for k in kind], float)
        return dict(kind=kind, d=d, rho=rho)

    def evaluate(self, tasks, xL, xE, xC, p, fL):
        """All args shape (N,). Returns dict of per-device T, E (SI units) plus means."""
        c, N = self.c, self.N
        xL, xE, xC = [np.asarray(v, float) for v in (xL, xE, xC)]
        s = xL + xE + xC
        assert np.allclose(s, 1.0), "fractions must sum to 1 (no silent renormalisation)"
        p = np.clip(p, 0.0, c["p_max_w"]); fL = np.clip(fL, 1e6, c["f_local_max"])
        d, rho = tasks["d"], tasks["rho"]
        # --- SINR with co-channel inter-cell interference --------------------------------
        sig = p * self.g_all[np.arange(N), self.assoc]
        act = ((xE + xC) > 0).astype(float)
        G = self.g_all[:, self.assoc]                               # G[j, n] = gain from device j to EN of device n
        interf = ((p * act)[:, None] * G * self.co_mask).sum(0)    # co-channel devices of OTHER cells only
        sinr = sig / (interf + self.sigma2)
        R = c["B"] * np.log2(1 + sinr) / self.share               # bit/s (TDMA share if channel shared)
        # --- latency ----------------------------------------------------------------------
        t_tx = (xE + xC) * d / R
        t_L = xL * d * rho / fL
        # edge capacity shared equally among devices that actually offload to that EN
        n_act = np.bincount(self.assoc, weights=(xE > 0).astype(float), minlength=self.M)
        cap_e = c["c_edge"] / np.maximum(n_act[self.assoc], 1.0)
        t_E = t_tx + xE * d * rho / cap_e
        t_C = t_tx + xC * d / c["c_wire"] + xC * d * rho / c["c_cloud"]
        if c["queue_model"]:
            t_E = t_E + c["q_edge_per_user"] * n_act[self.assoc] * (xE > 0)
            t_C = t_C + c["q_cloud"] * (xC > 0)
        T = np.maximum.reduce([t_L, t_E, t_C])
        # --- device energy (tx + local CPU) -----------------------------------------------
        E = p * t_tx + c["kappa"] * fL ** 2 * xL * d * rho
        return dict(T=T, E=E, Tm=T.mean(), Em=E.mean(), sinr=sinr, rate=R)

    def action_to_vectors(self, a):
        """a = (xL, xE, xC, p, fL) scalars -> same value for all devices (centralised homogeneous action)."""
        return [np.full(self.N, v) for v in a]

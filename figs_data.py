"""Extra figures computed from the saved result CSVs (code_v2/results4)."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter, LogLocator, FuncFormatter, NullLocator
R="results4/"; P="Teacher-guided policy (proposed)"; BF="Best-fixed action"
import os; os.makedirs("figs",exist_ok=True)
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.grid":True,"grid.alpha":.3})
C={"Proposed":"#0072B2","Best fixed":"#D55E00","GA":"#009E73","Local-only":"#7f7f7f","Plain DQN":"#CC79A7","Optimiser":"#000000"}
r=lambda f: pd.read_csv(R+f)
# ---- A1: latency & energy per method (default)
d=pd.concat([r("F_default.csv"),r("F_default_opt.csv")]); q=r("F_dqn_all.csv"); q=q[q.algorithm=="DQN"].copy(); q["algorithm"]="Plain DQN"
d=pd.concat([d,q]); d.loc[d.algorithm==P,"algorithm"]="Proposed"; d.loc[d.algorithm==BF,"algorithm"]="Best fixed"; d.loc[d.algorithm=="GA (per-instance)","algorithm"]="GA"; d.loc[d.algorithm.str.startswith("Optimiser"),"algorithm"]="Optimiser"
order=["Local-only","Best fixed","Plain DQN","GA","Optimiser","Proposed"]
fig,ax=plt.subplots(1,2,figsize=(7.1,2.5))
for a,col,lab in [(ax[0],"latency_ms","mean latency (s)"),(ax[1],"energy_mj","mean device energy (mJ)")]:
    m=[d[d.algorithm==k][col].mean()/(1e3 if col=="latency_ms" else 1) for k in order]; s=[(d[d.algorithm==k][col].std() if d[d.algorithm==k].seed.nunique()>1 else 0)/(1e3 if col=="latency_ms" else 1) for k in order]
    a.bar(range(len(order)),m,yerr=s,color=[C[k] for k in order],capsize=2);a.set_xticks(range(len(order)));a.set_xticklabels(order,rotation=25,ha="right");a.set_ylabel(lab)
plt.tight_layout();plt.savefig("figs/latency_energy_bars.pdf");plt.close()
# ---- A2: sweep lines
S={"Devices $N$":[("N=20","F_N20.csv",20),("default","F_default.csv",50),("N=75","F_N75.csv",75)],
   "Edge capacity (GHz)":[("cE5","F_cE5.csv",5),("default","F_default.csv",20),("cE40","F_cE40.csv",40)],
   "Bandwidth / channel (MHz)":[("B05","F_B05.csv",0.5),("default","F_default.csv",2),("B8","F_B8.csv",8)]}
names={P:"Proposed",BF:"Best fixed","GA (per-instance)":"GA","Local-only":"Local-only"}
fig,ax=plt.subplots(2,3,figsize=(7.1,4.2))
for j,(t,pts) in enumerate(S.items()):
    for alg,nm in names.items():
        xs=[p[2] for p in pts];L=[];E=[];Ls=[];Es=[]
        for _,f,_x in pts:
            g=r(f);g=g[g.algorithm==alg];L.append(g.latency_ms.mean()/1e3);E.append(g.energy_mj.mean());Ls.append(g.latency_ms.std()/1e3);Es.append(g.energy_mj.std())
        ax[0,j].errorbar(xs,L,yerr=Ls,marker="o",ms=3,capsize=2,color=C[nm],label=nm);ax[1,j].errorbar(xs,E,yerr=Es,marker="o",ms=3,capsize=2,color=C[nm],label=nm)
    ax[1,j].set_xlabel(t)
    if t.startswith("Band"): ax[0,j].set_xscale("log");ax[1,j].set_xscale("log")
    ax[0,j].set_yscale("log");ax[1,j].set_yscale("log")
    for a in (ax[0,j],ax[1,j]):
        a.set_xticks([p[2] for p in pts]);a.set_xticklabels([f"{p[2]:g}" for p in pts]);a.xaxis.set_minor_formatter(NullFormatter())
        a.yaxis.set_major_locator(LogLocator(base=10,subs=(1,2,3,5),numticks=12));a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'));a.yaxis.set_minor_locator(NullLocator())
ax[0,0].set_ylabel("mean latency (s)");ax[1,0].set_ylabel("mean energy (mJ)");ax[0,0].legend(fontsize=6)
plt.tight_layout();plt.savefig("figs/sweep_lines.pdf");plt.close()
# ---- A3: per-seed cost distribution (default)
fig,ax=plt.subplots(figsize=(3.5,2.5))
for i,k in enumerate(["Plain DQN","Proposed"]):
    v=d[d.algorithm==k].sort_values("seed").cost.values;ax.scatter(np.full(len(v),i)+np.linspace(-.12,.12,len(v)),v,color=C[k],s=18,zorder=3);ax.hlines(v.mean(),i-.25,i+.25,color=C[k])
for k,ls in [("Best fixed","--"),("GA",":"),("Optimiser","-.")]:
    ax.axhline(d[d.algorithm==k].cost.mean(),color=C[k],ls=ls,label=k,lw=1)
ax.set_xticks([0,1]);ax.set_xticklabels(["Plain DQN","Proposed"]);ax.set_ylabel("cost (lower is better)");ax.set_xlim(-.6,1.6);ax.legend(fontsize=6,loc="upper right")
plt.tight_layout();plt.savefig("figs/seed_spread.pdf");plt.close()
# ---- A4: ablation bars
c=pd.concat([r("A_comp1.csv"),r("A_comp2.csv")]);order=["Full (ens=3, mask, features)","No safety mask","Single network","No engineered features","20 demo instances","40 demo instances"]
lab=["Full","No mask","Single net","No eng.\nfeatures","20 demos","40 demos"]
fig,ax=plt.subplots(figsize=(3.5,2.4));m=[c[c.algorithm==k].cost.mean() for k in order];s=[c[c.algorithm==k].cost.std() for k in order]
ax.bar(range(6),m,yerr=s,capsize=2,color=["#0072B2","#D55E00"]+["#56B4E9"]*4);ax.set_xticks(range(6));ax.set_xticklabels(lab,fontsize=6.5);ax.set_ylabel("cost (lower is better)");ax.set_ylim(0.15,0.3)
plt.tight_layout();plt.savefig("figs/ablation_bars.pdf");plt.close()
print({k:round(d[d.algorithm==k].cost.mean(),3) for k in order[:0]+["Proposed","Plain DQN"]},"ok")

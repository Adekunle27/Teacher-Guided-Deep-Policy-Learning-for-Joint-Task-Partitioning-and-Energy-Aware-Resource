"""Final tables/figure (new path-loss model, fresh test layouts 30000+). Reads results4/."""
import pandas as pd, numpy as np, os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
P="Teacher-guided policy (proposed)"; BF="Best-fixed action"; os.makedirs("tables",exist_ok=True)
r4=lambda f: pd.read_csv("results4/"+f)
dd=pd.concat([r4("F_default.csv"),r4("F_default_opt.csv")]); dq=r4("F_dqn_all.csv"); dq=dq[dq.algorithm=="DQN"].copy(); dq["algorithm"]="Plain DQN (RL from scratch)"
main=pd.concat([dd,dq]); main.to_csv("results4/main_default_all.csv",index=False)
order=["Random","Local-only","Edge-only","Cloud-only",BF,"Plain DQN (RL from scratch)","GA (per-instance)","Optimiser (coord. descent, per-instance)",P]
rows=[]
for al in order:
    g=main[main.algorithm==al]; sd=g.cost.std(ddof=1) if len(g)>1 else 0
    rows.append(f"{al} & {g.seed.nunique()} & {g.latency_ms.mean():.0f} & {g.energy_mj.mean():.0f} & {g.cost.mean():.3f} $\\pm$ {sd:.3f} \\\\")
open("tables/main_results.tex","w").write("\\begin{table}[t]\\centering\\footnotesize\n\\caption{Default setting ($N{=}50$, 40 task instances on 20 test layouts never used for design). Cost $=0.5\\bar T/T_{\\mathrm{ref}}+0.5\\bar E/E_{\\mathrm{ref}}$ (lower is better). Per-instance rows optimise each test instance with full knowledge and are references, not deployable policies.}\n\\begin{tabular}{lcccc}\\toprule\nMethod & Seeds & Latency (ms) & Energy (mJ) & Cost\\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\\end{table}\n")
# stats vs proposed
p=main[main.algorithm==P].sort_values("seed"); srows=[]
for al in [BF,"Plain DQN (RL from scratch)","GA (per-instance)"]:
    o=main[main.algorithm==al].sort_values("seed")
    if o.cost.std()==0: t=stats.ttest_1samp(p.cost,o.cost.mean()); pv=f"{t.pvalue:.2g}"; d=(p.cost.mean()-o.cost.mean())/p.cost.std(ddof=1)
    else:
        t=stats.ttest_ind(p.cost,o.cost,equal_var=False); pv=f"{t.pvalue:.2g}"; sp=np.sqrt((p.cost.var(ddof=1)+o.cost.var(ddof=1))/2); d=(p.cost.mean()-o.cost.mean())/sp
    srows.append(f"{al} & {p.cost.mean()-o.cost.mean():+.3f} & {d:.2f} & {pv} \\\\")
open("tables/stat_tests.tex","w").write("\\begin{table}[t]\\centering\\footnotesize\n\\caption{Proposed vs.\\ other methods (cost difference, effect size, Welch/one-sample $t$-test $p$). Best-fixed is deterministic, so a one-sample test is used.}\n\\begin{tabular}{lccc}\\toprule\nvs. & $\\Delta$cost & effect size & $p$\\\\\\midrule\n"+"\n".join(srows)+"\n\\bottomrule\\end{tabular}\\end{table}\n")
# sweeps
fs=[("default","F_default.csv"),("N=20","F_N20.csv"),("N=75","F_N75.csv"),("Edge 5 GHz","F_cE5.csv"),("Edge 40 GHz","F_cE40.csv"),("B=0.5 MHz","F_B05.csv"),("B=8 MHz","F_B8.csv")]
rows=[];S=[]
for k,f in fs:
    d=r4(f);pp=d[d.algorithm==P];b=d[d.algorithm==BF];g=d[d.algorithm=="GA (per-instance)"];pv=stats.ttest_1samp(pp.cost,b.cost.mean()).pvalue
    red=100*(1-pp.cost.mean()/b.cost.mean());lr=100*(1-pp.latency_ms.mean()/b.latency_ms.mean());er=100*(1-pp.energy_mj.mean()/b.energy_mj.mean())
    rows.append(f"{k} & {pp.cost.mean():.3f} $\\pm$ {pp.cost.std(ddof=1):.3f} & {b.cost.mean():.3f} & {g.cost.mean():.3f} & {red:+.0f}\\% & {lr:+.0f}\\% & {er:+.0f}\\% & {pv:.2g} \\\\"); S.append((k,pp.cost.mean(),pp.cost.std(ddof=1),b.cost.mean(),g.cost.mean(),pv))
    print(f"{k:12s} {pp.cost.mean():.3f}±{pp.cost.std(ddof=1):.3f} bf {b.cost.mean():.3f} ga {g.cost.mean():.3f} red {red:+.0f}% lat {lr:+.0f}% en {er:+.0f}% p={pv:.2g}")
open("tables/sweeps.tex","w").write("\\begin{table*}[t]\\centering\\footnotesize\n\\caption{Sweeps (5 seeds; N=75 uses 40 demonstration instances, others 80--120). Cost is normalised per setting, so compare within a row. Reductions are relative to the best fixed action (positive = better); $p$: one-sample $t$-test against the deterministic best-fixed cost.}\n\\begin{tabular}{lccccccc}\\toprule\nSetting & Proposed cost & Best-fixed & GA (per-inst.) & Cost red. & Latency red. & Energy red. & $p$\\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\\end{table*}\n")
fig,ax=plt.subplots(figsize=(8,3.2));x=np.arange(len(S));w=.27
ax.bar(x-w,[s[3] for s in S],w,label="Best fixed action");ax.bar(x,[s[4] for s in S],w,label="GA (per-instance)");ax.bar(x+w,[s[1] for s in S],w,yerr=[s[2] for s in S],label="Teacher-guided (proposed)")
ax.set_xticks(x);ax.set_xticklabels([s[0] for s in S],rotation=20);ax.set_ylabel("cost (lower is better)");ax.legend(fontsize=7);ax.grid(alpha=.3,axis="y");plt.tight_layout();plt.savefig("figs/sweeps.png",dpi=200)
# weights
rows=[]
for lab,f,bf in [("$\\omega_1{=}0.9$ (latency first)","A_w09.csv",None),("$\\omega_1{=}0.5$ (balanced)","F_default.csv",None),("$\\omega_1{=}0.1$ (energy first, $\\kappa{=}8$)","A_w01_k8.csv",None)]:
    d=r4(f);pp=d[d.algorithm==P];b=d[d.algorithm==BF]
    rows.append(f"{lab} & {pp.latency_ms.mean():.0f} & {pp.energy_mj.mean():.0f} & {pp.cost.mean():.3f} $\\pm$ {pp.cost.std(ddof=1):.3f} & {b.latency_ms.mean():.0f} / {b.energy_mj.mean():.0f} & {b.cost.mean():.3f} \\\\")
open("tables/weights.tex","w").write("\\begin{table}[t]\\centering\\footnotesize\n\\caption{Reward-weight sensitivity (cost evaluated with each row's own weights). Latency (ms), energy (mJ).}\n\\begin{tabular}{lcccc c}\\toprule\nWeights & Latency & Energy & Proposed cost & Best-fixed T/E & Best-fixed cost\\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\\end{table}\n")
c=pd.concat([r4("A_comp1.csv"),r4("A_comp2.csv")]);full=c[c.algorithm.str.startswith("Full")].cost;rows=[]
for al in ["Full (ens=3, mask, features)","No safety mask","Single network","No engineered features","20 demo instances","40 demo instances"]:
    g=c[c.algorithm==al];pv="--" if al.startswith("Full") else f"{stats.ttest_ind(g.cost,full,equal_var=False).pvalue:.2g}"
    rows.append(f"{al} & {g.latency_ms.mean():.0f} & {g.energy_mj.mean():.0f} & {g.cost.mean():.3f} $\\pm$ {g.cost.std(ddof=1):.3f} & {pv} \\\\")
    print(al,round(g.cost.mean(),3),pv)
open("tables/ablation.tex","w").write("\\begin{table}[t]\\centering\\footnotesize\n\\caption{Component ablations (default setting, fresh test layouts, 5 seeds). $p$: Welch test vs.\\ the full model. This protocol resamples demonstrations differently from Table~\\ref{tab:x}, so compare only within this table.}\n\\begin{tabular}{lcccc}\\toprule\nVariant & Latency (ms) & Energy (mJ) & Cost & $p$\\\\\\midrule\n"+"\n".join(rows)+"\n\\bottomrule\\end{tabular}\\end{table}\n".replace("Table~\\ref{tab:x}","the main table"))

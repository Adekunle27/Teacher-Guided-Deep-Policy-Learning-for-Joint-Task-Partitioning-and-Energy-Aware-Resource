"""Behaviour figures: per-layout cost with/without mask; partition choices by task class (student vs teacher)."""
import os, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, json
os.makedirs("figs",exist_ok=True); OUT=os.path.abspath("figs"); sys.path.insert(0,".")
import run_experiments as R, imitation as I, dagger as D
from run_experiments import Slot, make_instance, cost
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.grid":True,"grid.alpha":.3})
class A: N=50; set=[]
cfg,scen,k0=I.setup(A()); N=50
d=[np.load(f"data/u_def_{o}.npz") for o in (0,40)]; X=np.concatenate([x["X"] for x in d]); Y=np.concatenate([x["Y"] for x in d]); nI=len(Y)//N
rng=np.random.default_rng(0); nets=[]
for _ in range(3):
    pick=rng.integers(0,nI,int(nI*2/3)); idx=np.concatenate([np.arange(p*N,(p+1)*N) for p in pick]); nets.append(I.train_ce(X[idx],Y[idx],len(R.ACTS),60,rng))
pred=D.make_predict(nets)
test=[make_instance(scen,30000+l,777+10*l+t,N,cfg) for l in range(20) for t in range(2)]
def run(e,t,kappa):
    s=Slot(e,t,rng);done=False;acts=np.zeros((N,5));kind=t["kind"]
    while not done:
        n=s.order[s.k];a=D.choose(s,pred,kappa);acts[n]=R.ACTS[a];done=s.step(R.ACTS[a])
    r=s.finish();return cost(r["Tm"],r["Em"],R.REF,R.W),acts
J={"bf":[],"nomask":[],"mask":[],"ga":[]};ACT=[]
for e,t in test:
    r=e.evaluate(t,*[np.full(N,v) for v in R.ACTS[k0]]);J["bf"].append(cost(r["Tm"],r["Em"],R.REF,R.W))
    J["nomask"].append(run(e,t,0)[0]);j,a=run(e,t,3.0);J["mask"].append(j);ACT.append((a,t["kind"]))
    v=R.ga_vectors(e,t,rng);r=e.evaluate(t,*v);J["ga"].append(cost(r["Tm"],r["Em"],R.REF,R.W))
Jm={k:np.mean(np.array(v).reshape(20,2),1) for k,v in J.items()}
o=np.argsort(Jm["bf"]);fig,ax=plt.subplots(figsize=(7.1,2.5));x=np.arange(20)
for k,lab,c,mk in [("bf","Best fixed","#D55E00","s"),("nomask","Proposed, no mask","#CC79A7","^"),("mask","Proposed, with mask","#0072B2","o"),("ga","GA (per-instance)","#009E73","d")]:
    ax.plot(x,Jm[k][o],marker=mk,ms=3.5,lw=1,color=c,label=lab)
ax.set_yscale("log");ax.set_xlabel("test layout (sorted by best-fixed cost)");ax.set_ylabel("cost (log scale)");ax.legend(fontsize=6.5,ncol=2);plt.tight_layout();plt.savefig(f"{OUT}/per_layout.pdf");plt.close()
print('layouts where proposed(mask) < best-fixed:',int(np.sum(Jm['mask']<Jm['bf'])),'of 20; GA < best-fixed:',int(np.sum(Jm['ga']<Jm['bf'])))
bad=np.sum(Jm["nomask"]>1.5*Jm["bf"]);print("layouts where no-mask cost > 1.5x best-fixed:",int(bad),"| with mask:",int(np.sum(Jm["mask"]>1.5*Jm["bf"])),"| mean no-mask %.3f mask %.3f"%(np.mean(J["nomask"]),np.mean(J["mask"])))
# partition behaviour by task class: student (mask) vs teacher on 10 instances
cls=["text","image","audio","video"];tea=[]
for e,t in test[:20:2]:
    ix=I.teacher(e,t,k0,R.W,R.REF,rng);tea.append((R.ACTS[ix],t["kind"]))
def agg(L):
    out=np.zeros((4,5));
    for k in range(4):
        rows=np.concatenate([a[kind==k] for a,kind in L]);out[k]=rows.mean(0) if len(rows) else np.nan
    return out
S=agg(ACT);T=agg(tea);fig,ax=plt.subplots(1,3,figsize=(7.1,2.5),gridspec_kw={"width_ratios":[1.1,1.1,1]})
for a,M,t in [(ax[0],T,"Teacher (10 instances)"),(ax[1],S,"Proposed policy (40 instances)")]:
    b=np.zeros(4)
    for j,(lab,c) in enumerate([("local","#7f7f7f"),("edge","#56B4E9"),("cloud","#E69F00")]):
        a.bar(range(4),M[:,j],bottom=b,color=c,label=lab);b+=M[:,j]
    a.set_xticks(range(4));a.set_xticklabels(cls);a.set_ylim(0,1);a.set_title(t,fontsize=7.5);a.set_ylabel("mean fraction of task")
ax[0].legend(fontsize=6,loc="lower left")
pm=R.ACTS[:,3].max();fm=R.ACTS[:,4].max();w=.35;xx=np.arange(4)
ax[2].bar(xx-w/2,S[:,3]/pm,w,label="tx power / max",color="#0072B2");ax[2].bar(xx+w/2,S[:,4]/fm,w,label="CPU / max",color="#D55E00");ax[2].set_xticks(xx);ax[2].set_xticklabels(cls);ax[2].set_ylim(0,1);ax[2].legend(fontsize=6);ax[2].set_title("Proposed: power and CPU level",fontsize=7.5)
plt.tight_layout();plt.savefig(f"{OUT}/partition_behaviour.pdf");plt.close()
np.set_printoptions(precision=2,suppress=True);print("student fractions L/E/C by class\n",S[:,:3]);print("teacher\n",T[:,:3]);print("student pow,cpu levels\n",S[:,3:]/np.array([pm,fm]))

"""Plain-DQN learning curve (seed 0): training cost and greedy validation cost vs episode."""
import os,sys,numpy as np,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
os.makedirs("figs",exist_ok=True);OUT=os.path.abspath("figs");sys.path.insert(0,".")
import run_experiments as R, imitation as I
from run_experiments import Slot,make_instance,cost
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.grid":True,"grid.alpha":.3})
class A: N=50; set=[]
cfg,scen,k0=I.setup(A()); N=50
R.GAMMA,R.LR,R.EPS_FRAC,R.EPS_MIN,R.UPD,R.BATCH=0.0,3e-4,0.6,0.05,1,128
rng=np.random.default_rng(1000);ag=R.DQN(len(R.ACTS),rng,gamma=0.0,lr=3e-4,batch=128)
val=[make_instance(scen,7000+l,333+l,N,cfg) for l in range(10)]
bf=np.mean([cost(*(lambda r:(r["Tm"],r["Em"]))(e.evaluate(t,*[np.full(N,v) for v in R.ACTS[k0]])),R.REF,R.W) for e,t in val])
def greedy():
    c=[]
    for e,t in val:
        s=Slot(e,t,rng);done=False
        while not done: done=s.step(R.ACTS[int(np.argmax(ag.q.forward(s.state()[None])[0]))])
        r=s.finish();c.append(cost(r["Tm"],r["Em"],R.REF,R.W))
    return np.mean(c)
E_=1500;tr=[];ev=[];evx=[]
for ep in range(E_):
    eps=max(0.05,1.0-ep/(0.6*E_))
    env,tasks=make_instance(scen,100000+int(rng.integers(0,200)),int(rng.integers(1<<30)),N,cfg)
    sl=Slot(env,tasks,rng);S=[];A_=[];done=False
    while not done:
        st=sl.state();a=ag.act(st,eps);S.append(st);A_.append(a);done=sl.step(R.ACTS[a])
    r=sl.finish();tr.append(cost(r["Tm"],r["Em"],R.REF,R.W))
    rew=np.clip(-(R.W[0]*r["T"]/R.REF[0]+R.W[1]*r["E"]/R.REF[1]),-3,0);Rw=[rew[sl.order[k]] for k in range(N)];S.append(np.zeros(R.SD,np.float32))
    for k in range(N): ag.push(S[k],A_[k],Rw[k],S[k+1],1.0 if k==N-1 else 0.0);ag.learn()
    if ep%100==99: ev.append(greedy());evx.append(ep+1)
tr=np.array(tr);k=50;sm=np.convolve(tr,np.ones(k)/k,"valid")
fig,ax=plt.subplots(figsize=(3.5,2.5));ax.plot(np.arange(k,E_+1),sm,color="#CC79A7",lw=1,label="training cost (with exploration)");ax.plot(evx,ev,"o-",ms=3,color="#0072B2",label="greedy validation cost")
ax.axhline(bf,color="#D55E00",ls="--",lw=1,label="best fixed action");ax.set_xlabel("training episode");ax.set_ylabel("cost");ax.set_ylim(0,min(3,max(ev)*1.2));ax.legend(fontsize=6);plt.tight_layout();plt.savefig(f"{OUT}/dqn_curve.pdf")
print("best-fixed validation cost %.3f | greedy DQN validation cost: first %.3f min %.3f last %.3f"%(bf,ev[0],min(ev),ev[-1]))

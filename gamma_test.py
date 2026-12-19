import sys,numpy as np
sys.path.insert(0,".")
import run_experiments as R, imitation as I
from run_experiments import Slot,make_instance,cost
class A: N=50; set=[]
cfg,scen,k0=I.setup(A()); N=50
mode,g=sys.argv[1],float(sys.argv[2])
rng=np.random.default_rng(1000);ag=R.DQN(len(R.ACTS),rng,gamma=g,lr=3e-4,batch=128)
val=[make_instance(scen,7000+l,333+l,N,cfg) for l in range(20)]
def vcost(f):
    c=[]
    for e,t in val:
        r=e.evaluate(t,*f(e));c.append(cost(r["Tm"],r["Em"],R.REF,R.W))
    return np.mean(c)
bf=vcost(lambda e:[np.full(N,v) for v in R.ACTS[k0]])
E_=1500;clip=[]
for ep in range(E_):
    eps=max(0.05,1.0-ep/(0.6*E_))
    env,tasks=make_instance(scen,100000+int(rng.integers(0,200)),int(rng.integers(1<<30)),N,cfg)
    sl=Slot(env,tasks,rng);S=[];A_=[];done=False
    while not done:
        st=sl.state();a=ag.act(st,eps);S.append(st);A_.append(a);done=sl.step(R.ACTS[a])
    r=sl.finish();S.append(np.zeros(R.SD,np.float32))
    raw=-(R.W[0]*r["T"]/R.REF[0]+R.W[1]*r["E"]/R.REF[1]);clip.append(np.mean(raw<-3))
    if mode=="own": Rw=[np.clip(raw,-3,0)[sl.order[k]] for k in range(N)]
    else: Rw=[0.0]*(N-1)+[-cost(r["Tm"],r["Em"],R.REF,R.W)]       # terminal slot-level reward
    for k in range(N): ag.push(S[k],A_[k],Rw[k],S[k+1],1.0 if k==N-1 else 0.0);ag.learn()
def greedy():
    c=[]
    for e,t in val:
        s=Slot(e,t,rng);done=False
        while not done: done=s.step(R.ACTS[int(np.argmax(ag.q.forward(s.state()[None])[0]))])
        r=s.finish();c.append(cost(r["Tm"],r["Em"],R.REF,R.W))
    return np.mean(c)
clip=np.array(clip)
print(f"mode={mode} gamma={g}: validation cost {greedy():.3f} | best-fixed {bf:.3f} | clipped share of device rewards: first100 {clip[:100].mean():.3f} last100 {clip[-100:].mean():.3f} overall {clip.mean():.3f}",flush=True)

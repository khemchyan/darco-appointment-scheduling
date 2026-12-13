from window import *
from run import actions,write
import time

def adaptive(st,op,ac):
 gg,idx=gaps(st,op)
 keys={(idx[a.employee,a.start][3],a.start-idx[a.employee,a.start][1],st.durations[a.service]) for a in ac}
 return len(ac)>=16 and len(keys)<=.75*len(ac)

def joint(st,op,ac,sc):
 K=len(sc); A=len(ac); H=st.h; N=st.n; M=st.m
 rr=[];cc=[];obj=[K*a.penalty for a in ac]; nvar=A
 def add(r,c):rr.append(r);cc.append(c)
 for i,a in enumerate(ac):
  add(0,i)
  for k in range(K):
   for t in range(a.start,a.start+st.durations[a.service]):add(1+k*(N*H+M)+a.employee*H+t,i)
 for k,q in enumerate(sc):
  for e,oe in enumerate(op):
   for t,items in enumerate(oe):
    for s,d in items:
     if not q[s]:continue
     i=nvar;nvar+=1;obj.append(-st.values[s]);base=1+k*(N*H+M)
     for u in range(t,t+d):add(base+e*H+u,i)
     add(base+N*H+s,i)
 mat=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(1+K*(N*H+M),nvar)).tocsc()
 upper=np.concatenate(([1],*[np.r_[np.ones(N*H),q] for q in sc]));lower=np.zeros(len(upper));lower[0]=1
 res=milp(np.array(obj,float),integrality=np.ones(nvar),bounds=Bounds(0,1),constraints=LinearConstraint(mat,lower,upper),options={'mip_rel_gap':0})
 if not res.success:raise RuntimeError(res.message)
 return int(round(-res.fun))

def instance(rng,i):
 n=int(rng.integers(1,5));h=int(rng.integers(6,13));m=4;wide=i%2==0;repeat=i%4<2;cl=[]
 for s in range(m):
  d=int(rng.integers(1,5));l=0 if wide else int(rng.integers(h-d+1));r=h-d if wide else int(rng.integers(l,h-d+1));es=tuple(range(n)) if repeat else tuple(e for e in range(n) if rng.random()<.8)
  cl.append(Class(d,int(rng.integers(1,7)),l,r,es))
 free=rng.random((1 if repeat else n,h))<.88
 if repeat:free=np.repeat(free,n,axis=0)
 st=state_for(free,cl);op=options(st,cl);ac=actions(st,op,int(rng.integers(m)),int(rng.integers(h)));sc=[tuple(map(int,rng.integers(0,5,m))) for _ in range(2)]
 return st,op,ac,sc

def main():
 rng=np.random.default_rng(78162026);rows=[]
 for i in range(120):
  st,op,ac,sc=instance(rng,i)
  if not ac:continue
  K=len(sc);ts=time.perf_counter();truth=[]
  for a in ac:truth.append(sum(exact(st,block_op(op,a.employee,a.start,st.durations[a.service]),q) for q in sc)-K*a.penalty)
  raw_ms=(time.perf_counter()-ts)*1000
  ts=time.perf_counter();gg,idx=gaps(st,op);gs=group_actions(st,op,ac,idx);group_truth=[]
  for g in gs:
   j=min(g,key=lambda j:ac[j].penalty);a=ac[j];z=sum(exact(st,block_op(op,a.employee,a.start,st.durations[a.service]),q) for q in sc)-K*a.penalty;group_truth.append(z)
   assert all(truth[k]==z+K*(a.penalty-ac[k].penalty) for k in g)
  group_ms=(time.perf_counter()-ts)*1000
  ts=time.perf_counter();opt=joint(st,op,ac,sc);joint_ms=(time.perf_counter()-ts)*1000;assert opt==max(truth)==max(group_truth)
  ts=time.perf_counter(); reps=[ac[min(g,key=lambda j:ac[j].penalty)] for g in gs]; jopt=joint(st,op,reps,sc); grouped_joint_ms=(time.perf_counter()-ts)*1000;assert jopt==opt
  for mode in ('off','on','adaptive'):
   ts=time.perf_counter();comp='auto' if mode=='adaptive' else mode=='on';out=solve(st,op,ac,sc,budget=4,compress=comp);comp=out['compressed'];ms=(time.perf_counter()-ts)*1000
   for (l,u),v in zip(out['expanded'],truth):assert l<=v<=u
   reg=(opt-truth[out['index']])/K;assert reg<=out['gap']+1e-9
   rows.append(dict(case=i,wide=i%2==0,repeated=i%4<2,mode=mode,compress=comp,actions=len(ac),groups=len(gs),regret=reg,bound=out['gap'],calls=out['calls'],certified=out['gap']==0,ms=ms,raw_ms=raw_ms,group_ms=group_ms,joint_ms=joint_ms,grouped_joint_ms=grouped_joint_ms))
  if i%25==0:print(i,flush=True)
 write('confirm.csv',rows)
if __name__=='__main__':main()

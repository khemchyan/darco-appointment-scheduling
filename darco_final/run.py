import csv,time,statistics,sys
from pathlib import Path
from window import *
ROOT=Path(__file__).parent
def write(name,rows):
 with (ROOT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def actions(st,op,c,pref,pen=True):
 return [Action(e,t,c,abs(t-pref) if pen else 0) for e,oe in enumerate(op) for t,items in enumerate(oe) if any(s==c for s,d in items)]
def validate():
 rng=np.random.default_rng(552601);rows=[]
 for i in range(100):
  n=int(rng.integers(1,4));h=int(rng.integers(5,10));cl=[]
  for s in range(3):
   d=int(rng.integers(1,4));l=int(rng.integers(0,h-d+1));r=int(rng.integers(l,h-d+1));es=tuple(e for e in range(n) if rng.random()<.8);cl.append(Class(d,int(rng.integers(1,6)),l,r,es))
  if i%2==0:cl=[Class(c.duration,c.value,0,h-c.duration,c.eligible) for c in cl]
  st=state_for(rng.random((n,h))<.91,cl);op=options(st,cl);c=int(rng.integers(3));ac=actions(st,op,c,int(rng.integers(h)))
  if not ac:continue
  sc=[tuple(map(int,rng.integers(0,4,3))) for _ in range(2)];truth=[];zs=[];ts=time.perf_counter()
  for a in ac:
   z=[exact(st,block_op(op,a.employee,a.start,st.durations[c]),q) for q in sc];zs.append(z);truth.append(sum(z)-2*a.penalty)
  milp_ms=(time.perf_counter()-ts)*1000
  gg,idx=gaps(st,op);gs=group_actions(st,op,ac,idx)
  for g in gs:
   for j in g:assert zs[j]==zs[g[0]]
  ts=time.perf_counter();out=solve(st,op,ac,sc,budget=4);darco_ms=(time.perf_counter()-ts)*1000
  ts=time.perf_counter();fast=solve(st,op,ac,sc,budget=0);initial_ms=(time.perf_counter()-ts)*1000
  base=solve(st,op,ac,sc,budget=4,compress=False,cache=False)
  for o in [out,fast,base]:
   for (l,u),z in zip(o['expanded'],truth):assert l<=z<=u
   assert (max(truth)-truth[o['index']])/2<=o['gap']+1e-9
  rows.append(dict(case=i,wide=i%2==0,actions=len(ac),groups=len(gs),checks=2*len(ac),regret=(max(truth)-truth[out['index']])/2,bound=out['gap'],certified=int(out['gap']==0),initial_certified=int(fast['gap']==0),initial_regret=(max(truth)-truth[fast['index']])/2,calls=out['calls'],milp_ms=milp_ms,darco_ms=darco_ms,initial_ms=initial_ms,uncompressed_calls=base['calls'],uncompressed_certified=int(base['gap']==0)))
 write('validation.csv',rows);print('VALIDATION',len(rows),sum(r['actions'] for r in rows),sum(r['groups'] for r in rows),sum(r['certified'] for r in rows),flush=True)
def episode(seed,load,special):
 rng=np.random.default_rng(seed);n=3;h=24;ds=(1,3,6);skills=[tuple(range(n)),tuple(range(n)) if not special else (0,1),tuple(range(n)) if not special else (0,)];cl=[]
 for s,d in enumerate(ds):
  for w in range(3):
   lo=0 if w<2 else 12;hi=min(11,h-d) if w==1 else h-d;cl.append(Class(d,1,lo,hi,skills[s]))
 free=np.ones((n,h),int);free[:,11:13]=0
 for e in range(n):
  if rng.random()<.5:free[e,int(rng.integers(9))]=0
 p=np.outer([.40,.35,.25],[.30,.35,.35]).ravel();rate=load*free.sum()/np.dot(p,[c.duration for c in cl]);N=rng.poisson(rate);times=sorted(rng.uniform(0,1,N));req=[]
 for c in rng.choice(len(cl),N,p=p):
  c=int(c);req.append((c,int(rng.integers(cl[c].lo,cl[c].hi+1))))
 return cl,free,p,rate,list(zip(times,req))
def choose(st,op,ac,pol,q,sc,pref):
 gg,idx=gaps(st,op)
 def weighted(a):
  e,l,r,sig=idx[a.employee,a.start];d=st.durations[a.service];before=Counter(s for items in sig for s,k in items);after=Counter(s for part in (signature(op[e],l,a.start),signature(op[e],a.start+d,r)) for items in part for s,k in items)
  return sum(q[s]*(before[s]-after[s]) for s in before),abs(a.start-pref),a.employee,a.start
 if pol=='earliest':return min(ac,key=lambda a:(a.start,a.employee)),None
 if pol=='best_fit':return min(ac,key=lambda a:(idx[a.employee,a.start][2]-idx[a.employee,a.start][1],min(a.start-idx[a.employee,a.start][1],idx[a.employee,a.start][2]-a.start-st.durations[a.service]),abs(a.start-pref),a.employee)),None
 if pol=='closest':return min(ac,key=lambda a:(abs(a.start-pref),a.employee)),None
 if pol=='window_gap':return min(ac,key=weighted),None
 if pol=='greedy_scenario':
  reps=[min(g,key=lambda i:(abs(ac[i].start-pref),i)) for g in group_actions(st,op,ac,idx)]
  def score(i):
   a=ac[i];o=block_op(op,a.employee,a.start,st.durations[a.service]);return sum(len(feasible_plan(st,o,x)) for x in sc),-abs(a.start-pref),-i
  return ac[max(reps,key=score)],None
 out=solve(st,op,ac,sc,iterations=3,bank_size=2,hybrid=(0 if pol=='darco' else 1,weighted));return out['action'],out['gap']
def online(reps):
 rows=[]
 for load in (.8,1.35):
  for special in (False,True):
   for i in range(reps):
    seed=9500000+int(load*100)*1000+10000*special+i;cl,free,p,rate,stream=episode(seed,load,special)
    for miss in (False,True):
     forecast=p if not miss else np.outer([.65,.25,.10],[.50,.30,.20]).ravel()
     rng=np.random.default_rng(seed+81234);forecasts=[(rate*(1-t)*forecast,[tuple(map(int,rng.poisson(rate*(1-t)*forecast))) for _ in range(3)]) for t,_ in stream]
     for pol in ('earliest','best_fit','closest','window_gap','greedy_scenario','darco','hybrid'):
      f=free.copy();acc=occ=dist=0;lat=[];bound=[]
      for (t,(c,pref)),(q,sc) in zip(stream,forecasts):
       ts=time.perf_counter();st=state_for(f,cl);op=options(st,cl);ac=sorted(actions(st,op,c,pref,False),key=lambda a:(abs(a.start-pref),a.employee,a.start))
       if not ac:continue
       a,g=choose(st,op,ac,pol,q,sc,pref);lat.append((time.perf_counter()-ts)*1000)
       if g is not None:bound.append(g)
       d=cl[c].duration;assert all(f[a.employee,a.start:a.start+d]);f[a.employee,a.start:a.start+d]=0;acc+=1;occ+=d;dist+=abs(a.start-pref)
      rows.append(dict(seed=seed,load=load,special=special,miss=miss,policy=pol,requests=len(stream),accepted=acc,occupied=occ,capacity=int(free.sum()),dist=dist,mean_ms=statistics.mean(lat) if lat else 0,mean_bound=statistics.mean(bound) if bound else 0))
    if i%4==0:print('online',load,special,i,flush=True)
    write('online.csv',rows)
def bench():
 rng=np.random.default_rng(81698);rows=[]
 for n,h in [(5,48),(15,96),(40,144),(100,288)]:
  for i in range(3):
   cl=[Class(d,1,l,r,tuple(e for e in range(n) if e%3!=s%3)) for s,d in enumerate([1,2,3,5,8,12]) for l,r in [(0,h-d),(0,h//2-d),(h//2,h-d)]];f=np.ones((n,h),int);f[:,h//2-2:h//2+2]=0;st=state_for(f,cl);op=options(st,cl);ac=actions(st,op,0,h//2);q=tuple(map(int,rng.poisson(2,len(cl))))
   for comp,cache in [(False,False),(False,True),(True,True)]:
    ts=time.perf_counter();o=solve(st,op,ac,[q],iterations=3,compress=comp,cache=cache);ms=(time.perf_counter()-ts)*1000
    rows.append(dict(n=n,h=h,case=i,actions=len(ac),groups=o['groups'],compress=comp,cache=cache,ms=ms,gap=o['gap']))
  write('benchmark.csv',rows);print('bench',n,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='validate':validate()
 elif sys.argv[1]=='online':online(int(sys.argv[2]))
 elif sys.argv[1]=='bench':bench()

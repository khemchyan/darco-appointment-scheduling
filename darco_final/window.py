"""Window-aware residual optimization; integer values/masses, half-open slots."""
from dataclasses import dataclass
from collections import Counter
from legacy import State, Action, dp, feasible_plan, prefixes
from functools import lru_cache
from math import prod
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

@dataclass(frozen=True)
class Class:
    duration:int
    value:int
    lo:int
    hi:int # inclusive start
    eligible:tuple

def state_for(free,classes):
    return State(tuple(tuple(map(int,b)) for b in free),tuple(c.duration for c in classes),tuple(c.value for c in classes),tuple(tuple(int(e in c.eligible) for c in classes) for e in range(len(free))))

def options(st,cl):
    out=[]
    for e,b in enumerate(st.free):
        p=np.r_[0,np.cumsum(b)]
        out.append(tuple(tuple((s,c.duration) for s,c in enumerate(cl) if e in c.eligible and c.lo<=t<=c.hi and t+c.duration<=st.h and p[t+c.duration]-p[t]==c.duration) for t in range(st.h)))
    return tuple(out)

def block_op(op,e,t,d):
    out=list(op);out[e]=tuple(tuple((s,k) for s,k in items if u+k<=t or u>=t+d) for u,items in enumerate(op[e]));return tuple(out)

def signature(oe,l,r):
    return tuple(tuple((s,d) for s,d in oe[t] if t+d<=r) for t in range(l,r))

def gaps(st,op):
    gg=[];idx={}
    for e,b in enumerate(st.free):
        t=0
        while t<st.h:
            if not b[t]:t+=1;continue
            l=t
            while t<st.h and b[t]:t+=1
            r=t;g=(e,l,r,signature(op[e],l,r));gg.append(g)
            for k in range(l,r):idx[e,k]=g
    return gg,idx

def group_actions(st,op,ac,idx):
    groups={};memo={};ids={};gapids={}
    for e,l,r,sig in idx.values():
        if (e,l) not in gapids:gapids[e,l]=ids.setdefault(sig,len(ids))
    for i,a in enumerate(ac):
        e,l,r,sig=idx[a.employee,a.start];offset=a.start-l;d=st.durations[a.service];mk=(gapids[e,l],offset,d)
        if mk not in memo:
            # IDs preserve exact tuple equality, not probabilistic hashes.
            parts=[signature(sig,0,offset),signature(sig,offset+d,len(sig))]
            memo[mk]=tuple(sorted(ids.setdefault(x,len(ids)) for x in parts if x))
        key=(mk[0],memo[mk]);groups.setdefault(key,[]).append(i)
    return list(groups.values())

def plan_fast(st,q,rel,ordered,key):
    rem=list(q);busy=[0]*st.n;plan=[]
    for seq in (sorted(rel,key=key),ordered):
        for e,t,s,d in seq:
            if not rem[s]:continue
            mask=((1<<d)-1)<<t
            if busy[e]&mask:continue
            busy[e]|=mask;rem[s]-=1;plan.append((e,t,s,d))
    return tuple(plan)

def prepare(st,op,q,gg,iterations=4,bank_size=2,cache=True):
    lam=[0]*st.m;bank=[];seen=set();placements=[(e,t,s,d) for e,oe in enumerate(op) for t,items in enumerate(oe) for s,d in items if q[s]]
    for k in range(iterations+1):
        if k==iterations:lam=list(st.values)
        key=tuple(lam)
        if key in seen:continue
        seen.add(key);w=tuple(v-l for v,l in zip(st.values,lam));memo={};vals={};rel=[];count=[0]*st.m;u=sum(l*x for l,x in zip(lam,q))
        for e,l,r,sig in gg:
            if not cache or sig not in memo:memo[sig]=dp(sig,w)
            f,b,p=memo[sig];vals[e,l]=(f,b);u+=f[-1]
            for t,s,d in p:rel.append((e,l+t,s,d));count[s]+=1
        bank.append((u,vals,rel))
        if k<iterations:
            # integer utility prices; sign step (valid bounds, no convergence claim)
            for s in range(st.m):lam[s]=max(0,min(st.values[s],lam[s]+int(np.sign(count[s]-q[s]))*max(1,st.values[s]//(2+k))))
    bank.sort(key=lambda z:z[0]);bank=bank[:bank_size]
    plans=[]
    skills=[sum(row[s] for row in st.eligible) for s in range(st.m)]
    for mode in (0,1):
        def key(z):
            e,t,s,d=z;v=st.values[s]
            return ((-v/d,-v) if mode==0 else (-v,-v/d))+(skills[s],e,t,s)
        ordered=sorted(placements,key=key)
        for rel in [()]+[x[2] for x in bank]:plans.append(plan_fast(st,q,rel,ordered,key))
    plans=sorted((prefixes(st,p,q) for p in set(tuple(sorted(p)) for p in plans)),key=lambda p:p[0],reverse=True)[:max(2,bank_size)]
    return bank,plans

def get_bounds(st,a,p,idx):
    e,l,r,_=idx[a.employee,a.start];t=a.start;end=t+st.durations[a.service];bank,plans=p
    lo=max(v-sta[e][end]+en[e][t] for v,sta,en in plans)
    hi=min(u-vals[e,l][0][-1]+vals[e,l][0][t-l]+vals[e,l][1][end-l] for u,vals,_ in bank)
    assert 0<=lo<=hi
    return lo,hi

def exact(st,op,q):
    pl=[(e,t,s,d) for e,oe in enumerate(op) for t,items in enumerate(oe) for s,d in items if q[s]]
    if not pl:return 0
    ri=[];ci=[]
    for i,(e,t,s,d) in enumerate(pl):
        for u in range(t,t+d):ri.append(e*st.h+u);ci.append(i)
        ri.append(st.n*st.h+s);ci.append(i)
    A=coo_matrix((np.ones(len(ri)),(ri,ci)),shape=(st.n*st.h+st.m,len(pl))).tocsc()
    res=milp(-np.array([st.values[s] for e,t,s,d in pl],float),integrality=np.ones(len(pl)),bounds=Bounds(0,1),constraints=LinearConstraint(A,0,np.r_[np.ones(st.n*st.h),q]),options={'mip_rel_gap':0})
    if not res.success:raise RuntimeError(res.message)
    return int(round(-res.fun))

def solve(st,op,ac,scenarios,budget=0,iterations=4,bank_size=2,compress=True,cache=True,hybrid=None,exact_refine=True):
    if not ac:return None
    gg,idx=gaps(st,op)
    if compress=='auto':
        if len(ac)<16: compress=False
        else:
            ids={}; gid={}
            for e,l,r,sig in gg: gid[e,l]=ids.setdefault(sig,len(ids))
            keys=set()
            for a in ac:
                e,l,r,_=idx[a.employee,a.start]
                keys.add((gid[e,l],a.start-l,st.durations[a.service]))
            compress=len(keys)<=.75*len(ac)
    gs=group_actions(st,op,ac,idx) if compress else [[i] for i in range(len(ac))]
    reps=[min(g,key=lambda i:(ac[i].penalty,i)) for g in gs];mass=len(scenarios)
    pp=[prepare(st,op,q,gg,iterations,bank_size,cache) for q in scenarios]
    ints=[[list(get_bounds(st,ac[i],p,idx)) for p in pp] for i in reps]
    def agg(j):return tuple(sum(x[k] for x in ints[j])-mass*ac[reps[j]].penalty for k in (0,1))
    scores=[agg(j) for j in range(len(reps))];calls=0;tried=set()
    def best():return max(range(len(reps)),key=lambda j:(scores[j][0],-scores[j][1],-j))
    for _ in range(budget):
        j=best();low=scores[j][0]
        if max((u for i,(l,u) in enumerate(scores) if i!=j),default=low)<=low:break
        opts=[(scores[i][1],u-l,-i,-k,i,k) for i in range(len(reps)) if scores[i][1]>low for k,(l,u) in enumerate(ints[i]) if u>l and (i,k) not in tried]
        if not opts:break
        *_,i,k=max(opts);tried.add((i,k));a=ac[reps[i]];o=block_op(op,a.employee,a.start,st.durations[a.service]);q=scenarios[k]
        if not exact_refine:break
        z=exact(st,o,q);assert ints[i][k][0]<=z<=ints[i][k][1];ints[i][k]=[z,z];scores[i]=agg(i);calls+=1
    j=best();expanded=[None]*len(ac)
    for k,g in enumerate(gs):
        for i in g:
            shift=mass*(ac[reps[k]].penalty-ac[i].penalty);expanded[i]=tuple(z+shift for z in scores[k])
    i=reps[j]
    if hybrid is not None:
        i=min((i for i,(l,u) in enumerate(expanded) if l>=scores[j][0]-mass*hybrid[0]),key=lambda i:hybrid[1](ac[i]))
    gap=max(0,max((u for k,(l,u) in enumerate(expanded) if k!=i),default=expanded[i][0])-expanded[i][0])/mass
    # use equivalence to avoid artificial ambiguity within selected equivalence class
    if compress:
        k=next(k for k,g in enumerate(gs) if i in g);shift=ac[i].penalty-ac[reps[k]].penalty
        gap=max(0,shift,max((u-expanded[i][0] for j,(l,u) in enumerate(scores) if j!=k),default=0)/mass)
    return dict(index=i,action=ac[i],gap=gap,groups=len(gs),calls=calls,expanded=expanded,compressed=compress)

"""DARCO phase 3: deterministic integer-valued reference prototype.
Time slots are half-open; scenarios have positive integer masses.
No external dependencies. See README for model and limitations.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import prod

@dataclass(frozen=True)
class State:
    free: tuple[tuple[int,...],...]
    durations: tuple[int,...]
    values: tuple[int,...]
    eligible: tuple[tuple[int,...],...]
    def __post_init__(self):
        if not self.free or not self.free[0] or not self.durations: raise ValueError('empty state')
        if len(self.values)!=len(self.durations) or len(self.eligible)!=len(self.free): raise ValueError('shape')
        if any(not isinstance(d,int) or d<=0 for d in self.durations) or any(not isinstance(v,int) or v<0 for v in self.values): raise ValueError('integer positive durations and nonnegative values required')
        if any(len(b)!=self.h or any(v not in (0,1) for v in b) for b in self.free): raise ValueError('free shape/bits')
        if any(len(b)!=self.m or any(v not in (0,1) for v in b) for b in self.eligible): raise ValueError('eligible shape/bits')
    @property
    def h(self): return len(self.free[0])
    @property
    def n(self): return len(self.free)
    @property
    def m(self): return len(self.durations)

@dataclass(frozen=True)
class Scenario:
    demand: tuple[int,...]
    mass: int=1

@dataclass(frozen=True, order=True)
class Action:
    employee: int
    start: int
    service: int
    penalty: int=0  # alpha*C in integral utility units

def options(state):
    result=[]
    for e,b in enumerate(state.free):
        p=[0]
        for z in b: p.append(p[-1]+z)
        result.append(tuple(tuple((s,d) for s,d in enumerate(state.durations)
            if state.eligible[e][s] and t+d<=state.h and p[t+d]-p[t]==d)
            for t in range(state.h)))
    return tuple(result)

def actions(state, service, earliest=0, latest=None, employees=None, preferred=None):
    if not 0<=service<state.m: raise ValueError('service')
    latest=state.h-1 if latest is None else latest
    employees=set(range(state.n)) if employees is None else set(employees)
    return [Action(e,t,service,0 if preferred is None else abs(t-preferred))
        for e,op in enumerate(options(state)) if e in employees
        for t,items in enumerate(op) if earliest<=t<=latest and any(s==service for s,d in items)]

def block(state,a):
    d=state.durations[a.service]; b=list(state.free); e=a.employee;t=a.start
    b[e]=b[e][:t]+(0,)*d+b[e][t+d:]
    return State(tuple(b),state.durations,state.values,state.eligible)

def dp(op,weights):
    h=len(op); f=[0]*(h+1); b=[0]*(h+1); choice=[None]*h
    for t in range(h):
        f[t+1]=max(f[t+1],f[t])
        for s,d in op[t]: f[t+d]=max(f[t+d],f[t]+weights[s])
    for t in range(h-1,-1,-1):
        b[t]=b[t+1]
        for s,d in op[t]:
            v=weights[s]+b[t+d]
            if v>b[t]: b[t]=v;choice[t]=(s,d)
    plan=[];t=0
    while t<h:
        c=choice[t]
        if c is None:t+=1
        else:
            s,d=c;plan.append((t,s,d));t+=d
    assert f[-1]==b[0]
    return f,b,plan

def feasible_plan(state,op,q,relaxed=(),mode=0,placements=None):
    """Repair relaxed proposals (drop excess demand), then greedily fill unused capacity."""
    remaining=list(q); busy=[[False]*state.h for _ in range(state.n)]; plan=[]
    def add(e,t,s,d):
        if remaining[s]>0 and not any(busy[e][t:t+d]):
            remaining[s]-=1;busy[e][t:t+d]=[True]*d;plan.append((e,t,s,d))
    if placements is None:
        placements=[(e,t,s,d) for e,oe in enumerate(op) for t,items in enumerate(oe) for s,d in items if q[s]>0]
    def key(z):
        e,t,s,d=z;v=state.values[s]
        return ((-v/d,-v) if mode==0 else (-v,-v/d))+(sum(row[s] for row in state.eligible),e,t,s)
    for z in sorted(relaxed,key=key):add(*z)
    for z in sorted(placements,key=key):add(*z)
    return tuple(plan)

def validate_plan(state,plan,q):
    rem=list(q);free=[list(x) for x in state.free];total=0
    for e,t,s,d in plan:
        assert state.eligible[e][s] and d==state.durations[s] and 0<=t<=state.h-d and rem[s]>0 and all(free[e][t:t+d])
        rem[s]-=1;free[e][t:t+d]=[0]*d;total+=state.values[s]
    return total

def prefixes(state,plan,q):
    val=validate_plan(state,plan,q)
    st=[[0]*(state.h+1) for _ in range(state.n)]; en=[[0]*(state.h+1) for _ in range(state.n)]
    for e,t,s,d in plan:st[e][t+1]+=state.values[s];en[e][t+d]+=state.values[s]
    for e in range(state.n):
        for t in range(1,state.h+1):st[e][t]+=st[e][t-1];en[e][t]+=en[e][t-1]
    return val,st,en

def prepare(state,op,q,iterations=12,bank_size=4):
    if iterations<1 or bank_size<1: raise ValueError('positive budgets')
    lam=[0]*state.m; seen={}; plans=[]
    for k in range(iterations):
        key=tuple(lam)
        if key not in seen:
            weights=tuple(v-l for v,l in zip(state.values,lam)); fg=[dp(oe,weights) for oe in op]
            u=sum(l*x for l,x in zip(lam,q))+sum(f[-1] for f,b,p in fg)
            rel=tuple((e,t,s,d) for e,(f,b,p) in enumerate(fg) for t,s,d in p)
            counts=[0]*state.m
            for e,t,s,d in rel:counts[s]+=1
            seen[key]=(u,fg,rel,counts,weights)
        u,fg,rel,counts,w=seen[key]
        # Integer projected subgradient heuristic; no convergence claim.
        for s in range(state.m):
            diff=counts[s]-q[s]
            step=max(1,state.values[s]//(2+k//3))
            if diff:lam[s]=min(state.values[s],max(0,lam[s]+(step if diff>0 else -step)))
    # Always include the trivial demand-value upper bound through lambda=v.
    key=state.values
    if key not in seen:
        w=(0,)*state.m;fg=[dp(oe,w) for oe in op]
        seen[key]=(sum(v*x for v,x in zip(state.values,q)),fg,(),[0]*state.m,w)
    bank=sorted(seen.values(),key=lambda z:z[0])[:bank_size]
    placements=[(e,t,s,d) for e,oe in enumerate(op) for t,items in enumerate(oe) for s,d in items if q[s]>0]
    for mode in (0,1):
        plans.append(feasible_plan(state,op,q,mode=mode,placements=placements))
        for u,fg,rel,c,w in bank:plans.append(feasible_plan(state,op,q,rel,mode,placements))
    # Keep top unique feasible plans (all may be reused; bounded bank).
    unique={tuple(sorted(p)) for p in plans}
    pp=sorted((prefixes(state,p,q) for p in unique),key=lambda z:z[0],reverse=True)
    return bank,pp[:max(2,bank_size)]

def bounds(state,a,prepared):
    bank,plans=prepared;e=a.employee;t=a.start;end=t+state.durations[a.service]
    lo=max(v-st[e][end]+en[e][t] for v,st,en in plans)
    hi=min(u-fg[e][0][-1]+fg[e][0][t]+fg[e][1][end] for u,fg,rel,c,w in bank)
    assert 0<=lo<=hi
    return lo,hi

class TooLarge(Exception):pass

def exact(state,q,state_cap=100_000):
    """Exact finite-demand DP; conservative state-count gate. Small instances only."""
    if state.n*(state.h+1)*prod(x+1 for x in q)>state_cap or state.n*(state.h+1)>400:
        raise TooLarge
    op=options(state)
    @lru_cache(None)
    def rec(e,t,left):
        if e==state.n:return 0
        if t==state.h:return rec(e+1,0,left)
        best=rec(e,t+1,left)
        for s,d in op[e][t]:
            if left[s]:
                z=list(left);z[s]-=1
                best=max(best,state.values[s]+rec(e,t+d,tuple(z)))
        return best
    return rec(0,0,tuple(q))

def solve(state,scenarios,candidates,iterations=12,bank_size=4,refine_budget=0,state_cap=100_000,epsilon=0,refine_iterations=6):
    """Return best lower-bound action, certificate, and bounds. Budget = candidate-scenario refinement calls (exact or heuristic)."""
    if not scenarios or any(len(s.demand)!=state.m or not isinstance(s.mass,int) or s.mass<=0 or any(not isinstance(q,int) or q<0 for q in s.demand) for s in scenarios):raise ValueError('scenarios')
    if refine_budget<0 or epsilon<0 or refine_iterations<1:raise ValueError('negative budget/tolerance')
    if not candidates:return {'action':None,'status':'no_feasible_action'}
    op=options(state)
    for a in candidates:
        if not(0<=a.employee<state.n and 0<=a.start<state.h and 0<=a.service<state.m and isinstance(a.penalty,int) and a.penalty>=0 and any(s==a.service for s,d in op[a.employee][a.start])):raise ValueError('invalid action')
    if len({(a.employee,a.start,a.service) for a in candidates})!=len(candidates):raise ValueError('duplicate candidates')
    if len({a.service for a in candidates})!=1:raise ValueError('one current request/service per decision')
    mass=sum(s.mass for s in scenarios); prep=[prepare(state,op,s.demand,iterations,bank_size) for s in scenarios]
    intervals=[[list(bounds(state,a,p)) for p in prep] for a in candidates]
    def agg(i):
        return tuple(sum(s.mass*intervals[i][k][j] for k,s in enumerate(scenarios))-mass*candidates[i].penalty for j in (0,1))
    scores=[agg(i) for i in range(len(candidates))]; tried=set(); calls=0; exact_calls=0; heuristic_calls=0
    def incumbent():return max(range(len(scores)),key=lambda i:(scores[i][0],-scores[i][1],-i))
    while calls<refine_budget:
        best=incumbent(); low=scores[best][0]
        if max((u for i,(l,u) in enumerate(scores) if i!=best),default=low)-low<=epsilon*mass:break
        # Highest potential challenger or incumbent; refine largest weighted scenario gap.
        choices=[(scores[i][1],sc.mass*(intervals[i][k][1]-intervals[i][k][0]),-i,-k,i,k)
                 for i,(l,u) in enumerate(scores) if u>low
                 for k,sc in enumerate(scenarios) if intervals[i][k][0]<intervals[i][k][1] and (i,k) not in tried]
        if not choices:break
        *_,i,k=max(choices);tried.add((i,k))
        after=block(state,candidates[i]); q=scenarios[k].demand
        lo,hi=intervals[i][k]
        try:
            z=exact(after,q,state_cap);assert lo<=z<=hi
            lo=hi=z;exact_calls+=1
        except TooLarge:
            bank,plans=prepare(after,options(after),q,refine_iterations,bank_size)
            lo=max(lo,max(v for v,st,en in plans));hi=min(hi,min(u for u,fg,rel,c,w in bank))
            heuristic_calls+=1
        assert lo<=hi
        calls+=1;intervals[i][k]=[lo,hi];scores[i]=agg(i)
    best=incumbent(); l,u=scores[best]; maxu=max(z[1] for z in scores)
    regret=max(0,max((z[1] for i,z in enumerate(scores) if i!=best),default=l)-l)
    # Ties allowed. For chosen action itself regret is identically zero.
    return {'action':candidates[best],'index':best,'status':'certified' if regret==0 else 'epsilon_certified' if regret<=epsilon*mass else 'bounded',
            'gap_numerator':regret,'mass':mass,'bounds_numerators':scores,'refinement_calls':calls,'exact_calls':exact_calls,'heuristic_calls':heuristic_calls,
            'pruned':sum(i!=best and z[1]<=l for i,z in enumerate(scores)),'max_upper_numerator':maxu}

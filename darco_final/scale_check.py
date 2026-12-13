from window import *
from run import actions,write
import time,statistics

def main():
 rng=np.random.default_rng(6172026); rows=[]
 for n,h in [(10,48),(40,96),(100,144)]:
  for repeat in (False,True):
   for i in range(4):
    m=9; cl=[]
    for s in range(m):
     d=int(rng.integers(1,9)); lo=0 if s%3==0 else int(rng.integers(0,h//2));hi=h-d if s%3==0 else int(rng.integers(max(lo,h//2),h-d+1)); es=tuple(e for e in range(n) if s==0 or (e%3!=s%3 if repeat else rng.random()<.75));cl.append(Class(d,1,lo,hi,es))
    f=np.ones((n,h),int)
    for e in range(n):
     f[e,h//2-2:h//2+2]=0
     if not repeat:
      for t in rng.integers(0,h,4): f[e,t:min(t+int(rng.integers(1,5)),h)]=0
    st=state_for(f,cl);op=options(st,cl);ac=actions(st,op,0,h//3);sc=[tuple(map(int,rng.poisson(2,m)))];gg,idx=gaps(st,op);gs=group_actions(st,op,ac,idx)
    for mode in (False,True,'auto'):
     times=[]
     for j in range(2):
      ts=time.perf_counter();out=solve(st,op,ac,sc,iterations=3,budget=0,compress=mode);times.append((time.perf_counter()-ts)*1000)
     rows.append(dict(n=n,h=h,repeat=repeat,case=i,mode=str(mode),used=out['compressed'],actions=len(ac),groups=len(gs),ms=statistics.median(times),bound=out['gap']))
    print(n,repeat,i,flush=True)
 write('scale_check.csv',rows)
if __name__=='__main__':main()

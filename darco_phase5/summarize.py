import pandas as pd,numpy as np,json
from pathlib import Path
root=Path(__file__).parent
v=pd.read_csv(root/'validation.csv');a=pd.read_csv(root/'online.csv');b=pd.read_csv(root/'benchmark.csv')
assert len(a)==a.seed.nunique()*2*7
out={'validation':{'cases':len(v),'actions':int(v.actions.sum()),'groups':int(v.groups.sum()),'scenario_milps':int(v.checks.sum()),'certified':int(v.certified.sum()),'initial_certified':int(v.initial_certified.sum()),'uncompressed_certified':int(v.uncompressed_certified.sum()),'refinements':int(v.calls.sum()),'uncompressed_refinements':int(v.uncompressed_calls.sum()),'mean_gap':float(v.bound.mean()),'mean_regret':float(v.regret.mean()),'median_paired_speedup':float(np.median(v.milp_ms/v.darco_ms)),'median_ms':v[['milp_ms','darco_ms','initial_ms']].median().to_dict()},'online':{},'benchmark':[]}
for miss,g in a.groupby('miss'):
 p=g.pivot(index='seed',columns='policy',values='accepted');den=g[g.policy=='darco'].set_index('seed').loc[p.index,'requests'].to_numpy();rng=np.random.default_rng(921);idx=rng.integers(0,len(p),(5000,len(p)));r={}
 for pol,x in g.groupby('policy'):
  d=(p[pol]-p.window_gap).to_numpy();r[pol]={'requests':int(x.requests.sum()),'accepted':int(x.accepted.sum()),'acceptance_pct':100*x.accepted.sum()/x.requests.sum(),'utilization_pct':100*x.occupied.sum()/x.capacity.sum(),'mean_episode_latency_ms':x.mean_ms.mean(),'delta_vs_window_gap_pp':100*d.sum()/den.sum(),'ci95_pp':np.quantile(100*d[idx].sum(1)/den[idx].sum(1),[.025,.975]).tolist()}
 out['online'][str(miss)]=r
for (n,comp,cache),g in b.groupby(['n','compress','cache']):out['benchmark'].append({'employees':int(n),'compress':bool(comp),'cache':bool(cache),'actions':int(g.actions.iloc[0]),'groups':int(g.groups.iloc[0]),'median_ms':float(g.ms.median()),'cases':len(g)})
(root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')

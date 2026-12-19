import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

KS = [5,10,15,20,25,30,40,50,60,70,80,90,100,110,120,130,140,160,180,200,220,260,300]
SEEDS = list(range(19,24))
METRICS = ['MAE','RMSE','NPP']

def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); result=np.empty(len(p)); result[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p))))); return result

def analyze(df):
    keys=['dataset','method','seed']
    if df.duplicated(keys).any(): raise ValueError('Duplicate dataset/method/seed/k rows')
    expected=set(SEEDS)
    rows=[]
    for dataset,g in df.groupby('dataset'):
        means={}
        for method,h in g.groupby('method'):
            if set(h.seed)!=expected: raise ValueError(f'Incomplete or unexpected grid: {dataset}/{method}')
            if not np.isfinite(h[METRICS].to_numpy(float)).all(): raise ValueError(f'Nonfinite metric: {dataset}/{method}')
            means[method]=h.groupby('seed')[METRICS].mean().reindex(SEEDS)
        if 'alpha-SGCF' not in means: raise ValueError(f'Missing alpha-SGCF: {dataset}')
        for method,b in means.items():
            if method=='alpha-SGCF': continue
            for metric in METRICS:
                x=means['alpha-SGCF'][metric].to_numpy(); y=b[metric].to_numpy(); d=x-y if metric=='NPP' else y-x
                avg=float(d.mean()); sd=float(d.std(ddof=1)); margin=stats.t.ppf(.975,4)*sd/np.sqrt(5)
                if sd==0:
                    t,p=(0.,1.) if avg==0 else (np.nan,np.nan)
                else:
                    t=avg/(sd/np.sqrt(5)); p=2*stats.t.sf(abs(t),4)
                rows.append(dict(dataset=dataset,baseline=method,metric=metric,n=5,proposed_mean=x.mean(),proposed_std=x.std(ddof=1),baseline_mean=y.mean(),baseline_std=y.std(ddof=1),mean_difference=avg,CI_lower=avg-margin,CI_upper=avg+margin,t_statistic=t,p_value=p,status='zero_variance' if sd==0 else 'ok'))
    if not rows: raise ValueError('No baseline comparisons')
    r=pd.DataFrame(rows); r['adjusted_p']=np.nan
    # One conservative family: all dataset/baseline/metric comparisons; undefined tests count as p=1 for adjustment.
    valid=r.p_value.notna(); adjusted=holm(r.p_value.fillna(1)); r.loc[valid,'adjusted_p']=adjusted[valid.to_numpy()]
    r['significant_improvement']=(r.adjusted_p<.05)&(r.mean_difference>0)
    r['significant_degradation']=(r.adjusted_p<.05)&(r.mean_difference<0)
    return r

def main():
    p=argparse.ArgumentParser(); p.add_argument('directory',type=Path); args=p.parse_args()
    files=[args.directory/'test.csv']
    if not files: raise ValueError('No experiment CSV files')
    df=pd.read_csv(files[0])
    if df.groupby(['dataset','seed']).partition.nunique().gt(1).any(): raise ValueError('Mismatched partitions')
    result=analyze(df); result.to_csv(args.directory/'statistical_tests.csv',index=False)
    df.groupby(['dataset','method','seed'])[METRICS].mean().reset_index().to_csv(args.directory/'seed_means.csv',index=False)
    print(result.to_string(index=False)); print('Saved:',args.directory/'statistical_tests.csv')
if __name__=='__main__': main()

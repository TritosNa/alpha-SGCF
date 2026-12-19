import argparse
from pathlib import Path
import pandas as pd

def main(kind):
    p=argparse.ArgumentParser(); p.add_argument('directory',type=Path); args=p.parse_args(); out=args.directory
    df=pd.read_csv(out/'validation.csv'); selected=pd.read_json(out/'selected.json'); keys=['dataset','method','seed']; selected=selected[keys+['alpha','delta','k']].rename(columns={x:'chosen_'+x for x in ['alpha','delta','k']}); df=df.merge(selected,on=keys,validate='many_to_one')
    if kind=='alpha':
        df=df[(df.method=='alpha-SGCF')&(df.delta==df.chosen_delta)&(df.k==df.chosen_k)]; param='alpha'
    elif kind=='delta':
        df=df[(df.method=='alpha-SGCF')&(df.alpha==df.chosen_alpha)&(df.k==df.chosen_k)]; param='delta'
    else:
        df=df[(df.alpha==df.chosen_alpha)&(df.delta==df.chosen_delta)&(df.k==df.chosen_k)]; cols=[c for c in df if c.startswith('NPP_')]; df=df.melt(id_vars=keys,value_vars=cols,var_name='tau',value_name='NPP'); df['tau']=df.tau.str.removeprefix('NPP_').astype(float); param='tau'
    metrics=['NPP'] if kind=='npp' else ['MAE','RMSE','NPP']; df.to_csv(out/f'{kind}_sensitivity_raw.csv',index=False); df.groupby(['dataset','method',param])[metrics].agg(['mean','std','count']).to_csv(out/f'{kind}_sensitivity.csv')

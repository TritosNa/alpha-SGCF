"""Shared validation-only tuning and locked final evaluation."""

import argparse
import importlib
import json
import os
import sys
import time
import random
import hashlib

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

# ==================== 路径设置 ====================

ROOT = Path(__file__).resolve().parent.parent

os.chdir(ROOT)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'Sims'))

# ==================== 项目模块导入 ====================

from cdsds import (
    create_three_way,
    nppCalc,
    create_testusers,
    Dataset,
    Reader,
    precision_recall_at_k
)
DATASETS=['filmtrust','ml-100k','ml-1m','yahoo']
METHODS=['alpha-SGCF','WCF','BCF','NHSM','NHSMKL','CPCC','PIP','EGJSM','EPIP','MPIP','RJaccard','RJMSD']
SEEDS=list(range(19,24))
KS=[5,10,15,20,25,30,40,50,60,70,80,90,100,110,120,130,140,160,180,200,220,260,300]
ALPHAS=[-5,-3,-1,.5,2,3,5,7,9]
DELTAS=[.1,.3,.5,.7,.9]
TAUS=[.025,.05,.075,.1,.125]
METRICS = [
    'MAE', 'RMSE', 'NPP',
    'Precision', 'Recall', 'F1',
    'Coverage',
    'fit_seconds',
    'predict_seconds',
    'total_seconds'
]

TOP_N = 10

def write_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(path)

def partition(out,d,seed,stage):
    folder=out/'partitions'/d/str(seed); folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'manifest.json'
    if not marker.exists():
        if stage!='tune': raise ValueError('Missing saved partition')
        train,val,test=create_three_way(seed,d)
        rows=[(train.to_raw_uid(u),train.to_raw_iid(i),r) for u,i,r in train.all_ratings()]
        for name, data in [('train',rows),('validation',val),('test',test)]:
            write_json(folder/(name+'.json'), [[str(u),str(i),float(r)] for u,i,r in data])
        write_json(marker,{'scale':list(train.rating_scale),'counts':[len(rows),len(val),len(test)]})
    meta=json.loads(marker.read_text()); names=['train','validation' if stage=='tune' else 'test']
    raw,held=[json.loads((folder/(n+'.json')).read_text()) for n in names]
    train=Dataset.load_from_df(pd.DataFrame(raw,columns=['u','i','r']),Reader(rating_scale=tuple(meta['scale']))).build_full_trainset()
    return train,held,hashlib.sha256(marker.read_bytes()+(folder/'train.json').read_bytes()+(folder/'test.json').read_bytes()+(folder/'validation.json').read_bytes()).hexdigest()

def model(method,alpha,delta,cache):
    opts=dict(sim_options={'name':'cosine','user_based':True,'min_support':0},verbose=False)
    if method=='alpha-SGCF':
        from AlphaDivergence import AlphaDivergenceSimilarity
        return AlphaDivergenceSimilarity(2,1,alpha=alpha,penalty=delta,epsilon=1e-6,item_cache=cache,**opts)
    return getattr(importlib.import_module('PCC' if method=='CPCC' else method),method)(2,1,**opts)


def coverage_at_n(predictions, train, n=10):
    user_items = defaultdict(list)

    for uid, iid, true_r, est, details in predictions:
        user_items[uid].append((iid, est))

    recommended = set()

    for uid, items in user_items.items():
        items.sort(
            key=lambda x: (-x[1], str(x[0]))
        )

        for iid, _ in items[:n]:
            try:
                train.to_inner_iid(iid)
                recommended.add(iid)
            except ValueError:
                continue

    return (
        len(recommended) / train.n_items
        if train.n_items else 0.0
    )
    
def evaluate(train, held, method, alpha,
             delta, ks, cache, seed):

    random.seed(seed)
    np.random.seed(seed)

    start = time.perf_counter()

    algo = model(method, alpha, delta, cache)
    algo.testusers = create_testusers(train, held)
    algo.fit(train)

    fit_seconds = time.perf_counter() - start

    lo, hi = train.rating_scale

    # 保留原实验使用的相关物品阈值
    threshold = 4.0

    for k in ks:

        algo.k = int(k)

        # 1. 未截断预测及预测时间
        start = time.perf_counter()

        raw = [
            algo.predict(u, i, r, clip=False)
            for u, i, r in held
        ]

        predict_seconds = (
            time.perf_counter() - start
        )

        if not raw:
            raise ValueError("Empty predictions")

        if not np.isfinite(
            [p.est for p in raw]
        ).all():
            raise ValueError("Nonfinite predictions")

        # 2. 评分截断，不重复运行预测
        clipped = [
            p._replace(
                est=float(np.clip(p.est, lo, hi))
            )
            for p in raw
        ]

        # 3. MAE and RMSE
        errors = np.array([
            abs(p.est - p.r_ui)
            for p in clipped
        ])

        mae = float(errors.mean())
        rmse = float(
            np.sqrt(np.mean(errors ** 2))
        )

        # 4. NPP：使用未截断预测
        npp = nppCalc(raw, lo, hi, tau=0.05)

        # 5. Precision, Recall, F1
        precisions, recalls = precision_recall_at_k(
            clipped,
            k=TOP_N,
            threshold=threshold
        )

        pre = float(
            np.mean(list(precisions.values()))
        )

        rec = float(
            np.mean(list(recalls.values()))
        )

        f1 = (
            2 * pre * rec / (pre + rec)
            if pre + rec > 0 else 0.0
        )

        # 6. Coverage
        coverage = coverage_at_n(
            clipped, train, TOP_N
        )

        # 7. 保存评价指标及运行时间
        row = dict(
            k=int(k),
            MAE=mae,
            RMSE=rmse,
            NPP=npp,
            Precision=pre,
            Recall=rec,
            F1=f1,
            Coverage=coverage,
            fit_seconds=fit_seconds,
            predict_seconds=predict_seconds,
            total_seconds=(
                fit_seconds + predict_seconds
            )
        )

        # 8. NPP 阈值敏感性实验
        for tau in TAUS:
            row[f'NPP_{tau:g}'] = nppCalc(
                raw, lo, hi, tau
            )

        if not np.isfinite(
            list(row.values())
        ).all():
            raise ValueError("Nonfinite evaluation")

        yield row

METRIC_NAMES = dict(zip(METRICS, [
    'mae', 'rmse', 'npp', 'pre', 'rec', 'f1', 'coverage',
    'fit_time', 'predict_time', 'total_time'
]))
METRIC_NAMES.update(peak_memory_mib='peak_memory',
                    fit_peak_memory_mib='fit_peak_memory', throughput='throughput')
METRIC_NAMES.update({f'NPP_{tau:g}': f'npp_tau_{tau:g}' for tau in TAUS})


def list_lines(group, suffix='', label_suffix=''):
    lines = []
    for metric, name in METRIC_NAMES.items():
        col = metric + suffix
        if col in group:
            values = ', '.join(f'{v:.6f}' for v in group[col])
            lines.append(f'{name}{label_suffix} = [{values}]')
    return lines


def print_run(batch):
    group = pd.DataFrame(batch).sort_values('k')
    r = group.iloc[0]
    lines = ['', '=' * 70,
             f"Dataset: {r.dataset} | Method: {r.method} | Seed: {r.seed}",
             f"Alpha: {r.alpha} | Delta: {r.delta}",
             f"ks = {group['k'].astype(int).tolist()}"]
    lines += list_lines(group)
    print('\n'.join(lines + ['=' * 70]), flush=True)


def print_metric_lists(df, out, filename='result_lists.txt'):
    keys = ['dataset', 'method']
    if {'alpha', 'delta'}.issubset(df.columns):
        keys += ['alpha', 'delta']
    lines = []
    for key, group in df.groupby(keys, sort=False):
        group = group.sort_values('k')
        lines += ['=' * 70, 'Average results of repeated runs']
        lines += [f'{name}: {value}' for name, value in zip(keys, key)]
        lines += [f"ks = {group['k'].astype(int).tolist()}"]
        lines += list_lines(group, '_mean')
        lines += ['', 'Standard deviations:']
        lines += list_lines(group, '_std', '_std')
        lines += ['']
    text = '\n'.join(lines)
    print(text, flush=True)
    (Path(out) / filename).write_text(text, encoding='utf-8')


def summarize(path, out, cfg, stage):
    df = pd.read_csv(path)
    keys = ['dataset', 'method']
    if stage == 'tune':
        keys += ['alpha', 'delta']
    keys += ['k']
    metrics = [m for m in METRIC_NAMES if m in df.columns]
    expected = set(cfg['seeds'])
    for key, group in df.groupby(keys):
        if len(group) != len(expected) or set(group.seed) != expected:
            raise ValueError(f'Incomplete or duplicate runs: {key}')
    expected_groups = sum(
        len(cfg['alphas']) * len(cfg['deltas'])
        if stage == 'tune' and m == 'alpha-SGCF' else 1
        for m in cfg['methods']
    ) * len(cfg['datasets']) * len(cfg['ks'])
    grouped = df.groupby(keys)[metrics]
    if grouped.ngroups != expected_groups:
        raise ValueError('Missing experiment groups')
    prefix = 'validation' if stage == 'tune' else 'test'
    summary = grouped.agg(['mean', 'std'])
    summary.columns = [f'{m}_{stat}' for m, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out / f'{prefix}_summary.csv', index=False)
    grouped.mean().reset_index().to_csv(out / f'{prefix}_mean.csv', index=False)
    grouped.std().reset_index().to_csv(out / f'{prefix}_std.csv', index=False)
    print_metric_lists(summary, out, f'{prefix}_result_lists.txt')


def main(default_stage=None):
    p=argparse.ArgumentParser(); p.add_argument('--stage',choices=['tune','test'],default=default_stage or 'tune'); p.add_argument('--out',type=Path,default=ROOT/'validation_results'); p.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS); p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS); p.add_argument('--alphas',nargs='+',type=float,default=ALPHAS); p.add_argument('--deltas',nargs='+',type=float,default=DELTAS); p.add_argument('--ks',nargs='+',type=int,default=KS); args=p.parse_args(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    config=out/'protocol.json'; selected=out/'selected.json'
    if args.stage=='tune':
        if config.exists(): raise FileExistsError('Use a fresh output directory for tuning')
        if any(not np.isfinite(a) or a in (0,1) for a in args.alphas) or any(not 0<d<=1 for d in args.deltas) or any(k<1 for k in args.ks): raise ValueError('Invalid grid')
        for values in [args.alphas,args.deltas,args.ks,args.datasets,args.methods]:
            if len(values)!=len(set(values)): raise ValueError('Duplicate grid entries')
        cfg=dict(datasets=args.datasets,methods=args.methods,alphas=args.alphas,deltas=args.deltas,ks=args.ks,seeds=SEEDS,tau=.05,taus=TAUS,criterion='MAE',formula=2)
        write_json(config,cfg)
    else:
        cfg=json.loads(config.read_text()); choices=json.loads(selected.read_text())
        if (out/'test.csv').exists(): raise FileExistsError('Final test already started; do not retune')
    winners=[]; path=out/('validation.csv' if args.stage=='tune' else 'test.csv')
    for d in cfg['datasets']:
        for seed in cfg['seeds']:
            train,held,digest=partition(out,d,seed,args.stage)
            for method in cfg['methods']:
                if args.stage=='tune': combos=[(a,b,cfg['ks']) for a in cfg['alphas'] for b in cfg['deltas']] if method=='alpha-SGCF' else [(0,0,cfg['ks'])]
                else:
                    choice=next(x for x in choices if (x['dataset'],x['seed'],x['method'])==(d,seed,method))
                    if choice['partition']!=digest: raise ValueError('Partition changed')
                    combos=[(choice['alpha'],choice['delta'],cfg['ks'])]
                cache={}; rows=[]
                for a,b,ks in combos:
                    batch=[dict(dataset=d,seed=seed,method=method,alpha=a,delta=b,delta_low=b/2,partition=digest,**r) for r in evaluate(train,held,method,a,b,ks,cache,seed)]
                    
                    if args.stage=='test':
                        batch=[{k:v for k,v in r.items() if not k.startswith('NPP_')} for r in batch]
                    pd.DataFrame(batch).to_csv(path,mode='a',header=not path.exists(),index=False); rows.extend(batch)
                    print_run(batch)
                if args.stage=='tune': winners.append(min(rows,key=lambda r:(r['MAE'],r['k'],r['alpha'],r['delta'])))
    summarize(path, out, cfg, args.stage)
    if args.stage == 'tune':
        write_json(selected, winners)


if __name__ == '__main__':
    main()

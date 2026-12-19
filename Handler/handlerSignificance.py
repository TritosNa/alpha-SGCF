from protocol import main
if __name__=='__main__': main('test')
# import argparse
# import csv
# import importlib
# import os
# import sys
# from pathlib import Path
# from functools import partial
# from datetime import datetime
# import time

# ROOT = Path(__file__).resolve().parent.parent
# DATASETS = ['filmtrust', 'ml-100k', 'ml-1m', 'yahoo']
# ALPHAS = dict(zip(DATASETS, [9, 5, 2, -5])) ###################################################################3
# METHODS = ['alpha-SGCF', 'WCF', 'BCF', 'NHSM', 'NHSMKL', 'CPCC', 'PIP', 'EGJSM', 'EPIP', 'MPIP', 'RJaccard', 'RJMSD']
# K_LIST = [5,10,15,20,25,30,40,50,60,70,80,90,100,110,120,130,140,160,180,200,220,260,300]
# PENALTY, EPSILON = .5, 1e-6

# def get_model(name, dataset):
#     if name == 'alpha-SGCF':
#         from AlphaDivergence_delta import AlphaDivergenceSimilarity
#         return partial(AlphaDivergenceSimilarity, alpha=ALPHAS[dataset], penalty=PENALTY, epsilon=EPSILON)
#     module = 'PCC' if name == 'CPCC' else name
#     return getattr(importlib.import_module(module), name)

# def main():
#     p = argparse.ArgumentParser()
#     p.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
#     p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
#     p.add_argument('--out', type=Path, default=ROOT/'significance_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
#     args = p.parse_args()
#     out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
#     os.chdir(ROOT); sys.path[:0] = [str(ROOT/'Sims'), str(ROOT)]
#     from cdsds import CalMetric
#     for dataset in args.datasets:
#         for method in args.methods:
#             path = out/f'{dataset}__{method}.csv'
#             if path.exists():
#                 raise FileExistsError(f'{path}: use a new output directory or move existing file')
#             print(dataset, method, flush=True)
#             evaluator = CalMetric(); last = time.perf_counter()
#             with path.open('x', newline='') as f:
#                 w = csv.writer(f); w.writerow(['dataset','method','seed','k','MAE','RMSE','NPP','fold_seconds']); f.flush()
#                 def save_fold(i, tensor, nppnsp):
#                     nonlocal last
#                     elapsed = time.perf_counter()-last
#                     for j,k in enumerate(K_LIST):
#                         w.writerow([dataset,method,19+i,k,tensor['mae'][i,j],tensor['rmse'][i,j],nppnsp['npp'][i,j],elapsed])
#                     f.flush(); print(f'seed {19+i}: {elapsed:.2f}s', flush=True); last=time.perf_counter()
#                 evaluator.Curvecvcalculate(get_model(method,dataset), fold=5, neighbours=K_LIST, dataset=dataset, fold_callback=save_fold)
#     print('Saved:',out)
# if __name__ == '__main__': main()

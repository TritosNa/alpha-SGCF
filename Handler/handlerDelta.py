from sensitivity import main
if __name__=='__main__': main('delta')


# import os
# import sys
# import argparse
# from pathlib import Path
# from datetime import datetime
# from functools import partial
# import pandas as pd
# import numpy as np

# ROOT = Path(__file__).resolve().parent.parent
# os.chdir(ROOT)
# sys.path.insert(0, str(ROOT / 'Sims'))
# from cdsds import CalMetric
# from AlphaDivergence_delta import AlphaDivergenceSimilarity

# DATASET_ALPHA = {'filmtrust': -1, 'ml-100k': 5, 'yahoo': -3, 'ml-1m': 5}
# K_LIST = [5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 160, 180, 200, 220, 260, 300]
# PENALTIES = [0.1, 0.3, 0.5, 0.7, 0.9]
# METRICS = ['MAE', 'RMSE', 'NPP', 'NDCG', 'HR', 'Novelty']
# FOLD = 5

# def append_csv(path, rows):
#     pd.DataFrame(rows).to_csv(path, mode='a', header=not path.exists(), index=False)

# def save_summary(out):
#     curves = pd.read_csv(out / 'curves.csv')
#     keys = ['dataset', 'alpha', 'penalty', 'delta_low']
#     summary = curves.groupby(keys, as_index=False)[METRICS].mean()
#     summary.to_csv(out / 'summary.csv', index=False)
#     for filename, source in [('best_by_dataset.csv', summary), ('best_by_k.csv', curves)]:
#         winners = []
#         for dataset, group in source.groupby('dataset'):
#             for metric in METRICS:
#                 best = group[metric].min() if metric in ('MAE', 'RMSE') else group[metric].max()
#                 for _, row in group[group[metric] == best].iterrows():
#                     record = {key: row[key] for key in keys}
#                     if 'k' in row.index:
#                         record['k'] = int(row.k)
#                     winners.append(dict(**record, metric=metric, value=best))
#         pd.DataFrame(winners).to_csv(out / filename, index=False)

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--datasets', nargs='+', choices=list(DATASET_ALPHA), default=list(DATASET_ALPHA))
#     parser.add_argument('--deltas', nargs='+', type=float, default=PENALTIES)
#     args = parser.parse_args()
#     if any(not 0 < d <= 1 for d in args.deltas):
#         parser.error('deltas must be in (0, 1]')
#     if len(set(args.deltas)) != len(args.deltas) or len(set(args.datasets)) != len(args.datasets):
#         parser.error('duplicate datasets or deltas')
#     out = ROOT / 'delta_cv_results' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
#     out.mkdir(parents=True)
#     print('Results:', out, flush=True)
#     for dataset in args.datasets:
#         alpha = DATASET_ALPHA[dataset]
#         for penalty in args.deltas:
#             meta = dict(dataset=dataset, alpha=alpha, penalty=penalty, delta_low=penalty/2)
#             print('\nConfiguration:', meta, flush=True)
#             model = partial(AlphaDivergenceSimilarity, alpha=alpha, epsilon=1e-6, penalty=penalty)
#             def save_fold(i, tensor, nppnsp):
#                 arrays = {'MAE': tensor['mae'], 'RMSE': tensor['rmse'], 'NPP': nppnsp['npp'],
#                           'NDCG': tensor['ndcg'], 'HR': tensor['hr'], 'Novelty': tensor['novelty']}
#                 append_csv(out / 'raw.csv', [dict(**meta, fold=i+1, seed=19+i, k=k,
#                            **{m: float(arrays[m][i,j]) for m in METRICS}) for j,k in enumerate(K_LIST)])
#                 print('Saved fold', i+1, flush=True)
#             evaluator = CalMetric()
#             ndcg, hr, novelty, mae, rmse, npp = evaluator.Curvecvcalculate(
#                 model, fold=FOLD, neighbours=K_LIST, dataset=dataset, fold_callback=save_fold)
#             means = dict(MAE=mae, RMSE=rmse, NPP=npp, NDCG=ndcg, HR=hr, Novelty=novelty)
#             arrays = {m: evaluator.metricTensor[m.lower()] for m in METRICS if m != 'NPP'}
#             arrays['NPP'] = evaluator.nppnsp['npp']
#             append_csv(out / 'curves.csv', [dict(**meta, k=k, folds=FOLD,
#                        **{m: float(means[m][j]) for m in METRICS},
#                        **{m+'_std': float(np.std(arrays[m][:,j], ddof=1)) for m in METRICS})
#                        for j,k in enumerate(K_LIST)])
#             save_summary(out)
#             print('K =', K_LIST, flush=True)
#             for m in METRICS:
#                 print(m, '=', means[m].tolist(), flush=True)
#             del evaluator
#     print(pd.read_csv(out/'best_by_dataset.csv').to_string(index=False), flush=True)
#     print('Finished:', out, flush=True)

# if __name__ == '__main__':
#     main()

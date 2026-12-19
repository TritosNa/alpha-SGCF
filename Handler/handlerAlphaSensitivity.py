from sensitivity import main
if __name__=='__main__': main('alpha')

# import argparse
# import os
# import sys
# import time
# from pathlib import Path
# from datetime import datetime
# from functools import partial
# import numpy as np
# import pandas as pd

# # ===== 修改实验参数 =====
# DATASETS = ['filmtrust', 'ml-100k', 'ml-1m', 'yahoo']
# ALPHAS = [-5, -3, -1, 0.5, 2, 3, 5, 7, 9]
# PENALTY = 0.5  # delta_high; delta_low = PENALTY / 2
# EPSILON = 1e-6
# FOLD = 5
# K_LIST = [5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 160, 180, 200, 220, 260, 300]
# # ========================
# ROOT = Path(__file__).resolve().parent.parent
# os.chdir(ROOT)
# sys.path.insert(0, str(ROOT))
# sys.path.insert(0, str(ROOT / 'Sims'))
# from cdsds import CalMetric
# from AlphaDivergence_delta import AlphaDivergenceSimilarity

# METRICS = ['MAE', 'RMSE', 'NPP', 'NDCG', 'HR', 'Novelty']

# def append_csv(path, rows):
#     pd.DataFrame(rows).to_csv(path, mode='a', header=not path.exists(), index=False)

# def run_one(DATASET, ALPHA, out):
#     meta = dict(dataset=DATASET, alpha=ALPHA, delta_high=PENALTY, delta_low=PENALTY/2, epsilon=EPSILON)
#     print('Configuration:', meta, flush=True)
#     print('Results:', out, flush=True)
#     model = partial(AlphaDivergenceSimilarity, alpha=ALPHA, epsilon=EPSILON, penalty=PENALTY)
#     evaluator = CalMetric()
#     fold_times = []
#     start = last = time.perf_counter()

#     def save_fold(i, tensor, nppnsp):
#         nonlocal last
#         elapsed = time.perf_counter() - last
#         fold_times.append(elapsed)
#         arrays = {m: tensor[m.lower()] for m in METRICS if m != 'NPP'}
#         arrays['NPP'] = nppnsp['npp']
#         append_csv(out / 'raw.csv', [dict(**meta, fold=i+1, seed=19+i, k=k,
#                    **{m: float(arrays[m][i,j]) for m in METRICS}) for j,k in enumerate(K_LIST)])
#         append_csv(out / 'fold_times.csv', [dict(**meta, fold=i+1, seed=19+i, seconds=elapsed)])
#         print(f'Fold {i+1}/{FOLD}, seed={19+i}, elapsed={elapsed:.2f} s', flush=True)
#         last = time.perf_counter()

#     ndcg, hr, novelty, mae, rmse, npp = evaluator.Curvecvcalculate(
#         model, fold=FOLD, neighbours=K_LIST, dataset=DATASET, fold_callback=save_fold)
#     total = time.perf_counter() - start
#     means = dict(MAE=mae, RMSE=rmse, NPP=npp, NDCG=ndcg, HR=hr, Novelty=novelty)
#     arrays = {m: evaluator.metricTensor[m.lower()] for m in METRICS if m != 'NPP'}
#     arrays['NPP'] = evaluator.nppnsp['npp']
#     append_csv(out / 'curves.csv', [dict(**meta, k=k, folds=FOLD,
#                   **{m: float(means[m][j]) for m in METRICS},
#                   **{m+'_std': float(np.std(arrays[m][:,j], ddof=1)) for m in METRICS})
#                   for j,k in enumerate(K_LIST)])
#     append_csv(out / 'summary.csv', [dict(**meta, folds=FOLD, total_seconds=total,
#                   mean_fold_seconds=float(np.mean(fold_times)), std_fold_seconds=float(np.std(fold_times, ddof=1)),
#                   **{m: float(np.mean(means[m])) for m in METRICS})])
#     print('K =', K_LIST, flush=True)
#     for m in METRICS:
#         print(m, '=', means[m].tolist(), flush=True)
#         print(m+'_std', '=', np.std(arrays[m], axis=0, ddof=1).tolist(), flush=True)
#     print('Fold times (s) =', fold_times, flush=True)
#     print(f'Mean fold time: {np.mean(fold_times):.2f} s', flush=True)
#     print(f'Total CV time: {total:.2f} s ({total/60:.2f} min)', flush=True)
#     print('Saved:', out, flush=True)

# def save_best(out):
#     summary = pd.read_csv(out / 'summary.csv')
#     curves = pd.read_csv(out / 'curves.csv')
#     for filename, source, keys in [
#         ('best_by_dataset.csv', summary, ['dataset']),
#         ('best_by_k.csv', curves, ['dataset', 'k'])]:
#         rows = []
#         for _, group in source.groupby(keys):
#             for metric in ['MAE', 'RMSE', 'NPP']:
#                 best = group[metric].max() if metric == 'NPP' else group[metric].min()
#                 for _, row in group[group[metric] == best].iterrows():
#                     record = {k: row[k] for k in keys + ['alpha']}
#                     rows.append(dict(**record, metric=metric, value=best))
#         pd.DataFrame(rows).to_csv(out / filename, index=False)


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--datasets', nargs='+', choices=['filmtrust','ml-100k','ml-1m','yahoo'], default=DATASETS)
#     parser.add_argument('--alphas', nargs='+', type=float, default=ALPHAS)
#     args = parser.parse_args()
#     if any(not np.isfinite(a) or a in (0, 1) for a in args.alphas):
#         parser.error('alpha must be finite and different from 0 and 1')
#     if len(set(args.alphas)) != len(args.alphas) or len(set(args.datasets)) != len(args.datasets):
#         parser.error('duplicate datasets or alphas')
#     out = ROOT / 'alpha_sensitivity_cv_results' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
#     out.mkdir(parents=True)
#     start = time.perf_counter()
#     for dataset in args.datasets:
#         for alpha in args.alphas:
#             run_one(dataset, alpha, out)
#             save_best(out)
#     total = time.perf_counter() - start
#     print(pd.read_csv(out / 'best_by_dataset.csv').to_string(index=False), flush=True)
#     print(f'Total experiment time: {total:.2f} s ({total/3600:.2f} h)', flush=True)
#     pd.DataFrame([{'total_seconds': total}]).to_csv(out / 'total_time.csv', index=False)


# if __name__ == '__main__':
#     main()

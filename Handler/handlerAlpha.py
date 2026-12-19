from protocol import main
if __name__=='__main__': main('tune')



# import os
# import sys
# import time
# from pathlib import Path
# from datetime import datetime
# from functools import partial
# import numpy as np
# import pandas as pd

# # ===== 修改实验参数 =====
# # DATASET = 'filmtrust' #9
# # DATASET = 'ml-100k'  # 5
# # DATASET = 'ml-1m,' # 2
# DATASET = 'yahoo' #-5
# ALPHA = -5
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

# def main():
#     if DATASET not in ('filmtrust', 'ml-100k', 'ml-1m', 'yahoo'):
#         raise ValueError('Invalid DATASET')
#     if not np.isfinite(ALPHA) or ALPHA in (0, 1):
#         raise ValueError('ALPHA must be finite and different from 0 and 1')
#     out = ROOT / 'alpha_cv_results' / f'{DATASET}_alpha_{ALPHA}_{datetime.now():%Y%m%d_%H%M%S_%f}'
#     out.mkdir(parents=True)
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
#     pd.DataFrame([dict(**meta, k=k, folds=FOLD,
#                   **{m: float(means[m][j]) for m in METRICS},
#                   **{m+'_std': float(np.std(arrays[m][:,j], ddof=1)) for m in METRICS})
#                   for j,k in enumerate(K_LIST)]).to_csv(out / 'curves.csv', index=False)
#     pd.DataFrame([dict(**meta, folds=FOLD, total_seconds=total,
#                   mean_fold_seconds=float(np.mean(fold_times)), std_fold_seconds=float(np.std(fold_times, ddof=1)),
#                   **{m: float(np.mean(means[m])) for m in METRICS})]).to_csv(out / 'summary.csv', index=False)
#     print('K =', K_LIST, flush=True)
#     for m in METRICS:
#         print(m, '=', means[m].tolist(), flush=True)
#         print(m+'_std', '=', np.std(arrays[m], axis=0, ddof=1).tolist(), flush=True)
#     print('Fold times (s) =', fold_times, flush=True)
#     print(f'Mean fold time: {np.mean(fold_times):.2f} s', flush=True)
#     print(f'Total CV time: {total:.2f} s ({total/60:.2f} min)', flush=True)
#     print('Saved:', out, flush=True)

# if __name__ == '__main__':
#     main()

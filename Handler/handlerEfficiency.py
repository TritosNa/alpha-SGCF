
import argparse
import json
import os
import sys
import subprocess
import platform
from pathlib import Path

import pandas as pd
import numpy as np
from protocol import print_metric_lists

ROOT = Path(__file__).resolve().parent.parent

WORKER = (
    ROOT / 'Handler' / 'efficiency_worker.py'
)

METRICS = [
    'fit_seconds',
    'predict_seconds',
    'total_seconds',
    'fit_peak_memory_mib',
    'peak_memory_mib',
    'throughput'
]


def valid_result(path, dataset, method, seed, ks):

    if not path.exists():
        return False

    try:
        df = pd.read_csv(path)

        return (
            len(df) == len(ks)
            and df['k'].is_unique
            and set(df['k']) == set(ks)
            and (df['dataset'] == dataset).all()
            and (df['method'] == method).all()
            and (df['seed'] == seed).all()
            and np.isfinite(
                df[METRICS].to_numpy(dtype=float)
            ).all()
        )

    except Exception:
        return False


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--out',
        type=Path,
        default=ROOT / 'validation_results'
    )

    parser.add_argument(
        '--datasets',
        nargs='+',
        default=None
    )

    parser.add_argument(
        '--methods',
        nargs='+',
        default=None
    )

    parser.add_argument(
        '--force',
        action='store_true',
        help='Repeat completed experiments'
    )

    args = parser.parse_args()

    out = args.out.resolve()

    # ==========================================
    # 1. Load experimental configuration
    # ==========================================

    config_path = out / 'protocol.json'
    selected_path = out / 'selected.json'

    if not config_path.exists():
        raise FileNotFoundError(config_path)

    if not selected_path.exists():
        raise FileNotFoundError(
            'selected.json is missing. '
            'Run handlerValidation.py first.'
        )

    cfg = json.loads(config_path.read_text())

    datasets = (
        args.datasets
        if args.datasets is not None
        else cfg['datasets']
    )

    methods = (
        args.methods
        if args.methods is not None
        else cfg['methods']
    )

    seeds = cfg['seeds']
    ks = cfg['ks']

    if not set(datasets).issubset(cfg['datasets']):
        raise ValueError('Unknown dataset.')

    if not set(methods).issubset(cfg['methods']):
        raise ValueError('Unknown method.')

    # ==========================================
    # 2. Create output directories
    # ==========================================

    efficiency_dir = out / 'efficiency'
    raw_dir = efficiency_dir / 'raw'
    log_dir = efficiency_dir / 'logs'

    raw_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================
    # 3. Fix computational environment
    # ==========================================

    env = os.environ.copy()

    env['OMP_NUM_THREADS'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '1'
    env['MKL_NUM_THREADS'] = '1'
    env['NUMEXPR_NUM_THREADS'] = '1'
    env['VECLIB_MAXIMUM_THREADS'] = '1'
    env['BLIS_NUM_THREADS'] = '1'
    env['PYTHONHASHSEED'] = '0'

    environment = dict(
        platform=platform.platform(),
        processor=platform.processor(),
        logical_cpu_count=os.cpu_count(),
        python_version=sys.version,
        numpy_version=np.__version__,
        pandas_version=pd.__version__,
        threads=1,
        seeds=seeds,
        ks=ks,
        memory_measurement='Peak RSS in MiB',
        timing_measurement='time.perf_counter',
        cache_policy='Fresh cache per process'
    )

    (efficiency_dir / 'environment.json').write_text(
        json.dumps(environment, indent=2)
    )

    # ==========================================
    # 4. Run independent processes
    # ==========================================

    total_jobs = (
        len(datasets)
        * len(methods)
        * len(seeds)
    )

    job = 0
    result_files = []

    for dataset in datasets:

        for method in methods:

            for seed in seeds:

                job += 1

                name = (
                    f'{dataset}_{method}_seed{seed}'
                )

                result_path = raw_dir / f'{name}.csv'
                log_path = log_dir / f'{name}.log'

                result_files.append(result_path)

                print(
                    f'\n[{job}/{total_jobs}] '
                    f'{dataset} | {method} | '
                    f'Seed={seed}',
                    flush=True
                )

                if (
                    not args.force
                    and valid_result(
                        result_path,
                        dataset,
                        method,
                        seed,
                        ks
                    )
                ):
                    print(
                        'Completed. Skipping.',
                        flush=True
                    )
                    continue

                # Each experiment starts a fresh process.
                cmd = [
                    sys.executable,
                    '-u',
                    str(WORKER),

                    '--out', str(out),
                    '--dataset', dataset,
                    '--method', method,
                    '--seed', str(seed),
                    '--result', str(result_path)
                ]

                with open(
                    log_path, 'w', encoding='utf-8'
                ) as log_file:

                    process = subprocess.Popen(
                        cmd,
                        cwd=str(ROOT),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1
                    )

                    for line in process.stdout:

                        print(
                            line,
                            end='',
                            flush=True
                        )

                        log_file.write(line)
                        log_file.flush()

                    return_code = process.wait()

                if return_code != 0:
                    raise RuntimeError(
                        f'Experiment failed: {name}. '
                        f'Check {log_path}'
                    )

                if not valid_result(
                    result_path,
                    dataset,
                    method,
                    seed,
                    ks
                ):
                    raise ValueError(
                        f'Invalid result: {result_path}'
                    )

    # ==========================================
    # 5. Merge raw results
    # ==========================================

    df = pd.concat(
        [
            pd.read_csv(path)
            for path in result_files
        ],
        ignore_index=True
    )

    df = df.sort_values(
        ['dataset', 'method', 'k', 'seed']
    )

    df.to_csv(
        efficiency_dir / 'efficiency.csv',
        index=False
    )

    # ==========================================
    # 6. Check repeated runs
    # ==========================================

    group_cols = [
        'dataset',
        'method',
        'k'
    ]

    counts = df.groupby(group_cols)['seed'].agg(
        ['size', 'nunique']
    )

    if not (
        (counts['size'] == len(seeds))
        & (counts['nunique'] == len(seeds))
    ).all():

        raise ValueError(
            'Incomplete or duplicated repeated runs.'
        )

    # ==========================================
    # 7. Calculate mean and standard deviation
    # ==========================================

    grouped = df.groupby(group_cols)[METRICS]

    summary = grouped.agg(['mean', 'std'])

    summary.columns = [
        f'{metric}_{stat}'
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary.to_csv(
        efficiency_dir / 'efficiency_summary.csv',
        index=False,
        float_format='%.10g'
    )

    grouped.mean().reset_index().to_csv(
        efficiency_dir / 'efficiency_mean.csv',
        index=False,
        float_format='%.10g'
    )

    grouped.std().reset_index().to_csv(
        efficiency_dir / 'efficiency_std.csv',
        index=False,
        float_format='%.10g'
    )

    print('\n' + '=' * 80)
    print('Efficiency experiments completed.')
    print('=' * 80)

    print_metric_lists(summary,efficiency_dir,filename='efficiency_result_lists.txt')

    print(
        '\nResults saved to:',
        efficiency_dir
    )


if __name__ == '__main__':
    main()

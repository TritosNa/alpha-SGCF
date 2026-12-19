
import argparse
import json
import random
import resource
import time
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from protocol import (
    partition,
    model,
    create_testusers
)


def peak_memory_mib():
    """
    Return peak resident set size in MiB.

    Linux: ru_maxrss is measured in KiB.
    macOS: ru_maxrss is measured in bytes.
    """
    rss = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss

    if platform.system() == 'Darwin':
        return rss / (1024 ** 2)

    return rss / 1024


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--out', type=Path, required=True
    )
    parser.add_argument(
        '--dataset', type=str, required=True
    )
    parser.add_argument(
        '--method', type=str, required=True
    )
    parser.add_argument(
        '--seed', type=int, required=True
    )
    parser.add_argument(
        '--result', type=Path, required=True
    )

    args = parser.parse_args()

    out = args.out.resolve()

    dataset = args.dataset
    method = args.method
    seed = args.seed

    random.seed(seed)
    np.random.seed(seed)

    # ==========================================
    # 1. Load locked experimental configuration
    # ==========================================

    cfg = json.loads(
        (out / 'protocol.json').read_text()
    )

    choices = json.loads(
        (out / 'selected.json').read_text()
    )

    choice = next(
        x for x in choices
        if (
            x['dataset'],
            x['seed'],
            x['method']
        ) == (
            dataset,
            seed,
            method
        )
    )

    alpha = choice['alpha']
    delta = choice['delta']

    ks = cfg['ks']

    # ==========================================
    # 2. Load fixed training and test partitions
    # ==========================================

    train, held, digest = partition(
        out, dataset, seed, 'test'
    )

    if digest != choice['partition']:
        raise ValueError(
            'The saved partition has changed.'
        )

    if not held:
        raise ValueError('Empty test set.')

    # ==========================================
    # 3. Record initial memory
    # ==========================================

    initial_peak_mib = peak_memory_mib()

    # ==========================================
    # 4. Fit model with a fresh cache
    # ==========================================

    cache = {}

    start = time.perf_counter()

    algo = model(
        method,
        alpha,
        delta,
        cache
    )

    algo.testusers = create_testusers(
        train, held
    )

    algo.fit(train)

    fit_seconds = time.perf_counter() - start

    fit_peak_memory_mib = peak_memory_mib()

    rows = []

    # ==========================================
    # 5. Evaluate different neighbourhood sizes
    # ==========================================

    for k in ks:

        algo.k = int(k)

        start = time.perf_counter()

        predictions = [
            algo.predict(
                u, i, r, clip=False
            )
            for u, i, r in held
        ]

        predict_seconds = (
            time.perf_counter() - start
        )

        current_peak_mib = peak_memory_mib()

        total_seconds = (
            fit_seconds + predict_seconds
        )

        if not np.isfinite(
            [p.est for p in predictions]
        ).all():
            raise ValueError(
                'Nonfinite predictions.'
            )

        row = dict(
            dataset=dataset,
            method=method,
            seed=seed,
            k=int(k),
            alpha=alpha,
            delta=delta,
            partition=digest,

            n_users=train.n_users,
            n_items=train.n_items,
            n_ratings=train.n_ratings,
            n_predictions=len(predictions),

            fit_seconds=fit_seconds,
            predict_seconds=predict_seconds,
            total_seconds=total_seconds,

            initial_peak_mib=initial_peak_mib,
            fit_peak_memory_mib=fit_peak_memory_mib,
            peak_memory_mib=current_peak_mib,

            throughput=(
                len(predictions) / predict_seconds
                if predict_seconds > 0
                else 0.0
            )
        )

        rows.append(row)

        print(
            f'Dataset={dataset} | '
            f'Method={method} | '
            f'Seed={seed} | K={k}\n'
            f'Fit={fit_seconds:.6f}s | '
            f'Predict={predict_seconds:.6f}s | '
            f'Total={total_seconds:.6f}s\n'
            f'Peak RSS={current_peak_mib:.3f} MiB',
            flush=True
        )

        print('-' * 80, flush=True)

        del predictions

    # ==========================================
    # 6. Save independent experimental results
    # ==========================================

    args.result.parent.mkdir(
        parents=True, exist_ok=True
    )

    tmp = args.result.with_suffix('.tmp')

    pd.DataFrame(rows).to_csv(
        tmp,
        index=False,
        float_format='%.10g'
    )

    tmp.replace(args.result)

    print(
        f'Results saved to: {args.result}',
        flush=True
    )


if __name__ == '__main__':
    main()

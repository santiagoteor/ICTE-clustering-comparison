import argparse
import os
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.preprocessing import StandardScaler

from code.metrics import compute_metrics
from code.algorithms_adapters import run_algorithm, DEFAULTS

ALGOS = list(DEFAULTS.keys())

def load_dataset(path, target=None):
    df = pd.read_csv(path)
    if target and target in df.columns:
        df = df.drop(columns=[target])
    X = df.select_dtypes(include=[np.number]).to_numpy()
    return X, df

def main():
    p = argparse.ArgumentParser(description="Run multiple clustering algorithms and export metrics.")
    p.add_argument("--data", required=True, help="Path to CSV dataset")
    p.add_argument("--target", default=None, help="Optional target/label column to drop")
    p.add_argument("--algos", nargs="+", default=ALGOS, help=f"Algorithms to run: {ALGOS}")
    p.add_argument("--out", default="outputs/results.csv", help="CSV file to write results")
    p.add_argument("--standardize", action="store_true", help="Standardize numeric features")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--params", nargs="*", default=[], help="Override params like kmeans.n_clusters=4 dbscan.eps=0.3")
    args = p.parse_args()

    overrides = {}
    for item in args.params:
        try:
            alg, kv = item.split(".", 1)
            k, v = kv.split("=", 1)
            if v.isdigit():
                v = int(v)
            else:
                try:
                    v = float(v)
                except ValueError:
                    if v.lower() == "true": v = True
                    elif v.lower() == "false": v = False
            overrides.setdefault(alg, {})[k] = v
        except Exception:
            print(f"[WARN] Could not parse param override: {item}")

    X, df = load_dataset(args.data, target=args.target)
    if args.standardize:
        X = StandardScaler().fit_transform(X)

    results = []
    Path(os.path.dirname(args.out) or ".").mkdir(parents=True, exist_ok=True)

    for alg in args.algos:
        params = dict(DEFAULTS.get(alg, {}), **overrides.get(alg, {}))
        if "random_state" in params:
            params["random_state"] = args.random_state
        print(f"--> Running {alg} with params={params}")
        labels, secs, n_clusters = run_algorithm(alg, X, params=params)
        m = compute_metrics(X, labels)
        row = {
            "algorithm": alg,
            "n_clusters": int(n_clusters),
            "runtime_s": round(secs, 4),
            **{k: (None if v is None else round(v, 4)) for k, v in m.items()},
        }
        results.append(row)

    out_df = pd.DataFrame(results)
    out_df.to_csv(args.out, index=False)
    print("\nSaved results to:", args.out)
    print(out_df.to_string(index=False))

if __name__ == "__main__":
    main()
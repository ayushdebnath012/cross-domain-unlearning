"""Write method-means.csv and shards.csv from the collected trial outputs.

Run after collect_graph.py. Reads graph_results/ (or the directory given as the
first argument) and writes both files there.
"""
import sys
from pathlib import Path

import pandas as pd

from collect_graph import OUT as DEFAULT_OUT

METHODS = ["Original", "Retrain", "Independent retrain", "RecEraser", "UltraRE",
           "SCIF", "IFRU", "UnlearnRec", "Obliviate", "GSGCF-RU"]
METRICS = ["requester_recall", "requester_ndcg", "other_recall", "other_ndcg",
           "fidelity", "auc", "abs_auc_gap"]
GROUPS = ["dataset", "source", "target", "backbone", "seed", "k"]


def save(frame, path):
    frame.to_csv(path, index=False, float_format="%.10g")


def paired(frame):
    """Add differences from the family-matched pre-deletion and retrained models."""
    frame = frame.copy()
    frame["abs_auc_gap"] = (frame.auc - .5).abs()
    keys = GROUPS + ["family"]
    before = frame[frame.method.isin(["Original", "RecEraser original", "UltraRE original"])]
    retrain = frame[frame.method.isin(["Retrain", "RecEraser retrain", "UltraRE retrain"])]
    for reference, label in [(before, "before"), (retrain, "retrain")]:
        columns = reference[keys + METRICS].rename(columns={m: f"{label}_{m}" for m in METRICS})
        frame = frame.merge(columns, on=keys, how="left", validate="many_to_one")
        assert frame[[f"{label}_{m}" for m in METRICS]].notna().all().all()
        for m in METRICS:
            frame[f"{m}_minus_{label}"] = frame[m] - frame[f"{label}_{m}"]
    return frame[frame.method.isin(METHODS)]


def main(out):
    frame = pd.read_csv(out / "per_seed.csv")
    assert not frame.duplicated(GROUPS + ["method"]).any()
    assert frame[METRICS[:-1]].apply(lambda s: s.between(0, 1)).all().all()
    frame = paired(frame)
    stats = METRICS + [f"{m}_minus_{b}" for b in ("before", "retrain") for m in METRICS]
    keys = ["k", "method"]
    # Average the settings within each draw first; the SD is across draw means.
    draws = frame.groupby(keys + ["seed"])[stats].mean().reset_index()
    table = draws.groupby(keys)[stats].mean().join(
        draws.groupby(keys)[METRICS].std().add_suffix("_seed_sd"))
    table["seeds"] = draws.groupby(keys).size()
    table["settings"] = frame.groupby(keys).size()
    table["median_speedup"] = frame.groupby(keys).speedup.median()
    table["median_seconds"] = frame.groupby(keys).seconds.median()
    save(table.reset_index(), out / "method-means.csv")

    runs = pd.concat([pd.read_csv(p) for p in sorted((out / "runs").glob("*.csv"))],
                     ignore_index=True)
    shards = runs[runs.method.isin(["RecEraser", "UltraRE"])]
    save(shards[["dataset", "source", "target", "seed", "backbone", "method",
                 "affected_shards", "seconds", "speedup"]], out / "shards.csv")
    print("Wrote method-means.csv and shards.csv to", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)

"""Build fixed Books / Movies temporal tasks from ratings-only archives."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

DOMAINS = ("books", "movies")
AMAZON = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only/"
DOUBAN = "https://github.com/DeepGraphLearning/RecommenderSystems/tree/master/socialRec#douban-data"


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def sample_rows(reader, percent):
    parts = []
    for rows in reader:
        rows.columns = ["user", "item", "rating", "timestamp"]
        rows = rows.dropna()
        rows = rows[rows["rating"].between(4, 5) & (rows["timestamp"] > 0)]
        buckets = pd.util.hash_pandas_object(rows["user"], index=False).to_numpy() % 10_000
        rows = rows.loc[buckets < percent * 100, ["user", "item", "timestamp"]].copy()
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)


def read(source, directory, percent):
    dtype = {"user": str, "item": str, "rating": float, "timestamp": float}
    names = list(dtype)
    if source == "amazon":
        for domain in DOMAINS:
            path = directory / f"{domain}.gz"
            data = sample_rows(pd.read_csv(path, compression="gzip", header=0, names=names,
                                           dtype=dtype, chunksize=250_000), percent)
            yield domain, data, path
    else:
        path = directory / "douban.gz"
        with tarfile.open(path, "r:gz") as archive:
            for member in archive:
                for singular, domain in (("book", "books"), ("movie", "movies")):
                    if member.name == f"Douban/{singular}/douban_{singular}.tsv":
                        with archive.extractfile(member) as ratings:
                            data = sample_rows(pd.read_csv(ratings, sep="\t", header=0, names=names,
                                                           dtype=dtype, chunksize=250_000), percent)
                        yield domain, data, path


def prepare(source, raw, out, percent, cap):
    inputs = {}
    frames = []
    for domain, data, path in read(source, raw, percent):
        inputs[domain] = path
        data["domain"] = DOMAINS.index(domain)
        data["item"] = domain + ":" + data["item"]
        if source == "amazon":
            data["timestamp"] = data["timestamp"] // 1000
        frames.append(data)
    if set(inputs) != set(DOMAINS):
        raise ValueError("Both domain files are required")
    ratings = pd.concat(frames, ignore_index=True).sort_values("timestamp", kind="stable")
    ratings = ratings.drop_duplicates(["user", "item"], keep="first")
    times = ratings["timestamp"].to_numpy()
    cuts = [int(times[min(len(times) - 1, int(p * len(times)))]) for p in (0.8, 0.9)]
    ratings["split"] = np.searchsorted(cuts, times, side="right")
    counts = ratings[ratings["split"].isin([0, 2])].groupby(["user", "domain", "split"]).size().unstack([1, 2], fill_value=0)
    priority = counts.index[(counts > 0).all(axis=1)].to_numpy()
    users = ratings["user"].unique()
    rng = np.random.default_rng(71)
    # Preserve available histories for every included user. Oversample users
    # with test positives in both domains to keep audit cohorts large enough.
    picked = set(rng.permutation(sorted(priority))[:cap // 2])
    picked.update(rng.permutation(sorted(set(users) - picked))[:cap - len(picked)])
    ratings = ratings[ratings["user"].isin(picked)].copy()
    ratings = ratings[ratings["user"].isin(ratings.loc[ratings["split"] == 0, "user"])]
    users = sorted(ratings["user"].unique())
    items = sorted(ratings["item"].unique())
    ratings["user"] = pd.Categorical(ratings["user"], categories=users).codes
    ratings["item"] = pd.Categorical(ratings["item"], categories=items).codes

    frames = {}
    statistics = {}
    for idx, domain in enumerate(DOMAINS):
        d = ratings[ratings["domain"] == idx]
        tr = d[d["split"] == 0]
        known = set(tr["item"])
        statistics[domain] = {"users": int(d["user"].nunique()), "items": int(d["item"].nunique()),
                              "train_users": int(tr["user"].nunique()), "train_items": len(known)}
        for split, label in enumerate(("train", "validation", "test")):
            part = d[d["split"] == split]
            statistics[domain][f"{label}_raw"] = len(part)
            if split:
                part = part[part["item"].isin(known) & part["user"].isin(tr["user"])]
            statistics[domain][label] = len(part)
            frames[f"{domain}_{label}"] = part[["user", "item"]].to_numpy(dtype=np.int64)
    u = {k: set(v[:, 0]) for k,v in frames.items()}
    both = u["books_train"] & u["movies_train"]
    eligible = both & u["books_test"] & u["movies_test"]
    if not eligible:
        raise ValueError("No users with both permitted training histories and two warm tests")
    out.mkdir(parents=True, exist_ok=True)
    pseudonyms = np.array([sha256(f"cdr-benchmark-v1/{source}/{u}".encode()).hexdigest()[:24]
                           for u in users])
    np.savez_compressed(out / f"{source}.npz", users=pseudonyms,
                        item_domain=np.array([int(i.startswith("movies:")) for i in items]), **frames)
    hashes = {path.name: digest(path) for path in sorted(set(inputs.values()))}
    meta = {"dataset": source, "source": AMAZON if source == "amazon" else DOUBAN,
            "raw_sha256": hashes, "positive_rating_min": 4, "duplicate": "earliest positive",
            "user_hash_sample_percent": percent, "user_cap": cap, "cap_seed": 71,
            "cutoffs_utc_seconds": cuts, "retained_users": len(users), "train_overlap": len(both),
            "eligible_before_audit_reservation": len(eligible), "domains": statistics,
            "split_sha256": digest(out / f"{source}.npz")}
    (out / f"{source}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(source, json.dumps(meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("amazon", "douban"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--hash-percent", type=float, default=15)
    parser.add_argument("--max-users", type=int, default=5000)
    args = parser.parse_args()
    prepare(args.source, args.raw, args.output, args.hash_percent, args.max_users)

"""Build the disjoint Comedy and Drama tasks from MovieLens 10M."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

DOMAINS = ("comedy", "drama")
SOURCE = "https://files.grouplens.org/datasets/movielens/ml-10m.zip"
EXPECTED = "813c411ccb6122564edfe752e7f80c4dcc5aa25fa94c93622f6877a7ba252862"

def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def prepare(raw, out, percent=100, cap=5000):
    source="movielens"
    path=Path(raw)
    if digest(path)!=EXPECTED:
        raise ValueError("Unexpected archive fingerprint. Check GroupLens release.")
    inputs={"ml-10m":path}
    frames=[]
    lookup={}
    ambiguous=0
    with zipfile.ZipFile(path) as archive:
        with archive.open("ml-10M100K/movies.dat") as titles:
            for row in titles:
                key,_,tags=row.strip().decode("utf-8").split("::",2)
                genres=set(tags.lower().split("|"))
                labels=[n for n,d in enumerate(DOMAINS) if d in genres]
                if len(labels)==1:
                    lookup[int(key)]=labels[0]
                elif len(labels)==2:
                    ambiguous+=1
        with archive.open("ml-10M100K/ratings.dat") as stream:
            for frame in pd.read_csv(stream,sep=":",header=None,usecols=[0,2,4,6],chunksize=250_000):
                frame.columns=["user","item","rating","timestamp"]
                frame=frame[frame.item.isin(lookup)&frame.rating.between(4,5)&(frame.timestamp>0)].copy()
                frame["user"]=frame.user.astype(str)
                buckets=pd.util.hash_pandas_object(frame.user,index=False).to_numpy() % 10000
                frame=frame.loc[buckets<percent*100].copy()
                frame["domain"]=frame.item.map(lookup)
                frames.append(frame[["user","item","timestamp","domain"]])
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
    domain_index=ratings.drop_duplicates("item").set_index("item").loc[items,"domain"].to_numpy(dtype=np.int64)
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
    both = u["comedy_train"] & u["drama_train"]
    eligible = both & u["comedy_test"] & u["drama_test"]
    if not eligible:
        raise ValueError("No users with both permitted training histories and two warm tests")
    out.mkdir(parents=True, exist_ok=True)
    pseudonyms = np.array([sha256(f"cdr-benchmark-v1/{source}/{u}".encode()).hexdigest()[:24]
                           for u in users])
    np.savez_compressed(out / f"{source}.npz", users=pseudonyms,
                        item_domain=domain_index, **frames)
    hashes = {path.name: digest(path) for path in sorted(set(inputs.values()))}
    meta = {"dataset": source, "source": SOURCE, "dual_tagged_titles_excluded":ambiguous,
            "raw_sha256": hashes, "positive_rating_min": 4, "duplicate": "earliest positive",
            "user_hash_sample_percent": percent, "user_cap": cap, "cap_seed": 71,
            "cutoffs_utc_seconds": cuts, "retained_users": len(users), "train_overlap": len(both),
            "eligible_before_audit_reservation": len(eligible), "domains": statistics,
            "split_sha256": digest(out / f"{source}.npz")}
    (out / f"{source}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(source, json.dumps(meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path("data"))
    parser.add_argument("--hash-percent",type=int,default=100)
    parser.add_argument("--max-users",type=int,default=5000)
    args=parser.parse_args()
    prepare(args.raw,args.output,args.hash_percent,args.max_users)

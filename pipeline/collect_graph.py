"""Validate every trial and summarize the multi-cutoff graph benchmark."""
from pathlib import Path
from hashlib import sha256
import json

from benchmark import DATASET_DOMAINS
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "graph_results"
GROUP = ["dataset","source","target","backbone","family","method"]
METHODS = ["Retrain","RecEraser","UltraRE","SCIF","IFRU","UnlearnRec","Obliviate","GSGCF-RU"]
METRICS = ["requester_ndcg","requester_recall","other_ndcg","other_recall","fidelity","auc",
           "seconds","speedup","prep_seconds"]
SEEDS = [17,29,43,71,103]


def validate(frame):
    assert len(frame) == 560
    from training import schedule_for
    for row in frame.itertuples():
        schedule = schedule_for(row.dataset, row.source, row.backbone)
        assert row.backbone_epoch_limit == schedule["epochs"]
        assert row.backbone_batch_size == schedule["batch_size"]
    assert set(frame.backbone) == {"DGCDR","DCD-XRec-reproduction"}
    assert set(frame.dataset) == set(DATASET_DOMAINS)
    assert set(frame.source) == set(frame.target) == set().union(*DATASET_DOMAINS.values())
    assert (frame.source!=frame.target).all()
    assert set(frame.seed)==set(SEEDS)
    assert not frame.duplicated(GROUP+["seed"]).any()
    assert frame.groupby(GROUP).size().eq(5).all()
    assert frame[METRICS[:6]].apply(lambda col:col.between(0,1)).all().all()
    for cohort in ("requester", "other"):
        assert frame[cohort+"_ndcg"].eq(0).equals(frame[cohort+"_recall"].eq(0))
    assert frame.prep_seconds.ge(0).all()
    assert (frame.retained_n+frame.delete_n==frame.original_n).all()
    assert np.allclose(frame.delete_pct,100*frame.delete_n/frame.original_n)
    assert frame.requester_target_test_n.ge(frame.requester_n).all()
    assert frame.requester_n.eq(frame.negative_n).all()
    assert frame.pool.eq(frame.eligible).all()
    assert frame.requester_n.eq((frame.eligible*0.05).round()).all()
    for _,group in frame.groupby(["dataset","source","seed","backbone"]):
        assert set(group.method)==set(METHODS+["Original","Independent retrain","RecEraser original",
                                              "RecEraser retrain","UltraRE original","UltraRE retrain"])
        for family,part in group.groupby("family"):
            reference = "Retrain" if family=="joint" else family+" retrain"
            ref = part[part.method==reference].iloc[0]
            assert ref.fidelity==1 and ref.speedup==1
            timed = part[~part.method.str.lower().str.endswith("original")]
            assert timed.seconds.gt(0).all()
            assert np.allclose(timed.speedup,ref.seconds/timed.seconds)
    cfg = json.loads((OUT/"config.json").read_text())
    for ds, domains in DATASET_DOMAINS.items():
        path = ROOT/"data"/(ds+".npz")
        if path.exists():
            with np.load(path) as d:
                h = sha256()
                for key in sorted(d):
                    h.update(key.encode())
                    h.update(np.ascontiguousarray(d[key]).tobytes())
                assert h.hexdigest()==cfg["split_fingerprints"][ds]
        for seed in SEEDS:
            manifests = [json.loads((OUT/"manifests"/f"{ds}-{s}-{seed}.json").read_text())
                         for s in domains]
            assert manifests[0]["role_ids"]==manifests[1]["role_ids"]
            roles = manifests[0]["role_ids"]
            groups = [set(roles[k]) for k in ("requesters","audit_nonmembers","shadow_members","shadow_nonmembers")]
            assert len(set.union(*groups))==sum(map(len,groups))
            assert set(roles["requester_pool"]) == set(roles["eligible"])
            assert set.union(*groups) <= set(roles["eligible"])
            assert len(groups[0]) == round(len(roles["eligible"])*0.05)
            assert not set(manifests[0]["other_evaluation_ids"]).intersection(set.union(*groups))
            for m in manifests:
                selection = frame[(frame.dataset==ds)&(frame.source==m["source"])&(frame.seed==seed)]
                for key in ("retained_n","delete_n","requester_target_test_n","requester_n","pool","eligible"):
                    assert selection[key].eq(m[key]).all()
                assert len(groups[0])==len(groups[1])==m["requester_n"]
                assert len(groups[2])==len(groups[3])==m["shadow_per_class"]


CUTOFFS = [20,50,100]
RANK = METRICS[:6]+["requester_hits","requesters_hit"]


def reshape(frame):
    tables = []
    for k in CUTOFFS:
        suffix = "" if k == 20 else f"_{k}"
        names = {metric+suffix:metric for metric in RANK}
        part = frame[GROUP+["seed","requester_n","negative_n","shadow_per_class","other_n",
                            "requester_target_test_n","prep_seconds","seconds","speedup"]+list(names)].rename(columns=names)
        part["k"] = k
        assert part[METRICS[:6]].apply(lambda x:x.between(0,1)).all().all()
        assert part.requester_hits.between(part.requesters_hit,part.requester_target_test_n).all()
        assert part.requesters_hit.between(0,part.requester_n).all()
        for key in ("requester_recall","requester_ndcg","requesters_hit"):
            assert part[key].eq(0).equals(part.requester_hits.eq(0))
        assert part.other_recall.eq(0).equals(part.other_ndcg.eq(0))
        assert part.loc[part.method.str.lower().isin(["retrain","receraser retrain","ultrare retrain"]),"fidelity"].eq(1).all()
        if tables:
            for field in ("requester_hits","requesters_hit","requester_recall","other_recall"):
                assert (part[field]>=tables[-1][field]).all()
        tables.append(part)
    return pd.concat(tables,ignore_index=True).sort_values(GROUP+["seed","k"])


def summarize(frame):
    data = reshape(frame)
    data.to_csv(OUT/"per_seed.csv",index=False)
    keys = GROUP+["k"]
    data["zero_hits"] = data.requester_hits.eq(0).astype(int)
    by = data.groupby(keys)
    summary = by[RANK+METRICS[6:]].agg(["mean","std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary["zero_hit_seeds"] = by.zero_hits.sum()
    summary["seeds"] = by.size()
    summary = summary.reset_index()
    assert len(summary)==336 and summary.seeds.eq(5).all()
    summary.to_csv(OUT/"summary.csv",index=False)
    primary = summary[summary.method.isin(METHODS)].copy()
    primary["zero_all_seeds"] = primary.zero_hit_seeds.eq(5)
    primary["nonzero_seeds"] = 5-primary.zero_hit_seeds
    primary.groupby(["dataset","k"]).agg(
        settings=("method","size"),zero_settings=("zero_all_seeds","sum"),
        settings_seed_runs=("seeds","sum"),run_hits=("nonzero_seeds","sum"),
        requester_recall=("requester_recall_mean","mean"),requester_ndcg=("requester_ndcg_mean","mean"),
        other_recall=("other_recall_mean","mean"),other_ndcg=("other_ndcg_mean","mean")
    ).to_csv(OUT/"overview.csv")
    effects = []
    for key,grp in data.groupby(GROUP[:-1]):
        family = key[-1]
        ref = "Retrain" if family=="joint" else family+" retrain"
        orig = "Original" if family=="joint" else family+" original"
        trials = grp.set_index(["method","k","seed"]).sort_index()
        for name in grp.method.unique():
            if name not in METHODS:
                continue
            for k in CUTOFFS:
                entry = dict(zip(GROUP,(*key,name)),k=k,reference=ref,original=orig)
                current = trials.xs((name,k))
                before = trials.xs((orig,k))
                scratch = trials.xs((ref,k))
                for label,series in [("original_auc",before.auc),("method_auc",current.auc),
                                     ("retrain_auc",scratch.auc),("auc_minus_retrain",current.auc-scratch.auc)] + [
                    (field+suffix,current[field]-other[field])
                    for field in ["requester_recall","requester_ndcg","fidelity"]
                    for suffix,other in [("_minus_retrain",scratch),("_minus_20",trials.xs((name,20)))]]:
                    assert series.count()==5
                    half=t.ppf(.975,4)*series.std()/np.sqrt(5)
                    entry[label] = series.mean()
                    entry[label+"_ci95_low"] = series.mean()-half
                    entry[label+"_ci95_high"] = series.mean()+half
                effects.append(entry)
    assert len(effects)==192
    pd.DataFrame(effects).to_csv(OUT/"paired_comparisons.csv",index=False)


if __name__ == "__main__":
    files = sorted((OUT/"runs").glob("*.csv"))
    frame = pd.concat([pd.read_csv(file) for file in files],ignore_index=True)
    validate(frame)
    summarize(frame)
    print("Checked 560 rows and 1,680 cutoff measurements including controls.")

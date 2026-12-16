"""Paired graph experiments. Run inside the benchmark directory."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import time

import numpy as np
import torch
import pandas as pd
from scipy.stats import t

import dgcdr
import dcd_xrec
from benchmark import REQUEST_FRACTION, DATASET_DOMAINS, SEEDS, cohorts, group_items, measure, audit, subset

BACKBONES = {"DGCDR": dgcdr, "DCD-XRec-reproduction": dcd_xrec}
from training import schedule_for, monitor_for, training_summary
RESULTS = Path("graph_results")
CACHE = Path("cache")
DEVICE = dgcdr.CONFIG["device"]


def timed(fn, *args, **kwargs):
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return result, time.perf_counter() - start


def fingerprint(data):
    h = hashlib.sha256()
    for key in sorted(data):
        h.update(key.encode())
        h.update(np.ascontiguousarray(data[key]).tobytes())
    return h.hexdigest()


def task(dataset, data, seed, source):
    target = 1 - source
    domains = DATASET_DOMAINS[dataset]
    roles = cohorts(data, seed, domains)
    request = roles["requesters"]
    negatives = np.r_[roles["shadow_nonmembers"], roles["audit_nonmembers"]]
    base = data[domains[source] + "_train"]
    s = subset(base, negatives, False)
    target_rows = data[domains[target] + "_train"]
    test = data[domains[target] + "_test"]
    original = np.vstack([np.column_stack([s, np.full(len(s), source)]),
                          np.column_stack([target_rows, np.full(len(target_rows), target)])])
    mask = (original[:, 2] == source) & np.isin(original[:, 0], request)
    retained, forget = original[~mask], original[mask]
    assert np.array_equal(retained[retained[:, 2] == target, :2], target_rows)
    assert np.array_equal(forget[:,:2],base[np.isin(base[:,0], request)])
    assert not np.isin(retained[retained[:,2]==source,0],request).any()
    assert np.isin(request, target_rows[:,0]).all()
    assert not np.intersect1d(s[:, 0], negatives).size
    assert np.array_equal(np.unique(forget[:, 0]), np.sort(request))
    truth, seen = group_items(test), group_items(target_rows)
    assert all(u in truth and u in seen for u in request)
    other_pool = sorted(set(truth) - set(request) - set(negatives) - set(roles["shadow_members"]))
    other = np.random.default_rng(seed + 1000).choice(other_pool, min(len(other_pool), 128), replace=False)
    users = np.unique(np.r_[request, negatives, roles["shadow_members"], other])
    indices = np.full(len(data["users"]), -1)
    indices[users] = np.arange(len(users))
    stats = dict(dataset=dataset, source=domains[source], target=domains[target], seed=seed,
                 eligible=len(roles["eligible"]), pool=len(roles["requester_pool"]), requester_n=len(request),
                 negative_n=len(roles["audit_nonmembers"]), shadow_per_class=len(roles["shadow_members"]),
                 original_n=len(original), retained_n=len(retained), delete_n=len(forget),
                 delete_pct=100 * len(forget) / len(original), delete_source_pct=100 * len(forget) / len(s),
                 withheld_before_original_n=len(base)-len(s), target_train_n=len(target_rows),
                 target_test_n=len(test), requester_target_test_n=len(subset(test, request)), other_n=len(other))
    key = f"{dataset}-{domains[source]}-{seed}"
    manifest = dict(stats, role_ids={k:data["users"][v].tolist() for k,v in roles.items()},
                    other_evaluation_ids=data["users"][other].tolist())
    (RESULTS / "manifests" / (key + ".json")).write_text(json.dumps(manifest, indent=2))
    return SimpleNamespace(key=key, stats=stats, source=source, target=target, seed=seed,
                           original=original, retained=retained, forget=forget, roles=roles,
                           validation=data[domains[target]+"_validation"],
                           users=users, indices=indices, other=other, seen=seen, truth=truth,
                           n_users=len(data["users"]), n_items=len(data["item_domain"]),
                           items=np.unique(target_rows[:, 1]))


def fit(ctx, rows, seed):
    monitor = monitor_for(ctx, rows, seed, "joint")
    fitted = ctx.module.fit(rows, ctx.source, ctx.n_users, ctx.n_items, seed,
                            monitor=monitor, **ctx.training)
    ctx.fit_log.append(monitor.summary())
    return fitted


def deleted(rows, request, source):
    return rows[~((rows[:, 2] == source) & np.isin(rows[:, 0], request))]


def scratch(ctx, seed):
    rows = deleted(ctx.original, ctx.roles["requesters"], ctx.source)
    fitted = fit(ctx, rows, seed)
    req = ctx.roles["requesters"]
    if ctx.module == dgcdr:
        ids = fitted.data.user_index[req]
        assert (ids >= fitted.data.num_overlap_user).all()
        assert (ids < fitted.model.target_num_users).all()
    else:
        assert not fitted.histories[ctx.source][req].any()
        assert fitted.histories[ctx.target][req].all()
    return fitted


def rank(ctx, trained):
    return ctx.module.rank(trained, ctx.users, ctx.items, ctx.seen)


def record(ctx, name, result, reference, attack, seconds, denominator, prep, family="joint"):
    path = RESULTS / "rankings"
    path.mkdir(exist_ok=True)
    np.savez_compressed(path / (ctx.label+"-"+name+".npz"), users=ctx.users,
                        items=result[0].astype(np.int32), scores=result[1])
    values = measure(name, result, reference, attack, ctx.indices, ctx.roles,
                     ctx.truth, ctx.other, seconds, denominator)
    return dict(ctx.stats, backbone=ctx.name, family=family, prep_seconds=prep, **values)


def baseline(ctx):
    original, prep = timed(fit, ctx, ctx.original, ctx.seed)
    ref, duration = timed(scratch, ctx, ctx.seed)
    reference = rank(ctx, ref)
    before = rank(ctx, original)
    attack = audit(before[1], ctx.indices, ctx.roles)
    repeat, repeat_time = timed(scratch, ctx, ctx.seed + 10000)
    independent = rank(ctx, repeat)
    rows = [record(ctx, "Original", before, reference, attack, None, duration, prep),
            record(ctx, "Retrain", reference, reference, attack, duration, duration, 0),
            record(ctx, "Independent retrain", independent, reference, attack, repeat_time, duration, 0)]
    torch.save(dict(state=original.model.state_dict(), variance=original.adam_variance,
                    before=before, reference=reference, duration=duration, prep=prep),
               CACHE / (ctx.label + ".pt"))
    return rows


def run(args):
    torch.set_num_threads(int(os.environ.get("CDR_THREADS", "2")))
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    for directory in (RESULTS / "manifests", RESULTS / "runs", CACHE):
        directory.mkdir(parents=True, exist_ok=True)
    configuration = dict(request_fraction=REQUEST_FRACTION, pool="all eligible before audit reservation", threads=torch.get_num_threads(),device=torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu",
                         pytorch=torch.__version__, pandas=pd.__version__, numpy=np.__version__,
                         dg_revision=dgcdr.REVISION, dgcdr=dgcdr.CONFIG, dcd_xrec=dcd_xrec.CONFIG,
                         training={ds:{source:{name:schedule_for(ds, source, name)
                                               for name in BACKBONES}
                                       for source in DATASET_DOMAINS[ds]}
                                   for ds in DATASET_DOMAINS},
                         seeds=SEEDS, split_fingerprints={})
    for ds in DATASET_DOMAINS:
        path = Path(f"data/{ds}.npz")
        if path.exists():
            with np.load(path) as archive:
                configuration["split_fingerprints"][ds] = fingerprint(dict(archive))
    configuration["cutoffs"] = [20,50,100]
    for dataset in args.datasets:
        with np.load(f"data/{dataset}.npz") as archive:
            data = dict(archive)
        configuration["split_fingerprints"][dataset] = fingerprint(data)
        metadata = Path(f"data/{dataset}.json").read_text()
        (RESULTS / f"{dataset}_split.json").write_text(metadata)
        tmp = RESULTS / f"config.{os.getpid()}.part"
        tmp.write_text(json.dumps(configuration,indent=2))
        tmp.replace(RESULTS / "config.json")
        for seed in args.seeds:
            for source in args.directions:
                ctx = task(dataset, data, seed, source)
                for name in args.backbones:
                    module = BACKBONES[name]
                    ctx.name, ctx.module = name, module
                    ctx.training = schedule_for(dataset, ctx.stats["source"], name)
                    ctx.label = f"{ctx.key}-{name}"
                    for stage in args.stages:
                        file = RESULTS / "runs" / f"{ctx.label}-{stage}.csv"
                        if file.exists() and (stage != "base" or (CACHE / (ctx.label + ".pt")).exists()):
                            continue
                        ctx.fit_log = []
                        if stage == "base":
                            rows = baseline(ctx)
                        elif stage == "updates":
                            from graph_updates import updates
                            rows = updates(ctx)
                        else:
                            from graph_ensemble import ensemble
                            rows = ensemble(ctx, stage)
                        information = training_summary(ctx, stage, rows)
                        frame = pd.DataFrame(information)
                        assert np.isfinite(frame[["requester_ndcg","requester_recall","fidelity","auc"]]).all().all()
                        frame.to_csv(file.with_suffix(".part"), index=False)
                        os.replace(file.with_suffix(".part"), file)
                        print(ctx.label, stage, "seconds", round(frame.seconds.sum(),2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages",nargs="+",default=["base","updates","RecEraser","UltraRE"])
    parser.add_argument("--datasets",nargs="+",choices=DATASET_DOMAINS,default=list(DATASET_DOMAINS))
    parser.add_argument("--backbones",nargs="+",choices=BACKBONES,default=list(BACKBONES))
    parser.add_argument("--directions",nargs="+",type=int,choices=(0,1),default=[0,1])
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    run(parser.parse_args())

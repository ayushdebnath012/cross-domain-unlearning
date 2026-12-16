"""Generate the tables for the paper and supplement from the aggregate records."""

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "tables"
OUT.mkdir(parents=True, exist_ok=True)

# Dataset statistics.
splits = {"movielens": json.loads((HERE / "movielens_split.json").read_text()),
          "douban": json.loads((HERE / "douban_split.json").read_text())}
cohorts = pd.read_csv(HERE / "cohorts.csv")
names = {"movielens": ("MovieLens", ("comedy", "drama")), "douban": ("Douban", ("books", "movies"))}
lines = []
for dataset, (title, domains) in names.items():
    split = splits[dataset]
    part = cohorts[cohorts.dataset == dataset]
    for n, domain in enumerate(domains):
        d = split["domains"][domain]
        lead = (rf"\multirow{{2}}{{*}}{{{title}}}" if n == 0 else "")
        tail = (rf" & \multirow{{2}}{{*}}{{{split['train_overlap']:,}}} & \multirow{{2}}{{*}}{{{int(part.eligible.iloc[0])}}}"
                rf" & \multirow{{2}}{{*}}{{{int(part.requesters.iloc[0])}}}") if n == 0 else " & & &"
        lines.append(f"{lead} & {domain.title()} & {d['train_users']:,} & {d['train_items']:,} & {d['train']:,} & {d['test']:,}{tail} \\\\")
    if dataset == "movielens":
        lines.append(r"\midrule")
(OUT / "datasets.tex").write_text("\n".join(lines + [r"\bottomrule"]) + "\n")


# Each output file represents exactly one source-to-target experiment.
runs = pd.read_csv(HERE / "per_seed.csv")
directions = [
    ("movielens", "comedy", "drama"), ("movielens", "drama", "comedy"),
    ("douban", "books", "movies"), ("douban", "movies", "books"),
]
backbones = ["DGCDR", "DCD-XRec-reproduction"]
# Unlearning methods appear in order of publication, oldest first, as in the figures.
methods = [
    "Original", "Retrain", "Independent retrain",
    "RecEraser retrain", "RecEraser", "UltraRE retrain", "UltraRE",
    "SCIF", "GSGCF-RU", "IFRU", "UnlearnRec", "Obliviate",
]
seeds = [17, 29, 43, 71, 103]
cutoffs = [20, 50, 100]
assert len(runs) == 1680
assert not runs.duplicated(["dataset","source","target","backbone","method","k","seed"]).any()
assert set(zip(runs.dataset, runs.source, runs.target)) == set(directions)
assert sorted(runs.k.unique()) == cutoffs
runs["cost"] = runs.seconds.fillna(runs.prep_seconds)


def mean_sd(series, precision=3):
    assert len(series) == 5 and series.notna().all()
    sd = f"{series.std():.{precision}f}"
    if precision >= 3:
        sd = sd.lstrip("0")
    return f"{series.mean():.{precision}f}" + r"$_{\pm " + sd + "}$"


def save_table(name, rows):
    (OUT / (name+".tex")).write_text("\n".join(rows+[r"\bottomrule"])+"\n")


comparisons = pd.read_csv(HERE / 'paired_comparisons.csv')
for dataset, source, target in directions:
    name = source + "_to_" + target
    subset = runs[(runs.dataset == dataset) & (runs.source == source) & (runs.target == target)]
    cohort = cohorts[(cohorts.dataset == dataset) & (cohorts.source == source) & (cohorts.target == target)]
    assert sorted(cohort.seed) == seeds
    assert len(subset) == 420
    assert set(subset.requester_n) == set(cohort.requesters)
    rows, detail = [], [[], []]
    for method in methods:
        if method in ["SCIF", "RecEraser retrain", "UltraRE retrain"]:
            for body in detail:
                body.append(r"\midrule")
        if method in ["RecEraser", "SCIF"]:
            rows.append(r"\midrule")
        label = method
        if method == "Retrain":
            label = r"\textbf{Retrain}"
        cells = [label]
        for i, backbone in enumerate(backbones):
            group = subset[(subset.backbone==backbone) & (subset.method==method)]
            by_k = {k: group[group.k==k].sort_values("seed") for k in cutoffs}
            for sample in by_k.values():
                assert sample.seed.tolist() == seeds
            top = by_k[100]
            assert top.cost.notna().all()
            speedup = "--" if method in ["Original","Independent retrain"] else (
                f"{top.speedup.median():.2f}" + r"$\times$")
            # Requester Recall then NDCG at every cutoff, as grouped in the supplement.
            cells.extend([f"{by_k[k][field].mean():.3f}"
                          for field in ("requester_recall", "requester_ndcg") for k in cutoffs])
            cells.extend([f"{top.other_recall.mean():.3f}", f"{top.fidelity.mean():.4f}",
                          f"{top.auc.mean():.3f}", f"{top.cost.median():.2f}", speedup])
            full = [label]
            for field in ("requester_recall","requester_ndcg"):
                full.extend(mean_sd(by_k[k][field]) for k in cutoffs)
            full += [mean_sd(top.other_recall),mean_sd(top.other_ndcg),
                     mean_sd(top.fidelity,4),mean_sd(top.auc)]
            detail[i].append(" & ".join(full) + r" \\")
        # Independent retrain and the retrained ensembles appear only in the supplement's per-backbone tables.
        if method not in ["Independent retrain", "RecEraser retrain", "UltraRE retrain"]:
            rows.append(" & ".join(cells) + r" \\")
    save_table(name, rows)
    for key, body in zip(["dgcdr","dcdxrec"],detail):
        save_table(name+"_"+key, body)
    print(name, "verified for",len(seeds),"seeds per backbone and cutoff")

    # Paired membership differences against the retrained model from the same family.
    body = []
    for method in ["RecEraser","UltraRE","SCIF","GSGCF-RU","IFRU","UnlearnRec","Obliviate"]:
        if method == "SCIF":
            body.append(r"\midrule")
        row = [method]
        for backbone in backbones:
            group = subset[(subset.backbone==backbone) & (subset.method==method) & (subset.k==100)]
            ref = method+" retrain" if method in ["RecEraser","UltraRE"] else "Retrain"
            base = subset[(subset.backbone==backbone) & (subset.method==ref) & (subset.k==100)]
            match = comparisons[(comparisons.source==source) & (comparisons.target==target) &
                                (comparisons.backbone==backbone) & (comparisons.method==method) &
                                (comparisons.k==100)]
            assert len(match)==1
            r = match.iloc[0]
            assert r.reference==ref and abs(group.auc.mean()-base.auc.mean()-r.auc_minus_retrain)<1e-7
            def delta(v):
                return f"{v:+.4f}" if abs(v)>=0.00005 else "0.0000"
            row += [f"{group.seconds.median():.2f}",f"{base.seconds.median():.2f}",
                    f"{group.speedup.median():.2f}"+r"$\times$",
                    "$"+delta(r.auc_minus_retrain)+r"\;["+delta(r.auc_minus_retrain_ci95_low)+
                    ", "+delta(r.auc_minus_retrain_ci95_high)+"]$"]
        body.append(" & ".join(row)+r" \\")
    save_table(name+"_audit",body)

# Supplement F pools all 40 trials for each method.
summary = runs[runs.k==100].copy()
summary["abs_gap"] = (summary.auc-0.5).abs()
rows = []
for method in ["Original","Retrain","Independent retrain","RecEraser","UltraRE",
               "SCIF","GSGCF-RU","IFRU","UnlearnRec","Obliviate"]:
    group = summary[summary.method==method]
    assert len(group)==40
    if method in ("RecEraser","SCIF"):
        rows.append(r"\midrule")
    values = [method]
    values.append(f"{runs[(runs.method==method)&(runs.k==20)].requester_ndcg.mean():.4f}")
    fields = ["requester_recall","requester_ndcg","other_recall","other_ndcg","fidelity","auc","abs_gap"]
    values += [f"{group[field].mean():.4f}" for field in fields]
    values.append(f"{group.cost.median():.3f}")
    values.append("--" if method in ("Original","Independent retrain") else
                  f"{group.speedup.median():.2f}" + r"$\times$")
    rows.append(" & ".join(values)+r" \\")
save_table("overview",rows)

# Ranges across direction/backbone settings for the unscaled radar quantities.
profile_rows = []
for m in ["SCIF","GSGCF-RU","IFRU","UnlearnRec","Obliviate","RecEraser","UltraRE"]:
    ref = m+" retrain" if m in ("RecEraser","UltraRE") else "Retrain"
    metrics = []
    for _, part in summary.groupby(["backbone", "source"]):
        g,h = part[part.method==m],part[part.method==ref]
        assert len(g)==len(h)==5
        metrics.append((g.requester_recall.mean()/h.requester_recall.mean(),
                        g.requester_ndcg.mean()/h.requester_ndcg.mean(),
                        g.fidelity.mean(),g.speedup.median(),
                        abs(g.auc.mean()-h.auc.mean())))
    assert len(metrics)==8
    if m=="RecEraser":
        profile_rows.append(r"\midrule")
    row=[m]
    for vals,decimals in zip(zip(*metrics),[3,3,4,2,4]):
        row.append(f"{min(vals):,.{decimals}f}--{max(vals):,.{decimals}f}")
    profile_rows.append(" & ".join(row)+r" \\")
save_table("profiles",profile_rows)

# Supplement H. Pair on the same requester seed before aggregating across draws.
joint_methods = ["SCIF", "GSGCF-RU", "IFRU", "UnlearnRec", "Obliviate"]
def matched_runs(source, backbone, method, k=100):
    df = runs[(runs.source==source) & (runs.backbone==backbone)
              & (runs.method==method) & (runs.k==k)].set_index("seed").sort_index()
    assert df.index.tolist()==seeds
    return df

counts = {"requester_recall": 0, "requester_ndcg": 0}
wins = 0
for _, source, target in directions:
    for b in backbones:
        original=matched_runs(source,b,"Original")
        independent=matched_runs(source,b,"Independent retrain")
        ref=matched_runs(source,b,"Retrain")
        wins += int((original.fidelity > independent.fidelity).sum())
        for method in joint_methods:
            model=matched_runs(source,b,method)
            for col in counts:
                a=model[col].mean()
                counts[col] += int(abs(a-original[col].mean()) < abs(a-ref[col].mean()))
assert wins==25 and list(counts.values())==[32,28]

rows=[]
for k in cutoffs:
    trials=comparisons[(comparisons.k==k)&comparisons.method.isin(joint_methods)]
    assert len(trials)==40
    row=[str(k)]
    for metric in ["requester_recall", "requester_ndcg", "auc"]:
        field=metric+"_minus_retrain"
        lo,hi=trials[field+"_ci95_low"],trials[field+"_ci95_high"]
        row.extend(["$%+.3f$ to $%+.3f$" % (trials[field].min(),trials[field].max()),
                    str(int(((lo>0)|(hi<0)).sum()))])
    rows.append(" & ".join(row)+r" \\")
save_table("cutoff_differences",rows)

rows=[]
for seed in seeds:
    row=[str(seed)]
    for b in backbones:
        for method in ["SCIF","Retrain"]:
            row.append(f"{matched_runs('comedy',b,method).at[seed,'seconds']:.3f}")
        row.append(f"{matched_runs('comedy',b,'SCIF').at[seed,'speedup']:,.1f}"+r"$\times$")
    for method in ["UltraRE","UltraRE retrain","Retrain"]:
        row.append(f"{matched_runs('movies',backbones[0],method).at[seed,'requester_recall']:.4f}")
    rows.append(" & ".join(row)+r" \\")
save_table("paired_examples",rows)

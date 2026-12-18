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
# Only a single Retrain row is shown. Ensemble rebuilds provide paired references.
partitioned = ["RecEraser", "UltraRE"]
approximate = ["SCIF", "GSGCF-RU", "IFRU", "UnlearnRec", "Obliviate"]
eligible = partitioned + approximate
methods = ["Original", "Retrain"] + eligible
seeds = [17, 29, 43, 71, 103]
cutoffs = [20, 50, 100]
assert len(runs) == 1680
assert not runs.duplicated(["dataset","source","target","backbone","method","k","seed"]).any()
assert set(zip(runs.dataset, runs.source, runs.target)) == set(directions)
assert sorted(runs.k.unique()) == cutoffs
runs["cost"] = runs.seconds.fillna(runs.prep_seconds)
runs["abs_gap"] = (runs.auc - .5).abs()
comparisons = pd.read_csv(HERE / "paired_comparisons.csv")


def save_table(name, rows):
    (OUT / (name+".tex")).write_text("\n".join(rows+[r"\bottomrule"])+"\n")


def loss(field, value):
    if field == "auc":
        return abs(value-.5)
    if field == "delta":
        return abs(value)
    return value if field in ("cost", "abs_gap") else -value


def pretty(x, field, compact):
    if field in ("cost", "speedup"):
        places = (0 if x >= 100 else 1 if x >= 10 else 2) if compact else 2
    else:
        places = 4 if field in ("fidelity", "delta", "abs_gap") else 3
    if field == "cost" and x < 1:
        places = 3
    while x > 1e-12 and round(x, places) == 0:
        places += 1
    return f"{x:.{places}f}"


def format_result(mean, sd, field, compact=False):
    """Show efficiency as a mean and all other scores as mean ± sample SD."""
    if field in ("cost", "speedup"):
        return mean
    spread = pretty(sd, field, compact)
    if compact:
        return r"\statcell{"+mean+"}{"+spread+"}"
    return mean+r"\,$\pm$\,"+spread


def column(data, field, k=100, *, compact=False, n=5):
    """Use sample SD and select all numerical ties before formatting."""
    df = data[data.k == k]
    stats = {}
    for method in methods:
        g = df[df.method == method].sort_values(["source", "backbone", "seed"])
        assert len(g) == n and (n != 5 or list(g.seed) == seeds)
        if field == "speedup" and method == "Original":
            continue
        if field == "delta":
            ref = method+" retrain" if method in partitioned else "Retrain"
            h = df[df.method == ref].sort_values(["source", "backbone", "seed"])
            assert list(g.seed) == list(h.seed)
            values = g.auc.to_numpy() - h.auc.to_numpy()
        else:
            values = g[field].to_numpy()
        assert pd.notna(values).all()
        stats[method] = (values.mean(), values.std(ddof=1))
    best = min(loss(field, stats[m][0]) for m in eligible)
    cells = {"Original": "--"}
    for method, (mean, sd) in stats.items():
        win = method in eligible and abs(loss(field, mean)-best) < 1e-12
        a = pretty(abs(mean),field,compact)
        if mean < -1e-12:
            a = r"$-$"+a
        if win:
            a = r"\textbf{"+a+"}"
        cells[method] = format_result(a, sd, field, compact)
    return cells


def matrix(name, columns):
    rows = []
    for method in methods:
        if method in ("RecEraser", "SCIF"):
            rows.append(r"\midrule")
        rows.append(" & ".join([method]+[col[method] for col in columns])+r" \\")
    save_table(name, rows)


utility = [(f,k) for f in ("requester_recall","requester_ndcg") for k in cutoffs]
main_metrics = utility + [(f,100) for f in ("other_recall","fidelity","auc","cost","speedup")]
details = utility + [(f,100) for f in ("other_recall","other_ndcg","fidelity","auc")]
for dataset, source, target in directions:
    name = source + "_to_" + target
    subset = runs[(runs.dataset == dataset) & (runs.source == source) & (runs.target == target)]
    cohort = cohorts[(cohorts.dataset == dataset) & (cohorts.source == source) & (cohorts.target == target)]
    assert sorted(cohort.seed) == seeds and len(subset)==420
    assert set(subset.requester_n) == set(cohort.requesters)
    primary, audit = [], []
    for backbone, key in zip(backbones, ["dgcdr","dcdxrec"]):
        data = subset[subset.backbone == backbone]
        primary.extend(column(data, f, k, compact=True) for f,k in main_metrics)
        matrix(name+"_"+key,[column(data,f,k) for f,k in details])
        audit.extend(column(data,f) for f in ("cost","speedup","delta"))
    matrix(name,primary)
    matrix(name+"_audit",audit)
    print(name, "verified for", len(seeds), "seeds per backbone and cutoff")

# Pooled summary across the 40 setting/seed combinations per method.
summary = runs[runs.k==100].copy()
overview = [("requester_ndcg",20)] + [(f,100) for f in (
    "requester_recall","requester_ndcg","other_recall","other_ndcg","fidelity","auc",
    "abs_gap","cost","speedup")]
matrix("overview",[column(runs,f,k,n=40) for f,k in overview])

# Profiles report variability across the eight direction/backbone settings.
profiles = []
for m in approximate + partitioned:
    ref = m+" retrain" if m in partitioned else "Retrain"
    for (b, source), part in summary.groupby(["backbone", "source"]):
        g,h = part[part.method==m],part[part.method==ref]
        assert len(g)==len(h)==5
        profiles.append(dict(method=m, backbone=b, source=source,
            recall=g.requester_recall.mean()/h.requester_recall.mean(),
            ndcg=g.requester_ndcg.mean()/h.requester_ndcg.mean(),
            fidelity=g.fidelity.mean(), speedup=g.speedup.mean(),
            abs_gap=abs(g.auc.mean()-h.auc.mean())))
profiles = pd.DataFrame(profiles)
summary_rows = []
fields = ["recall", "ndcg", "fidelity", "speedup", "abs_gap"]
means = profiles.groupby("method")[fields].mean()
for m in approximate + partitioned:
    if m == "RecEraser":
        summary_rows.append(r"\midrule")
    row = [m]
    for f in fields:
        a = means.at[m, f]
        b = profiles.loc[profiles.method == m, f].std(ddof=1)
        val = pretty(a, f, False)
        if abs(loss(f,a)-min(loss(f,x) for x in means[f])) < 1e-12:
            val = r"\textbf{"+val+"}"
        row.append(format_result(val, b, f))
    summary_rows.append(" & ".join(row)+r" \\")
save_table("profiles",summary_rows)

# Supplement H. Pair on the same user selection seed before aggregating across runs.
joint_methods = ["SCIF", "GSGCF-RU", "IFRU", "UnlearnRec", "Obliviate"]
def matched_runs(source, backbone, method, k=100):
    df = runs[(runs.source==source) & (runs.backbone==backbone)
              & (runs.method==method) & (runs.k==k)].set_index("seed").sort_index()
    assert df.index.tolist()==seeds
    return df

counts = {"requester_recall": 0, "requester_ndcg": 0}

for _, source, target in directions:
    for b in backbones:
        original=matched_runs(source,b,"Original")
        ref=matched_runs(source,b,"Retrain")
        for method in joint_methods:
            model=matched_runs(source,b,method)
            for col in counts:
                a=model[col].mean()
                counts[col] += int(abs(a-original[col].mean()) < abs(a-ref[col].mean()))
assert list(counts.values())==[32,28]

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
for run, seed in enumerate(seeds, 1):
    row=[str(run)]
    for b in backbones:
        for method in ["SCIF","Retrain"]:
            row.append(f"{matched_runs('comedy',b,method).at[seed,'seconds']:.3f}")
        row.append(f"{matched_runs('comedy',b,'SCIF').at[seed,'speedup']:,.1f}"+r"$\times$")
    for method in ["UltraRE","Retrain"]:
        row.append(f"{matched_runs('movies',backbones[0],method).at[seed,'requester_recall']:.4f}")
    rows.append(" & ".join(row)+r" \\")
save_table("paired_examples",rows)

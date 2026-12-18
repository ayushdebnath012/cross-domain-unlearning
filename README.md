# A Benchmark for Cross-Domain Recommendation Unlearning

Code and aggregate results for the WWW '27 Resource Track paper *A Benchmark for Cross-Domain Recommendation Unlearning*.

A user asks a cross-domain recommender to forget their history in one domain (the source) while keeping their history in the other (the target). The benchmark checks how well unlearning methods carry out this request on two cross-domain backbones. It reports four aspects:

| Aspect | Measure |
|---|---|
| Unlearning effectiveness | AUROC of a membership inference attack that predicts source membership from target scores (0.5 is chance) |
| Ranking agreement | Top-k overlap with the retrained model |
| Recommendation utility | Recall and NDCG at k = 20, 50 and 100, for selected users and for 128 other users |
| Unlearning efficiency | Unlearning time and speedup over retraining |

**Design.** Four deletion directions: Comedy ↔ Drama on MovieLens 10M and Books ↔ Movies on Douban. Two backbones: DGCDR, and our reduced reconstruction of DCD-XRec. Five independent runs, each selecting a random 5% of eligible users. The benchmark compares seven methods with Original (before deletion) and Retrain (same initialization, retained data). The aggregate files also keep an independent retrain (new initialization), which the paper's tables omit. Partitioned methods are compared with full rebuilds of their own ensembles.

| Family | Methods |
|---|---|
| Partitioned (two shards) | RecEraser, UltraRE |
| Approximate unlearning | SCIF, GSGCF-RU, IFRU, UnlearnRec, Obliviate |

All methods are our adaptations to cross-domain graph models, not the authors' released code.

## Repository layout

```
pipeline/   data preparation, training, unlearning, evaluation and checks
evidence/   aggregate results from the paper's runs, plus scripts that rebuild its tables and figures
```

## Rebuild the paper's tables and figures (no GPU)

These scripts read only the aggregate files in `evidence/`.

```sh
pip install numpy pandas matplotlib
python evidence/paper_tables.py tables     # LaTeX tables in tables/
python evidence/paper_figures.py figures   # PDF and SVG figures in figures/
```

`paper_tables.py` checks that each setting has all five runs before writing a table.

## Rerun the benchmark

### 1. Environment

The paper's runs used PyTorch 2.8.0 (CUDA 12.8), NumPy 2.0.2 and pandas 2.2.3 on one NVIDIA B300. The code also runs on CPU, slowly.

```sh
pip install -r requirements.txt
pip install --no-deps recbole==1.0.1 colorlog colorama texttable thop
```

RecBole 1.0.1 pins old versions of its dependencies, so install it with `--no-deps`. pip may print a version warning; you can ignore it.

DGCDR comes from its authors' release at a fixed revision. It is downloaded during setup, not copied into this repository:

```sh
cd pipeline
REV=468c9c514e508e7c3bc78258805615a6d348af11
mkdir -p upstream
curl -fL https://codeload.github.com/WangYuhan-0520/DGCDR/tar.gz/$REV -o dgcdr.tar.gz
tar -xzf dgcdr.tar.gz -C upstream --strip-components=1 DGCDR-$REV/recbole_cdr
export PYTHONPATH=$PWD/upstream
```

Run every later command from `pipeline/`.

### 2. Data

This repository does not redistribute ratings. Download them from their original sources:

- **MovieLens 10M:** `ml-10m.zip` from [GroupLens](https://files.grouplens.org/datasets/movielens/ml-10m.zip). Expected SHA-256: `813c411ccb6122564edfe752e7f80c4dcc5aa25fa94c93622f6877a7ba252862`.
- **Douban:** the archive linked under *Douban data* in the [DGRec repository](https://github.com/DeepGraphLearning/RecommenderSystems/tree/master/socialRec#douban-data). It must contain `Douban/book/douban_book.tsv` and `Douban/movie/douban_movie.tsv`. Save it as `douban.gz` in an empty directory. The archive used for the paper has SHA-256 `8c2106750f457c8770d125718041f518ab088b6f8696c21c5e1764d85ff6a993`.

```sh
python prepare.py --raw /path/to/ml-10m.zip --output data
python prepare_douban.py douban --raw /path/to/douban_dir --output data
python verify_split.py
```

`prepare.py` rejects any archive with a different hash. Both scripts write `data/<dataset>.npz` and `data/<dataset>.json`. User IDs are replaced with hashed pseudonyms. The JSON files record the source, hashes, split cutoffs and counts. Compare them with `evidence/movielens_split.json` and `evidence/douban_split.json`: MovieLens should retain 4,434 users and Douban 4,182. `verify_split.py` checks the MovieLens split: disjoint genre catalogs, unique user–item pairs, warm test users and items, and eligibility counts.

### 3. Run and collect

```sh
export OMP_NUM_THREADS=1 CDR_THREADS=1
python graph_run.py          # every dataset, direction, draw, backbone and stage
python check_cohort.py       # cohort sizes and deleted interactions -> cohorts.csv
python collect_graph.py      # per-trial records and paired 95% t-intervals
python verify_rankings.py    # recheck saved rankings against held-out items
python audit_checks.py       # recheck attack AUROCs and top-k overlaps
python collect_completed.py  # training schedules -> completed_training_fits.csv
python summarize.py          # method-means.csv and shards.csv
```

`graph_run.py` can run one part of the design at a time. This is how the paper's 40 jobs were spread over 12 parallel workers:

```sh
python graph_run.py --datasets douban --directions 0 --seeds 17 --backbones DGCDR
```

| Option | Values (default: all) |
|---|---|
| `--datasets` | `movielens`, `douban` |
| `--directions` | `0` deletes the first domain (Comedy, Books); `1` deletes the second (Drama, Movies) |
| `--seeds` | user selections for the five runs, `17 29 43 71 103` |
| `--backbones` | `DGCDR`, `DCD-XRec-reproduction` |
| `--stages` | `base` (Original and both retrains), `updates` (approximate methods), `RecEraser`, `UltraRE` |

Finished stages are skipped, so an interrupted run can be resumed. Results go to `graph_results/` and model checkpoints to `cache/`. The collection scripts write `per_seed.csv`, `paired_comparisons.csv`, `cohorts.csv`, `completed_training_fits.csv`, `auc_sensitivity.csv`, `method-means.csv` and `shards.csv` to `graph_results/`. These correspond to the files in `evidence/`. The `seed` column identifies the run.

Workers shared one GPU, so absolute times depend on load. Each speedup compares an update with its matching retraining run in the same draw.

| File | Contents |
|---|---|
| `benchmark.py` | Request sampling, evaluation metrics, membership attack |
| `training.py` | Training schedules and validation-based epoch selection |
| `dgcdr.py` | Wrapper around the released DGCDR model |
| `dcd_xrec.py` | Reduced DCD-XRec reconstruction |
| `graph_run.py` | Runs the benchmark |
| `graph_updates.py` | Approximate unlearning methods |
| `graph_ensemble.py` | RecEraser and UltraRE |

## Evidence files

| File | Contents |
|---|---|
| `per_seed.csv` | 1,680 records: 4 directions × 2 backbones × 5 draws × 14 models (including references) × 3 cutoffs. Times repeat across cutoffs. |
| `paired_comparisons.csv` | Within-draw differences from the matching reference, with 95% t-intervals over the five draws |
| `method-means.csv` | Means over all 40 trials per method and cutoff, with median time and speedup |
| `cohorts.csv` | Eligible users, selected users, audit pairs and deleted source interactions per draw |
| `shards.csv` | Shards affected by each partitioned request |
| `completed_training_fits.csv` | Schedule, selected epoch and optimizer steps for each of the 600 fits |
| `auc_sensitivity.csv` | Attack AUROC from probabilities and from raw logits |
| `config.json` | Model, training and run settings |
| `movielens_split.json`, `douban_split.json` | Data sources, hashes, split cutoffs and counts |

Recall, NDCG, overlap and AUROC are on a 0–1 scale. Selected users' utility is measured in the retained target domain, so it does not measure erasure directly. The attack is one score-based classifier, and chance AUROC does not guarantee privacy. Draws can share users.

## License

Code and aggregate results are released under the MIT License (see `LICENSE`). MovieLens and Douban remain subject to their providers' terms. DGCDR is downloaded from its authors' repository and is not covered by this license.

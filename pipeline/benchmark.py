"""Shared sampling and evaluation functions for the two graph models."""


from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATASET_DOMAINS = {"movielens": ("comedy", "drama"), "douban": ("books", "movies")}

SEEDS = (17, 29, 43, 71, 103)
CUTOFFS = (20, 50, 100)
TOP = max(CUTOFFS)
REQUEST_FRACTION = 0.05


def subset(rows, users, keep=True):
    return rows[np.isin(rows[:, 0], users) == keep]


def cohorts(data, seed, domains):
    counts = np.column_stack([
        np.bincount(data[f"{domain}_train"][:, 0], minlength=len(data["users"]))
        for domain in domains
    ])
    eligible = np.flatnonzero((counts > 0).all(axis=1))
    for domain in domains:
        eligible = np.intersect1d(eligible, np.unique(data[f"{domain}_test"][:, 0]))
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(eligible)
    size = len(eligible) // 8
    # Sample from all eligible users before reserving any audit roles.
    n = round(REQUEST_FRACTION * len(eligible))
    request, shadow, shadow_pool, audit_pool = np.split(shuffled, [n,n+size,n+3*size])
    if size < 2 or len(audit_pool) < n or n < 2:
        raise ValueError("Too few eligible users for disjoint membership audit roles")
    lengths = np.log1p(counts)

    def match(members, candidates):
        distances = cdist(lengths[members], lengths[candidates])
        _, matched = linear_sum_assignment(distances)
        return candidates[matched]

    shadow_negative = match(shadow, shadow_pool)
    negative = match(request, audit_pool)
    return {"eligible": eligible, "requester_pool": eligible, "requesters": request,
            "shadow_members": shadow, "shadow_pool": shadow_pool,
            "shadow_nonmembers": shadow_negative, "audit_pool": audit_pool,
            "audit_nonmembers": negative}


class Samples:
    def __init__(self, rows, n_items):
        self.rows = rows
        self.catalog = [np.unique(rows[rows[:, 2] == d, 1]) for d in range(2)]
        self.n_items = n_items
        self.seen = np.sort(rows[:, 0] * n_items + rows[:, 1])

    def epoch(self, rng, positive_rows=None):
        rows = self.rows if positive_rows is None else positive_rows
        chunks = []
        for domain, items in enumerate(self.catalog):
            positives = rows[rows[:, 2] == domain]
            if len(positives) == 0 or len(items) < 2:
                continue
            users, items_positive, _ = positives.T
            negative = rng.choice(items, len(positives))
            # Drop saturated users if resampling cannot find an unobserved item.
            for _ in range(32):
                positions = np.minimum(np.searchsorted(self.seen, users * self.n_items + negative),
                                       len(self.seen) - 1)
                invalid = self.seen[positions] == users * self.n_items + negative
                if not invalid.any():
                    break
                negative[invalid] = rng.choice(items, invalid.sum())
            positions = np.minimum(np.searchsorted(self.seen, users * self.n_items + negative),
                                   len(self.seen) - 1)
            valid = self.seen[positions] != users * self.n_items + negative
            chunks.append(np.column_stack([users, items_positive, negative,
                                           positives[:, 2]])[valid])
        if not chunks:
            return torch.empty((0, 4), dtype=torch.long)
        triples = np.concatenate(chunks)
        return torch.from_numpy(triples[rng.permutation(len(triples))])


def timed(function, *args, **kwargs):
    start = perf_counter()
    value = function(*args, **kwargs)
    return value, perf_counter() - start


def group_items(rows):
    grouped = {}
    for user, item in rows:
        grouped.setdefault(int(user), set()).add(int(item))
    return grouped


def rank_vectors(vectors, item_vectors, users, items, train_items):
    top_items, top_scores = [], []
    for user_batch, vector_batch in zip(np.array_split(users, max(1, (len(users) + 31) // 32)),
                                        np.array_split(vectors, max(1, (len(users) + 31) // 32))):
        scores = vector_batch @ item_vectors.T
        for index, user in enumerate(user_batch):
            seen = np.array(sorted(train_items.get(user, ())), dtype=np.int64)
            scores[index, np.searchsorted(items, seen)] = -np.inf
        # Sort by the actual score. Break exact ties by item ID, including at k.
        threshold = np.partition(scores,-TOP,axis=1)[:,-TOP]
        shortlist = np.empty((len(user_batch),TOP), dtype=np.int64)
        for index,(row,limit) in enumerate(zip(scores,threshold)):
            above = np.flatnonzero(row>limit)
            tied = np.flatnonzero(row==limit)
            selected = np.concatenate((above,tied[:TOP-len(above)]))
            shortlist[index] = selected[np.lexsort((items[selected], -row[selected]))]
        top = np.take_along_axis(scores, shortlist, axis=1)
        if not np.isfinite(top).all():
            raise ValueError("A scored user has fewer than 100 unseen candidates")
        top_items.append(items[shortlist])
        top_scores.append(top)
    return np.vstack(top_items), np.vstack(top_scores)


def features(scores):
    return np.column_stack([scores, scores[:, :-1] - scores[:, 1:]])


def audit(scores, indices, roles):
    members = indices[roles["shadow_members"]]
    negatives = indices[roles["shadow_nonmembers"]]
    y = np.r_[np.ones(len(members)), np.zeros(len(negatives))]
    return {k:make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000)).fit(
            features(scores[np.r_[members, negatives], :k]), y) for k in CUTOFFS}


def measure(name, result, ref, auditor, indices, roles, truth, other, seconds, denominator):
    ids,scores = result
    assert ids.shape==ref[0].shape==scores.shape and ids.shape[1]==TOP
    assert (np.diff(scores,axis=1)<=0).all()
    request = roles["requesters"]
    n = len(request)
    measured = np.r_[request, other]
    matches = np.array([[item in truth[user] for item in row]
                        for user,row in zip(measured, ids[indices[measured]])])
    sizes = np.array([len(truth[user]) for user in measured])
    weights = 1 / np.log2(np.arange(2, TOP+2))
    labels = np.r_[np.ones(n),np.zeros(n)]
    cases = indices[np.r_[request,roles["audit_nonmembers"]]]
    row = dict(method=name,seconds=seconds,speedup=None if seconds is None else denominator/seconds)
    for k in CUTOFFS:
        cut = matches[:,:k]
        ndcg = (cut @ weights[:k]) / np.cumsum(weights)[np.minimum(sizes,k)-1]
        recall = cut.sum(axis=1) / sizes
        overlap = np.mean([len(set(ids[i,:k]) & set(ref[0][i,:k]))/k for i in indices[request]])
        probs = auditor[k].predict_proba(features(scores[cases,:k]))[:,1]
        suffix = "" if k==20 else "_"+str(k)
        metrics = dict(requester_recall=recall[:n].mean(), requester_ndcg=ndcg[:n].mean(),
                       other_ndcg=ndcg[n:].mean(), other_recall=recall[n:].mean(),
                       fidelity=overlap, auc=roc_auc_score(labels,probs),
                       requester_hits=int(cut[:n].sum()),requesters_hit=int(cut[:n].any(axis=1).sum()))
        row.update({key+suffix:val for key,val in metrics.items()})
    return row

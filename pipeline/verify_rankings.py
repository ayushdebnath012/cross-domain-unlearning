"""Independently check saved recommendation lists against the chronological split."""
from collections import defaultdict
from math import log2,fsum,isclose
import json
import numpy as np
import pandas as pd

from collect_graph import OUT,ROOT,CUTOFFS,METHODS

def groups(pairs):
    result = defaultdict(set)
    for u,i in pairs:
        result[u].add(i)
    return result

def check(run):
    count = 0
    hits_by_pair = defaultdict(list)
    for dataset,ds in run.groupby("dataset"):
        with np.load(ROOT/"data"/(dataset+".npz")) as archive:
            data = dict(archive)
        user_index = {key:i for i,key in enumerate(data["users"].tolist())}
        for target,frame in ds.groupby("target"):
            train = groups(data[target+"_train"])
            test = groups(data[target+"_test"])
            pool = set(data[target+"_train"][:,1])
            for (source,seed),task in frame.groupby(["source","seed"]):
                label = f"{dataset}-{source}-{seed}"
                m = json.loads((OUT/"manifests"/(label+".json")).read_text())
                req = [user_index[key] for key in m["role_ids"]["requesters"]]
                other = [user_index[key] for key in m["other_evaluation_ids"]]
                assert all(test[u] and test[u]<=pool-train[u] for u in req+other)
                for row in task.itertuples():
                    path = OUT/"rankings"/f"{label}-{row.backbone}-{row.method}.npz"
                    with np.load(path) as archive:
                        scores = archive["scores"]
                        assert np.isfinite(scores).all() and (np.diff(scores,axis=1)<=0).all()
                        ranks = dict(zip(archive["users"],archive["items"].tolist()))
                    assert all(len(ids)==len(set(ids))==100 and set(ids)<=pool
                               and not train[u].intersection(ids) for u,ids in ranks.items())
                    if dataset=="movielens" and row.method in METHODS:
                        for u in req:
                            for j,item in enumerate(ranks[u],1):
                                if item in test[u]:
                                    hits_by_pair[(target,u,item)].append((seed,row.backbone,row.method,j))
                    for k in CUTOFFS:
                        suffix = "" if k==20 else "_"+str(k)
                        for cohort,users in [("requester",req),("other",other)]:
                            ndcg,recall,hits = [],[],[]
                            for u in users:
                                positions = [j for j,i in enumerate(ranks[u][:k],1) if i in test[u]]
                                hits.append(len(positions))
                                recall.append(len(positions)/len(test[u]))
                                ideal = fsum(1/log2(j+1) for j in range(1,min(k,len(test[u]))+1))
                                ndcg.append(fsum(1/log2(j+1) for j in positions)/ideal)
                            for field,vals in [("ndcg",ndcg),("recall",recall)]:
                                expected = getattr(row,cohort+"_"+field+suffix)
                                assert isclose(expected,fsum(vals)/len(vals),abs_tol=1.e-12), (path,k,cohort,field)
                            if cohort=="requester":
                                assert sum(hits)==getattr(row,"requester_hits"+suffix)
                                assert sum(bool(v) for v in hits)==getattr(row,"requesters_hit"+suffix)
                        count += 1
    if len(run[run.dataset=="movielens"])==280:
        events=[]
        for i,((target,_,_),hits) in enumerate(sorted(hits_by_pair.items()),1):
            for seed,model,method,rank in sorted(hits):
                events.append(dict(pair=i,target=target,seed=seed,backbone=model,method=method,rank=rank))
        pd.DataFrame(events,columns=["pair","target","seed","backbone","method","rank"]).to_csv(
            OUT/"movielens_hits.csv",index=False)
    print(f"Checked {len(run)} lists of rankings and {count} cutoff evaluations against held-out items.")

if __name__ == "__main__":
    runs=pd.concat([pd.read_csv(path) for path in sorted((OUT/"runs").glob("*.csv"))],ignore_index=True)
    check(runs)

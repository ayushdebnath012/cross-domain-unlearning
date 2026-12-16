"""Validate the requester sample before training and report its actual size."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from collect_graph import ROOT, OUT, SEEDS
from benchmark import DATASET_DOMAINS

def main():
    records=[]
    for ds, domains in DATASET_DOMAINS.items():
        if not (ROOT/"data"/(ds+".npz")).exists():
            continue
        with np.load(ROOT/"data"/(ds+".npz")) as data:
            identities=data["users"]
            common=set.intersection(*(set(data[f"{d}_{split}"][:,0]) for d in domains for split in ("train","test")))
            eligible=identities[sorted(common)]
            count=round(len(common)*.05)
            for seed in SEEDS:
                sample=np.random.default_rng(seed).permutation(eligible)[:count]
                for source,target in [domains,domains[::-1]]:
                    filename=f"{ds}-{source}-{seed}.json"
                    manifest=json.loads((OUT/"manifests"/filename).read_text())
                    roles=manifest["role_ids"]
                    assert set(roles["eligible"])==set(roles["requester_pool"])==set(eligible)
                    assert np.array_equal(sample,roles["requesters"])
                    assert manifest["eligible"]==manifest["pool"]==len(eligible)
                    assert manifest["requester_n"]==manifest["negative_n"]==count
                    separated=[set(roles[key]) for key in ["requesters","audit_nonmembers","shadow_members","shadow_nonmembers"]]
                    assert sum(map(len,separated))==len(set.union(*separated))
                    assert set.union(*separated)<=set(eligible)
                    assert not set(manifest["other_evaluation_ids"])&set.union(*separated)
                    idx=np.flatnonzero(np.isin(identities,sample))
                    def interactions(domain,split):
                        return int(np.isin(data[f"{domain}_{split}"][:,0],idx).sum())
                    deleted=interactions(source,"train")
                    target_test=interactions(target,"test")
                    assert deleted==manifest["delete_n"] and target_test==manifest["requester_target_test_n"]
                    records.append(dict(dataset=ds,source=source,target=target,seed=seed,eligible=len(eligible),
                        requesters=count,actual_pct=count*100/len(eligible),audit_pairs=count,
                        shadow_per_class=manifest["shadow_per_class"],deleted_training_events=deleted,
                        source_pct_deleted=manifest["delete_source_pct"],
                        requester_target_train_kept=interactions(target,"train"),requester_target_test=target_test))
    df=pd.DataFrame(records)
    df.to_csv(OUT/"cohorts.csv",index=False)
    print(df.groupby(["dataset","source"]).agg({"requesters":"first","eligible":"first",
        "actual_pct":"first","requester_target_test":["min","max"],"deleted_training_events":["min","max"]}).to_string())
if __name__=="__main__":
    main()

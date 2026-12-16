"""Verify disjoint genre catalogs, unique user-item pairs, warm splits and eligibility."""
from pathlib import Path
import json
import numpy as np
from prepare import DOMAINS

def verify():
    root=Path(__file__).resolve().parent
    metadata=json.loads((root/"data/movielens.json").read_text())
    with np.load(root/"data/movielens.npz") as data:
        users,tag=data["users"],data["item_domain"]
        assert len(users)==len(set(users))==metadata["retained_users"]
        eligible=set(range(len(users)))
        for domain,label in enumerate(DOMAINS):
            seen=set()
            stats=metadata["domains"][label]
            for split in ("train","validation","test"):
                rows=data[label+"_"+split]
                assert (tag[rows[:,1]]==domain).all()
                keys=set(rows[:,0]*len(tag)+rows[:,1])
                assert len(keys)==len(rows)==stats[split] and seen.isdisjoint(keys)
                seen.update(keys)
                u,i=map(set,rows.T)
                if split=="train":
                    warm_u,warm_i=u,i
                    assert len(warm_i)==stats["train_items"]
                else:
                    assert u<=warm_u and i<=warm_i
                if split!="validation":
                    eligible &= u
        assert len(eligible)==metadata["eligible_before_audit_reservation"]
        print("Verified disjoint catalogs, unique positives, warm evaluation and eligibility for",len(eligible),"users.")

if __name__=="__main__":
    verify()

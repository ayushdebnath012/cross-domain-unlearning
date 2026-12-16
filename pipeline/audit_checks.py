"""Validate frozen membership attacks and overlaps using the saved ranked outputs."""
import json
from scipy.special import expit
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from collect_graph import ROOT,OUT,CUTOFFS

def verify(frame):
    checks=0
    comparisons=[]
    for ds,part in frame.groupby("dataset"):
        with np.load(ROOT/"data"/(ds+".npz")) as data:
            userids = data["users"].tolist()
        for (source,seed,model,family),group in part.groupby(["source","seed","backbone","family"]):
            key=f"{ds}-{source}-{seed}"
            m=json.loads((OUT/"manifests"/(key+".json")).read_text())["role_ids"]
            original = "Original" if family=="joint" else family+" original"
            retrain = "Retrain" if family=="joint" else family+" retrain"
            def load(method):
                with np.load(OUT/"rankings"/f"{key}-{model}-{method}.npz") as z:
                    return z["users"],z["items"],z["scores"]
            users,_,before = load(original)
            refusers,ref,_ = load(retrain)
            assert np.array_equal(users,refusers)
            pos = {userids[u]:i for i,u in enumerate(users)}
            def select(role):
                return [pos[uid] for uid in m[role]]
            shadow = select("shadow_members")+select("shadow_nonmembers")
            train_y = np.repeat([1.,0.],len(shadow)//2)
            req=select("requesters")
            test = req+select("audit_nonmembers")
            for k in CUTOFFS:
                def features(scores):
                    raw = scores[:,:k]
                    return np.hstack((raw,-np.diff(raw,axis=1)))
                design = features(before[shadow])
                normalizer = StandardScaler()
                xs = normalizer.fit_transform(design)
                model_fit = LogisticRegression(C=1,max_iter=1000).fit(xs,train_y)
                assert np.isfinite(model_fit.coef_).all() and model_fit.n_iter_[0]<1000
                suffix = "" if k==20 else f"_{k}"
                for row in group.itertuples():
                    order,items,scores=load(row.method)
                    assert np.array_equal(order,users)
                    overlap = sum(len(set(items[i,:k]) & set(ref[i,:k])) for i in req)/(k*len(req))
                    assert np.isclose(overlap,getattr(row,"fidelity"+suffix))
                    # Sum feature products directly and compute AUROC by counting concordant pairs.
                    x = normalizer.transform(features(scores[test]))
                    logits = np.sum(x*model_fit.coef_[0],axis=1)+model_fit.intercept_[0]
                    assert np.isfinite(logits).all()
                    # The benchmark scores probabilities. Finite precision can tie different logits.
                    def concordance(values):
                        delta=values[:len(req),None]-values[None,len(req):]
                        return float(np.mean((delta>0)+.5*(delta==0)))
                    prob=expit(logits)
                    assert np.allclose(prob,model_fit.predict_proba(x)[:,1],atol=1e-12,rtol=1e-12)
                    auc=concordance(prob)
                    continuous_auc=concordance(logits)
                    assert np.isclose(auc,getattr(row,"auc"+suffix),rtol=0,atol=1.e-12), (key,model,row.method,k,auc)
                    comparisons.append(dict(dataset=ds,source=source,target=row.target,seed=seed,backbone=model,
                         method=row.method,k=k,probability_auc=auc,logit_auc=continuous_auc,
                         logit_minus_probability=continuous_auc-auc,
                         saturated_probabilities=int(np.count_nonzero((prob==1)|(prob==0)))))
                    checks+=1
    comparison=pd.DataFrame(comparisons)
    comparison.to_csv(OUT/"auc_sensitivity.csv",index=False)
    print("Probability and logit AUC differences above 1e-12:", int(comparison.logit_minus_probability.abs().gt(1e-12).sum()))
    print(f"Checked {checks} AUROCs and top-k overlaps.")

if __name__=="__main__":
    data = pd.concat([pd.read_csv(p) for p in sorted((OUT/"runs").glob("*.csv"))],ignore_index=True)
    verify(data)

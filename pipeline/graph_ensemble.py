"""Two partitioned cross-domain adaptations with independent full-bank references."""
import numpy as np
import dcd_xrec
from types import SimpleNamespace
from sklearn.cluster import KMeans
import torch
from torch import nn
from torch.nn import functional as F

import dgcdr
from graph_run import DEVICE, deleted, record, timed
from training import monitor_for
from benchmark import Samples, audit, rank_vectors


def train_component(ctx, rows, seed, label):
    train = ctx.training
    monitor = monitor_for(ctx, rows, seed, label)
    # Vectorized on-device sampling preserves within-domain negative exclusion.
    if ctx.module == dgcdr:
        model,layout = dgcdr.make_model(rows,ctx.source,ctx.n_users,ctx.n_items,seed)
        fitted = SimpleNamespace(model=model,data=layout)
        user_ids = torch.as_tensor(layout.user_index,device=DEVICE)
        item_ids = torch.as_tensor(layout.item_index,device=DEVICE)
    else:
        model = dcd_xrec.Reconstruction(ctx.n_users,ctx.n_items,seed).to(DEVICE)
        graphs,histories = dcd_xrec.graph_state(rows,ctx.n_users,ctx.n_items)
        fitted = SimpleNamespace(model=model,graphs=graphs,histories=histories)
    opt = torch.optim.Adam(model.parameters(),lr=train["lr"])
    domains = []
    for d in (ctx.source,ctx.target):
        table = torch.as_tensor(rows[rows[:,2]==d],device=DEVICE)
        catalog = torch.unique(table[:,1])
        if int(torch.bincount(table[:,0]).max()) >= len(catalog):
            raise ValueError("A shard user has no valid negative")
        keys = (table[:,0]*ctx.n_items+table[:,1]).sort().values
        domains.append((table,catalog,keys))
    size = train["batch_size"]
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    for epoch in range(1, train["epochs"]+1):
        model.train()
        samples = []
        for table,catalog,keys in domains:
            idx = torch.randperm(len(table),device=DEVICE,generator=rng)
            u,p,d = table[idx].T
            n = catalog[torch.randint(len(catalog),(len(u),),device=DEVICE,generator=rng)]
            while True:
                proposed = u*ctx.n_items+n
                loc = torch.searchsorted(keys,proposed).clamp_max(len(keys)-1)
                bad = torch.where(keys[loc]==proposed)[0]
                if not len(bad):
                    break
                n[bad] = catalog[torch.randint(len(catalog),(len(bad),),device=DEVICE,generator=rng)]
            samples.append(torch.stack([u,p,n,d],1))
        if ctx.module == dgcdr:
            batches = [part.split(size) for part in samples]
            for j in range(max(map(len,batches))):
                interaction = {}
                for name,parts in zip(("source","target"),batches):
                    u,p,n,_ = parts[j%len(parts)].T
                    interaction[name+"_u"] = user_ids[u]
                    interaction[name+"_i"] = item_ids[p]
                    interaction["neg_"+name+"_i"] = item_ids[n]
                opt.zero_grad()
                loss = sum(model.calculate_loss(interaction))
                loss.backward()
                opt.step()
                monitor.steps += 1
        else:
            batch = torch.cat(samples)
            for chunk in batch[torch.randperm(len(batch),device=DEVICE,generator=rng)].split(size):
                opt.zero_grad()
                loss = model.loss(chunk,graphs,histories)
                loss.backward()
                opt.step()
                monitor.steps += 1
        if not torch.isfinite(loss):
            raise ValueError("Non-finite shard objective")
        if monitor.epoch(fitted, opt, epoch, loss):
            break
    monitor.restore(model, opt)
    ctx.fit_log.append(monitor.summary())
    model.eval()
    return fitted


def partition(ctx, rows, method):
    # Only target training interactions determine routes. Recomputing from
    # permitted data therefore yields identical assignments after deletion.
    rng = np.random.default_rng(ctx.seed)
    target = rows[rows[:,2] == ctx.target]
    sketch = rng.normal(size=(ctx.n_items,16)).astype(np.float32)
    profiles = np.zeros((ctx.n_users,16),dtype=np.float32)
    np.add.at(profiles,target[:,0],sketch[target[:,1]])
    active = np.unique(target[:,0])
    profiles /= np.maximum(np.linalg.norm(profiles,axis=1,keepdims=True),1.e-7)
    x = profiles[active]
    km = KMeans(n_clusters=2,n_init=3,random_state=ctx.seed).fit(x)
    centers = km.cluster_centers_
    for _ in range(6):
        cost = ((x[:,None]-centers[None])**2).sum(-1)
        if method == "UltraRE":
            # Entropic transport with uniform user mass and equal shard mass.
            plan = np.exp(-cost/0.1)
            for _ in range(15):
                plan /= plan.sum(1,keepdims=True)
                plan *= (len(x)/2)/plan.sum(0,keepdims=True)
            centers = (plan.T@x)/plan.sum(0)[:,None]
            ordering = np.argsort(plan[:,1]-plan[:,0],kind="stable")
        else:
            ordering = np.argsort(cost[:,0]-cost[:,1],kind="stable")
            centers = np.stack([x[part].mean(0) for part in np.array_split(ordering,2)])
    route = rng.integers(0,2,ctx.n_users)
    for shard,part in enumerate(np.array_split(ordering,2)):
        route[active[part]] = shard
    return route


@torch.no_grad()
def representations(ctx, trained):
    if ctx.module == dgcdr:
        u,i = trained.model.get_restore_e()
        return u[trained.data.user_index], i[trained.data.item_index]
    return trained.model.predict(torch.arange(ctx.n_users,device=DEVICE),ctx.target,
                                 trained.graphs,trained.histories)


def combine(ctx, rows, components, method):
    # Query-ready score combination. Attention over component user factors
    # or logistic stacking of component scores. Refit from a fixed seed.
    torch.manual_seed(ctx.seed+555)
    rng = np.random.default_rng(ctx.seed+555)
    train = rows[rows[:,2]==ctx.target]
    sample = train[rng.choice(len(train),min(len(train),16384),replace=False)]
    triples = Samples(train,ctx.n_items).epoch(rng,sample).to(DEVICE)
    u,p,n = triples[:,:3].T
    users = torch.stack([m[0] for m in components],1)
    items = torch.stack([m[1] for m in components],1)
    positive = (users[u]*items[p]).sum(-1)
    negative = (users[u]*items[n]).sum(-1)
    if method=="RecEraser":
        attention = nn.Sequential(nn.Linear(users.size(-1),16),nn.Tanh(),nn.Linear(16,1)).to(DEVICE)
        opt = torch.optim.Adam(attention.parameters(),lr=0.02)
        for _ in range(24):
            w = attention(users[u]).squeeze(-1).softmax(-1)
            loss = F.softplus(((negative-positive)*w).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        weights = attention(users).squeeze(-1).softmax(-1).detach()
        bias = torch.zeros((),device=DEVICE)
    else:
        stack = nn.Linear(2,1).to(DEVICE)
        nn.init.constant_(stack.weight,0.5)
        nn.init.zeros_(stack.bias)
        opt = torch.optim.Adam(stack.parameters(),lr=0.03)
        for _ in range(32):
            loss = F.softplus(-stack(positive)).mean() + F.softplus(stack(negative)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        weights = stack.weight.detach().expand(len(users),-1)
        bias = stack.bias.detach().squeeze()
    users = (users * weights[:,:,None]).flatten(1)
    items = items.flatten(1)
    return torch.cat([users,torch.ones_like(users[:,:1])],1),torch.cat(
        [items,bias.expand(len(items),1)],1)


def bank(ctx, method, phase, previous=None):
    if phase=="original":
        rows = ctx.original
    else:
        rows = deleted(ctx.original,ctx.roles["requesters"],ctx.source)
    routes = partition(ctx,rows,method)
    affected = set(routes[ctx.roles["requesters"]])
    components = []
    for j in range(2):
        if previous is not None and j not in affected:
            assert np.array_equal(routes,previous[2])
            components.append(previous[0][j])
        else:
            shard = rows[routes[rows[:,0]]==j]
            model = train_component(ctx,shard,ctx.seed+100+j,f"{method} {phase} shard {j}")
            components.append(representations(ctx,model))
    return components,combine(ctx,rows,components,method),routes,len(affected)


def ensemble(ctx,method):
    original,prep = timed(bank,ctx,method,"original")
    reference,duration = timed(bank,ctx,method,"reference")
    adapted,seconds = timed(bank,ctx,method,"update",original)
    def evaluate(fitted):
        u,i = fitted[1]
        return rank_vectors(u[ctx.users].cpu().numpy(),i[ctx.items].cpu().numpy(),
                            ctx.users,ctx.items,ctx.seen)
    ref = evaluate(reference)
    prior = evaluate(original)
    updated = evaluate(adapted)
    attack = audit(prior[1],ctx.indices,ctx.roles)
    rows = []
    for name,out,cost,advance in [(method+" original",prior,None,prep),
                                  (method+" retrain",ref,duration,0),
                                  (method,updated,seconds,prep)]:
        row = record(ctx,name,out,ref,attack,cost,duration,advance,method)
        row["affected_shards"] = adapted[3]
        rows.append(row)
    return rows

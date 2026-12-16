"""Cross-domain update adapters with a common, differentiable graph interface."""
from types import SimpleNamespace
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import dgcdr
import dcd_xrec
from benchmark import Samples, audit, rank_vectors
from graph_run import CACHE, DEVICE, deleted, record, timed


def tensor(a):
    return torch.as_tensor(a, device=DEVICE, dtype=torch.long)


class GraphView(nn.Module):
    """Expose global identity order, regardless of DGCDR's internal overlap layout."""
    def __init__(self, ctx, rows, checkpoint):
        super().__init__()
        self.ctx = ctx
        self.is_dg = ctx.module == dgcdr
        if self.is_dg:
            self.model, self.layout = dgcdr.make_model(rows, ctx.source, ctx.n_users, ctx.n_items, ctx.seed)
            self.model.load_state_dict(checkpoint["state"])
            self.u = tensor(self.layout.user_index)
            self.i = tensor(self.layout.item_index)
            self.param_names = [f"{d}_{k}_embedding.weight"
                                for d in ("source","target") for k in ("user","item")]
        else:
            self.model = dcd_xrec.Reconstruction(ctx.n_users,ctx.n_items,ctx.seed).to(DEVICE)
            self.model.load_state_dict(checkpoint["state"])
            self.graphs, self.histories = dcd_xrec.graph_state(rows,ctx.n_users,ctx.n_items)
            self.param_names = ["users","items"]
        self.eval()
        self.model.requires_grad_(False)

    def parameters_global(self, mapping):
        if self.is_dg:
            return tuple(mapping[k][self.u if "user" in k else self.i].detach() for k in self.param_names)
        return (mapping["users"][self.ctx.source].detach(),mapping["items"].detach(),
                mapping["users"][self.ctx.target].detach(),mapping["items"].detach())

    def forward(self):
        if self.is_dg:
            _, su, si, tu, ti = self.model()
            return su[self.u], si[self.i], tu[self.u], ti[self.i]
        common, specific, items = self.model.encode(self.graphs)
        output = []
        for domain in (self.ctx.source,self.ctx.target):
            output.extend([common[domain] + specific[domain],items[domain]])
        return tuple(output)

    def evaluate(self, tables, inference=False):
        if self.is_dg:
            params = {}
            for name, values in zip(self.param_names,tables):
                ids = self.layout.users if "user" in name else self.layout.items
                params["model."+name] = F.pad(values[tensor(ids[1:])],(0,0,1,0))
        else:
            users = [tables[0],tables[2]]
            if self.ctx.source == 1:
                users.reverse()
            item_source = self.ctx.source_items[:,None]
            params = {"model.users":torch.stack(users),
                      "model.items":torch.where(item_source,tables[1],tables[3])}
            if inference:
                # Materialize the adjusted weights for fixed-seed reverse diffusion.
                with torch.no_grad():
                    self.model.users.copy_(params["model.users"])
                    self.model.items.copy_(params["model.items"])
                    return self.model.predict(tensor(self.ctx.users),self.ctx.target,self.graphs,self.histories)
        vectors = torch.func.functional_call(self, params, ())
        if inference:
            return vectors[2][tensor(self.ctx.users)], vectors[3]
        return vectors


def margins(vectors, triples):
    u,p,n = triples[:,:3].T
    return ((vectors[1][p] - vectors[1][n]) * vectors[0][u]).sum(-1)


def bpr(vectors, pairs):
    return sum(F.softplus(-margins(vectors[2*d:2*d+2],tr)).mean() for d,tr in enumerate(pairs))


def samples(ctx, rows, forget, rng):
    # Every deleted edge contributes once. The same retained triples measure
    # the change induced by rebuilding neighborhoods.
    old = Samples(ctx.original,ctx.n_items)
    removed = old.epoch(rng,forget).to(DEVICE)
    sampler = Samples(rows,ctx.n_items)
    pairs = []
    for d in (ctx.source,ctx.target):
        candidates = rows[rows[:,2] == d]
        local = candidates[np.isin(candidates[:,0],forget[:,0]) | np.isin(candidates[:,1],forget[:,1])]
        chosen = candidates[rng.choice(len(candidates),min(len(candidates),4096),replace=False)]
        local = local[rng.choice(len(local),min(len(local),4096),replace=False)]
        pairs.append(sampler.epoch(rng,np.unique(np.vstack((chosen,local)),axis=0)).to(DEVICE))
    if len(removed)!=len(forget):
        raise ValueError("A deletion edge lacks a valid negative")
    return removed,pairs


def influence(ctx, old, new, base, removed, pairs, selective):
    # Restricted Hessian over both user tables for SCIF. IFRU also updates
    # item tables and includes change in the retained graph's ranking loss.
    active = [0,2] if selective else [0,1,2,3]
    params = tuple(base[j].clone().requires_grad_() if j in active else base[j] for j in range(4))
    variables = [params[j] for j in active]
    before = old.evaluate(params)
    direct = F.softplus(-margins(before,removed)).mean()
    retained_loss = bpr(before,pairs)
    fraction = len(removed)/len(ctx.original)
    if selective:
        # Preserve the collaborative signal of the retained target positives.
        anchor = pairs[1][torch.isin(pairs[1][:,0],removed[:,0].unique())]
        correction = F.softplus(-margins(before[2:],anchor)).mean()
        objective = fraction * (direct - correction)
    else:
        objective = fraction * direct + (1-fraction) * (retained_loss - bpr(new.evaluate(params),pairs))
    rhs = torch.autograd.grad(objective,variables,retain_graph=True)
    masks = []
    for j in active:
        if selective:
            mask = torch.zeros((len(params[j]),1),device=DEVICE)
            mask[removed[:,0]] = 1
        else:
            mask = 1.0
        masks.append(mask)
    rhs = [g.detach()*m for g,m in zip(rhs,masks)]
    # Truncated damped inverse via Hessian-vector products on paired BPR.
    gradient = torch.autograd.grad(retained_loss + fraction*direct,variables,create_graph=True)
    v = rhs
    damping, step = 0.05, 1.0
    for _ in range(4):
        hv = torch.autograd.grad(gradient,variables,grad_outputs=v,retain_graph=True)
        v = [(x+step*(b-damping*x-h))*mask for x,b,h,mask in zip(v,rhs,hv,masks)]
    output = list(base)
    for j,change in zip(active,v):
        output[j] = base[j] + step*change
    return output


def obliterate(old,new,base,variance,removed,pairs):
    variables = [a.clone().requires_grad_() for a in base]
    predictions = old.evaluate(variables)
    loss = F.softplus(-margins(predictions,removed)).mean()
    grads = torch.autograd.grad(loss,variables,allow_unused=True)
    factors = []
    for j,(g,v) in enumerate(zip(grads,variance)):
        ids = removed[:,j%2].unique() if j<2 else pairs[1][:,j%2].unique()
        if j==2:
            ids = removed[:,0].unique()
        if g is None:
            g = torch.zeros_like(v)
        change = (0.001*g[ids]/(v[ids].sqrt()+1.e-5)).clamp(-0.03,0.03)
        u,s,vh = torch.linalg.svd(change,full_matrices=False)
        rank = min(len(s),4)
        factors.append((ids,nn.Parameter(u[:,:rank]*s[:rank]),nn.Parameter(vh[:rank])))
    def adapted():
        return [x.index_add(0,ids,a@b) for x,(ids,a,b) in zip(base,factors)]
    opt = torch.optim.Adam([p for _,a,b in factors for p in (a,b)],lr=0.003)
    teacher = [margins(predictions[2*d:],p).detach() for d,p in enumerate(pairs)]
    for _ in range(4):
        output = new.evaluate(adapted())
        loss = F.softplus(margins(output,removed)).mean()
        for d,p in enumerate(pairs):
            loss = loss + 5*F.mse_loss(margins(output[2*d:],p),teacher[d])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return adapted()


def aggregate_edges(ctx, edges, users, items):
    u,i = edges[:,:2].T
    du = torch.bincount(u,minlength=ctx.n_users).clamp_min(1)
    di = torch.bincount(i,minlength=ctx.n_items).clamp_min(1)
    w = (du[u]*di[i]).float().rsqrt()[:,None]
    return (torch.zeros_like(users).index_add(0,u,w*items[i]),
            torch.zeros_like(items).index_add(0,i,w*users[u]))


def pretrain(ctx,old,base):
    # Synthetic source deletions are sampled independently of the request.
    torch.manual_seed(ctx.seed+300)
    encoder = nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,16,bias=False)).to(DEVICE)
    opt = torch.optim.Adam(encoder.parameters(),lr=0.005)
    rng = np.random.default_rng(ctx.seed+300)
    s = ctx.original[ctx.original[:,2]==ctx.source]
    for _ in range(8):
        mock = s[rng.choice(len(s),min(2048,len(s)//10),replace=False)]
        triples = Samples(ctx.original,ctx.n_items).epoch(rng,mock).to(DEVICE)
        proposed = apply_encoder(ctx,encoder,base,triples)
        loss = F.softplus(margins(proposed,triples)).mean()
        loss = loss + 4*sum(F.mse_loss(v,x) for v,x in zip(proposed,base))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return encoder


def apply_encoder(ctx,encoder,base,removed):
    one = aggregate_edges(ctx,removed,*base[:2])
    two = aggregate_edges(ctx,removed,*one)
    result = list(base)
    for j in (0,1,2):
        ids = removed[:,j%2].unique()
        delta = encoder(torch.cat((base[j][ids],one[j%2][ids],two[j%2][ids]),1))
        result[j] = base[j].index_add(0,ids,-0.1*delta)
    return result


def learn_operator(ctx,new,base,old,removed,pairs,encoder):
    with torch.no_grad():
        reference = old.evaluate(base)
    if encoder is None:
        operators = [nn.Parameter(torch.eye(16,device=DEVICE)) for _ in range(3)]
        opt = torch.optim.Adam(operators,lr=0.01)
        def adapted():
            result = list(base)
            for j,op in enumerate(operators):
                idx = removed[:,j%2].unique()
                result[j] = base[j].index_copy(0,idx,base[j][idx] @ op)
            return result
    else:
        opt = torch.optim.Adam(encoder.parameters(),lr=0.002)
        def adapted():
            return apply_encoder(ctx,encoder,base,removed)
    for _ in range(5):
        predictions = new.evaluate(adapted())
        if encoder is None:
            # Random nonedges give the reference similarity for deleted pairs.
            u,p,n = removed[:,:3].T
            goal = (reference[0][u]*reference[1][n]).sum(-1)
            predicted = (predictions[0][u]*predictions[1][p]).sum(-1)
            loss = F.mse_loss(predicted,goal)
        else:
            loss = F.softplus(margins(predictions,removed)).mean() + bpr(predictions,pairs)
        for j in range(4):
            ids = pairs[j//2][:,j%2].unique()
            loss = loss + F.mse_loss(predictions[j][ids],reference[j][ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return adapted()


def update(ctx,checkpoint,old,base,method,encoder):
    retained = deleted(ctx.original,ctx.roles["requesters"],ctx.source)
    new = GraphView(ctx,retained,checkpoint)
    removed,pairs = samples(ctx,retained,ctx.forget,np.random.default_rng(ctx.seed+1))
    if method in ("SCIF","IFRU"):
        result = influence(ctx,old,new,base,removed,pairs,method=="SCIF")
    elif method=="Obliviate":
        result = obliterate(old,new,base,old.parameters_global(checkpoint["variance"]),removed,pairs)
    else:
        result = learn_operator(ctx,new,base,old,removed,pairs,encoder)
    with torch.no_grad():
        users, items = new.evaluate(result,inference=True)
        return users.cpu().numpy(),items[ctx.items].cpu().numpy()


def updates(ctx):
    checkpoint = torch.load(CACHE/(ctx.label+".pt"),weights_only=False,map_location=DEVICE)
    old = GraphView(ctx,ctx.original,checkpoint)
    ctx.source_items = torch.zeros(ctx.n_items,device=DEVICE,dtype=torch.bool)
    ctx.source_items[tensor(ctx.original[ctx.original[:,2]==ctx.source,1])] = True
    base = old.parameters_global(checkpoint["state"])
    auditor = audit(checkpoint["before"][1],ctx.indices,ctx.roles)
    rows = []
    for method in ("SCIF","IFRU","UnlearnRec","Obliviate","GSGCF-RU"):
        encoder,advance = (timed(pretrain,ctx,old,base) if method=="UnlearnRec" else (None,0))
        vectors,seconds = timed(update,ctx,checkpoint,old,base,method,encoder)
        out = rank_vectors(*vectors,ctx.users,ctx.items,ctx.seen)
        rows.append(record(ctx,method,out,checkpoint["reference"],auditor,seconds,
                           checkpoint["duration"],checkpoint["prep"]+advance))
    return rows

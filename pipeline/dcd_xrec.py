"""Independent DCD-XRec reconstruction from the RecSys 2026 public description."""
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from benchmark import Samples, rank_vectors

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONFIG = {"dimension": 16, "graph_layers": 2, "diffusion_steps": 8, "diffusion_weight": 0.1,
          "alignment_weight": 0.05, "conditioning_mix": 0.5, "inference_seed": 4307}


def graph_state(rows, n_users, n_items):
    graphs, has_history = [], []
    for domain in range(2):
        u, i = rows[rows[:, 2] == domain, :2].T
        size = n_users + n_items
        starts, ends = np.r_[u, n_users + i], np.r_[n_users + i, u]
        degree = np.bincount(starts, minlength=size).clip(min=1) ** -0.5
        weights = (degree[starts] * degree[ends]).astype(np.float32)
        graph = sp.csr_matrix((weights, (starts, ends)), shape=(size, size))
        graphs.append(torch.sparse_csr_tensor(
            graph.indptr.astype(np.int64), graph.indices.astype(np.int64), graph.data, size=(size, size)
        ))
        has_history.append(torch.from_numpy(np.bincount(u, minlength=n_users) > 0))
    return [a.to(DEVICE) for a in graphs], [h.to(DEVICE) for h in has_history]


class Reconstruction(nn.Module):
    def __init__(self, n_users, n_items, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.n_users = n_users
        d = CONFIG["dimension"]
        steps = CONFIG["diffusion_steps"]
        self.users = nn.Parameter(torch.randn(2, n_users, d) * 0.05)
        self.items = nn.Parameter(torch.randn(n_items, d) * 0.05)
        self.shared = nn.Linear(d, d, bias=False)
        self.specific = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(2))
        self.denoisers = nn.ModuleList(
            nn.Sequential(nn.Linear(3 * d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d)) for _ in range(2)
        )
        self.time = nn.Embedding(steps, d)
        self.register_buffer("alpha_bar", (1 - torch.linspace(0.03, 0.35, steps)).cumprod(0))

    def encode(self, graphs):
        layers = []
        for domain, graph in enumerate(graphs):
            initial = torch.cat((self.users[domain], self.items))
            propagation = initial
            combined = initial
            for _ in range(CONFIG["graph_layers"]):
                propagation = torch.sparse.mm(graph, propagation)
                combined = combined + propagation
            layers.append(combined / (CONFIG["graph_layers"] + 1))
        u = [v[:self.n_users] for v in layers]
        i = [v[self.n_users:] for v in layers]
        common = [self.shared(v) for v in u]
        specific = [layer(v) for layer, v in zip(self.specific, u)]
        return common, specific, i

    def predict_noise(self, x, common, specific, step, domain):
        return self.denoisers[domain](torch.cat((x, common + self.time(step), specific), dim=-1))

    def diffuse_loss(self, target, augmented, common, specific, domain):
        step = torch.randint(len(self.alpha_bar), (len(target),), device=DEVICE)
        a = self.alpha_bar[step, None]
        epsilon = torch.randn_like(target)
        clean = torch.cat((target, augmented)).detach()
        steps = step.repeat(2)
        noise = epsilon.repeat(2, 1)
        a = a.repeat(2, 1)
        noisy = a.sqrt() * clean + (1 - a).sqrt() * noise
        prediction = self.predict_noise(noisy, common.repeat(2, 1), specific.repeat(2, 1), steps, domain)
        return F.mse_loss(prediction, noise)

    def loss(self, batch, graphs, histories):
        common, specific, items = self.encode(graphs)
        loss = self.items.new_zeros(())
        for domain in range(2):
            examples = batch[batch[:, 3] == domain]
            if not len(examples):
                continue
            u, p, n = examples[:, :3].T
            user = common[domain][u] + specific[domain][u]
            loss = loss + F.softplus(((items[domain][n] - items[domain][p]) * user).sum(-1)).mean()
            cross = u[histories[1 - domain][u]]
            if not len(cross):
                continue
            own, own_specific = common[domain][cross], specific[domain][cross]
            shared_other, specific_other = common[1 - domain][cross], specific[1 - domain][cross]
            alignment = (1 - F.cosine_similarity(own, shared_other)).mean()
            separation = F.cosine_similarity(own, own_specific).square().mean()
            loss = loss + CONFIG["alignment_weight"] * (alignment + separation)
            clean = own + own_specific
            augmented = own_specific + 0.5 * (own + shared_other) + 0.05 * torch.randn_like(clean)
            loss = loss + CONFIG["diffusion_weight"] * self.diffuse_loss(
                clean, augmented, shared_other, specific_other, domain
            )
        return loss

    @torch.no_grad()
    def predict(self, users, domain, graphs, histories):
        common, specific, items = self.encode(graphs)
        own = common[domain][users] + specific[domain][users]
        cross = histories[1 - domain][users]
        if cross.any():
            others = users[cross]
            # Generate noise for every stable global identity. All paired
            # methods and seeds use the same inference noise for that identity.
            generator = torch.Generator(device=DEVICE).manual_seed(CONFIG["inference_seed"] + domain)
            z = torch.randn((self.n_users, own.size(1)), generator=generator, device=DEVICE)[others]
            for t in range(len(self.alpha_bar) - 1, -1, -1):
                step = torch.full((len(z),), t, dtype=torch.long, device=DEVICE)
                a = self.alpha_bar[t]
                eps = self.predict_noise(z, common[1 - domain][others], specific[1 - domain][others], step, domain)
                clean = (z - (1 - a).sqrt() * eps) / a.sqrt()
                if t:
                    previous = self.alpha_bar[t - 1]
                    z = previous.sqrt() * clean + (1 - previous).sqrt() * eps
            z = F.normalize(clean, dim=1) * own[cross].norm(dim=1, keepdim=True)
            own[cross] = torch.lerp(own[cross], z, CONFIG["conditioning_mix"])
        return own, items[domain]


def fit(rows, source, n_users, n_items, seed, *, epochs, batch_size, lr, monitor):
    graphs, histories = graph_state(rows, n_users, n_items)
    model = Reconstruction(n_users, n_items, seed).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    sampler = Samples(rows, n_items)
    fitted = SimpleNamespace(model=model, graphs=graphs, histories=histories, target=1-source)
    for epoch in range(1, epochs+1):
        model.train()
        for batch in sampler.epoch(rng).split(batch_size):
            optimizer.zero_grad()
            loss = model.loss(batch.to(DEVICE), graphs, histories)
            if not torch.isfinite(loss).item():
                raise RuntimeError("DCD-XRec reconstruction produced a non-finite objective")
            loss.backward()
            optimizer.step()
            monitor.steps += 1
        if monitor.epoch(fitted, optimizer, epoch, loss):
            break
    model.eval()
    return SimpleNamespace(model=model, graphs=graphs, histories=histories, target=1 - source,
                           adam_variance={name: optimizer.state[p]["exp_avg_sq"].detach()
                                          for name, p in model.named_parameters() if p in optimizer.state})


@torch.no_grad()
def rank(trained, users, items, target_train):
    u, i = trained.model.predict(torch.from_numpy(users).to(DEVICE), trained.target, trained.graphs, trained.histories)
    return rank_vectors(u.cpu().numpy(), i[items].cpu().numpy(), users, items, target_train)

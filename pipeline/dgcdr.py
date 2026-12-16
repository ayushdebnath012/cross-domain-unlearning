"""Run the authors' DGCDR model on fixed chronological deletion tasks."""
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from recbole_cdr.model.cross_domain_recommender.dgcdr import DGCDR as ReleasedDGCDR

from benchmark import Samples, rank_vectors

REVISION = "468c9c514e508e7c3bc78258805615a6d348af11"
CONFIG = {
    "device": "cuda" if torch.cuda.is_available() else "cpu", "source_domain": {"NEG_PREFIX": "neg_"}, "target_domain": {"NEG_PREFIX": "neg_"},
    "embedding_size": 16, "n_layers": 2, "reg_weight": 0.001, "temperature": 0.3,
    "drop_rate": 0.1, "connect_way": "concat", "preference_disentangle": True,
    "fuse_mode": "attention", "loss_type": "BPR", "attention_mode": "all", "concat_mode": "part",
    "cl_sim_weight": 0.01, "cl_org_weight": 1, "cl_decoder_weight": 0.01,
    "item_negative": True, "item_cl_weight": 0.01, "item_mapping": False,
    "item_disentangle": True, "feature_mapping_way": "projection", "mlp_hidden_size": [256],
    "activation_func": "leakyrelu", "init_way": "xavier",
}


class Domain:
    def __init__(self, name, users, items):
        self.uid_field, self.iid_field, self.label_field = (f"{name}_{key}" for key in ("u", "i", "y"))
        self._sizes = {self.uid_field: users, self.iid_field: items}

    def num(self, field):
        return self._sizes[field]


class TrainingData:
    """Map global IDs into the released model's overlap/target/source layout."""

    def __init__(self, rows, source, n_users, n_items):
        target = 1 - source
        s, t = (rows[rows[:, 2] == d, :2] for d in (source, target))
        su, tu = np.unique(s[:, 0]), np.unique(t[:, 0])
        si, ti = np.unique(s[:, 1]), np.unique(t[:, 1])
        if np.intersect1d(si, ti).size:
            raise ValueError("Domain item namespaces must be disjoint")
        overlap = np.intersect1d(su, tu)
        if not len(overlap) or not len(si) or not len(ti):
            raise ValueError("DGCDR requires training in both domains and shared users")

        self.users = np.r_[-1, overlap, np.setdiff1d(tu, su), np.setdiff1d(su, tu),
                           np.setdiff1d(np.arange(n_users), np.union1d(su, tu))]
        self.items = np.r_[-1, ti, si, np.setdiff1d(np.arange(n_items), np.union1d(si, ti))]
        self.user_index = self.users.argsort()[1:]
        self.item_index = self.items.argsort()[1:]
        self.source_domain_dataset = Domain("source", len(su) + 1, len(si) + 1)
        self.target_domain_dataset = Domain("target", len(tu) + 1, len(ti) + 1)
        self.num_total_user, self.num_total_item = len(self.users), len(self.items)
        self.num_overlap_user, self.num_overlap_item = len(overlap) + 1, 1
        self.overlap_id_field = "overlap_user"

        self._interactions = {}
        for name, pairs in (("source", s), ("target", t)):
            u, i = pairs.T
            self._interactions[name] = sp.coo_matrix(
                (np.ones(len(u), dtype=np.float32), (self.user_index[u], self.item_index[i])),
                shape=(self.num_total_user, self.num_total_item),
            )

    def inter_matrix(self, form, value_field, domain):
        if form != "coo" or value_field is not None:
            raise ValueError("Only unweighted COO is used by released DGCDR")
        return self._interactions[domain]

    def interaction(self, source, target):
        batch = {}
        for split, triples in ((self.source_domain_dataset, source),
                               (self.target_domain_dataset, target)):
            u, p, n = triples[:, :3].T.numpy()
            batch[split.uid_field] = torch.from_numpy(self.user_index[u])
            batch[split.iid_field] = torch.from_numpy(self.item_index[p])
            batch[f"neg_{split.iid_field}"] = torch.from_numpy(self.item_index[n])
        return {k:v.to(CONFIG["device"]) for k,v in batch.items()}


class DGCDR(ReleasedDGCDR):
    def get_norm_adj_mat(self, interaction_matrix, n_users=None, n_items=None):
        # Same symmetric normalization as the release. Construct CSR directly
        # to avoid Python dictionaries for every graph edge.
        row, col = interaction_matrix.row, interaction_matrix.col + n_users
        u, v = np.r_[row, col], np.r_[col, row]
        degree = np.bincount(u, minlength=n_users + n_items)
        inverse = (degree + 1e-7) ** -0.5
        values = (inverse[u] * inverse[v]).astype(np.float32)
        size = n_users + n_items
        graph = sp.csr_matrix((values, (u, v)), shape=(size, size))
        return torch.sparse_csr_tensor(graph.indptr.astype(np.int64), graph.indices.astype(np.int64),
                                       graph.data, size=(size, size))


def make_model(rows, source, n_users, n_items, seed):
    data = TrainingData(rows, source, n_users, n_items)
    torch.manual_seed(seed)
    model = DGCDR(CONFIG, data).to(CONFIG["device"])
    # Pair initialization by global identity even when overlap counts and
    # internal row positions change after a complete history deletion.
    with torch.no_grad():
        for domain in ("source", "target"):
            for kind, ids in (("user", data.users), ("item", data.items)):
                w = getattr(model, f"{domain}_{kind}_embedding").weight
                w.copy_(w[torch.from_numpy(ids + 1)])
    return model, data


def batches(rows, n_items, source, rng, size):
    triplets = Samples(rows, n_items).epoch(rng)
    source_batches = list(triplets[triplets[:, 3] == source].split(size))
    target_batches = list(triplets[triplets[:, 3] == 1 - source].split(size))
    if not len(source_batches[0]) or not len(target_batches[0]):
        raise ValueError("Both domains need BPR triplets")
    for i in range(max(len(source_batches), len(target_batches))):
        yield source_batches[i % len(source_batches)], target_batches[i % len(target_batches)]


def fit(rows, source, n_users, n_items, seed, *, epochs, batch_size, lr, monitor):
    model, data = make_model(rows, source, n_users, n_items, seed)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    fitted = SimpleNamespace(model=model, data=data)
    for epoch in range(1, epochs+1):
        model.train()
        for s, t in batches(rows, n_items, source, rng, batch_size):
            optimizer.zero_grad()
            loss = sum(model.calculate_loss(data.interaction(s, t)))
            if not torch.isfinite(loss).item():
                raise RuntimeError("DGCDR produced a non-finite objective")
            loss.backward()
            optimizer.step()
            monitor.steps += 1
        if monitor.epoch(fitted, optimizer, epoch, loss):
            break
    monitor.restore(model, optimizer)
    model.eval()
    return SimpleNamespace(model=model, data=data, adam_variance={
        name: optimizer.state[p]["exp_avg_sq"].detach()
        for name, p in model.named_parameters() if p in optimizer.state
    })


@torch.no_grad()
def rank(trained, users, items, target_train):
    model, data = trained.model, trained.data
    model.init_restore_e()
    uv, iv = model.get_restore_e()
    return rank_vectors(uv[data.user_index[users]].cpu().numpy(), iv[data.item_index[items]].cpu().numpy(),
                        users, items, target_train)

"""Backbone schedules and validation checkpoint selection."""
import copy
import json

import numpy as np

from benchmark import group_items

DGCDR = "DGCDR"


def schedule_for(dataset, deleted_domain, backbone):
    if backbone == DGCDR:
        # The release uses 2048 when Douban Books are the source, 4096 for Movies.
        batch = 2048 if dataset == "douban" and deleted_domain == "books" else 4096
        return dict(epochs=400, batch_size=batch, lr=0.0001)
    return dict(epochs=100, batch_size=65536, lr=0.005)


class FitMonitor:
    def __init__(self, ctx, rows, seed, label):
        self.ctx = ctx
        self.seed = seed
        self.label = label
        self.steps = 0
        self.epochs_run = 0
        self.best_epoch = 0
        self.best_score = None
        self.best_snapshot = None
        self.patience = 10 if ctx.name == DGCDR else None
        self.validation_users = 0
        if self.patience:
            self.catalog = np.unique(rows[rows[:, 2] == ctx.target, 1])
            self.seen = group_items(rows[rows[:, 2] == ctx.target, :2])
            catalog = set(self.catalog)
            self.truth = {}
            for user, positives in group_items(ctx.validation).items():
                seen = self.seen.get(user)
                if seen is not None and len(catalog)-len(seen) >= 100:
                    relevant = (positives & catalog) - seen
                    if relevant:
                        self.truth[user] = relevant
            self.users = np.asarray(sorted(self.truth), dtype=np.int64)
            self.validation_users = len(self.users)
            if not self.validation_users:
                raise ValueError(f"No warm validation positives for {ctx.label} {label}")

    def epoch(self, fitted, optimizer, epoch, loss):
        self.epochs_run = epoch
        if self.patience:
            fitted.model.eval()
            ranking, _ = self.ctx.module.rank(fitted, self.users, self.catalog, self.seen)
            recall = np.mean([len(set(items[:20]) & self.truth[u])/len(self.truth[u])
                              for u, items in zip(self.users, ranking)])
            if self.best_score is None or recall > self.best_score:
                self.best_score = float(recall)
                self.best_epoch = epoch
                self.best_snapshot = (copy.deepcopy(fitted.model.state_dict()),
                                      copy.deepcopy(optimizer.state_dict()))
        else:
            self.best_epoch = epoch
        done = self.patience is not None and epoch - self.best_epoch >= self.patience
        if epoch == 1 or epoch % 10 == 0 or done or epoch == self.ctx.training["epochs"]:
            print(f"{self.ctx.label} {self.label} fit_seed={self.seed} "
                  f"epoch={epoch}/{self.ctx.training['epochs']} steps={self.steps} "
                  f"loss={loss.item():.6f} "
                  f"best_epoch={self.best_epoch} val_recall20={self.best_score}", flush=True)
        return done

    def restore(self, model, optimizer):
        if self.best_snapshot is not None:
            model.load_state_dict(self.best_snapshot[0])
            optimizer.load_state_dict(self.best_snapshot[1])
            self.best_snapshot = None

    def summary(self):
        return dict(fit=self.label, seed=self.seed, epochs_run=self.epochs_run,
                    selected_epoch=self.best_epoch, optimizer_steps=self.steps,
                    validation_users=self.validation_users, val_recall20=self.best_score)


def monitor_for(ctx, rows, seed, label):
    return FitMonitor(ctx, rows, seed, label)


def training_summary(ctx, stage, rows):
    """Attach schedule provenance and per-fit epoch records to each stage."""
    encoded = json.dumps(ctx.fit_log, allow_nan=False)
    for row in rows:
        row.update(stage=stage, backbone_epoch_limit=ctx.training["epochs"],
                   backbone_batch_size=ctx.training["batch_size"],
                   backbone_learning_rate=ctx.training["lr"], fit_log=encoded)
    return rows

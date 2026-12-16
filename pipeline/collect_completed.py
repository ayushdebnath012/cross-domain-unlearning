"""Export verified measurements and training counts for completed stages."""
import json

import pandas as pd

from collect_graph import OUT, METHODS, reshape
from training import schedule_for

PRIMARY_AND_ORIGINAL = ["Original"] + METHODS


def collect():
    sources = sorted((OUT / "runs").glob("*.csv"))
    if not sources:
        print("Training is in progress. No stage has completed.")
        return
    frames = []
    fits = []
    for file in sources:
        stage = pd.read_csv(file)
        first = stage.iloc[0]
        schedule = schedule_for(first.dataset, first.source, first.backbone)
        assert stage.backbone_epoch_limit.eq(schedule["epochs"]).all()
        assert stage.backbone_batch_size.eq(schedule["batch_size"]).all()
        assert stage.fit_log.nunique() == 1
        history = json.loads(first.fit_log)
        for fit in history:
            assert 1 <= fit["selected_epoch"] <= fit["epochs_run"] <= schedule["epochs"]
            assert fit["optimizer_steps"] >= fit["epochs_run"]
            if first.backbone == "DCD-XRec-reproduction":
                assert fit["selected_epoch"] == fit["epochs_run"] == schedule["epochs"]
            fits.append(dict(dataset=first.dataset, deleted=first.source, retained=first.target,
                             request_seed=int(first.seed), backbone=first.backbone,
                             stage=first.stage, epoch_limit=schedule["epochs"], **fit))
        frames.append(stage)
    cutoffs = reshape(pd.concat(frames, ignore_index=True))
    cutoffs = cutoffs[cutoffs.method.isin(PRIMARY_AND_ORIGINAL)]
    cutoffs.to_csv(OUT / "completed_per_seed.csv", index=False)
    pd.DataFrame(fits).to_csv(OUT / "completed_training_fits.csv", index=False)
    print(f"{len(sources)} completed stages out of 160. "
          f"Exported {len(cutoffs)} cutoff measurements and {len(fits)} training fits.")


if __name__ == "__main__":
    collect()

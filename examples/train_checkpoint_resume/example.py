"""設定と seed を記録し、学習を epoch の境界から再開する"""
from lib.research_runtime import load_config, seed_everything


def train(path, build, step, save, checkpoint=None):
    """Single CPU process. Use Torch RNG only during epochs. Save synchronously."""
    import torch

    config = load_config(path)
    seeds = seed_everything(config.data["seed"])
    model, optimizer = build(config.data)
    start = 0
    if checkpoint is not None:
        if checkpoint["config"] != config.expanded_sha256:
            raise ValueError("changed configuration")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"])
        start = checkpoint["next_epoch"]
    for epoch in range(start, config.data["epochs"]):
        step(epoch, model, optimizer)
        save(dict(next_epoch=epoch + 1, config=config.expanded_sha256, seeds=seeds,
                  model=model.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state()))

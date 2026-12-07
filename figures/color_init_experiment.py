"""Effect of the color initialization: same subject, same seed, same sample order,
trained for a few hundred iterations with and without color_init().

Saves:
  gt.png                          input image (front camera)
  albedo_before_init.png          Gaussian colors before color_init (all gray)
  albedo_after_init.png           Gaussian colors right after color_init
  render_before_init.png / render_after_init.png   full rendering at iteration 0
  albedo_<run>_it<N>.png          Gaussian colors after N iterations, for both runs
  losses.json                     per-iteration losses of both runs
  loss_curve.png / .pdf           the plot
"""
import argparse
import os
import copy
import json
import random

import yaml
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.utils import save_image

import mlf
from SplatFlame import SplatTexAvatars
from scripts.render_videos import replace_subject


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save(img_hw3, path):
    save_image(img_hw3.clamp(0, 1).permute(2, 0, 1), path)


def build(conf, seed, with_init):
    """Model exactly as in training; without init the colors go back to their value before color_init()."""
    seed_all(seed)
    trainer = SplatTexAvatars(**conf)                      # calls color_init() in __init__
    if not with_init:
        with torch.no_grad():
            trainer.gaussians['colors'].zero_()            # value before color_init: sigmoid(0) = 0.5 gray
    return trainer


@torch.no_grad()
def snapshot(trainer, sample, out, name):
    o = trainer.step(sample)
    save(trainer._get_channel_image(sample, o, "albedo"), os.path.join(out, f"albedo_{name}.png"))
    save(o.rbuffer['rgb'].squeeze(0), os.path.join(out, f"render_{name}.png"))


def train(trainer, n_iters, seed, snap_iters, snap_sample, out, name):
    """Same steps as train_(), for n_iters iterations; returns the per-iteration losses."""
    seed_all(seed)                                         # same shuffling for both runs
    core = [o for k, o in trainer.optims.items() if k not in trainer.BLEND_OPTIMS]
    blend = [trainer.optims[k] for k in trainer.BLEND_OPTIMS]

    losses = {"total": [], "rgb": []}
    loader = iter(trainer.trainloader)
    for it in range(n_iters):
        try:
            sample = next(loader)
        except StopIteration:
            loader = iter(trainer.trainloader)
            sample = next(loader)
        sample = trainer.preprocess_sample(sample)
        o = trainer.step(sample)
        o.loss_total.backward()
        for opt in core:
            opt.step()
            opt.zero_grad(set_to_none=True)
        if trainer.curr_iter >= trainer.blend_start_iter:
            for opt in blend:
                opt.step()
                opt.zero_grad(set_to_none=True)

        losses["total"].append(o.loss_total.item())
        rgb = getattr(o, "loss_rgb", None)
        losses["rgb"].append(rgb.item() if torch.is_tensor(rgb) else float("nan"))
        trainer.curr_iter += 1

        if (it + 1) in snap_iters:
            snapshot(trainer, snap_sample, out, f"{name}_it{it + 1}")
        if it % 50 == 0:
            mlf.log.info(f"{name}: iter {it}  loss {losses['total'][-1]:.4f}")
    return losses


def ema(x, a):
    out, m = [], None
    for v in x:
        m = v if m is None else a * m + (1 - a) * v
        out.append(m)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser("Color initialization: with vs without")
    p.add_argument("--conf", required=True)
    args = p.parse_args()
    with open(args.conf) as f:
        rc = yaml.safe_load(f)

    subject = str(rc["subject"])
    conf = replace_subject(copy.deepcopy(mlf.util.conf.read_conf(rc["base_conf"])),
                           str(rc["base_subject"]), subject)
    conf["checkpoint"] = None
    out = os.path.join(rc["outdir"], subject)
    os.makedirs(out, exist_ok=True)

    n_iters = int(rc.get("n_iters", 800))
    seed = int(rc.get("seed", 0))
    snap_iters = set(rc.get("snapshot_iters", [100, 800]))
    curves = {}

    for name, with_init in (("with_init", True), ("without_init", False)):
        mlf.log.info(f"===== {name} =====")
        trainer = build(conf, seed, with_init)

        idxs = trainer._cam_idxs(trainer.evalset, rc["camera"])     # fixed view for the images
        snap_sample = trainer._load_sample(trainer.evalset, idxs[min(rc.get("frame", 0), len(idxs) - 1)])
        if name == "with_init":
            save(snap_sample['rgb'].squeeze(0), os.path.join(out, "gt.png"))
        snapshot(trainer, snap_sample, out, "after_init" if with_init else "before_init")

        curves[name] = train(trainer, n_iters, seed, snap_iters, snap_sample, out, name)
        del trainer
        torch.cuda.empty_cache()

    with open(os.path.join(out, "losses.json"), "w") as f:
        json.dump(curves, f)

    # plot (EMA smoothing only for readability; the raw values are in losses.json)
    key = rc.get("plot_loss", "total")
    a = float(rc.get("smoothing", 0.9))
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    for name, label, col in (("with_init", "w/ color init.", "tab:blue"),
                             ("without_init", "w/o color init.", "tab:orange")):
        y = curves[name][key]
        ax.plot(range(len(y)), ema(y, a), color=col, label=label, linewidth=1.5)
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "loss_curve.png"), dpi=200)
    fig.savefig(os.path.join(out, "loss_curve.pdf"))
    mlf.log.info(f"Done: {out}")
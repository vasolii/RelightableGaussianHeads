import argparse
import os
import copy

import yaml
import torch
from torchvision.utils import save_image, make_grid

import mlf
from SplatFlame import SplatTexAvatars
from DDGIProbeGrid import DDGIProbeGrid
from scripts.render_videos import replace_subject


def set_probe_grid(trainer, probe_counts):
    """Replace the probe grid, keeping the same bounding box.
    probe_counts: probes per axis, e.g. [4, 5, 4] -> voxel_counts [3, 4, 3]."""
    old = trainer.ddgi_grid
    min_b = old.origin
    max_b = old.origin + old.spacing * (old.probe_counts.float() - 1.0)
    voxel_counts = [int(n) - 1 for n in probe_counts]
    trainer.ddgi_grid = DDGIProbeGrid(min_bounds=min_b, max_bounds=max_b,
                                      voxel_counts=voxel_counts, device=trainer.device)
    trainer.d_far = 1.5 * torch.linalg.norm(trainer.ddgi_grid.spacing)    # depends on the spacing


if __name__ == "__main__":
    p = argparse.ArgumentParser("Indirect lighting for different probe grids")
    p.add_argument("--conf", required=True)
    args = p.parse_args()
    with open(args.conf) as f:
        rc = yaml.safe_load(f)

    # load the trained model
    subject = str(rc["subject"])
    conf = replace_subject(copy.deepcopy(mlf.util.conf.read_conf(rc["base_conf"])),
                           str(rc["base_subject"]), subject)
    conf["checkpoint"] = None
    trainer = SplatTexAvatars(**conf)
    trainer.checkpoint_load(rc["checkpoint"])

    ds = trainer.evalset
    idxs = trainer._cam_idxs(ds, rc["camera"])
    sample = trainer._load_sample(ds, idxs[min(rc.get("frame", 0), len(idxs) - 1)])

    out = os.path.join(rc["outdir"], subject)
    os.makedirs(out, exist_ok=True)
    gain = float(rc.get("gain", 8.0))                                       # same k for every grid
    back = 1.0 if rc.get("bg", "white") == "white" else 0.0

    tiles = []
    for counts in rc["probe_counts"]:
        name = "x".join(str(c) for c in counts)
        mlf.log.info(f"===== probes {name} =====")
        set_probe_grid(trainer, counts)

        with torch.no_grad():
            o = trainer.step(sample)
            rb = trainer._raster(sample, o, o.indirect_light_rgb)
            ind = rb['rgb'].squeeze(0)                                      # (H, W, 3)
            fg = (rb['alphas'].squeeze() > 0.5).float()[..., None]          # (H, W, 1) head pixels
            img = (ind * gain).clamp(0, 1) * fg + back * (1.0 - fg)

        img = img.permute(2, 0, 1).cpu()
        save_image(img, os.path.join(out, f"indirect_{name}.png"))
        tiles.append(img)
        del o, rb
        torch.cuda.empty_cache()

    # one row: indirect for every grid (no padding)
    save_image(make_grid(tiles, nrow=len(tiles), padding=0), os.path.join(out, "grid.png"))
    mlf.log.info("Done.")
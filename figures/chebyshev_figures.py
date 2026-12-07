import argparse
import os
import copy

import yaml
import torch
import matplotlib
from torchvision.utils import save_image, make_grid

import mlf
import utils
from SplatFlame import SplatTexAvatars
from scripts.render_videos import replace_subject


# Both switches are read by utils.sample_probes_with_occlusion_test at call time.
_chebyshev = utils.compute_chebyshev_visibility


def set_visibility(chebyshev, backface):
    utils.compute_chebyshev_visibility = (
        _chebyshev if chebyshev else (lambda dist, mean, mean_sq: torch.ones_like(dist)))
    utils.USE_BACKFACE_WEIGHT = backface


# (name, chebyshev, backface)
CONFIGS = [
    ("both",           True,  True),     # full method
    ("backface_only",  False, True),
    ("chebyshev_only", True,  False),
    ("none",           False, False),
]


if __name__ == "__main__":
    p = argparse.ArgumentParser("Indirect lighting with/without Chebyshev and back-face weight")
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
    out = os.path.join(rc["outdir"], subject)
    os.makedirs(out, exist_ok=True)
    gain = float(rc.get("gain", 8.0))                 # same k for every config
    diff_gain = float(rc.get("diff_gain", 16.0))      # k for the leak maps
    cmap = matplotlib.colormaps[rc.get("leak_cmap", "inferno")]
    back = 1.0 if rc.get("bg", "white") == "white" else 0.0

    tiles = []
    for frame in rc.get("frames", [0]):
        sample = trainer._load_sample(ds, idxs[min(frame, len(idxs) - 1)])
        raw = {}
        for name, cheb, bf in CONFIGS:
            set_visibility(cheb, bf)
            with torch.no_grad():
                o = trainer.step(sample)
                rb = trainer._raster(sample, o, o.indirect_light_rgb)
                raw[name] = rb['rgb'].squeeze(0).cpu()                      # (H, W, 3)
                fg = (rb['alphas'].squeeze() > 0.5).float()[..., None].cpu()
            del o, rb
            torch.cuda.empty_cache()
        set_visibility(True, True)                     # back to the full method

        def show(x):
            return ((x * gain).clamp(0, 1) * fg + back * (1.0 - fg)).permute(2, 0, 1)

        def leak_map(x):
            """light present in x but not in the full method, as a heatmap"""
            leak = (x - raw["both"]).clamp(min=0).mean(-1)
            heat = torch.from_numpy(cmap((leak * diff_gain).clamp(0, 1).numpy())[..., :3]).float()
            return (heat * fg + back * (1.0 - fg)).permute(2, 0, 1)

        row_img, row_leak = [], []
        for name, _, _ in CONFIGS:
            img = show(raw[name])
            save_image(img, os.path.join(out, f"frame{frame:04d}_{name}.png"))
            row_img.append(img)
            if name == "both":
                row_leak.append(torch.full_like(img, back))                 # nothing to compare
            else:
                lm = leak_map(raw[name])
                save_image(lm, os.path.join(out, f"frame{frame:04d}_{name}_leak.png"))
                row_leak.append(lm)
            mlf.log.info(f"frame {frame} | {name:15s}: mean indirect {raw[name].mean():.4f}, "
                         f"mean leak vs both {(raw[name] - raw['both']).clamp(min=0).mean():.5f}")
        tiles += row_img + row_leak

    # per frame two rows: indirect, leak vs full method
    # columns: both | backface only | chebyshev only | none
    save_image(make_grid(tiles, nrow=len(CONFIGS), padding=0), os.path.join(out, "grid.png"))
    mlf.log.info("Done.")
import argparse
import os
import gc
import copy

import yaml
import torch
from torchvision.utils import save_image, make_grid

import mlf
from SplatFlame import SplatTexAvatars
from NVDIFFREC.envmap import EnvironmentMap_relight
from scripts.render_videos import replace_subject


COLUMNS = ("albedo", "normals", "relit", "final")


def save(img, path):
    save_image(img.clamp(0, 1).permute(2, 0, 1), path)


def save_grid(rows, path):
    """rows: list of rows, each a list of [H, W, 3] images -> one image, no padding."""
    imgs = [img.clamp(0, 1).permute(2, 0, 1) for row in rows for img in row]
    save_image(make_grid(imgs, nrow=len(rows[0]), padding=0), path)


if __name__ == "__main__":
    p = argparse.ArgumentParser("Albedo / normals / relit for the loss ablation")
    p.add_argument("--conf", required=True)
    args = p.parse_args()
    with open(args.conf) as f:
        rc = yaml.safe_load(f)

    base_conf = mlf.util.conf.read_conf(rc["base_conf"])
    base_subject = str(rc["base_subject"])
    env = EnvironmentMap_relight(rc["envmap"])
    all_rows = []                                          # rows of every subject, for the combined grid

    for subject, runs in rc["subjects"].items():          # runs: {variant name: checkpoint}
        subject = str(subject)
        frame = rc["frames"].get(subject, 0) if isinstance(rc.get("frames"), dict) else rc.get("frame", 0)
        out = os.path.join(rc["outdir"], subject)
        os.makedirs(out, exist_ok=True)
        rows = []                                          # one row per variant

        for variant, chkp in runs.items():
            mlf.log.info(f"===== {subject} / {variant} =====")
            conf = replace_subject(copy.deepcopy(base_conf), base_subject, subject)
            conf["checkpoint"] = None
            trainer = SplatTexAvatars(**conf)
            trainer.checkpoint_load(chkp)

            ds = trainer.evalset
            idxs = trainer._cam_idxs(ds, rc["nvs_camera"])
            sample = trainer._load_sample(ds, idxs[min(frame, len(idxs) - 1)])
            with torch.no_grad():
                o = trainer.step(sample)
                imgs = {
                    "albedo":  trainer._get_channel_image(sample, o, "albedo"),
                    "normals": trainer._get_channel_image(sample, o, "normals"),
                    "relit":   trainer._relit_image(sample, o, env, bg="white"),
                    "final":   o.rbuffer['rgb'].squeeze(0),
                }
            for name, img in imgs.items():
                save(img, os.path.join(out, f"{variant}_{name}.png"))
            rows.append([imgs[c].detach().cpu() for c in COLUMNS])

            del trainer, o, imgs
            gc.collect()
            torch.cuda.empty_cache()

        # one image per subject: rows = variants, columns = albedo | normals | relit | final
        save_grid(rows, os.path.join(out, "grid.png"))
        mlf.log.info(f"Grid: {os.path.join(out, 'grid.png')}  (rows: {', '.join(runs.keys())})")
        all_rows.extend(rows)

    # all subjects stacked (only if every image has the same size)
    if all_rows and len({r[0].shape for r in all_rows}) == 1:
        save_grid(all_rows, os.path.join(rc["outdir"], "all_subjects_grid.png"))
        mlf.log.info(f"Combined grid: {os.path.join(rc['outdir'], 'all_subjects_grid.png')}")

    mlf.log.info("Done.")
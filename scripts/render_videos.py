import argparse
import os
import gc
import copy

import yaml
import torch

import mlf
from SplatFlame import SplatTexAvatars
from NVDIFFREC.envmap import EnvironmentMap_relight


def replace_subject(obj, old, new):
    """Replace the subject id in every string value, in place (keeps the config's types)."""
    if isinstance(obj, dict):
        for k in list(obj.keys()):
            obj[k] = replace_subject(obj[k], old, new)
        return obj
    if isinstance(obj, list):
        for i in range(len(obj)):
            obj[i] = replace_subject(obj[i], old, new)
        return obj
    if isinstance(obj, str):
        return obj.replace(old, new)
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser("All videos and figures for all subjects")
    p.add_argument("--render_conf", required=True)
    p.add_argument("--only", nargs="*", default=None, help="e.g. --only 074 104")
    args = p.parse_args()

    with open(args.render_conf) as f:
        rc = yaml.safe_load(f)

    base_conf = mlf.util.conf.read_conf(rc["base_conf"])
    base_subject = str(rc["base_subject"])
    subjects = rc["subjects"] if not args.only else {s: rc["subjects"][s] for s in args.only}

    # ---------------- env maps: loaded ONCE ----------------
    envs = {}
    for name, path in rc["envmaps"].items():
        mlf.log.info(f"Loading env map '{name}': {path}")
        envs[name] = EnvironmentMap_relight(path)
    if not envs:
        raise ValueError("No env map loaded (check 'envmaps' in the config)")

    # ---------------- shared settings ----------------
    fps = rc["fps"]
    frame = rc.get("rotate_frame", 0)                       # fixed frame for rotation / point lights
    n_frames = rc.get("rotate_n_frames", 256)
    light_kw = dict(
        radius=rc.get("light_radius", 1.1),
        power=rc.get("light_power", 3.14159),
        ambient=rc.get("light_ambient", 0.0),
        min_roughness=rc.get("light_min_roughness", 0.08),
        bg=rc.get("light_bg", "black"),
    )

    for subject, chkp in subjects.items():
        subject = str(subject)
        mlf.log.info(f"===== Subject {subject} =====")

        conf = replace_subject(copy.deepcopy(base_conf), base_subject, subject)
        conf["checkpoint"] = None
        mlf.log.info(f"data_root: {conf['dataset_conf_test']['kwargs']['data_root']}")

        trainer = SplatTexAvatars(**conf)
        trainer.checkpoint_load(chkp)

        out = os.path.join(rc["outdir"], subject)

        # 1. self-reenactment (test set)
        trainer.render_video_for_subject(
            trainer.testset, rc["camera"], os.path.join(out, "self_reenactment"),
            fps, channels=rc["channels"])

        # 2. novel view (validation set)
        trainer.render_video_for_subject(
            trainer.evalset, rc["nvs_camera"], os.path.join(out, "novel_view"),
            fps, channels=rc["channels"])

        # 3. relighting: final | env_1 | env_2 | ...   (+ stills at strip_frames)
        trainer.render_relight_video(
            trainer.evalset, rc["nvs_camera"], os.path.join(out, "relight"),
            fps, envs, with_gt=rc.get("relight_with_gt", False),
            strip_frames=rc.get("strip_frames"))

        # 4. env map rotation   (+ stills at still_angles)
        trainer.render_envmap_rotation(
            trainer.evalset, rc["nvs_camera"], os.path.join(out, "envmap_rotation"),
            envs, frame=frame, n_frames=n_frames, fps=fps,
            bg=rc.get("rotate_bg", "white"), still_angles=rc.get("still_angles"))

        # 5. point lights: white + 3 colored   (+ stills at still_angles)
        trainer.render_point_lights(
            trainer.evalset, rc["nvs_camera"], os.path.join(out, "point_lights"),
            frame=frame, n_frames=n_frames, fps=fps,
            still_angles=rc.get("still_angles"), **light_kw)


        del trainer
        gc.collect()
        torch.cuda.empty_cache()

    mlf.log.info("Done.")
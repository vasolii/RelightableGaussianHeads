"""Rendering of videos and figures for SplatTexAvatars (no training code here).

Used as a mixin:   class SplatTexAvatars(RenderMixin, mlf.Pipeline)
All methods use `self`, so they need the model's own methods:
    self.step, self.preprocess_sample, self._raster, self.environment_map_light,
    self.brdf_lut, self.ddgi_grid, self.gaussians, self.tex_size, self.flame_model, ...
"""
import os
import json
import math
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision.utils import make_grid, save_image
from tqdm import tqdm
from PIL import Image, ImageDraw

import mlf
import t3d


class RenderMixin:

    @torch.no_grad()
    def render_video(self, dataset, outdir, fps, channels="final"):
        if isinstance(channels, str):
            channels = [channels]

        frames_dir = os.path.join(outdir, 'frames')
        os.makedirs(frames_dir, exist_ok=True)

        loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

        for idx, sample in enumerate(tqdm(loader, desc="Rendering video frames")):
            sample = self.preprocess_sample(sample)
            step_output = self.step(sample)

            panels = [self._get_channel_image(sample, step_output, ch) for ch in channels]
            frame = panels[0] if len(panels) == 1 else make_grid(
                [p.permute(2, 0, 1) for p in panels], nrow=len(panels), padding=0
            ).permute(1, 2, 0)

            save_image(frame.permute(2, 0, 1), os.path.join(frames_dir, f'frame_{idx:05d}.png'))

        subprocess.run([
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", os.path.join(frames_dir, "frame_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            os.path.join(outdir, "final.mp4")
        ], check=True)

        mlf.log.info(f"Video rendering complete: {outdir}")

    @torch.no_grad()
    def _get_channel_image(self, sample, step_out, channel: str, white_bg=True):
        """Returns [H, W, 3] for one channel, on a white background, without any boost."""
        if channel == "final":
            return step_out.rbuffer['rgb'].squeeze(0)            # already on white (step)
        if channel == "gt":
            return sample['rgb'].squeeze(0)                      # already on white (dataset)
        if channel == "normals":
            n = step_out.rbuffer['normals'].squeeze(0)           # [H, W, 3] world space
            a = step_out.rbuffer['alphas'].squeeze(0)            # [H, W, 1]
            img = (F.normalize(n, dim=-1) * 0.5 + 0.5) * a
            return (img + (1.0 - a)).clamp(0, 1) if white_bg else img

        channel_map = {
            "albedo":      step_out.albedo_rgb,
            "direct":      step_out.direct_light_rgb,
            "indirect":    step_out.indirect_light_rgb,
            "specular":    step_out.spec_direct,
            "roughness":   step_out.gs_roughness,
            "reflectance": step_out.gs_reflectance,
        }
        colors = channel_map[channel]

        rb = self._raster(sample, step_out, colors, bg_channels=colors.shape[-1])   # black background
        img = rb['rgb'].squeeze(0)[..., :colors.shape[-1]]     # color channels only (no depth)
        if img.shape[-1] == 1:
            img = img.expand(-1, -1, 3)
        if white_bg:
            a = rb['alphas'].squeeze(0)
            img = img + (1.0 - a)                                # premultiplied -> white background
        return img.clamp(0, 1)


    def render_video_for_subject(self, dataset, camera_index_filter, outdir, fps, channels="final"):
        idxs_sorted = sorted(
            [i for i, c in enumerate(dataset.cam_infos) if c.camera_index == camera_index_filter],
            key=lambda i: dataset.cam_infos[i].timestep_index
        )
        subset = torch.utils.data.Subset(dataset, idxs_sorted)
        self.render_video(subset, outdir, fps, channels=channels)

    @torch.no_grad()
    def _relit_colors(self, sample, output, env):
        """Per-Gaussian color under a new env map (no indirect)."""
        N = output.gs_means.shape[0]
        view_dir = F.normalize(sample['campos'] - output.gs_means, dim=-1)
        n = F.normalize(output.normals, dim=-1)
        res = env.shading(
            albedo      = output.albedo_rgb.T.reshape(3, 1, N),
            roughness   = output.gs_roughness.T.reshape(1, 1, N),
            reflectance = output.gs_reflectance.T.reshape(1, 1, N),
            normal      = n.reshape(1, N, 3).contiguous(),
            viewdir     = view_dir.reshape(1, N, 3).contiguous()
        )
        return res["shading"].reshape(3, N).T.contiguous()

    @torch.no_grad()
    def export_overview_figure(self, dataset, camera_index, outdir, frame=0, neighbors=2, spec_boost=4.0, white_bg=True):
        """Saves all images for the method figure (same camera).
        Heads are saved for frame `frame` and `neighbors` frames before/after,
        in heads/frameXXXX_tYYYY[_center]/. Everything else comes from the center frame.
          heads/   : albedo, c*E_direct, c*E_diffuse, E_direct, E_indirect (raw + norm), L_s (raw + x), final, gt
          env/     : env map (cross + latlong), 3 specular mips (mono), BRDF LUT
          probes/  : radiance, depth, irradiance (raw + norm) cubemaps of every probe
          uv_maps/ : c, r, F0, alpha, s
        """
        d_heads = os.path.join(outdir, 'heads');   os.makedirs(d_heads, exist_ok=True)
        d_env   = os.path.join(outdir, 'env');     os.makedirs(d_env, exist_ok=True)
        d_prb   = os.path.join(outdir, 'probes');  os.makedirs(d_prb, exist_ok=True)
        d_uv    = os.path.join(outdir, 'uv_maps'); os.makedirs(d_uv, exist_ok=True)

        # ---------------- frames: the center one + neighbors before/after ----------------
        idxs = sorted([i for i, c in enumerate(dataset.cam_infos) if c.camera_index == camera_index],
                      key=lambda i: dataset.cam_infos[i].timestep_index)
        if len(idxs) == 0:
            raise ValueError(f"No sample found for camera_index={camera_index}")
        pos = min(frame, len(idxs) - 1)
        frames = [pos] + [f for f in range(pos - neighbors, pos + neighbors + 1)
                          if f != pos and 0 <= f < len(idxs)]          # center frame first (it sets the scales)

        def save(img_hw3, path):
            save_image(img_hw3.clamp(0, 1).permute(2, 0, 1), path)

        def head(sample, o, d, colors, name, boost=1.0, gamma=1.0):
            """Rasterize per-Gaussian colors with the same visible Gaussians and camera."""
            if colors.shape[-1] == 1:
                colors = colors.expand(-1, 3)
            rb = self._raster(sample, o, colors.contiguous())
            img = (rb['rgb'].squeeze(0) * boost).clamp(0, 1) ** gamma
            if white_bg:
                a = rb['alphas'].squeeze(0)               # [H, W, 1]
                img = img + (1.0 - a)                     # rgb on black is already premultiplied by alpha
            save(img, os.path.join(d, f'{name}.png'))

        # ---------------- heads (for every frame) ----------------
        Ei_scale = cEi_scale = None
        for fi in frames:
            sample = torch.utils.data.default_collate([dataset[idxs[fi]]])
            sample = self.preprocess_sample(sample)
            o_f = self.step(sample)
            ts = dataset.cam_infos[idxs[fi]].timestep_index
            d = os.path.join(d_heads, f'frame{fi:04d}_t{ts:04d}' + ('_center' if fi == pos else ''))
            os.makedirs(d, exist_ok=True)

            c = o_f.albedo_rgb
            Ei = o_f.indirect_light_rgb
            cEi = c * Ei                                                                # the term as in the equation
            if Ei_scale is None:                                                        # same scale for all frames
                Ei_scale  = 1.0 / (Ei.quantile(0.99).item() + 1e-8)
                cEi_scale = 1.0 / (cEi.quantile(0.99).item() + 1e-8)

            H = lambda *args, **kw: head(sample, o_f, d, *args, **kw)
            H(c,                                         'albedo')
            H(c * o_f.direct_light_rgb,                  'c_Edirect')
            H(c * (o_f.direct_light_rgb + Ei),           'c_E_diffuse')                 # shaded albedo
            H(o_f.direct_light_rgb,                      'E_direct')
            H(Ei,                                        'E_indirect_raw')              # raw values
            H(Ei, f'E_indirect_x{Ei_scale:.0f}', boost=Ei_scale)                       # normalized for visibility
            H(cEi,                                       'c_Eindirect_raw')             # raw values
            H(cEi, f'c_Eindirect_x{cEi_scale:.0f}', boost=cEi_scale)                   # normalized for visibility
            H(o_f.spec_direct, 'Ls_raw')                                               # raw values
            H(o_f.spec_direct, f'Ls_x{spec_boost:g}', boost=spec_boost, gamma=0.5)     # boosted for visibility only

            for k in (2, 4, 8):                                                        # common linear boost, no gamma
                H(cEi,            f'c_Eindirect_lin_x{k}', boost=float(k))
                H(o_f.spec_direct, f'Ls_lin_x{k}',         boost=float(k))

            save(o_f.rbuffer['rgb'].squeeze(0), os.path.join(d, 'final.png'))
            save(sample['rgb'].squeeze(0),      os.path.join(d, 'gt.png'))
            mlf.log.info(f"frame {fi} (t={ts}): E_indirect mean={Ei.mean().item():.4f}, max={Ei.max().item():.4f}")

            if fi == pos:
                o = o_f                                   # the center frame, for probes / mesh

        # ---------------- env map ----------------
        light = self.environment_map_light
        layout = {2: (0, 1), 1: (1, 0), 4: (1, 1), 0: (1, 2), 5: (1, 3), 3: (2, 1)}   # +y / -x +z +x -z / -y

        def cross(cube):                                 # cube: [6, R, R, C] -> [3R, 4R, 3]
            if cube.shape[-1] == 1:
                cube = cube.expand(-1, -1, -1, 3)
            R = cube.shape[1]
            img = torch.ones(3 * R, 4 * R, 3, device=cube.device)
            for f, (r_, c_) in layout.items():
                img[r_ * R:(r_ + 1) * R, c_ * R:(c_ + 1) * R] = cube[f]
            return img

        save(cross(torch.sigmoid(light.base)), os.path.join(d_env, 'env_cross.png'))
        save(light.export_envmap(return_img=True), os.path.join(d_env, 'env_latlong.png'))
        save(cross(light.diffuse), os.path.join(d_env, 'env_diffuse_cross.png'))

        n_mips = len(light.specular)
        for i in range(n_mips):            # sharp, middle, blurry
            mono = light.specular[i].mean(-1, keepdim=True)        # as in the shading
            save(cross(mono), os.path.join(d_env, f'spec_mip{i}_mono.png'))

        lut = self.brdf_lut.reshape(self.brdf_lut.shape[-3], self.brdf_lut.shape[-2], 2)   # [H, W, 2] = (A, B)
        save(torch.cat([lut, torch.zeros_like(lut[..., :1])], -1), os.path.join(d_env, 'brdf_lut.png'))

        # ---------------- probes ----------------
        def cross_chw(faces):                            # faces: [6, C, H, W] -> [C, 3H, 4W] (same as in report)
            faces = torch.flip(faces, dims=[-2])
            _, C, H, W = faces.shape
            img = torch.ones((C, H * 3, W * 4), device=self.device)
            for f, (r_, c_) in layout.items():
                img[:, r_ * H:(r_ + 1) * H, c_ * W:(c_ + 1) * W] = faces[f]
            return img

        cmap = plt.get_cmap('turbo')
        for p in range(self.ddgi_grid.total_probes):
            ind = self.ddgi_grid.id_to_indice(p).tolist()
            sfx = f'probe{p}_{ind[0]}{ind[1]}{ind[2]}'

            save_image(cross_chw(o.cubemaps_render[p]).clamp(0, 1), os.path.join(d_prb, f'{sfx}_radiance.png'))

            if o.cubemaps_irr is not None:
                irr = F.interpolate(o.cubemaps_irr[p], scale_factor=8, mode='nearest')   # 8x8 -> 64x64, keeps texels visible
                save_image(cross_chw(irr).clamp(0, 1), os.path.join(d_prb, f'{sfx}_irradiance_raw.png'))
                irr_n = irr / (irr.quantile(0.99) + 1e-8)                                 # normalized for visibility
                save_image(cross_chw(irr_n).clamp(0, 1), os.path.join(d_prb, f'{sfx}_irradiance_norm.png'))

            dep = o.cubemaps_depth[p]                                          # [6, 1, R, R]
            valid = dep[dep > 0]
            dmin = valid.min() if valid.numel() > 0 else 0.0
            dmax = valid.max() if valid.numel() > 0 else 1.0
            dn = ((dep - dmin) / (dmax - dmin + 1e-6)).clamp(0, 1).squeeze(1).cpu().numpy()
            dc = torch.from_numpy(np.stack([cmap(dn[f])[..., :3] for f in range(6)], 0)).permute(0, 3, 1, 2).float().to(self.device)
            save_image(cross_chw(dc), os.path.join(d_prb, f'{sfx}_depth.png'))

        # ---------------- UV maps ----------------
        T = self.tex_size
        mask = torch.zeros(T, T, 1, device=self.device)
        mask[o.valid_pixel_mask[:, 0], o.valid_pixel_mask[:, 1]] = 1.0

        def uv(tex_hwc, name, normalize=False):
            if tex_hwc.shape[-1] == 1:
                tex_hwc = tex_hwc.expand(-1, -1, 3)
            if normalize:                                # min-max over valid texels only
                v = tex_hwc[mask[..., 0] > 0]
                tex_hwc = (tex_hwc - v.min()) / (v.max() - v.min() + 1e-8)
            save(tex_hwc * mask + (1.0 - mask), os.path.join(d_uv, f'{name}.png'))   # white outside the UV layout

        g = self.gaussians
        hwc = lambda t: t.squeeze(0).permute(1, 2, 0)
        refl = self.min_reflectance + (self.max_reflectance - self.min_reflectance) * torch.sigmoid(hwc(g['reflectance']))
        uv(torch.sigmoid(hwc(g['colors'])),                    'uv_albedo')
        uv(torch.sigmoid(hwc(g['roughness'])),                 'uv_roughness')
        uv(refl,                                               'uv_F0_normalized', normalize=True)
        uv(torch.sigmoid(hwc(g['opacities'])),                 'uv_opacity')
        uv(hwc(g['scales']).mean(-1, keepdim=True),            'uv_scale_log_normalized', normalize=True)

        # ---------------- mesh (for Blender) ----------------
        t3d.io.obj.write(t3d.Mesh(v_pos=o.v_pos.detach(), t_pos_idx=self.flame_model.faces.detach()),
                         os.path.join(outdir, 'flame_mesh.obj'))

        mlf.log.info(f"Overview figure: images saved in {outdir}")


    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _cam_idxs(self, dataset, camera_index):
        """Indices of all samples of one camera, in time order."""
        idxs = sorted([i for i, c in enumerate(dataset.cam_infos) if c.camera_index == camera_index],
                      key=lambda i: dataset.cam_infos[i].timestep_index)
        if len(idxs) == 0:
            raise ValueError(f"No sample found for camera_index={camera_index}")
        return idxs

    def _load_sample(self, dataset, i):
        """Batch of 1, moved to the GPU."""
        return self.preprocess_sample(torch.utils.data.default_collate([dataset[i]]))

    @staticmethod
    def _save_img(img, path):
        save_image(img.clamp(0, 1).permute(2, 0, 1), path)

    @staticmethod
    def _save_strip(imgs, path, nrow=None, pad=0):
        """imgs: list of [H, W, 3] -> one image, side by side (pad > 0 adds white gaps)."""
        grid = make_grid([im.permute(2, 0, 1) for im in imgs], nrow=nrow or len(imgs),
                         padding=pad, pad_value=1.0)
        save_image(grid, path)

    def _save_stills(self, rows, labels, outdir):
        """rows: {row name: [img per column]}, labels: one name per column.
        Saves every image, one strip per row and one strip with all rows."""
        os.makedirs(outdir, exist_ok=True)
        for name, imgs in rows.items():
            d = os.path.join(outdir, name)
            os.makedirs(d, exist_ok=True)
            for lab, im in zip(labels, imgs):
                self._save_img(im, os.path.join(d, f'{lab}.png'))
            self._save_strip(imgs, os.path.join(outdir, f'strip_{name}.png'))
        all_imgs = [im for imgs in rows.values() for im in imgs]
        self._save_strip(all_imgs, os.path.join(outdir, 'strip_all.png'), nrow=len(labels))

    def _encode(self, frames_dir, out_path, fps):
        subprocess.run([
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", os.path.join(frames_dir, "frame_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path
        ], check=True)

    @torch.no_grad()
    def _relit_image(self, sample, o, env, bg="white", deg=0.0):
        """Head under a new env map. bg: "white" | "black" | "env" (rotated env map behind the head)."""
        rb = self._raster(sample, o, self._relit_colors(sample, o, env))
        img = rb['rgb'].squeeze(0)[..., :3]                                  # premultiplied, black background
        a = rb['alphas'].squeeze(0)                                          # [H, W, 1]
        if bg == "white":
            img = img + (1.0 - a)
        elif bg == "env":
            H = int(sample['height'].squeeze().item())
            W = int(sample['width'].squeeze().item())
            back = env.get_back_map(deg % 360.0, res=[H, W]).permute(1, 2, 0)[..., :3].clamp(0, 1)
            img = img + (1.0 - a) * back
        return img.clamp(0, 1)

    def _orbit_frame(self, sample, o):
        """Head center and camera axes, used to place the orbiting light(s)."""
        c2w = sample['c2w'].squeeze(0)                                       # [4, 4] camera-to-world (OpenCV)
        right  = F.normalize(c2w[:3, 0], dim=0)                              # camera right
        up     = F.normalize(-c2w[:3, 1], dim=0)                             # camera up (y points down in OpenCV)
        to_cam = F.normalize(-c2w[:3, 2], dim=0)                             # from the head towards the camera
        center = o.v_pos.mean(0)                                             # head center from the FLAME mesh
        return center, right, up, to_cam

    @staticmethod
    def _orbit_pos(theta, center, right, up, to_cam, radius):
        """Goliath / RGCA orbit: horizontal circle at 1100 mm, 300 mm above (~15°), front at theta = 0,
        positive theta = towards the left of the image."""
        d = (-math.sin(theta) * right * 1100.0
             + up * 300.0
             + math.cos(theta) * to_cam * 1100.0)
        return center + radius * F.normalize(d, dim=0)

    # ------------------------------------------------------------------
    # relighting video + optional frame strips
    # ------------------------------------------------------------------
    @torch.no_grad()
    def render_relight_video(self, dataset, camera_index, outdir, fps, envs, with_gt=False, white_bg=True,
                             strip_frames=None):
        """Video, each frame: [gt] | final | env_1 | env_2 | ...
        strip_frames: e.g. [0, 20, 30] -> also saves those frames in stills/, one row per lighting
                      (final, env_1, ...), columns = frames.  None = video only (as before)."""
        idxs = self._cam_idxs(dataset, camera_index)
        frames_dir = os.path.join(outdir, 'frames')
        os.makedirs(frames_dir, exist_ok=True)

        keep = set(strip_frames or [])
        rows = {"final": []}
        rows.update({name: [] for name in envs})

        for k, i in enumerate(tqdm(idxs, desc="Relighting frames")):
            sample = self._load_sample(dataset, i)
            o = self.step(sample)                                           # once per frame

            final = o.rbuffer['rgb'].squeeze(0).clamp(0, 1)
            relit = {name: self._relit_image(sample, o, env, bg="white" if white_bg else "black")
                     for name, env in envs.items()}

            panels = ([sample['rgb'].squeeze(0)] if with_gt else []) + [final] + list(relit.values())
            frame = make_grid([p.permute(2, 0, 1) for p in panels], nrow=len(panels), padding=0)
            save_image(frame, os.path.join(frames_dir, f'frame_{k:05d}.png'))

            if k in keep:                                                   # same images as the video
                rows["final"].append(final.cpu())
                for name, img in relit.items():
                    rows[name].append(img.cpu())

        self._encode(frames_dir, os.path.join(outdir, "relight.mp4"), fps)

        if keep:
            labels = [f'frame{f:04d}' for f in sorted(keep) if f < len(idxs)]
            self._save_stills(rows, labels, os.path.join(outdir, 'stills'))

        mlf.log.info(f"Relight video: {outdir}  (order: {'gt | ' if with_gt else ''}final | {' | '.join(envs.keys())})")

    # ------------------------------------------------------------------
    # env map rotation video + optional stills at given angles
    # ------------------------------------------------------------------
    @torch.no_grad()
    def render_envmap_rotation(self, dataset, camera_index, outdir, envs, frame=0, n_frames=120, fps=25,
                               bg="env", still_angles=None):
        """Fixed frame, each env map makes a full turn around y (set_rotate_y of HRAvatar).
        Video, each frame: env_1 | env_2 | ...
        still_angles: e.g. [-90, -45, 0, 45, 90] -> also saves the head at those angles in stills/,
                      one row per env map.  None = video only (as before)."""
        idxs = self._cam_idxs(dataset, camera_index)
        sample = self._load_sample(dataset, idxs[min(frame, len(idxs) - 1)])
        o = self.step(sample)                                               # once: the frame is fixed

        frames_dir = os.path.join(outdir, 'frames')
        os.makedirs(frames_dir, exist_ok=True)

        for k in tqdm(range(n_frames), desc="Env map rotation"):
            deg = k / n_frames * 360.0
            panels = []
            for env in envs.values():
                env.set_rotate_y(deg)
                panels.append(self._relit_image(sample, o, env, bg=bg, deg=deg))
            frame_img = make_grid([p.permute(2, 0, 1) for p in panels], nrow=len(panels), padding=0)
            save_image(frame_img, os.path.join(frames_dir, f'frame_{k:05d}.png'))

        if still_angles:                                                    # exact angles, not the nearest frame
            rows = {}
            for name, env in envs.items():
                rows[name] = []
                for deg in still_angles:
                    env.set_rotate_y(float(deg) % 360.0)
                    rows[name].append(self._relit_image(sample, o, env, bg=bg, deg=float(deg)).cpu())
            self._save_stills(rows, [f'deg{int(d):+04d}' for d in still_angles], os.path.join(outdir, 'stills'))

        for env in envs.values():
            env.set_rotate_y(0.0)                                           # reset for whatever runs next

        self._encode(frames_dir, os.path.join(outdir, "envmap_rotation.mp4"), fps)
        mlf.log.info(f"Env map rotation video: {outdir}  (order: {' | '.join(envs.keys())}, background: {bg})")

    # ------------------------------------------------------------------
    # point light shading
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _point_light_colors(self, sample, o, light_pos, power=3.0, ref_dist=0.3, ambient=0.02,
                            min_roughness=0.35, color=None, mask_outliers=True,
                            outlier_r=0.4, outlier_f0=0.06):
        """Per-Gaussian color under a single point light.
        Same as nvdiffrec's bsdf_pbr, but with the learned F0 instead of (spec_str, metallic):
            diffuse  = albedo * lambert(n, l)
            specular = GGX(F0, n, wo, wi, roughness^2)
        color:         RGB color of the light (None = white)
        mask_outliers: zero the specular of extreme materials (r < outlier_r or F0 > outlier_f0)"""
        import NVDIFFREC.renderutils as ru

        N = o.gs_means.shape[0]                                              # number of Gaussians

        # nvdiffrec expects image-shaped tensors [1, H, W, C]; the N Gaussians are passed as a 1 x N "image"
        kd  = o.albedo_rgb.reshape(1, 1, N, 3).contiguous()                  # diffuse albedo
        ks  = o.gs_reflectance.expand(-1, 3).reshape(1, 1, N, 3).contiguous()   # learned F0
        alpha = (o.gs_roughness ** 2).reshape(1, 1, N, 1).contiguous()       # GGX alpha = roughness^2
        pos = o.gs_means.reshape(1, 1, N, 3).contiguous()                    # world position
        nrm = F.normalize(o.normals, dim=-1).reshape(1, 1, N, 3).contiguous()   # shading normal

        view_pos   = sample['campos'].reshape(1, 1, 1, 3).expand(1, 1, N, 3)    # camera position
        light_pos_ = light_pos.reshape(1, 1, 1, 3).expand(1, 1, N, 3)           # light position
        wo = F.normalize(view_pos - pos, dim=-1).contiguous()                # direction to the camera
        wi = F.normalize(light_pos_ - pos, dim=-1).contiguous()              # direction to the light

        diffuse  = kd * ru.lambert(nrm, wi)                                  # albedo * max(n.l, 0) / pi
        specular = ru.pbr_specular(ks, nrm, wo, wi, alpha,
                                   min_roughness=min_roughness)              # GGX with the learned F0
        if mask_outliers:
            outlier = ((o.gs_roughness < outlier_r) | (o.gs_reflectance > outlier_f0)).reshape(1, 1, N, 1)
            specular = specular * (~outlier).float()                         # extreme materials: no specular
        col = (diffuse + specular).reshape(N, 3)                             # unit-light radiance per Gaussian

        if color is not None:
            col = col * torch.as_tensor(color, dtype=col.dtype, device=col.device).reshape(1, 3)  # colored light

        d2 = ((light_pos[None] - o.gs_means) ** 2).sum(-1, keepdim=True).clamp_min(1e-6)  # squared distance
        falloff = (ref_dist ** 2) / d2                                       # 1/d^2, equal to 1 at ref_dist
        return col * power * falloff + o.albedo_rgb * ambient

    @torch.no_grad()
    def _point_light_image(self, sample, o, colors, bg="black"):
        rb = self._raster(sample, o, colors)
        img = rb['rgb'].squeeze(0)[..., :3]                                  # premultiplied, black background
        if bg == "white":
            img = img + (1.0 - rb['alphas'].squeeze(0))
        return img.clamp(0, 1)

    # ------------------------------------------------------------------
    # top view of the orbit: where the light(s) are, seen from above
    # ------------------------------------------------------------------
    @staticmethod
    def _light_map(thetas, colors, size=120, bg="black"):
        """Small top-view diagram, camera at the bottom:
             circle = orbit, gray disk = head, triangle = camera, colored dots = lights.
        thetas: orbit angle of every light (rad, 0 = in front, + = left of the image)
        colors: RGB in [0, 1] of every light.   Returns [size, size, 3] in [0, 1]."""
        fg   = (90, 90, 90) if bg == "white" else (170, 170, 170)
        back = (255, 255, 255) if bg == "white" else (0, 0, 0)
        img = Image.new("RGB", (size, size), back)
        dr = ImageDraw.Draw(img)

        c = size / 2.0
        R = size * 0.36                                                     # orbit radius in the diagram
        dr.ellipse([c - R, c - R, c + R, c + R], outline=fg, width=1)       # orbit
        h = size * 0.08
        dr.ellipse([c - h, c - h * 1.15, c + h, c + h * 1.15], fill=fg)     # head (slightly oval)
        n = size * 0.05                                                     # nose: shows where the face looks
        dr.polygon([(c - n * 0.5, c + h * 1.05), (c + n * 0.5, c + h * 1.05), (c, c + h * 1.05 + n)], fill=fg)

        cy, t = c + R + size * 0.09, size * 0.05                            # camera, below the orbit
        dr.polygon([(c, cy - t), (c - t, cy + t * 0.8), (c + t, cy + t * 0.8)], outline=fg, width=1)

        r = size * 0.055
        for th, col in zip(thetas, colors):                                 # x = -sin(theta), y(down) = cos(theta)
            x, y = c - R * math.sin(th), c + R * math.cos(th)
            rgb = tuple(int(255 * v) for v in col)
            dr.ellipse([x - r, y - r, x + r, y + r], fill=rgb, outline=fg)
        return torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0)

    @staticmethod
    def _paste_map(img, mp, margin=6):
        """Paste the diagram in the top-right corner of img [H, W, 3]."""
        out = img.clone()
        s = mp.shape[0]
        out[margin:margin + s, -margin - s:-margin] = mp.to(img.device)
        return out

    # ------------------------------------------------------------------
    # point lights: one white light AND three colored lights, in one pass
    # ------------------------------------------------------------------
    @torch.no_grad()
    def render_point_lights(self, dataset, camera_index, outdir, frame=0, n_frames=256, fps=25,
                            radius=1.1, power=math.pi, ambient=0.0, min_roughness=0.08,
                            bg="black", mask_outliers=True,
                            colors=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                            still_angles=None, show_map=True, map_size=120):
        """Fixed frame; lights orbit the head (Goliath / RGCA protocol).
          white:   one white light at angle theta
          colored: light j at theta - j * 360/len(colors)  (evenly spaced, 120° for 3)
        Videos:  point_light.mp4 (white) | colored_lights.mp4 | point_lights_combined.mp4 (white | colored)
        still_angles: e.g. [-90, -45, 0, 45, 90] -> stills/: row "white" and row "colored",
                      one column per angle (theta of the white light = theta of the first colored light).
        show_map: top-view diagram of the light positions in the top-right corner (videos only;
                  the stills are saved both without and with it)."""
        idxs = self._cam_idxs(dataset, camera_index)
        sample = self._load_sample(dataset, idxs[min(frame, len(idxs) - 1)])
        o = self.step(sample)                                               # the head does not move
        center, right, up, to_cam = self._orbit_frame(sample, o)
        step = 2.0 * math.pi / len(colors)

        def shade(theta, rgb):
            light_pos = self._orbit_pos(theta, center, right, up, to_cam, radius)
            return self._point_light_colors(sample, o, light_pos, power=power, ref_dist=radius,
                                             ambient=0.0, min_roughness=min_roughness,
                                             color=rgb, mask_outliers=mask_outliers), light_pos

        def render(theta):
            """-> (white image, colored image, angles of the colored lights, light positions)"""
            white, p_white = shade(theta, None)
            thetas = [theta - j * step for j in range(len(colors))]
            total = o.albedo_rgb * ambient
            p_col = []
            for th, rgb in zip(thetas, colors):
                c, p = shade(th, rgb)
                total = total + c
                p_col.append(p.tolist())
            img_w = self._point_light_image(sample, o, white + o.albedo_rgb * ambient, bg=bg)
            img_c = self._point_light_image(sample, o, total, bg=bg)
            return img_w, img_c, thetas, (p_white.tolist(), p_col)

        def with_map(img, thetas, cols):
            return self._paste_map(img, self._light_map(thetas, cols, map_size, bg)) if show_map else img

        d_w, d_c, d_b = (os.path.join(outdir, s, 'frames') for s in ('white', 'colored', 'combined'))
        for d in (d_w, d_c, d_b):
            os.makedirs(d, exist_ok=True)
        positions = []

        for k in tqdm(range(n_frames), desc="Point lights"):
            theta = 2.0 * math.pi * k / n_frames
            img_w, img_c, thetas, pos = render(theta)
            positions.append(pos)
            img_w = with_map(img_w, [theta], [(1.0, 1.0, 1.0) if bg == "black" else (1.0, 0.85, 0.2)])
            img_c = with_map(img_c, thetas, colors)
            save_image(img_w.permute(2, 0, 1), os.path.join(d_w, f'frame_{k:05d}.png'))
            save_image(img_c.permute(2, 0, 1), os.path.join(d_c, f'frame_{k:05d}.png'))
            both = make_grid([img_w.permute(2, 0, 1), img_c.permute(2, 0, 1)], nrow=2, padding=0)
            save_image(both, os.path.join(d_b, f'frame_{k:05d}.png'))

        if still_angles:
            rows = {"white": [], "colored": []}
            rows_map = {"white": [], "colored": []}
            for deg in still_angles:
                theta = math.radians(deg)
                img_w, img_c, thetas, _ = render(theta)
                rows["white"].append(img_w.cpu())
                rows["colored"].append(img_c.cpu())
                rows_map["white"].append(self._paste_map(img_w, self._light_map(
                    [theta], [(1.0, 1.0, 1.0) if bg == "black" else (1.0, 0.85, 0.2)], map_size, bg)).cpu())
                rows_map["colored"].append(self._paste_map(img_c, self._light_map(
                    thetas, colors, map_size, bg)).cpu())
            labels = [f'deg{int(d):+04d}' for d in still_angles]
            self._save_stills(rows, labels, os.path.join(outdir, 'stills'))
            self._save_stills(rows_map, labels, os.path.join(outdir, 'stills_with_map'))

        with open(os.path.join(outdir, 'light_paths.json'), 'w') as f:
            json.dump({"colors": [list(c) for c in colors], "positions": positions}, f)

        self._encode(d_w, os.path.join(outdir, "point_light.mp4"), fps)
        self._encode(d_c, os.path.join(outdir, "colored_lights.mp4"), fps)
        self._encode(d_b, os.path.join(outdir, "point_lights_combined.mp4"), fps)
        mlf.log.info(f"Point lights: {outdir}")
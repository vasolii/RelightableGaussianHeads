from typing import List, Dict, Any, Literal, Tuple
from dataclasses import dataclass
import pytorch3d.transforms
import torch
from torchvision.utils import make_grid, save_image
from DDGIProbeGrid import DDGIProbeGrid
import utils
import torch.nn.functional as F
from pbr import CubemapLight, get_brdf_lut, saturate_dot
import nvdiffrast.torch as dr
import albedo_loss
from render_mixin import RenderMixin

import mlf
import t3d
import tloaders
import random

from tqdm import tqdm
import os

@dataclass
class StepOutput:
    """
    Utility struct for the output of our step() method
    """
    rbuffer: t3d.render.gsplats.RenderBuffer3DGS = None
    loss_total: torch.Tensor = None
    loss_rgb: torch.Tensor = None
    loss_ssim: torch.Tensor = None
    loss_normals: torch.Tensor = None
    v_pos: torch.Tensor = None
    gs_means: torch.Tensor = None
    gs_scales: torch.Tensor = None
    gs_quats: torch.Tensor = None
    gs_opacities: torch.Tensor = None
    gs_means_tex: torch.Tensor = None
    cubemaps_irr: torch.Tensor = None
    probe_dot: torch.Tensor = None
    visible: torch.Tensor = None
    normals: torch.Tensor = None
    cubemaps_depth: torch.Tensor = None
    gs_reflectance: torch.Tensor = None
    gs_roughness: torch.Tensor = None
    valid_pixel_mask: torch.Tensor = None
    direct_light_rgb: torch.Tensor = None
    indirect_light_rgb: torch.Tensor = None
    albedo_rgb: torch.Tensor = None
    spec_direct: torch.Tensor = None
    cubemaps_render: torch.Tensor = None

class SplatTexAvatars(RenderMixin, mlf.Pipeline):
    """
    Relightable head avatars: 2D Gaussians on FLAME with materials stored in UV maps,
    lit by a learnable environment map (direct) and a dynamic probe grid (indirect).
    """
    def __init__(
        self,
        seed: int, # The global seed to set.
        name: str, # The experiment name.
        outdir_root: str, # The root output directory.
        device: List[int],
        nepochs: int, # The number of training epochs.
        batch_size: int,
        report_iters: int,
        checkpoint_iters: int,
        texmap_size: int, # the size of the UV texture maps
        dataset_conf_train: Dict[str, Any], # the configuration of the training dataset to use
        dataset_conf_val: Dict[str, Any],
        dataset_conf_test: Dict[str, Any],
        flame_rotation: List[float],
        flame_2023_kwargs: Dict[str, Any],
        lr_colors: float=1.0e-3,
        lr_scales: float=1.0e-3,
        lr_displacement: float=1.0e-3,
        lr_opacities: float=1.0e-3,
        lr_normals: float=1.0e-3,
        lr_weight_module: float=1.0e-3,
        lr_reflectance: float=1.0e-3,
        lr_roughness: float=1.0e-3,
        lr_environment_map: float=1.0e-3,
        checkpoint: str=None,
        w_normals: float=0.0,
        w_albedo: float=0.0,
        w_mask: float=0.1,
        backface_culling: bool=False,
        padding: float=0.005,
        voxel_counts: Tuple[int, int, int]=(1, 1, 1),
        num_basis_blend: int=20,
        probe_resolution: int=128
    ):
        """
        Initialize a SplatTexAvatars object.

        :param seed The global seed to set.
        :param name The experiment name.
        :param outdir_root The root output directory.
        :param device A list of device indexes to use.
        :param nepochs The number of training epochs.
        :param batch_size The batch_size to set.
        :param dataset_conf_* The configuration of the train / validation / test datasets.
        :param flame_2023_kwargs Initialization keyword arguments for Flame2023
        :param checkpoint Checkpoint to load. If None no checkpoint will be loaded.
        """
        mlf.log.info(f"Initializing {self.__class__.__name__}")
        super(SplatTexAvatars, self).__init__(seed, name, outdir_root, device)
        mlf.tboard.init(self.outdir_instance)
        # save configuration as a file for easy finding later
        mlf.util.conf.save_conf(
            os.path.join(self.outdir_instance, f'{self.instance_name}.yaml'),
            seed=seed,
            name=name,
            outdir_root=outdir_root,
            device=device,
            nepochs=nepochs,
            batch_size=batch_size,
            report_iters=report_iters,
            checkpoint_iters=checkpoint_iters,
            texmap_size=texmap_size,
            dataset_conf_train=dataset_conf_train,
            dataset_conf_val=dataset_conf_val,
            dataset_conf_test=dataset_conf_test,
            flame_rotation=flame_rotation,
            flame_2023_kwargs=flame_2023_kwargs,
            checkpoint=checkpoint,
            lr_colors=lr_colors,
            lr_scales=lr_scales,
            lr_displacement=lr_displacement,
            lr_opacities=lr_opacities,
            lr_normals=lr_normals,
            lr_weight_module=lr_weight_module,
            lr_reflectance=lr_reflectance,
            lr_roughness=lr_roughness,
            lr_environment_map=lr_environment_map,
            w_normals=w_normals,
            w_albedo=w_albedo,
            w_mask=w_mask,
            backface_culling=backface_culling,
            padding=padding,
            voxel_counts=voxel_counts,
            num_basis_blend=num_basis_blend,
            probe_resolution=probe_resolution
        )

        # configure datasets
        self.batch_size = batch_size
        self.configure_dataloaders(dataset_conf_train, dataset_conf_val, dataset_conf_test, batch_size)

        # load FLAME
        mlf.log.info("Configuring FLAME...")
        self.flame_rotation = torch.tensor(flame_rotation).to(self.device)
        self.flame_model = t3d.Flame2023(**flame_2023_kwargs).to(self.device)

        # UV texture map resolution (one Gaussian per valid texel)
        self.tex_size = texmap_size

        # pipeline state
        self.interp_frame_len = 5
        self.nepochs = nepochs
        self.report_iters = report_iters
        self.checkpoint_iters = checkpoint_iters

        # learning rates
        self.lr_colors = lr_colors
        self.lr_scales = lr_scales
        self.lr_displacement = lr_displacement
        self.lr_opacities = lr_opacities
        self.lr_normals = lr_normals
        self.lr_environment_map = lr_environment_map
        self.lr_reflectance = lr_reflectance
        self.lr_roughness = lr_roughness
        self.lr_weight_module = lr_weight_module

        # loss weights
        self.w_normals = w_normals
        self.w_albedo = w_albedo
        self.w_mask = w_mask

        # assemble hyperparams dict for logging on tboard
        self.hparams_dict = {
            "tex_size": texmap_size,
            "lr_colors": lr_colors,
            "lr_scales": lr_scales,
            "lr_displacement": lr_displacement,
            "lr_opacities": lr_opacities,
            "lr_normals": lr_normals,
            "lr_environment_map": self.lr_environment_map,
            "w_normals": w_normals,
            "nepochs": nepochs,
            "w_albedo": w_albedo,
            "w_mask": w_mask
        }

        # initial Gaussian scales: the size of each texel on the neutral FLAME mesh
        with torch.no_grad():
            # neutral FLAME (zero shape, expression and pose)
            v_pos_mean = self.flame_model(
                torch.zeros(1,flame_2023_kwargs['nid_params'], device=self.device),
                torch.zeros(1,flame_2023_kwargs['nex_params'], device=self.device),
                torch.zeros(1, 3, device=self.device),
                torch.zeros(1, 3, device=self.device),
                torch.zeros(1, 3, device=self.device),
                torch.zeros(1, 6, device=self.device),
                torch.zeros(1, 3, device=self.device),
                return_lmks=False
            )
            # 3D position of every texel of the UV map
            gs_means_tex, mask, _, _ = t3d.algo.mesh.texture_to_v_pos(
                v_pos_mean.squeeze(),
                self.flame_model.verts_uvs.clone(),
                self.flame_model.faces,
                self.flame_model.textures_idx,
                self.tex_size, self.tex_size
            )
            # texel size = mean distance to the next texel in u and v; clamped to avoid huge Gaussians on UV seams
            dx = gs_means_tex[1:, :, :] - gs_means_tex[:-1, :, :]
            dy = gs_means_tex[:, 1:, :] - gs_means_tex[:, :-1, :]
            size_x = torch.nn.functional.pad(torch.norm(dx, dim=-1), (0, 0, 0, 1))
            size_y = torch.nn.functional.pad(torch.norm(dy, dim=-1), (0, 1, 0, 0))
            texel_size_map = (size_x + size_y) / 2.0

            valid_sizes = texel_size_map[mask]
            mean_size = valid_sizes.mean()

            texel_size_map = torch.clamp(texel_size_map, min=1e-6, max=mean_size * 3.0)

            texel_size_map[~mask] = texel_size_map[mask].mean()
            init_scales = torch.log(texel_size_map).unsqueeze(0).repeat(1, 3, 1, 1)

        # per-texel Gaussian attributes, stored as UV maps (before activation)
        self.gaussians = torch.nn.ParameterDict({
            'colors': torch.nn.Parameter(torch.zeros((1,3,self.tex_size,self.tex_size), device=self.device)),
            'scales': torch.nn.Parameter(init_scales.clone()),
            'displacement': torch.nn.Parameter(torch.zeros((1, 3, self.tex_size, self.tex_size), device=self.device)),
            'opacities': torch.nn.Parameter(torch.full((1, 1, self.tex_size, self.tex_size), 0.0, device=self.device)),
            'normals_rot': torch.nn.Parameter(torch.zeros((1, 3, self.tex_size, self.tex_size), device=self.device)),  # axis-angle rotation that refines the mesh normal
            'reflectance': torch.nn.Parameter(torch.full((1, 1, self.tex_size, self.tex_size), -4.0, device=self.device)),
            'roughness': torch.nn.Parameter(torch.full((1, 1, self.tex_size, self.tex_size), 1.5, device=self.device))})

        # range of the specular reflectance F0 (0.04 = typical dielectric, e.g. skin)
        self.min_reflectance = 0.04
        self.max_reflectance = 0.8

        # learnable environment map (direct light) and the split-sum BRDF lookup table
        self.environment_map_light = CubemapLight(base_res=128, scale = 1, bias = 0.0).to(self.device)
        self.brdf_lut = get_brdf_lut().to(self.device)

        self._resumed = checkpoint is not None

        # initialize the albedo from the first frame; returns the number of expression parameters
        num_basis_in = self.color_init()

        # blendshapes: expression parameters -> weights of learned correction bases
        self.num_basis_blend = num_basis_blend
        self.num_basis_in = num_basis_in

        self.backface_culling = backface_culling

        # MLP: FLAME expression parameters -> blendshape weights
        self.weight_module = torch.nn.Sequential(
                torch.nn.Linear(self.num_basis_in, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, self.num_basis_blend)
            ).to(self.device)

        # learned blendshape bases: per-texel position offsets and rotation (quaternion) corrections
        self.displacement_delta = torch.nn.Parameter(
            torch.zeros(self.num_basis_blend, 3, self.tex_size, self.tex_size, device=self.device)
        )

        self.normals_delta = torch.nn.Parameter(
            torch.zeros(self.num_basis_blend, 4, self.tex_size, self.tex_size, device=self.device)
        )

        self.total_iters = self.nepochs * len(self.trainloader)
        self.blend_start_iter = round(self.total_iters * 0.06) # blendshapes start after 6% of training
        self.nrm_start_iter = round(self.total_iters * 0.2) # normal loss starts after 20% of training

        self.configure_optims()

        # DDGI probe grid around the head
        self.probe_resolution = probe_resolution
        global_min_bounds, global_max_bounds= self.compute_global_grid_bounds(padding=padding)

        self.ddgi_grid = DDGIProbeGrid(
            min_bounds=global_min_bounds,
            max_bounds=global_max_bounds,
            voxel_counts=voxel_counts,
            device=self.device
        )

        # probe render resolution (factor > 1 renders larger and average-pools)
        self.high_res_factor = 1
        self.high_res = self.probe_resolution *self.high_res_factor

        # d_far: depth assigned to empty texels (Chebyshev visibility)
        probe_spacing = self.ddgi_grid.spacing
        self.d_far = 1.5 * torch.linalg.norm(probe_spacing)

        # converts planar depth to distance from the probe centre
        self.depth_mult_hr = utils.compute_depth_multiplier(
            self.high_res,
            self.ddgi_grid.get_cubemap_K(self.high_res)[0],
            self.device
        )

        # --- irradiance conversion (DDGI Eq. 1 on the cubemap) ---
        self.irr_in_res  = 16      # radiance texels used in the integral (omega_t)
        self.irr_out_res = 8       # irradiance texels stored per face (n_j)
        K_in = self.ddgi_grid.get_cubemap_K(self.irr_in_res)[0]
        self.irr_W = utils.build_irradiance_matrix(self.irr_in_res, self.irr_out_res, K_in, self.device)   # [384, 1536]

        # direction of every texel of the rendered cubemaps (for the back-face test)
        self.cube_dirs = utils.get_cubemap_pixel_dirs(self.probe_resolution, self.device)

        # metrics meter for validation
        self.metric_meter = t3d.metrics.MeterDict()

        self.binary_cross_entropy = torch.nn.BCELoss()

        if checkpoint is not None:
            mlf.log.info(f"Loading checkpoint from: {checkpoint}")
            self.checkpoint_load(checkpoint)

    def configure_dataloaders(
        self,
        dataset_conf_train: Dict[str, Any]=None,
        dataset_conf_val: Dict[str, Any]=None,
        dataset_conf_test: Dict[str, Any]=None,
        batch_size=1
    ) -> None:
        """
        Configure dataset loading and dataloaders.

        :param dataset_conf_train The configuration for the training set.
        :param dataset_conf_val The configuration for the validation set.
        :param dataset_conf_test The configuration for the testing set.
        """
        if dataset_conf_train is not None:
            mlf.log.info(f"Loading training set: {dataset_conf_train.key}...")
            self.trainset = tloaders.DatasetRegistry.get_dataset(
                dataset_conf_train.key, **dataset_conf_train.kwargs
            )
            self.trainloader = torch.utils.data.DataLoader(
                self.trainset, batch_size=batch_size, shuffle=True
            )
        else:
            mlf.log.info("Training set is None. Skipping.")

        if dataset_conf_val is not None:
            mlf.log.info(f"Loading validation set: {dataset_conf_val.key}...")
            self.evalset = tloaders.DatasetRegistry.get_dataset(
                dataset_conf_val.key, **dataset_conf_val.kwargs
            )
            self.evalloader = torch.utils.data.DataLoader(
                self.evalset, batch_size=batch_size, shuffle=False
            )
        else:
            mlf.log.info("Validation set is None. Skipping")

        if dataset_conf_test is not None:
            mlf.log.info(f"Loading test set: {dataset_conf_test.key}...")
            self.testset = tloaders.DatasetRegistry.get_dataset(
                dataset_conf_test.key, **dataset_conf_test.kwargs
            )
            self.testloader = torch.utils.data.DataLoader(
                self.testset, batch_size=batch_size, shuffle=False
            )
        else:
            mlf.log.info("Testing set is None. Skipping.")


    BLEND_OPTIMS = ("weight_module", "displacement_delta", "normals_delta")

    def configure_optims(self) -> None:
        """
        Configures one Adam optimizer and one cosine scheduler per parameter group.
        """
        groups = {
            "colors":             ([self.gaussians['colors']],              self.lr_colors),
            "scales":             ([self.gaussians['scales']],              self.lr_scales),
            "displacement":       ([self.gaussians['displacement']],        self.lr_displacement),
            "opacities":          ([self.gaussians['opacities']],           self.lr_opacities),
            "normals":            ([self.gaussians['normals_rot']],         self.lr_normals),
            "environment_map":    ([self.environment_map_light.base],       self.lr_environment_map),
            "reflectance":        ([self.gaussians['reflectance']],         self.lr_reflectance),
            "roughness":          ([self.gaussians['roughness']],           self.lr_roughness),
            "weight_module":      (list(self.weight_module.parameters()),   self.lr_weight_module),
            "displacement_delta": ([self.displacement_delta],               self.lr_displacement * 0.1),
            "normals_delta":      ([self.normals_delta],                    self.lr_normals * 0.1),
        }
        self.optims = {k: torch.optim.Adam(params, lr=lr) for k, (params, lr) in groups.items()}
        self.scheds = {k: torch.optim.lr_scheduler.CosineAnnealingLR(o, self.nepochs, eta_min=1e-6)
                       for k, o in self.optims.items()}


    def preprocess_sample(self, sample: tloaders.FlameSample) -> tloaders.FlameSample:
        """
        Input sample preprocessing happens here.
        Upload sample data to device.

        :param sample A FlameSample object.
        :return The processed sample, a FlameSample object.
        """
        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                sample[key] = value.to(self.device)
        return sample

    def parse_flame_params(self, sample: tloaders.FlameSample) -> Tuple[torch.Tensor, ...]:
        """
        Parses the FLAME parameters of the specified sample.

        :param sample A FlameSample object.
        :return A tuple containing flame parameters
        """
        flame_id_params = sample['fl_id_params']
        flame_ex_params = sample['fl_ex_params']
        flame_rot_params = sample['fl_rot']
        flame_neck_params = sample['fl_neck']
        flame_jaw_params = sample['fl_jaw']
        flame_eyes_params = sample['fl_eyes']
        flame_trans_params = sample['fl_trans']
        flame_static_offset_params = sample['fl_static_offset']
        return flame_id_params, flame_ex_params, flame_rot_params, flame_neck_params, flame_jaw_params, flame_eyes_params, flame_trans_params, flame_static_offset_params

    def get_first_frame_sample(self):
        """Return the training samples of the first timestep (all cameras)."""
        first_frame_samples=[]

        for i, cam_infos in enumerate(self.trainset.cam_infos):
            if cam_infos.timestep_index == 0:
                sample = self.trainset[i]
                sample = self.preprocess_sample(sample)
                first_frame_samples.append(sample)
            elif cam_infos.timestep_index > 0:
                break

        return first_frame_samples

    def compute_global_grid_bounds(self, padding=0.15):
        """Axis-aligned box that contains the FLAME mesh in every frame of all datasets (for the probe grid)."""
        with torch.no_grad():

            global_min = torch.tensor([float('inf'), float('inf'), float('inf')], device=self.device)
            global_max = torch.tensor([float('-inf'), float('-inf'), float('-inf')], device=self.device)

            datasets = [
                getattr(self, 'trainset', None),
                getattr(self, 'evalset', None),
                getattr(self, 'testset', None)
            ]

            for dataset in datasets:
                if dataset is not None:
                    idxs = []
                    seen_timestep_idxs = []

                    # take one sample per timestep index
                    for i, cam_info in enumerate(dataset.cam_infos):
                        t = cam_info.timestep_index
                        if t not in seen_timestep_idxs:
                            seen_timestep_idxs.append(t)
                            idxs.append(i)

                    subset = torch.utils.data.Subset(dataset, idxs)
                    loader = torch.utils.data.DataLoader(subset, batch_size=1, shuffle=False)

                    for sample in loader:
                        sample = self.preprocess_sample(sample)

                        # forward FLAME
                        (
                            fl_id_params,
                            fl_ex_params,
                            fl_rot,
                            fl_neck,
                            fl_jaw,
                            fl_eyes,
                            fl_trans,
                            fl_static_offsets
                        ) = self.parse_flame_params(sample)

                        v_pos = self.flame_model(
                            fl_id_params, fl_ex_params, fl_rot, fl_neck, fl_jaw, fl_eyes, fl_trans, return_lmks=False,
                            static_offset=fl_static_offsets
                        )

                        v_pos = v_pos.squeeze(0)

                        global_min = torch.min(global_min, v_pos.min(dim=0)[0])
                        global_max = torch.max(global_max, v_pos.max(dim=0)[0])

            global_min_bounds = global_min - padding
            global_max_bounds = global_max + padding

            mlf.log.info("Global Bounding Box computed successfully.")

            return global_min_bounds, global_max_bounds


    def color_init(self) -> int:
        """
        Initialize the albedo map from the first frame: every texel takes the average colour of the
        cameras that see it, weighted by the viewing angle and by visibility (depth test).

        :return The number of FLAME expression parameters (input size of the blendshape MLP).
        """
        with torch.no_grad():

            first_frame_samples = self.get_first_frame_sample()

            temp_loader = torch.utils.data.DataLoader(
                first_frame_samples,
                batch_size=1,
                shuffle=False
            )

            sample = next(iter(temp_loader))

            # forward FLAME
            (
                fl_id_params,
                fl_ex_params,
                fl_rot,
                fl_neck,
                fl_jaw,
                fl_eyes,
                fl_trans,
                fl_static_offsets
            ) = self.parse_flame_params(sample)

            v_pos = self.flame_model(
                fl_id_params, fl_ex_params, fl_rot, fl_neck, fl_jaw, fl_eyes, fl_trans, return_lmks=False,
                static_offset=fl_static_offsets
            )

            # 3D position of every texel of the UV map
            gs_means_tex, mask, pix_to_face, bary_coords = t3d.algo.mesh.texture_to_v_pos(
                v_pos.squeeze(),
                self.flame_model.verts_uvs.clone(),
                self.flame_model.faces,
                self.flame_model.textures_idx,
                self.tex_size,
                self.tex_size
            )

            # valid texels
            gs_mask = torch.nonzero(mask)

            # activated texture maps
            tex_colors = torch.sigmoid(self.gaussians['colors']).squeeze(0).permute(1, 2, 0)
            tex_scales = torch.exp(self.gaussians['scales']).squeeze(0).permute(1, 2, 0)
            tex_disp   = self.gaussians['displacement'].squeeze(0).permute(1, 2, 0)
            tex_rot    = self.gaussians['normals_rot'].squeeze(0).permute(1, 2, 0)

            # sample at the valid texels (fully opaque for the visibility test)
            gs_colors    = tex_colors[gs_mask[:, 0], gs_mask[:, 1], :]
            gs_scales    = tex_scales[gs_mask[:, 0], gs_mask[:, 1], :]
            gs_dis       = tex_disp[gs_mask[:, 0], gs_mask[:, 1], :] / self.tex_size
            gs_opacities_solid = torch.ones(gs_mask.shape[0], device=self.device)
            gs_rot_aa    = tex_rot[gs_mask[:, 0], gs_mask[:, 1], :]

            # mesh normals at every Gaussian, rotated by the learned refinement
            gs_nrms_base = t3d.algo.mesh.interpolate_vertex_normals(
                            v_pos.squeeze(), self.flame_model.faces, pix_to_face, bary_coords
                        )
            gs_nrms_base = gs_nrms_base[gs_mask[:, 0], gs_mask[:, 1], :]

            q = pytorch3d.transforms.axis_angle_to_quaternion(gs_rot_aa)
            n_refined = pytorch3d.transforms.quaternion_apply(q, gs_nrms_base)
            n_refined = torch.nn.functional.normalize(n_refined, dim=-1)

            # positions: point on the mesh + learned offset
            gs_means_base = gs_means_tex[gs_mask[:, 0], gs_mask[:, 1], :]
            gs_means = gs_means_base + gs_dis

            # disc orientation from the refined normal
            gs_rot_matrices = t3d.algo.onb.duff(n_refined)                          # Nx3x3
            gs_quats = pytorch3d.transforms.matrix_to_quaternion(gs_rot_matrices)   # Nx4

            num_gaussians = gs_mask.shape[0]

            total_weighted_color = torch.zeros((num_gaussians, 3), device=self.device)
            total_weights = torch.zeros((num_gaussians, 1), device=self.device)

            for sample in temp_loader:

                rbuffer = t3d.render.surfsplats.rasterize(
                    means=gs_means,
                    scales=gs_scales,
                    opacities=gs_opacities_solid,
                    quats=gs_quats,
                    colors=gs_colors.unsqueeze(0),
                    c2w=sample['c2w'],
                    K=sample['K'],
                    width=sample['width'].squeeze().cpu().item(),
                    height=sample['height'].squeeze().cpu().item(),
                    bg=torch.ones([1, 3], device=self.device),
                    mode='gsplat',
                    depth_mode='median'
                )

                # weight = cosine between the view direction and the normal
                view_direction = sample['campos'] - gs_means
                view_direction = torch.nn.functional.normalize(view_direction, dim=-1)

                weight = (view_direction * n_refined).sum(dim=-1, keepdim=True)

                # projected position of every Gaussian in [-1, 1] (for grid_sample)
                uvs = rbuffer['means2d']
                w, h = sample['width'].squeeze(), sample['height'].squeeze()
                uvs_norm = (uvs / torch.tensor([w, h], device=self.device)) * 2.0 - 1.0
                grid = uvs_norm.unsqueeze(1)

                # occlusions: keep only Gaussians at the depth of the visible surface
                uvs_clamped = uvs.squeeze().clone()
                uvs_clamped[:, 0] = uvs_clamped[:, 0].clamp(0, w - 1)
                uvs_clamped[:, 1] = uvs_clamped[:, 1].clamp(0, h - 1)

                median_depth = rbuffer['median'].squeeze()
                pixel_median_depth = median_depth[uvs_clamped[:, 1].long(), uvs_clamped[:, 0].long()]

                epsilon = 0.01
                is_visible = (rbuffer['depths'].squeeze(0) - pixel_median_depth).abs() < epsilon
                weight = weight * is_visible.float().unsqueeze(-1)

                # image colour at the projected position
                sampled_rgb = torch.nn.functional.grid_sample(
                    sample['rgb'].permute(0, 3, 1, 2),
                    grid,
                    mode='bilinear',
                    padding_mode='zeros',
                    align_corners=True
                ).squeeze().permute(1, 0) # [N, 3]

                weight = weight.squeeze(0)

                total_weighted_color += weight * sampled_rgb
                total_weights += weight

            # weighted average, stored as inverse sigmoid (the map is activated with a sigmoid)
            final_rgb = total_weighted_color / (total_weights + 1e-8)

            final_rgb = torch.clamp(final_rgb, 0.001, 0.999)
            final_rgb_raw = torch.log(final_rgb / (1.0 - final_rgb))

            updated_init_colors = torch.zeros((1, 3, self.tex_size, self.tex_size), device=self.device)
            updated_init_colors[0, :, gs_mask[:, 0], gs_mask[:, 1]] = final_rgb_raw.permute(1, 0)

            self.gaussians['colors'].copy_(updated_init_colors)

            mlf.log.info("Color initialization complete!")

            num_basis_in = sample['fl_ex_params'].shape[-1]

            return num_basis_in


    def step(self, sample: tloaders.FlameSample):
        """
        Perform one forward step:
        Gaussians on FLAME -> direct light -> probes -> indirect light -> final render -> losses.

        :param sample A dataset sample.
        :return A StepOutput object.
        """
        # ==================================================================
        # 1. Gaussians on the FLAME mesh (positions, normals, materials)
        # ==================================================================
        (
            fl_id_params,
            fl_ex_params,
            fl_rot,
            fl_neck,
            fl_jaw,
            fl_eyes,
            fl_trans,
            fl_static_offsets
        ) = self.parse_flame_params(sample)

        v_pos = self.flame_model(
            fl_id_params, fl_ex_params, fl_rot, fl_neck, fl_jaw, fl_eyes, fl_trans, return_lmks=False,
            static_offset=fl_static_offsets
        )

        # 3D position of every texel of the UV map
        gs_means_tex, mask, pix_to_face, bary_coords = t3d.algo.mesh.texture_to_v_pos(
            v_pos.squeeze(),
            self.flame_model.verts_uvs.clone(),
            self.flame_model.faces,
            self.flame_model.textures_idx,
            self.tex_size,
            self.tex_size
        )

        # valid texels
        gs_mask = torch.nonzero(mask)

        # blendshapes (only after blend_start_iter)
        blend_weight = None if self.curr_iter < self.blend_start_iter else fl_ex_params

        # base rotation to quaternion before blending
        q_base = pytorch3d.transforms.axis_angle_to_quaternion(
            self.gaussians['normals_rot'].squeeze(0).permute(1, 2, 0)
            ).permute(2, 0, 1).unsqueeze(0)   # [1,4,H,W]

        if blend_weight is not None:

            psi = self.weight_module(blend_weight[:,:self.num_basis_in]) # [B, num_basis_blend]

            disp_blended = (
                self.gaussians['displacement']
                + (psi.view(self.num_basis_blend, 1, 1, 1) * self.displacement_delta).sum(0, keepdim=True)
            )

            delta_raw = (psi.view(self.num_basis_blend, 1, 1, 1) * self.normals_delta).sum(0, keepdim=True)

            # additive quaternion composition
            rot_blended_raw = q_base + delta_raw
            rot_blended = torch.nn.functional.normalize(rot_blended_raw, dim=1)

            tex_disp = disp_blended.squeeze(0).permute(1, 2, 0)
            tex_rot  = rot_blended.squeeze(0).permute(1, 2, 0)
        else:
            tex_disp = self.gaussians['displacement'].squeeze(0).permute(1, 2, 0)
            tex_rot = q_base.squeeze(0).permute(1, 2, 0)

        # activated texture maps
        tex_colors = torch.sigmoid(self.gaussians['colors']).squeeze(0).permute(1, 2, 0)
        tex_scales = torch.exp(self.gaussians['scales']).squeeze(0).permute(1, 2, 0)
        tex_opac   = torch.sigmoid(self.gaussians['opacities']).squeeze(0).permute(1, 2, 0)
        tex_reflectance = torch.sigmoid(self.gaussians['reflectance']).squeeze(0).permute(1, 2, 0)
        tex_reflectance = self.min_reflectance + (self.max_reflectance - self.min_reflectance) * tex_reflectance
        tex_roughness = torch.sigmoid(self.gaussians['roughness']).squeeze(0).permute(1, 2, 0)

        # sample at the valid texels
        gs_colors    = tex_colors[gs_mask[:, 0], gs_mask[:, 1], :]
        gs_scales    = tex_scales[gs_mask[:, 0], gs_mask[:, 1], :]
        gs_dis       = tex_disp[gs_mask[:, 0], gs_mask[:, 1], :] / self.tex_size
        gs_opacities = tex_opac[gs_mask[:, 0], gs_mask[:, 1], :].squeeze()
        gs_rot_quat    = tex_rot[gs_mask[:, 0], gs_mask[:, 1], :]
        gs_reflectance = tex_reflectance[gs_mask[:, 0], gs_mask[:, 1], :]
        gs_roughness = tex_roughness[gs_mask[:, 0], gs_mask[:, 1], :]

        # mesh normals at every Gaussian
        gs_nrms_base = t3d.algo.mesh.interpolate_vertex_normals(
                        v_pos.squeeze(), self.flame_model.faces, pix_to_face, bary_coords
                    )
        gs_nrms_base = gs_nrms_base[gs_mask[:, 0], gs_mask[:, 1], :]
        gs_nrms_base = F.normalize(gs_nrms_base, dim=-1)

        # refined normals: rotate the mesh normals by the learned rotation
        q = torch.nn.functional.normalize(gs_rot_quat, dim=-1)
        n_refined = pytorch3d.transforms.quaternion_apply(q, gs_nrms_base)

        # positions: point on the mesh + learned offset
        gs_means_base = gs_means_tex[gs_mask[:, 0], gs_mask[:, 1], :]
        gs_means = gs_means_base + gs_dis

        # disc orientation from the refined normal
        gs_rot_matrices = t3d.algo.onb.duff(n_refined) # Nx3x3
        gs_quats = pytorch3d.transforms.matrix_to_quaternion(gs_rot_matrices) # Nx4

        # ==================================================================
        # 2. Direct light from the environment map (diffuse + split-sum specular)
        # ==================================================================
        self.environment_map_light.build_mips()

        specular_mono = [s.mean(dim=-1, keepdim=True) for s in self.environment_map_light.specular]

        # diffuse: irradiance in the direction of the normal
        direct_light_rgb = dr.texture(
            self.environment_map_light.diffuse[None].contiguous(),
            n_refined.reshape(1, 1, -1, 3).contiguous(),
            filter_mode="linear",
            boundary_mode="cube",
        ).reshape(-1, 3)

        # view and reflection directions
        view_dir = sample['campos'] - gs_means
        view_dir = F.normalize(view_dir, dim=-1)

        cos_theta   = (n_refined * view_dir).sum(-1, keepdim=True).clamp(min=0.0)
        reflect_dir = 2.0 * cos_theta * n_refined - view_dir

        # BRDF LUT
        NoV       = saturate_dot(n_refined, view_dir)# [N, 1]
        fg_uv     = torch.cat([NoV, gs_roughness], dim=-1)# [N, 2]

        fg_lookup = dr.texture(
            self.brdf_lut,
            fg_uv.reshape(1, 1, -1, 2).contiguous(),# [1, 1, N, 2]
            filter_mode="linear",
            boundary_mode="clamp",
        ).reshape(-1, 2)# [N, 2]

        # pre-filtered environment, mip level by roughness
        mip_level  = self.environment_map_light.get_mip(gs_roughness)# [N, 1]

        spec_light = dr.texture(
            specular_mono[0][None, ...],
            reflect_dir.reshape(1, 1, -1, 3).contiguous(),
            mip=[m[None, ...] for m in specular_mono[1:]],
            mip_level_bias=mip_level.reshape(1, 1, -1),
            filter_mode="linear-mipmap-linear",
            boundary_mode="cube",
        ).reshape(-1, 1)

        ks = utils.fresnel_schlick_roughness(NoV, gs_roughness, gs_reflectance)
        spec_scale_bias = ks * fg_lookup[..., 0:1] + fg_lookup[..., 1:2]
        spec_direct = spec_light * spec_scale_bias

        gs_colors_direct_lit  = direct_light_rgb * gs_colors

        # ==================================================================
        # 3. Probe cubemaps: the head lit by the direct light, seen from every probe
        # ==================================================================
        # squared distance Gaussian-probe, rendered as an extra channel (2nd moment for Chebyshev)
        gs_dist_sq_per_probe = ((gs_means.unsqueeze(0) - self.ddgi_grid.probe_positions.unsqueeze(1)) ** 2).sum(-1) # [total_probes, N]
        gs_dist_sq_per_probe = gs_dist_sq_per_probe.clamp_max(self.d_far ** 2)
        gs_dist_sq_expanded = gs_dist_sq_per_probe.repeat_interleave(6, dim=0)  # [total_probes*6, N]

        # 4 channels [rgb, r^2]
        feats = torch.cat([
            gs_colors_direct_lit.expand(self.ddgi_grid.total_probes*6, -1, -1),  # [total_probes*6, N, 3]
            gs_dist_sq_expanded.unsqueeze(-1)                                    # [total_probes*6, N, 1]
        ], dim=-1)  # [total_probes*6, N, 4]

        bg_rgb = torch.zeros([self.ddgi_grid.total_probes*6, 3], device=self.device)
        bg_feature = torch.zeros([self.ddgi_grid.total_probes*6, 1], device=self.device)
        bg = torch.cat([bg_rgb, bg_feature], dim=-1)

        # radiance + depth (geometry detached)
        rbuffer_cubemap = t3d.render.surfsplats.rasterize(
            means=gs_means.detach().contiguous(),
            scales=gs_scales.detach().contiguous(),
            opacities=gs_opacities.detach().contiguous(),
            quats=gs_quats.detach().contiguous(),
            colors=feats.contiguous(),
            c2w=self.ddgi_grid.get_cubemap_c2w().contiguous(),
            K=self.ddgi_grid.get_cubemap_K(self.high_res),
            width=self.high_res,
            height=self.high_res,
            bg=bg,
            mode='gsplat',
            depth_mode='expected'
        )

        # mesh normals seen from every probe: at every texel, the normal of the visible surface (for the back-face mask)
        with torch.no_grad():
            C = self.ddgi_grid.total_probes * 6
            rbuffer_nrm = t3d.render.surfsplats.rasterize(
                means=gs_means.detach().contiguous(),
                scales=gs_scales.detach().contiguous(),
                opacities=gs_opacities.detach().contiguous(),
                quats=gs_quats.detach().contiguous(),
                colors=gs_nrms_base.detach().expand(C, -1, -1),     # same normals for every camera
                c2w=self.ddgi_grid.get_cubemap_c2w().contiguous(),
                K=self.ddgi_grid.get_cubemap_K(self.high_res),
                width=self.high_res,
                height=self.high_res,
                bg=torch.zeros([C, 3], device=self.device),          # empty = zero normal
                mode='gsplat',
                depth_mode='expected'
            )
        nrm_hr = rbuffer_nrm['rgb'].permute(0, 3, 1, 2)          # [6P, 3, H, W]
        flat_nrm = F.avg_pool2d(nrm_hr, kernel_size=self.high_res_factor, stride=self.high_res_factor)

        final_probe_rgb_hr = rbuffer_cubemap['rgb'][..., :3] # 3 channels
        final_probe_rgb_hr = final_probe_rgb_hr.permute(0, 3, 1, 2)

        # planar depth -> radial depth
        depth_nchw_hr = rbuffer_cubemap['depth'].permute(0, 3, 1, 2).detach()  # [6P, 1, R, R]
        depth_mult_hr = self.depth_mult_hr.squeeze(0).squeeze(0)

        final_radial_depth_hr = depth_nchw_hr * depth_mult_hr

        # depth moments for the Chebyshev test (empty texels -> d_far)
        acc_r2_hr = rbuffer_cubemap['features'][..., :1].permute(0, 3, 1, 2).detach() # accumulated r^2
        alphas_hr = rbuffer_cubemap['alphas'].permute(0, 3, 1, 2).detach()
        acc_d_hr = final_radial_depth_hr * alphas_hr

        m1_hr = acc_d_hr + (1 - alphas_hr) * self.d_far
        m2_hr = acc_r2_hr + (1 - alphas_hr) * (self.d_far ** 2)
        m1_hr = m1_hr.clamp_max(self.d_far)

        m1 = F.avg_pool2d(m1_hr, kernel_size=self.high_res_factor, stride=self.high_res_factor)
        m2 = F.avg_pool2d(m2_hr, kernel_size=self.high_res_factor, stride=self.high_res_factor)
        alphas = F.avg_pool2d(alphas_hr, kernel_size=self.high_res_factor, stride=self.high_res_factor)
        final_probe_rgb = F.avg_pool2d(final_probe_rgb_hr, kernel_size=self.high_res_factor, stride=self.high_res_factor)

        # ---------- radiance -> irradiance (DDGI Eq. 1) ----------
        P = self.ddgi_grid.total_probes

        # (1) back faces -> 0 (DDGI 2021, Sec. 4.1): texel direction omega_t vs mesh normal n_p
        dirs = self.cube_dirs.repeat(P, 1, 1, 1)                                   # [6P, R, R, 3]
        nrm = F.normalize(flat_nrm.permute(0, 2, 3, 1), dim=-1)                     # [6P, R, R, 3]
        front = ((dirs * nrm).sum(-1) < 0).float().unsqueeze(1)                     # [6P, 1, R, R]  1 = front face
        radiance = final_probe_rgb * front                                          # empty texels are already 0 (black bg)

        # (2) radiance L_t at 16x16 per face
        rad_in = F.adaptive_avg_pool2d(radiance, self.irr_in_res)                   # [6P, 3, 16, 16]
        rad_in = rad_in.view(P, 6, 3, self.irr_in_res, self.irr_in_res)             # [P, 6, 3, 16, 16]
        rad_in = rad_in.permute(0, 1, 3, 4, 2).reshape(P, -1, 3)                    # [P, 1536, 3]  same order as omega_t

        # (3) E_bar = W @ L  for every probe
        irr = torch.einsum('jt,ptc->pjc', self.irr_W, rad_in)                       # [P, 384, 3]

        # (4) back to cubemap layout
        r = self.irr_out_res
        flat_irr = irr.view(P, 6, r, r, 3).permute(0, 1, 4, 2, 3).reshape(P * 6, 3, r, r)   # [6P, 3, 8, 8]

        probe_coverage = alphas.view(P, -1).mean(dim=1)       # [P]: fraction of the cubemap covered by geometry
        probe_inside = probe_coverage > 0.95                  # [P]: True = probe inside the head

        # ==================================================================
        # 4. Indirect light: the 8 probes of each Gaussian's cell
        #    (trilinear x Chebyshev visibility x back-face x inside-probe weights)
        # ==================================================================
        probe_ids ,base_weights = self.ddgi_grid.get_cube_probes_weights(gs_means)

        dist_to_probe = torch.norm(gs_means.unsqueeze(-2) - self.ddgi_grid.probe_positions[probe_ids], dim=-1).detach()

        normalized_weights, sampled_cubemap_rgb, probe_dot = utils.sample_probes_with_occlusion_test(
                    directions=n_refined,
                    probe_ids=probe_ids,
                    res=self.probe_resolution,          # resolution of the depth maps (visibility)
                    flat_depth=m1,
                    flat_depth_sq=m2,
                    flat_alpha=alphas,
                    dist_to_probe=dist_to_probe,
                    base_weights=base_weights,
                    probe_positions=self.ddgi_grid.probe_positions,
                    gs_means=gs_means,
                    probe_inside=probe_inside,
                    flat_irr=flat_irr,
                    irr_res=self.irr_out_res,
                )

        lit_rgb =(sampled_cubemap_rgb * normalized_weights.unsqueeze(-1)).sum(dim=1)

        # final colour: albedo * (direct + indirect) + specular
        diffuse_rgb = gs_colors * (direct_light_rgb + lit_rgb)
        gs_colors_lit = diffuse_rgb + spec_direct

        # ==================================================================
        # 5. Final render from the sample camera
        # ==================================================================
        if self.backface_culling:
            visible = (n_refined * view_dir).sum(-1) > 0
        else:
            visible = torch.ones(gs_means.shape[0], dtype=torch.bool, device=self.device)

        rbuffer = t3d.render.surfsplats.rasterize(
            means=gs_means[visible],
            scales=gs_scales[visible],
            opacities=gs_opacities[visible],
            quats=gs_quats[visible],
            colors=gs_colors_lit[visible].unsqueeze(0),
            c2w=sample['c2w'],
            K=sample['K'],
            width=sample['width'].squeeze().cpu().item(),
            height=sample['height'].squeeze().cpu().item(),
            bg=torch.ones([1, 3], device=self.device),
            mode='gsplat',
            depth_mode='expected'
        )

        torch.cuda.empty_cache()

        # ==================================================================
        # 6. Losses
        # ==================================================================
        # photometric: L1 + 0.2 D-SSIM
        loss_total = 0.0
        loss_rgb = t3d.loss.l1(rbuffer['rgb'], sample['rgb'])
        loss_ssim = 1.0 - t3d.loss.ssim(rbuffer['rgb'].squeeze(), sample['rgb'].squeeze())
        loss_total += loss_rgb + 0.2 * loss_ssim

        # rendered normals consistent with the normals from depth (2DGS)
        loss_normals = 0.0
        if self.w_normals > 0.0 and self.curr_iter >= self.nrm_start_iter:

            normals = rbuffer['normals'].squeeze().permute(2, 0, 1)
            normals_from_depth = rbuffer['surf_normals'].squeeze().permute(2, 0, 1)
            normals_from_depth = normals_from_depth * rbuffer['alphas'].squeeze(0).permute(2, 0, 1).detach()
            error_nrm = (1 - (normals * normals_from_depth).sum(dim=0))[None]
            loss_normals = error_nrm.mean()

            loss_total += loss_normals * self.w_normals

        # opacity: binary cross-entropy with the person mask
        loss_mask = 0.0
        if self.w_mask > 0.0:
            flame_mask = sample['msk'][..., None]                                   # [1, H, W, 1], 1 = person
            loss_mask = self.binary_cross_entropy(rbuffer['alphas'].squeeze(), flame_mask.squeeze())
            loss_total += self.w_mask * loss_mask

        # albedo flattening: piecewise-constant albedo
        loss_albedo = 0.0
        if (self.w_albedo > 0.0):
            gt_uv_albedo, visible_uv_mask = albedo_loss.image_space_to_visible_uv(
                sample['rgb'],
                sample['c2w'],
                sample['K'],
                self.tex_size,
                gs_mask,
                gs_means_tex[gs_mask[:, 0], gs_mask[:, 1], :].unsqueeze(0).clone().detach(),
                v_pos.squeeze(),
                self.flame_model.faces,
                self.flame_model.verts_uvs,
                self.flame_model.textures_idx,
            )

            gt_albedo = gt_uv_albedo * visible_uv_mask.unsqueeze(-1)
            albedo = torch.sigmoid(self.gaussians['colors']).squeeze(0).permute(1, 2, 0)* visible_uv_mask.unsqueeze(-1)
            loss_albedo = albedo_loss.piecewise_constancy(gt_albedo.unsqueeze(0).permute(0, 3, 1, 2), albedo.unsqueeze(0).permute(0, 3, 1, 2))
            loss_total += self.w_albedo * loss_albedo

        final_radial_depth_grouped = final_radial_depth_hr.reshape(-1, 6, 1, self.probe_resolution, self.probe_resolution)

        return StepOutput(
            rbuffer=rbuffer,
            loss_total=loss_total,
            loss_rgb=loss_rgb,
            loss_ssim=loss_ssim,
            loss_normals=loss_normals,
            v_pos=v_pos.squeeze(),
            gs_means=gs_means,
            cubemaps_irr=flat_irr.view(-1, 6, 3, self.irr_out_res, self.irr_out_res),
            probe_dot= probe_dot,
            visible=visible,
            normals=n_refined,
            cubemaps_depth=final_radial_depth_grouped,
            gs_reflectance=gs_reflectance,
            gs_roughness=gs_roughness,
            gs_scales=gs_scales,
            gs_quats=gs_quats,
            gs_opacities=gs_opacities,
            gs_means_tex=gs_means_tex,
            valid_pixel_mask=gs_mask,
            direct_light_rgb=direct_light_rgb,
            indirect_light_rgb=lit_rgb,
            spec_direct = spec_direct,
            albedo_rgb=gs_colors,
            cubemaps_render=rbuffer_cubemap['rgb'].permute(0, 3, 1, 2).reshape(-1, 6, 3, self.probe_resolution, self.probe_resolution)
        )

    def train_(self) -> None:
        """
        Start the training process
        """

        try:
            mlf.log.info(f"{self.__class__.__name__}: Starting training")

            start_epoch = self.curr_epoch if self._resumed else 0

            for e in range(start_epoch, self.nepochs):
                self.curr_epoch = e
                epoch_loop = tqdm(enumerate(self.trainloader), total=len(self.trainloader), desc=f"Epoch {self.curr_epoch}")
                for idx, sample in epoch_loop:

                    sample = self.preprocess_sample(sample)

                    step_output = self.step(sample)

                    # backward
                    step_output.loss_total.backward()

                    # optim steps (blendshape groups only after blend_start_iter)
                    blend_on = self.curr_iter >= self.blend_start_iter
                    for name, optim in self.optims.items():
                        if name in self.BLEND_OPTIMS and not blend_on:
                            continue
                        optim.step()
                        optim.zero_grad(set_to_none=True)

                    self.ema.update('loss_total', step_output.loss_total)

                    if self.curr_iter % 10 == 0:
                        curr_lr = self.optims['colors'].param_groups[0]['lr']
                        loss_dict = self.ema.get()
                        loss_dict.update({'lr': curr_lr})
                        epoch_loop.set_postfix(loss_dict)

                    if self.curr_iter % self.report_iters == 0:
                        self.report(sample, step_output)

                    if self.curr_iter % self.checkpoint_iters == 0:
                        self.checkpoint_save()

                    self.curr_iter += 1

                for name, sched in self.scheds.items():
                    sched.step()
                    mlf.tboard.scalar(self.optims[name].param_groups[0]['lr'], f"lr/{name}", self.curr_epoch)

                if self.evalloader is not None:
                    metrics_dict_nvs = self.validate()
                    mlf.log.info(f"e: {self.curr_epoch} | i: {self.curr_iter} - Novel View Synthesis:")
                    for key, value in metrics_dict_nvs.items():
                        mlf.log.info(f"{key}: {value}")

            # final validate + test
            metrics_dict_nvs_final = self.validate()
            mlf.log.info(f"e: {self.curr_epoch} | i: {self.curr_iter} - Novel View Synthesis:")
            for key, value in metrics_dict_nvs_final.items():
                mlf.log.info(f"{key}: {value}")

            metrics_dict_reenact_final = self.test()
            mlf.log.info(f"e: {self.curr_epoch} | i: {self.curr_iter} - Self-Reenactment:")
            for key, value in metrics_dict_reenact_final.items():
                mlf.log.info(f"{key}: {value}")

            self.write_metrics_file(metrics_dict_nvs_final, metrics_dict_reenact_final)
            mlf.log.info(f"{self.__class__.__name__}: Training terminated.")

        except BaseException as ex:
            mlf.log.info(f"Exception: {self.instance_name}")
            mlf.log.info(f"{ex}")
            raise ex


    def forward(
        self,
        id,
        cam_id,
        timestep_index,
        fovx,
        fovy,
        fx,
        fy,
        cx,
        cy,
        K,
        extrin,
        R,
        T,
        c2w,
        campos,
        projmat,
        rgb,
        msk,
        width,
        height,
        fl_id_params,
        fl_ex_params,
        fl_trans,
        fl_rot,
        fl_neck,
        fl_jaw,
        fl_eyes,
        fl_static_offset,
    ) -> StepOutput:
        sample = tloaders.FlameSample(
            id=id,
            cam_id=cam_id,
            timestep_index=timestep_index,
            fovx=fovx,
            fovy=fovy,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            K=K,
            extrin=extrin,
            R=R,
            T=T,
            c2w=c2w,
            campos=campos,
            projmat=projmat,
            rgb=rgb,
            msk=msk,
            width=width,
            height=height,
            fl_id_params=fl_id_params,
            fl_ex_params=fl_ex_params,
            fl_trans=fl_trans,
            fl_rot=fl_rot,
            fl_neck=fl_neck,
            fl_jaw=fl_jaw,
            fl_eyes=fl_eyes,
            fl_static_offset=fl_static_offset,
        )
        self.preprocess_sample(sample)
        out = self.step(sample)
        return out

    @torch.no_grad()
    def _evaluate(self, dataset, loader, tag: str, mode: str) -> Dict[str, Any]:
        """
        Run one evaluation pass over a dataset and log PSNR / SSIM / LPIPS.

        :param tag  Name used in the logs and tensorboard (e.g. "Novel view synthesis")
        :param mode Passed to report() ('val' or 'test')
        :return The averaged metrics
        """
        # report a different random frame at each evaluation
        report_idx = random.choice(range(1, len(dataset)))
        self.metric_meter.reset()

        mlf.log.info(f"{tag} - epoch {self.curr_epoch}...")
        loop = tqdm(enumerate(loader), total=len(loader), desc=f"{tag} - epoch {self.curr_epoch}")
        for idx, sample in loop:
            sample = self.preprocess_sample(sample)
            step_output = self.step(sample)

            gt = sample['rgb'].squeeze(0)
            pred = step_output.rbuffer['rgb'].squeeze(0)
            self.metric_meter.update('psnr', t3d.metrics.psnr(gt, pred))
            self.metric_meter.update('ssim', t3d.metrics.ssim(gt, pred))
            self.metric_meter.update('lpips', t3d.metrics.lpips(gt.permute(2, 0, 1), pred.permute(2, 0, 1)))

            if idx % report_idx == 0:
                self.report(sample, step_output, mode)

        metrics_dict = self.metric_meter.get()
        self.metric_meter.reset()
        for name in ('psnr', 'ssim', 'lpips'):
            mlf.tboard.scalar(metrics_dict[name], f"{tag}-{name.upper()}", self.curr_epoch)
        mlf.log.info(f"{tag} terminated.")
        return metrics_dict

    def validate(self) -> Dict[str, Any]:
        """Novel view synthesis: held-out camera."""
        return self._evaluate(self.evalset, self.evalloader, "Novel view synthesis", 'val')

    def test(self) -> Dict[str, Any]:
        """Self-reenactment: held-out sequence."""
        return self._evaluate(self.testset, self.testloader, "Self-reenactment", 'test')

    @torch.no_grad()
    def checkpoint_save(self, keep_last_n: int = 3):
        """
        Save a checkpoint and keep only the last keep_last_n.
        """
        chkp_filename = f"{self.instance_name}-{self.get_filename_suffix()}.chkp"
        chkp_filepath = os.path.join(self.outdir_chkp, chkp_filename)
        mlf.log.info(f"Saving checkpoint at: {chkp_filepath}")

        out_state = {
            "curr_epoch": self.curr_epoch,
            "curr_iter": self.curr_iter,
            "gaussians": self.gaussians.state_dict(),
            "environment_map": self.environment_map_light.state_dict(),
            "weight_module": self.weight_module.state_dict(),
            "displacement_delta": self.displacement_delta,
            "normals_delta": self.normals_delta,
        }

        for name in self.optims:
            out_state[f"optim_{name}"] = self.optims[name].state_dict()
            out_state[f"sched_{name}"] = self.scheds[name].state_dict()

        torch.save(out_state, chkp_filepath)
        mlf.log.info("Checkpoint saved.")

        existing_chkps = sorted(
            [os.path.join(self.outdir_chkp, f) for f in os.listdir(self.outdir_chkp) if f.endswith('.chkp')],
            key=os.path.getmtime
        )
        for old_chkp in existing_chkps[:-keep_last_n]:
            os.remove(old_chkp)
            mlf.log.info(f"Removed old checkpoint: {old_chkp}")


    @torch.no_grad()
    def checkpoint_load(self, path):
        """
        Load a checkpoint

        :param path The filepath of the checkpoint file to load.
        """
        state_dict = torch.load(path, weights_only=False)
        self.curr_epoch = state_dict['curr_epoch']
        self.curr_iter = state_dict['curr_iter']

        self.gaussians.load_state_dict(state_dict['gaussians'])
        self.environment_map_light.load_state_dict(state_dict['environment_map'])
        self.weight_module.load_state_dict(state_dict['weight_module'])
        with torch.no_grad():
            self.displacement_delta.copy_(state_dict['displacement_delta'])
            self.normals_delta.copy_(state_dict['normals_delta'])

        for name in self.optims:
            self.optims[name].load_state_dict(state_dict[f"optim_{name}"])
            self.scheds[name].load_state_dict(state_dict[f"sched_{name}"])


    @torch.no_grad()
    def _raster(self, sample, step_out, colors, bg_channels=3):
        """Rasterize the same visible Gaussians as the final render, with other per-Gaussian colours."""
        m = step_out.visible if step_out.visible is not None else slice(None)
        return t3d.render.surfsplats.rasterize(
            means=step_out.gs_means[m],
            scales=step_out.gs_scales[m],
            opacities=step_out.gs_opacities[m],
            quats=step_out.gs_quats[m],
            colors=colors[m].unsqueeze(0),
            c2w=sample['c2w'],
            K=sample['K'],
            width=sample['width'].squeeze().cpu().item(),
            height=sample['height'].squeeze().cpu().item(),
            bg=torch.zeros([1, bg_channels], device=self.device),
            mode='gsplat',
            depth_mode='expected'
        )

    @torch.no_grad()
    def report(self, sample: tloaders.FlameSample, step_out: StepOutput, mode: Literal['train', 'val', 'test']='train') -> None:
        """
        Log training data to tensorboard and save to disk

        :param sample A FlameSample object.
        :param step_out A StepOutput object.
        """
        # random colour per Gaussian, to see the individual splats
        gs_rgbs_debug = torch.abs(torch.rand_like(step_out.gs_means))
        gs_rgbs_debug = gs_rgbs_debug / gs_rgbs_debug.max()

        # render every component of the shading
        rbuffer_albedo       = self._raster(sample, step_out, step_out.albedo_rgb)
        rbuffer_direct       = self._raster(sample, step_out, step_out.direct_light_rgb)
        rbuffer_indirect     = self._raster(sample, step_out, step_out.indirect_light_rgb)
        rbuffer_debug        = self._raster(sample, step_out, gs_rgbs_debug)
        rbuffer_specular_dir = self._raster(sample, step_out, step_out.spec_direct, bg_channels=1)
        rbuffer_roughness    = self._raster(sample, step_out, step_out.gs_roughness, bg_channels=1)
        rbuffer_reflectance  = self._raster(sample, step_out, step_out.gs_reflectance, bg_channels=1)

        #========================
        # Tensorboard logging
        #========================
        # image grid: GT | render | albedo | direct | indirect | splats | specular | roughness | reflectance
        viewpoint_grid_img = [
            sample['rgb'].squeeze().permute(2, 0, 1),
            step_out.rbuffer['rgb'].squeeze().permute(2, 0, 1),
            rbuffer_albedo['rgb'].squeeze().permute(2, 0, 1),
            rbuffer_direct['rgb'].squeeze().permute(2, 0, 1),
            rbuffer_indirect['rgb'].squeeze().permute(2, 0, 1),
            rbuffer_debug['rgb'].squeeze().permute(2, 0, 1),
            rbuffer_specular_dir['rgb'][0, :, :, 0].repeat(3, 1, 1),
            rbuffer_roughness['rgb'][0, :, :, 0].repeat(3, 1, 1),
            rbuffer_reflectance['rgb'][0, :, :, 0].repeat(3, 1, 1)
        ]
        viewpoint_grid = make_grid(viewpoint_grid_img, nrow=len(viewpoint_grid_img))

        # log viewpoint images
        mlf.tboard.image(viewpoint_grid, f'{mode}-viewpoint', self.curr_iter, fmt="CHW")

        # log losses
        mlf.tboard.scalar(step_out.loss_total, 'loss total', self.curr_iter)
        mlf.tboard.scalar(step_out.loss_rgb, 'loss rgb', self.curr_iter)
        mlf.tboard.scalar(step_out.loss_ssim, 'loss ssim', self.curr_iter)
        mlf.tboard.scalar(step_out.loss_normals, 'loss normals reg', self.curr_iter)

        #================================
        # intermediate artifacts saving
        #================================
        if mode == 'train':
            outdir_folder = self.outdir_train
        elif mode == 'val':
            outdir_folder = self.outdir_eval
        elif mode == 'test':
            outdir_folder = self.outdir_test
        else:
            raise ValueError(f"Invalid mode for reporting: {mode}")

        output_folder = os.path.join(outdir_folder, self.get_filename_suffix())
        if not os.path.exists(output_folder):
            os.mkdir(output_folder)

        # save viewpoint grid
        img_grid_filename = f'img_grid_{self.get_filename_suffix()}.png'
        save_image(viewpoint_grid, os.path.join(output_folder, img_grid_filename))

        # save the environment map as an equirectangular image
        env_img =self.environment_map_light.export_envmap(return_img=True)  # [H, W, 3]
        filename = f'envmap_{self.get_filename_suffix()}.png'
        save_image(
            env_img.permute(2, 0, 1),
            os.path.join(output_folder, filename)
        )

        # save the FLAME mesh
        mesh = t3d.Mesh(v_pos=step_out.v_pos.detach(), t_pos_idx=self.flame_model.faces.detach())
        filename = f'mesh_{self.get_filename_suffix()}.obj'
        t3d.io.obj.write(mesh, os.path.join(output_folder, filename))


    def write_metrics_file(self, nvs_dict: Dict[str, float], reenact_dict: Dict[str, float]) -> None:
        """
        Append the final novel view synthesis and self-reenactment metrics to test_metrics_final.txt.
        """
        lines = []
        lines += ["Novel View Synthesis:\n"]
        for key, value in nvs_dict.items():
            lines += [f"{key}: {value}\n"]

        lines += ["Self-reenactment:\n"]
        for key, value in reenact_dict.items():
            lines += [f"{key}: {value}\n"]

        filepath = os.path.join(self.outdir_instance, 'test_metrics_final.txt')
        with open(filepath, 'a') as outfd:
            outfd.writelines(lines)
        mlf.log.info(f"Saved test metrics filepath: {filepath}")
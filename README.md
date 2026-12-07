# Head Avatar Reconstruction with Texture and Lighting Decomposition via Gaussian Splatting

Diploma thesis, School of Electrical and Computer Engineering, Aristotle University of Thessaloniki, 2026

**Vasiliki Varvara Plevridi**<br>
Supervisor: Prof. A. Delopoulos<br>
Co-supervisor: A. Karakottas

https://github.com/user-attachments/assets/6789e610-6bf7-4ed9-b1bf-60a1fe4f3cf8

*Subject 306 of NeRSemble: novel view synthesis, self-reenactment, decomposition (left to right: ground truth, render, albedo, indirect light, specular, normals) and relighting with environment maps and point lights.*

[Thesis (IKEE)](https://ikee.lib.auth.gr/record/377822) · [Video](https://youtube.com/shorts/F4acoZs2x7Q)

## Overview

The reconstruction of photorealistic, animatable head avatars from multi-view video has advanced significantly with the introduction of Gaussian Splatting. Most methods, however, directly learn the color captured by the camera, so the lighting of the capture remains baked onto the avatar, which therefore cannot be relit. This thesis proposes a method for reconstructing relightable head avatars that decomposes the surface texture from the lighting.

The avatar is represented by 2D Gaussians attached to the FLAME parametric model, while their properties, such as albedo, roughness, reflectance and normals, are stored in UV texture maps. The final color is computed with a physically based shading model, as the sum of a diffuse and a specular component. Direct lighting is modeled with a learnable environment map, from which both the diffuse and, through the split-sum approximation, the specular component are derived. Indirect lighting, which contributes to the diffuse component, is modeled with a dynamic probe grid, based on DDGI, which is updated in every frame from the geometry of the head itself.

The method is evaluated on nine subjects of the NeRSemble dataset, achieving an average PSNR of 32.48dB in novel view synthesis and 26.78dB on novel expression sequences. Finally, relighting experiments with novel environment maps and point lights show that the learned materials produce realistic results under lighting conditions different from those of the capture.

<p align="center"><img src="assets/pipeline.png" width="100%"></p>

## Results

Nine subjects of NeRSemble, following the protocol of [GaussianAvatars](https://shenhanqian.github.io/gaussian-avatars).
Mean ± standard deviation over the subjects.

| | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| Novel view synthesis | 32.48 ± 2.26 | 0.941 ± 0.023 | 0.069 ± 0.031 |
| Self-reenactment | 26.78 ± 2.09 | 0.910 ± 0.033 | 0.083 ± 0.030 |

The metrics measure reconstruction under the capture lighting. The quality of the decomposition
and of relighting is shown qualitatively in the video above.

## Repository structure

```
├── main.py              training entry point
├── SplatFlame.py        model, shading and losses
├── render_mixin.py      relighting and video rendering
├── DDGIProbeGrid.py     probe grid for indirect light
├── utils.py             irradiance, visibility and shading helpers
├── albedo_loss.py       albedo flattening loss
├── pbr/                 environment light and BRDF lookup table
├── NVDIFFREC/           HDR environment maps for relighting
├── figures/             figures of the thesis
└── scripts/             video rendering
```

## Note on running the code

This repository is shared to show the implementation of the method. Training depends on internal
libraries that are not publicly available (`mlf`, `t3d`, `tloaders`), so the code cannot be run as is.

- **Public dependencies:** PyTorch, gsplat, nvdiffrast, PyTorch3D
- **Data:** [NeRSemble](https://tobias-kirschstein.github.io/nersemble/) multi-view video, with FLAME tracking from [VHAP](https://github.com/ShenhanQian/VHAP), obtained under their licenses
- **FLAME model:** https://flame.is.tue.mpg.de

## Acknowledgements

- Environment lighting and split-sum: adapted from [GS-IR](https://github.com/lzhnb/GS-IR) and [HRAvatar](https://github.com/Pixel-Talk/HRAvatar), which build on [nvdiffrec](https://github.com/NVlabs/nvdiffrec)
- Albedo flattening loss: based on [Bi et al., 2015](https://doi.org/10.1145/2766946)
- Indirect lighting: [DDGI (Majercik et al., 2019)](https://jcgt.org/published/0008/02/01/)
- Experimental protocol: [GaussianAvatars](https://shenhanqian.github.io/gaussian-avatars)

import torch
import t3d
import torch.nn.functional as F
from pytorch3d.structures import Meshes
from pytorch3d.renderer import OrthographicCameras, RasterizationSettings, MeshRasterizer, PerspectiveCameras

def piecewise_constancy(gt_rgb: torch.Tensor, rgb: torch.Tensor, h: int=5, sigma: float=0.01, k: float=0.3, a: float=0.01, b: float=10.0):
    gt_lab = rgb_to_lab(gt_rgb)
    k_scale = torch.tensor([k, 1.0, 1.0], device=gt_lab.device).view(1, 3, 1, 1)
    f = gt_lab * k_scale

    local_flattening_term = local_flattening(f, rgb, h, sigma)
    global_sparsity_term = global_sparsity(f, rgb, sigma)
    image_approximation_term = t3d.loss.l2(gt_rgb, rgb)

    total_loss = local_flattening_term + a * global_sparsity_term + b * image_approximation_term
    return total_loss

def global_sparsity(f: torch.Tensor, x: torch.Tensor, sigma: float=1.0, num_global_samples: int=1000):
    """
    f: gt CIELab texture (B, 3, H, W) 
    x: input RGB texture (B, 3, H, W) 
    h: window size
    sigma: window standard deviation
    """
    B, C, H, W = x.shape
    N = H * W
    K = num_global_samples

    # Flatten spatial dims
    # albedo_flat: (B, 3, N)
    x_flat = x.view(B, C, -1)
    f_flat = f.view(B, 3, -1)

    # Randomly sample K indices
    # We want to compare distant pixels, so random sampling is effective
    indices = torch.randperm(N, device=x.device)[:K]
    
    # Gather samples
    # shape: (B, 3, K)
    p_x = x_flat[:, :, indices]
    p_f = f_flat[:, :, indices]

    # Compute Pairwise Weights (based on guidance)
    # Expansion for broadcasting: (B, 3, K, 1) vs (B, 3, 1, K)
    # Result: (B, K, K) matrix of distances
    dist_f = torch.sum((p_f.unsqueeze(3) - p_f.unsqueeze(2))**2, dim=1)
    w_pq = torch.exp(-dist_f / (2 * sigma**2))

    # Compute Pairwise L1 Distance (based on albedo)
    diff_x = torch.sum(torch.abs(p_x.unsqueeze(3) - p_x.unsqueeze(2)), dim=1)

    # Sum weighted differences 
    # We normalize by K*K to keep loss scale manageable
    global_energy = torch.sum(diff_x * w_pq)
    
    return global_energy / (B * K * K)

def local_flattening(f: torch.Tensor, x: torch.Tensor, h: int=11, sigma: float=1.0) -> torch.Tensor:
    """
    f: gt CIELab texture (B, 3, H, W) 
    x: input RGB texture (B, 3, H, W) 
    h: window size
    sigma: window standard deviation
    """
    B, C, H, W = x.shape
    pad = h // 2
    num_neighbors = h * h
    device = x.device

    kernels = torch.eye(num_neighbors, device=device).view(num_neighbors, 1, h, h)

    x_padded = F.pad(x, (pad, pad, pad, pad), mode='replicate')
    f_padded = F.pad(f, (pad, pad, pad, pad), mode='replicate')

    x_neighbors = F.conv2d(
        x_padded,
        kernels.repeat(C, 1, 1, 1), # [h*h, 1, h, h] -> [C*h*h, 1, h, h]
        groups=C
    ).view(B, C, num_neighbors, H, W)
    f_neighbors = F.conv2d(
        f_padded,
        kernels.repeat(C, 1, 1, 1), # [h*h, 1, h, h] -> [C*h*h, 1, h, h]
        groups=C
    ).view(B, C, num_neighbors, H, W)

    dist_f = torch.sum((f.unsqueeze(2) - f_neighbors)**2, dim=1)
    w_ij = torch.exp(-dist_f / (2 * sigma**2))
    
    diff_x = torch.sum(torch.abs(x.unsqueeze(2) - x_neighbors), dim=1)
    
    energy = torch.sum(diff_x * w_ij)

    return energy / (B * H * W)

def rgb_to_lab(rgb):
    """
    Converts an RGB image to CIELab.
    Input: img (B, 3, H, W) in range [0, 1]
    Output: Lab (B, 3, H, W) normalized to [0, 1]
    """

    mask = rgb > 0.04045
    rgb_linear = torch.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)

    # Matrix for RGB -> XYZ
    M = torch.tensor([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ], device=rgb.device)
    
    # Apply matrix multiplication across the channel dimension
    xyz = torch.einsum('ij,bihw->bjhw', M, rgb_linear)

    # XYZ to Lab
    xyz_ref = torch.tensor([0.95047, 1.0, 1.08883], device=rgb.device).view(1, 3, 1, 1)
    xyz_scaled = xyz / xyz_ref

    # Nonlinear function f(t)
    delta = 6/29
    mask = xyz_scaled > (delta**3)
    f_xyz = torch.where(mask, xyz_scaled**(1/3), (xyz_scaled / (3 * delta**2)) + (4/29))

    L = 116 * f_xyz[:, 1:2, :, :] - 16      # Use Y for L
    a = 500 * (f_xyz[:, 0:1, :, :] - f_xyz[:, 1:2, :, :])
    b = 200 * (f_xyz[:, 1:2, :, :] - f_xyz[:, 2:3, :, :])
    lab = torch.cat([L, a, b], dim=1)
    
    # Normalization to [0, 1]
    # L is [0, 100], a is approx [-128, 127], b is approx [-128, 127]
    lab[:, 0, :, :] /= 100.0
    lab[:, 1, :, :] = (lab[:, 1, :, :] + 128) / 255.0
    lab[:, 2, :, :] = (lab[:, 2, :, :] + 128) / 255.0

    return lab

def get_visible_faces_from_camera(
    v_pos: torch.Tensor,           # N_verts x 3
    faces: torch.Tensor,           # N_faces x 3
    c2w: torch.Tensor,             # 4 x 4
    K: torch.Tensor,               # 3 x 3
    width: int,
    height: int,
    device: torch.device
) -> torch.Tensor:
    """
    Rasterize mesh from camera viewpoint to get visible face indices.

    Returns:
        visible_faces: Set of face indices that are visible from this camera
    """

    # Create mesh
    mesh = Meshes(verts=[v_pos], faces=[faces])

    # Convert camera parameters to PyTorch3D format
    # c2w is world-to-camera, PyTorch3D uses camera-to-world (R, T)
    conv_mat = torch.tensor([
        [-1.0,  0.0,  0.0, 0.0],
        [ 0.0, -1.0,  0.0, 0.0],
        [ 0.0,  0.0,  1.0, 0.0],
        [ 0.0,  0.0,  0.0, 1.0]
    ]).to(c2w.device)
    w2c = torch.inverse(c2w)

    w2c = conv_mat @ w2c
    R = w2c[:3, :3].unsqueeze(0)  # 1 x 3 x 3
    T = w2c[:3, 3].unsqueeze(0)   # 1 x 3

    # Extract focal lengths and principal point from intrinsics
    fx = K[0, 0]
    fy = K[1, 1]
    px = K[0, 2]
    py = K[1, 2]

    cameras = PerspectiveCameras(
        focal_length=((fx, fy),),
        principal_point=((px, py),),
        R=R.transpose(1, 2),
        T=T,
        image_size=((height, width),),
        device=device,
        in_ndc=False
    )

    # Rasterize
    raster_settings = RasterizationSettings(
        image_size=(height, width),
        blur_radius=0.0,
        faces_per_pixel=1,
        perspective_correct=True,
        cull_backfaces=True  # Only front-facing
    )

    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
    fragments = rasterizer(mesh)

    # Get unique visible face indices
    pix_to_face = fragments.pix_to_face[0, ..., 0]  # H x W
    visible_faces = torch.unique(pix_to_face[pix_to_face >= 0])

    return visible_faces

def rasterize_visible_faces_to_uv(
    visible_faces: torch.Tensor,   # M (visible face indices)
    t_uvs_idx: torch.Tensor,       # N_faces x 3 (UV indices per face)
    v_uvs: torch.Tensor,           # N_uv_verts x 2 (UV coordinates)
    tex_size: int,
    device: torch.device
) -> torch.Tensor:
    """
    Rasterize visible triangles directly into UV space.

    This creates an orthographic "UV camera" that looks at the UV plane,
    and rasterizes only the visible faces using their vertex UV coordinates.

    Args:
        visible_faces: Indices of faces visible from camera
        t_uvs_idx: UV indices for each face (texture face indices)
        v_uvs: UV coordinates array (can be larger than vertex count due to seams)
        tex_size: Size of the UV texture
        device: Torch device

    Returns:
        visible_uv_mask: tex_size x tex_size binary mask of visible UV regions
    """

    # Create a mesh using UV coordinates as 3D positions
    # We'll add a z=0 coordinate to make them 3D
    v_uvs_copy = v_uvs.clone()
    v_uvs_copy[:, 1] = 1.0 - v_uvs_copy[:, 1]     # flip y coordinate
    v_uvs_3d = torch.cat([
        v_uvs_copy * 2.0 - 1.0,  # Scale from [0,1] to [-1,1] for NDC space
        torch.zeros(v_uvs_copy.shape[0], 1, device=device)
    ], dim=1)  # N_uv_verts x 3

    # Filter to only include visible faces using UV indices
    visible_uv_face_indices = t_uvs_idx[visible_faces]  # M x 3

    # Create mesh with only visible faces
    mesh = Meshes(verts=[v_uvs_3d], faces=[visible_uv_face_indices])

    # Setup orthographic camera looking down at UV plane
    # Identity rotation (camera at z=1 looking at z=0)
    R = torch.eye(3, device=device).unsqueeze(0)  # 1 x 3 x 3
    T = torch.tensor([[0.0, 0.0, 1.0]], device=device)  # 1 x 3

    cameras = OrthographicCameras(
        R=R,
        T=T,
        device=device,
        in_ndc=True
    )

    # Rasterize in UV space
    raster_settings = RasterizationSettings(
        image_size=tex_size,
        blur_radius=0.0,
        faces_per_pixel=1,
        perspective_correct=False,  # Use orthographic projection
        cull_backfaces=False  # Don't cull, we want all visible triangles
    )

    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
    fragments = rasterizer(mesh)

    # Get mask of where triangles were rasterized
    pix_to_face = fragments.pix_to_face[0, ..., 0]  # tex_size x tex_size
    visible_uv_mask = (pix_to_face >= 0)  # True where a face was rasterized

    return visible_uv_mask

def image_space_to_visible_uv(
    gt_rgb: torch.Tensor,          # B x H x W x 3
    c2w: torch.Tensor,             # B x 4 x 4
    K: torch.Tensor,               # B x 3 x 3
    tex_size: int,
    gs_mask: torch.Tensor,         # N x 2 (UV texel indices)
    gs_means: torch.Tensor,        # 1 x N x 3 (3D positions)
    v_pos: torch.Tensor,           # Mesh vertices
    faces: torch.Tensor,           # Face indices (position indices)
    v_uvs: torch.Tensor,           # Vertex UV coordinates
    t_uvs_idx: torch.Tensor        # Texture UV face indices
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Project GT RGB image to UV space by sampling RGB at projected 3D point locations.
    Also returns visibility mask based on which faces are visible from camera.

    Returns:
        gt_uv_albedo: tex_size x tex_size x 3 tensor with GT RGB projected to UV space
        visible_uv_mask: tex_size x tex_size binary mask of visible UV regions
    """
    _, height, width, _ = gt_rgb.shape
    device = gt_rgb.device

    # Get visible faces from the camera viewpoint (in 3D/screen space)
    visible_faces = get_visible_faces_from_camera(
        v_pos, faces, c2w.squeeze(), K.squeeze(), width, height, device
    )

    # Create visibility mask in UV space by directly rasterizing visible triangles
    visible_uv_mask = rasterize_visible_faces_to_uv(
        visible_faces, t_uvs_idx, v_uvs, tex_size, device
    )

    # Project 3D gaussian means to image space
    # gs_means is 1 x N x 3
    w2c = torch.inverse(c2w)  # World to camera

    # Transform to camera space
    gs_means_hom = torch.cat([gs_means, torch.ones_like(gs_means[..., :1])], dim=-1)  # 1 x N x 4
    gs_camera = torch.matmul(w2c, gs_means_hom.squeeze(0).T).T.squeeze()  # N x 4

    # Project to image space
    gs_camera_3d = gs_camera[:, :3]  # N x 3
    gs_image = torch.matmul(K.squeeze(0), gs_camera_3d.T).T  # N x 3

    # Normalize by depth
    gs_pixels = gs_image[:, :2] / (gs_image[:, 2:3] + 1e-6)  # N x 2

    # Sample GT RGB at these pixel locations
    # Normalize pixel coords to [-1, 1] for grid_sample
    normalized_coords = torch.stack([
        2.0 * gs_pixels[:, 0] / width - 1.0,   # x
        2.0 * gs_pixels[:, 1] / height - 1.0   # y
    ], dim=-1).unsqueeze(0).unsqueeze(0)  # 1 x 1 x N x 2

    # Sample from GT RGB image
    gt_rgb_permuted = gt_rgb.permute(0, 3, 1, 2)  # B x 3 x H x W
    sampled_rgb = torch.nn.functional.grid_sample(
        gt_rgb_permuted,
        normalized_coords,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=False
    )  # 1 x 3 x 1 x N

    sampled_rgb = sampled_rgb.squeeze(0).squeeze(1).T  # N x 3

    # Initialize output
    gt_uv_albedo = torch.zeros([tex_size, tex_size, 3], device=device)
    # Place sampled RGB values at UV locations
    gt_uv_albedo[gs_mask[:, 0], gs_mask[:, 1], :] = sampled_rgb

    return gt_uv_albedo, visible_uv_mask.float()
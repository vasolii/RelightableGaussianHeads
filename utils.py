import torch
import torch.nn.functional as F

USE_BACKFACE_WEIGHT = True

#Planar depth to radial distance multiplier
def compute_depth_multiplier(resolution, K, device):
    y, x = torch.meshgrid(torch.arange(resolution, device=device, dtype=torch.float32),
                          torch.arange(resolution, device=device, dtype=torch.float32), 
                          indexing='ij')
    
    fx, fy = K[0, 0].item(), K[1, 1].item()
    cx, cy = K[0, 2].item(), K[1, 2].item()

    x_ray = (x - cx) / fx
    y_ray = (y - cy) / fy   

    multiplier = torch.sqrt(x_ray**2 + y_ray**2 + 1.0)

    return multiplier.view(1,1,1,resolution,resolution)

#Get cubemap face index from normal vectors and compute corresponding UVs
def get_cubemap_face_idx_uvs(normals):
    abs_n = torch.abs(normals)
    max_val, max_idx = torch.max(abs_n, dim=-1)

    is_positive = (normals.gather(-1, max_idx.unsqueeze(-1)).squeeze(-1)) > 0

    face_idx = max_idx * 2 + (~is_positive).long()
 
    #Define the UV mapping for each face based on the dominant axis
    uv_indicies = torch.tensor([[2,1],[0,2],[0,1]], device=normals.device)

    current_uv_indices = uv_indicies[max_idx]

    #Gather the corresponding normal components for u and v
    u = normals.gather(-1, current_uv_indices[...,0:1]).squeeze(-1)
    v = normals.gather(-1, current_uv_indices[...,1:2]).squeeze(-1)

    #u = torch.where(is_positive, u, -u)

    #FIX
    u_sign = torch.tensor([-1,  1,  1,  1,  1, -1], device=normals.device, dtype=normals.dtype)
    v_sign = torch.tensor([ 1,  1, -1,  1,  1,  1], device=normals.device, dtype=normals.dtype)
    u = u * u_sign[face_idx]
    v = v * v_sign[face_idx]

    #Normalize u and v to [0,1] range based on the max_val
    u = (u / torch.abs(max_val) + 1.0) / 2.0
    v = (v / torch.abs(max_val) + 1.0) / 2.0

    grid_uv = torch.stack([u, v], dim=-1) * 2.0 - 1.0

    grid_uv = torch.clamp(grid_uv, -1.0 + 1e-6, 1.0 - 1e-6)

    return face_idx, grid_uv

#fix indirect
def get_cubemap_pixel_dirs(resolution, device):

    #center of each pixel in normalized device coordinates [-1, 1]
    c = (torch.arange(resolution, device=device, dtype=torch.float32) + 0.5) / resolution * 2.0 - 1.0
    gv, gu = torch.meshgrid(c, c, indexing='ij')

    u_sign = [-1,  1,  1,  1,  1, -1]
    v_sign = [ 1,  1, -1,  1,  1,  1]
    uv_indicies = [[2, 1], [0, 2], [0, 1]]

    dirs = torch.zeros(6, resolution, resolution, 3, device=device)

    for f in range(6):
        axis = f // 2                                    
        dirs[f, ..., axis] = 1.0 if f % 2 == 0 else -1.0  
        dirs[f, ..., uv_indicies[axis][0]] = gu * u_sign[f]
        dirs[f, ..., uv_indicies[axis][1]] = gv * v_sign[f]
    return F.normalize(dirs, dim=-1)


def  get_trilinear_weights(alphas):

    ax, ay, az = alphas[:, 0], alphas[:, 1], alphas[:, 2]

    weights = torch.stack([
        (1 - ax) * (1 - ay) * (1 - az), # [0,0,0]
        ax       * (1 - ay) * (1 - az), # [1,0,0]
        (1 - ax) * ay       * (1 - az), # [0,1,0]
        (1 - ax) * (1 - ay) * az,       # [0,0,1]
        ax       * ay       * (1 - az), # [1,1,0]
        (1 - ax) * ay       * az,       # [0,1,1]
        ax       * (1 - ay) * az,       # [1,0,1]
        ax       * ay       * az        # [1,1,1]
    ], dim=-1) # [N, 8]
    
    return weights

#compute chebyshev weights
def compute_chebyshev_visibility(dist_to_probe, mean_depth, mean_sq_depth):

    variance = torch.clamp(mean_sq_depth - mean_depth**2, min=1e-3)

    diff = torch.clamp(dist_to_probe - mean_depth - 0.05, min=0.0) #change

    chebyshev_weight = variance / (variance + diff**2)


    visibility = torch.where(
        dist_to_probe <= mean_depth,
        torch.ones_like(chebyshev_weight),
        chebyshev_weight
    )  

    return visibility

def get_probe_pixel_coords(res, grid_uv):

    pixel_coords = ((grid_uv + 1.0) / 2.0 * (res)).long() #res-1?
    pixel_coords = torch.clamp(pixel_coords, 0, res - 1)

    u = pixel_coords[..., 0]  # (N, 8) or N
    v = pixel_coords[..., 1]  # (N, 8) or N

    return u,v


def sample_probes_with_occlusion_test(directions, probe_ids, res, flat_depth, flat_depth_sq, flat_alpha,
                                 dist_to_probe, base_weights, probe_positions, gs_means, probe_inside,
                                 flat_irr, irr_res):
    N = directions.shape[0]

    # ---------- colour: irradiance E_bar_k(n_s), one texel in the direction of the normal ----------
    faces_idx, grid_uv = get_cubemap_face_idx_uvs(directions)                     # face + (u, v) of n_s
    flat_ids = probe_ids * 6 + faces_idx.unsqueeze(-1)                            # (N, 8): which probe face
    grid_uv_exp = grid_uv.unsqueeze(1).expand(-1, 8, -1)                          # (N, 8, 2)
    u_i, v_i = get_probe_pixel_coords(irr_res, grid_uv_exp)                       # texel in the 8x8 map
    sampled_irr = flat_irr[flat_ids, :, v_i, u_i]                                 # (N, 8, 3)

    # ---------- visibility: depth in the direction probe -> s (unchanged) ----------
    dir_to_probe = F.normalize(probe_positions[probe_ids] - gs_means.unsqueeze(-2).detach(), dim=-1)  # (N, 8, 3)
    faces_v, uv_v = get_cubemap_face_idx_uvs((-dir_to_probe).reshape(-1, 3))
    ids_v = probe_ids * 6 + faces_v.reshape(N, 8)
    u_v, v_v = get_probe_pixel_coords(res, uv_v.reshape(N, 8, 2))
    depth    = flat_depth[ids_v, :, v_v, u_v].squeeze(-1)
    depth_sq = flat_depth_sq[ids_v, :, v_v, u_v].squeeze(-1)
    alpha_v  = flat_alpha[ids_v, :, v_v, u_v].squeeze(-1)

    visibility_weights = torch.ones_like(dist_to_probe)
    has_geometry = alpha_v >= 0.01
    if has_geometry.any():
        visibility_weights[has_geometry] = compute_chebyshev_visibility(
            dist_to_probe[has_geometry], depth[has_geometry], depth_sq[has_geometry])

    #visibility_weights = torch.ones_like(dist_to_probe)   # DEBUG: Chebyshev off

    # ---------- backface weight (unchanged) ----------
    #dot = (dir_to_probe * directions.unsqueeze(1)).sum(-1)                        # (N, 8)
    #backface_weight = torch.clamp(dot, min=0.0001)

    # ---------- backface weight ----------
    dot = (dir_to_probe * directions.unsqueeze(1)).sum(-1)                        # (N, 8)
    if USE_BACKFACE_WEIGHT:
        backface_weight = torch.clamp(dot, min=0.0001)
    else:
        backface_weight = dot.abs().clamp(min=0.0001)    # same falloff, but probes behind are not rejected

    # ---------- final weights (unchanged) ----------
    final_weights = base_weights * visibility_weights * backface_weight
    final_weights = final_weights * (~probe_inside)[probe_ids].float()
    normalized_weights = final_weights / (final_weights.sum(dim=-1, keepdim=True) + 1e-6)

    return normalized_weights, sampled_irr, dot

def fresnel_schlick_roughness(cos_theta, roughness, F0):
    FMi = (-5.55473 * cos_theta - 6.98316) * cos_theta
    return F0 + (torch.max(1.0 - roughness, F0) - F0) * torch.pow(2.0, FMi)


def cubemap_solid_angles(res, K, device):
    """
    Solid angle of every cubemap texel, for all 6 faces:
        dOmega_t = dA * cos(theta_t) / r_t^2
    r_t        = compute_depth_multiplier  (= sqrt(1 + u^2 + v^2), same as the radial-depth factor)
    cos(theta) = 1 / r_t
    dA         = 1 / (fx * fy)             (= (2/res)^2 for a 90-degree face)
    Returns: [6 * res * res], same ordering as get_cubemap_pixel_dirs(res).reshape(-1, 3)
    """
    r = compute_depth_multiplier(res, K, device).reshape(res, res)   # row = y (v), column = x (u)
    dA = 1.0 / (K[0, 0].item() * K[1, 1].item())
    cos_theta = 1.0 / r
    domega = dA * cos_theta / r**2                                     # [res, res]
    return domega.reshape(1, -1).repeat(6, 1).reshape(-1)              # identical for every face

def build_irradiance_matrix(res_in, res_out, K_in, device):
    """
    DDGI Eq. 1 written as a matrix:   E_bar[j] = sum_t W[j, t] * L[t]
        W[j, t] = max(0, n_j . omega_t) * dOmega_t  /  sum_t' max(0, n_j . omega_t') * dOmega_t'
    K_in: intrinsics of the radiance cubemap at resolution res_in
    Returns: [6 * res_out^2, 6 * res_in^2]
    """
    omega  = get_cubemap_pixel_dirs(res_in,  device).reshape(-1, 3)   # omega_t  [T, 3]  (input texels)
    n      = get_cubemap_pixel_dirs(res_out, device).reshape(-1, 3)   # n_j      [J, 3]  (output texels)
    domega = cubemap_solid_angles(res_in, K_in, device)               # dOmega_t [T]

    cos = (n @ omega.T).clamp(min=0.0)                                # max(0, n_j . omega_t)
    W = cos * domega[None, :]                                         # * dOmega_t
    return W / W.sum(dim=1, keepdim=True)                             # normalize (like result.xyz /= result.w)
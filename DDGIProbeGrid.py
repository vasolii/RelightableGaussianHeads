import torch
import t3d
import utils 

class DDGIProbeGrid:
    def __init__(self, min_bounds, max_bounds, voxel_counts, device="cuda"):
        self.device = device
        self.probe_counts = torch.tensor(voxel_counts, device=device).int() + 1
        self.total_probes = int(torch.prod(self.probe_counts)) 

        self.origin = min_bounds
        self.spacing = (max_bounds - min_bounds) / (self.probe_counts.float() - 1.0)
        self.probe_positions = self.compute_probes_pos() #(total_probes,3)

    def compute_probes_pos(self):
        x = torch.arange(self.probe_counts[0], device=self.device) 
        y = torch.arange(self.probe_counts[1], device=self.device) 
        z = torch.arange(self.probe_counts[2], device=self.device)

        grid_z, grid_y, grid_x = torch.meshgrid(z, y, x, indexing='ij')

        indices = torch.stack([grid_x, grid_y, grid_z], dim=-1) #(Nx, Ny, Nz, 3)

        world_positions = self.origin + indices * self.spacing

        return world_positions.view(-1, 3)
    
    def indice_to_id(self, indice):
        Nx = self.probe_counts[0]
        Ny = self.probe_counts[1]

        probe_id = (indice[...,0] + indice[...,1]*Nx +indice[...,2]*Nx*Ny).long()

        return probe_id
    
    def id_to_indice(self, probe_id):
        Nx = self.probe_counts[0]
        Ny = self.probe_counts[1]

        i = probe_id % Nx
        j = (probe_id // Nx) % Ny
        k = probe_id // (Nx * Ny)

        indice = torch.stack([i, j, k], dim=-1)
    
        return indice
    
    def get_cubemap_c2w(self):
        # Define the 6 cubemap face directions
        directions = torch.tensor([
            [-1, 0, 0],   # +X
            [1, 0, 0],  # -X
            [0, -1, 0],   # +Y
            [0, 1, 0],  # -Y
            [0, 0, -1],   # +Z
            [0, 0, 1]   # -Z
        ], device=self.device).float()

        # Define the up vectors for each face
        up_vectors = torch.tensor([
            [0, 1, 0],  # +X
            [0, 1, 0],  # -X
            [0, 0, -1],   # +Y
            [0, 0, 1],  # -Y
            [0, 1, 0],  # +Z
            [0, 1, 0]   # -Z
        ], device=self.device).float()

        # Eyes are at the probe positions
        eyes = self.probe_positions.repeat_interleave(6, dim=0) #(total_probes*6, 3)

        targets = eyes + directions.repeat(self.total_probes, 1) #(total_probes*6, 3)
        ups = up_vectors.repeat(self.total_probes, 1) #(total_probes*6, 3)

        c2w = t3d.cam.orient.lookat(eyes, targets, ups) #(total_probes*6, 4, 4)

        return c2w
    
    def get_cubemap_K(self, resolution):
        f = resolution / 2.0
        K = torch.tensor([[f, 0, (resolution-1)/2],
                          [0, f, (resolution-1)/2],
                          [0, 0, 1]], device=self.device).float()
        K = K.unsqueeze(0).expand(self.total_probes*6, -1, -1) #(total_probes*6, 3, 3)
        return K
    
    def get_cube_probes_weights(self, base_coord):

        grid_coord = (base_coord - self.origin) / self.spacing 

        base_probe_indice = torch.floor(grid_coord)

        base_probe_indice = torch.clamp(
        base_probe_indice,
        min=torch.zeros(3, device=self.device),
        max=self.probe_counts.float() - 2.0
    )

        alphas = grid_coord - base_probe_indice
        alphas = torch.clamp(alphas, 0.0, 1.0)

        cube_offsets = torch.tensor([
            [0,0,0],
            [1,0,0],
            [0,1,0],
            [0,0,1],
            [1,1,0],
            [0,1,1],
            [1,0,1],
            [1,1,1]
        ], device = self.device)
        
        cube_probes_indices = base_probe_indice.unsqueeze(-2) + cube_offsets #(N, 8, 3
        
        weights = utils.get_trilinear_weights(alphas) #(N, 8)

        return self.indice_to_id(cube_probes_indices), weights #(N, 8)
    

    
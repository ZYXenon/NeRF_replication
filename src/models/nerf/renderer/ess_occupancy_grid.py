import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class OccupancyGrid:
    """
    Empty Space Skipping (ESS) implementation for KiloNeRF
    使用3D occupancy grid来跳过空的空间区域
    """
    def __init__(self, resolution, bbox_min, bbox_max, subsample_resolution=(3, 3, 3), 
                 occupancy_threshold=0.01, device='cuda'):
        """
        Args:
            resolution: 3D grid resolution, e.g., [144, 256, 160]
            bbox_min: 场景边界框最小值, shape (3,)
            bbox_max: 场景边界框最大值, shape (3,)
            subsample_resolution: 子采样分辨率, e.g., (3, 3, 3)
            occupancy_threshold: occupancy阈值，低于此值认为是空区域
            device: 计算设备
        """
        self.device = device
        self.resolution = torch.tensor(resolution, device=device)
        self.bbox_min = torch.tensor(bbox_min, device=device, dtype=torch.float32)
        self.bbox_max = torch.tensor(bbox_max, device=device, dtype=torch.float32)
        self.bbox_size = self.bbox_max - self.bbox_min
        self.subsample_resolution = subsample_resolution
        self.occupancy_threshold = occupancy_threshold
        
        # 初始化occupancy grid，形状为 [X, Y, Z]
        self.occupancy_grid = torch.zeros(resolution, device=device, dtype=torch.float32)
        self.is_initialized = False
        
        # 计算voxel大小
        self.voxel_size = self.bbox_size / self.resolution
        
    def world_to_grid(self, world_coords):
        """
        将世界坐标转换为grid坐标
        Args:
            world_coords: shape (..., 3)
        Returns:
            grid_coords: shape (..., 3), 范围在[0, resolution-1]
        """
        # 归一化到[0, 1]
        normalized = (world_coords - self.bbox_min[None, ...]) / self.bbox_size[None, ...]
        # 转换到grid坐标
        grid_coords = normalized * (self.resolution - 1)[None, ...]
        return grid_coords
    
    def grid_to_world(self, grid_coords):
        """
        将grid坐标转换为世界坐标
        Args:
            grid_coords: shape (..., 3)
        Returns:
            world_coords: shape (..., 3)
        """
        # 归一化到[0, 1]
        normalized = grid_coords / (self.resolution - 1)[None, ...]
        # 转换到世界坐标
        world_coords = normalized * self.bbox_size[None, ...] + self.bbox_min[None, ...]
        return world_coords
    
    def sample_occupancy(self, world_coords):
        """
        通过三线性插值采样occupancy值
        Args:
            world_coords: shape (..., 3)
        Returns:
            occupancy: shape (...)
        """
        original_shape = world_coords.shape[:-1]
        world_coords = world_coords.reshape(-1, 3)
        
        # 转换到grid坐标
        grid_coords = self.world_to_grid(world_coords)
        
        # 确保坐标在有效范围内 - 分别对每个维度进行clamp
        grid_coords[:, 0] = torch.clamp(grid_coords[:, 0], 0.0, float(self.resolution[0] - 1))
        grid_coords[:, 1] = torch.clamp(grid_coords[:, 1], 0.0, float(self.resolution[1] - 1))
        grid_coords[:, 2] = torch.clamp(grid_coords[:, 2], 0.0, float(self.resolution[2] - 1))
        
        # 转换为[0, 1]范围用于grid_sample
        # 分别处理每个维度
        normalized_coords = torch.zeros_like(grid_coords)
        normalized_coords[:, 0] = 2.0 * grid_coords[:, 0] / float(self.resolution[0] - 1) - 1.0
        normalized_coords[:, 1] = 2.0 * grid_coords[:, 1] / float(self.resolution[1] - 1) - 1.0  
        normalized_coords[:, 2] = 2.0 * grid_coords[:, 2] / float(self.resolution[2] - 1) - 1.0
        
        # 调整维度顺序：从(x,y,z)到(z,y,x)用于grid_sample
        normalized_coords = normalized_coords[..., [2, 1, 0]]  # xyz -> zyx
        
        # 添加batch和channel维度
        occupancy_grid_expanded = self.occupancy_grid.unsqueeze(0).unsqueeze(0)  # [1, 1, X, Y, Z]
        coords_expanded = normalized_coords.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # [1, 1, 1, N, 3]
        
        # 三线性插值
        occupancy = F.grid_sample(
            occupancy_grid_expanded, 
            coords_expanded,
            mode='bilinear', 
            padding_mode='border', 
            align_corners=True
        )
        
        # 移除多余维度并reshape回原来的形状
        occupancy = occupancy.squeeze().reshape(original_shape)
        
        return occupancy
    
    def initialize_grid(self, nerf_model, batch_size=16384, num_samples_per_voxel=None):
        """
        初始化occupancy grid
        Args:
            nerf_model: NeRF网络模型
            batch_size: 批处理大小
            num_samples_per_voxel: 每个voxel内的采样点数，如果为None则使用subsample_resolution
        """
        print("Initializing occupancy grid...")
        
        if num_samples_per_voxel is None:
            num_samples_per_voxel = self.subsample_resolution
        
        was_training = nerf_model.training
        nerf_model.eval()
        
        with torch.no_grad():
            # 生成所有voxel中心点
            x_coords = torch.linspace(0, self.resolution[0]-1, self.resolution[0], device=self.device)
            y_coords = torch.linspace(0, self.resolution[1]-1, self.resolution[1], device=self.device)
            z_coords = torch.linspace(0, self.resolution[2]-1, self.resolution[2], device=self.device)
            
            grid_x, grid_y, grid_z = torch.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
            voxel_centers = torch.stack([grid_x, grid_y, grid_z], dim=-1)  # [X, Y, Z, 3]
            
            # 转换到世界坐标
            world_centers = self.grid_to_world(voxel_centers)
            
            # 为每个voxel生成子采样点
            if isinstance(num_samples_per_voxel, (list, tuple)):
                sx, sy, sz = num_samples_per_voxel
            else:
                sx = sy = sz = num_samples_per_voxel
            
            # 在每个voxel内均匀采样
            sub_x = torch.linspace(-0.5, 0.5, sx, device=self.device) * self.voxel_size[0]
            sub_y = torch.linspace(-0.5, 0.5, sy, device=self.device) * self.voxel_size[1]
            sub_z = torch.linspace(-0.5, 0.5, sz, device=self.device) * self.voxel_size[2]
            
            sub_grid_x, sub_grid_y, sub_grid_z = torch.meshgrid(sub_x, sub_y, sub_z, indexing='ij')
            sub_offsets = torch.stack([sub_grid_x, sub_grid_y, sub_grid_z], dim=-1)  # [sx, sy, sz, 3]
            
            # 计算所有采样点
            all_points = world_centers[..., None, None, None, :] + sub_offsets[None, None, None, ...]
            all_points = all_points.reshape(-1, 3)  # [X*Y*Z*sx*sy*sz, 3]
            
            # 分批处理
            all_occupancies = []
            total_points = all_points.shape[0]
            
            for i in range(0, total_points, batch_size):
                batch_points = all_points[i:i+batch_size]
                N_points = batch_points.shape[0]
                
                try:
                    # 创建固定的视角方向（向前看）
                    viewdirs = torch.zeros(N_points, 3, device=self.device)
                    viewdirs[:, 2] = 1.0  # 向前看 (0, 0, 1)
                    
                    # 重塑为网络期望的格式
                    # inputs: [N_rays, N_samples, 3] -> 我们把每个点当作一条射线的一个采样点
                    pts_for_network = batch_points.unsqueeze(1)  # [N_points, 1, 3]
                    
                    # 调用网络的forward方法
                    raw_output = nerf_model(pts_for_network, viewdirs, model="coarse")
                    
                    # 提取density (alpha通道是最后一个)
                    # raw_output shape: [N_points, 1, 4] (RGB + alpha)
                    density = raw_output[:, 0, 3]  # [N_points]
                    
                    # 应用ReLU激活函数（确保density为正）
                    density = torch.clamp(density, min=0.0)
                    
                except Exception as e:
                    print(f"Error processing batch {i//batch_size + 1}: {e}")
                    print(f"Batch points shape: {batch_points.shape}")
                    
                    # 回退：使用零density
                    density = torch.zeros(N_points, device=self.device)
                
                all_occupancies.append(density)
                
                # 显示进度
                if (i // batch_size + 1) % 10 == 0:
                    progress = (i + batch_size) / total_points * 100
                    print(f"Progress: {progress:.1f}% ({i + batch_size}/{total_points} points)")
            
            # 合并所有批次的结果
            all_occupancies = torch.cat(all_occupancies, dim=0)
            
            # 重新reshape并计算每个voxel的平均occupancy
            try:
                occupancies = all_occupancies.reshape(
                    self.resolution[0], self.resolution[1], self.resolution[2], sx * sy * sz
                )
                
                # 计算每个voxel的平均occupancy
                self.occupancy_grid = occupancies.mean(dim=-1)
                
                # 应用阈值
                self.occupancy_grid = (self.occupancy_grid > self.occupancy_threshold).float()
                
                # 统计占用的voxel数量
                occupied_voxels = (self.occupancy_grid > 0).sum().item()
                total_voxels = self.occupancy_grid.numel()
                occupancy_ratio = occupied_voxels / total_voxels
                
                print(f"Occupancy grid initialized: {occupied_voxels}/{total_voxels} "
                      f"voxels occupied ({occupancy_ratio:.3f})")
                
            except Exception as e:
                print(f"Error reshaping occupancies: {e}")
                print(f"all_occupancies shape: {all_occupancies.shape}")
                print(f"Expected shape: {self.resolution[0]} x {self.resolution[1]} x {self.resolution[2]} x {sx * sy * sz}")
                
                # 创建一个空的grid作为fallback
                self.occupancy_grid = torch.zeros(
                    self.resolution[0], self.resolution[1], self.resolution[2], 
                    device=self.device, dtype=torch.float32
                )
        
        self.is_initialized = True
        
        # 恢复原来的训练状态
        if was_training:
            nerf_model.train()
        else:
            nerf_model.eval()
    
    def filter_rays(self, rays_o, rays_d, z_vals):
        """
        过滤射线上的采样点，跳过空的voxel
        Args:
            rays_o: 射线起点, shape [N_rays, 3]
            rays_d: 射线方向, shape [N_rays, 3] 
            z_vals: 采样深度, shape [N_rays, N_samples]
        Returns:
            valid_mask: shape [N_rays, N_samples], True表示有效点
        """
        if not self.is_initialized:
            # 如果grid未初始化，返回全部有效
            return torch.ones_like(z_vals, dtype=torch.bool)
        
        N_rays, N_samples = z_vals.shape
        
        # 计算采样点坐标
        pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]  # [N_rays, N_samples, 3]
        pts_flat = pts.reshape(-1, 3)
        
        # 采样occupancy值
        occupancy_values = self.sample_occupancy(pts_flat)
        occupancy_values = occupancy_values.reshape(N_rays, N_samples)
        
        # 返回有效mask
        valid_mask = occupancy_values > 0
        
        return valid_mask
    
    def update_grid(self, nerf_model, batch_size=16384):
        """
        更新occupancy grid（可在训练过程中定期调用）
        """
        self.initialize_grid(nerf_model, batch_size)
    
    def save_grid(self, path):
        """保存occupancy grid"""
        torch.save({
            'occupancy_grid': self.occupancy_grid,
            'resolution': self.resolution,
            'bbox_min': self.bbox_min,
            'bbox_max': self.bbox_max,
            'is_initialized': self.is_initialized
        }, path)
    
    def load_grid(self, path):
        """加载occupancy grid"""
        data = torch.load(path, map_location=self.device)
        self.occupancy_grid = data['occupancy_grid'].to(self.device)
        self.resolution = data['resolution'].to(self.device)
        self.bbox_min = data['bbox_min'].to(self.device)
        self.bbox_max = data['bbox_max'].to(self.device)
        self.bbox_size = self.bbox_max - self.bbox_min
        self.voxel_size = self.bbox_size / self.resolution
        self.is_initialized = data['is_initialized']
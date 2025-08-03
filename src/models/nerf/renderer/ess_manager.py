"""
ESS Manager for NeRF
管理Empty Space Skipping的occupancy grid初始化、保存和加载
"""

import os
import torch
from src.config import cfg
from src.models.make_network import make_network
from ess_occupancy_grid import OccupancyGrid


class ESSManager:
    """管理ESS occupancy grid的类"""
    
    def __init__(self, config):
        self.cfg = config
        self.occupancy_grid = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def create_occupancy_grid(self):
        """创建occupancy grid"""
        if not self.cfg.task_arg.use_ess:
            return None
            
        resolution = self.cfg.task_arg.ess_resolution
        bbox_min = self.cfg.task_arg.ess_bbox_min
        bbox_max = self.cfg.task_arg.ess_bbox_max
        subsample_resolution = self.cfg.task_arg.ess_subsample_resolution
        occupancy_threshold = self.cfg.task_arg.ess_occupancy_threshold
        
        self.occupancy_grid = OccupancyGrid(
            resolution=resolution,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            subsample_resolution=subsample_resolution,
            occupancy_threshold=occupancy_threshold,
            device=self.device
        )
        
        return self.occupancy_grid
    
    def get_grid_save_path(self):
        """获取occupancy grid的保存路径"""
        if hasattr(self.cfg.task_arg, 'ess_grid_path') and self.cfg.task_arg.ess_grid_path:
            return self.cfg.task_arg.ess_grid_path
        else:
            # 自动生成路径
            save_dir = os.path.join(self.cfg.result_dir, "ess_grids")
            os.makedirs(save_dir, exist_ok=True)
            filename = f"occupancy_grid_{self.cfg.scene}_{self.cfg.task_arg.ess_resolution[0]}x{self.cfg.task_arg.ess_resolution[1]}x{self.cfg.task_arg.ess_resolution[2]}.pth"
            return os.path.join(save_dir, filename)
    
    def initialize_grid(self, nerf_model=None, force_reinit=False):
        """初始化occupancy grid"""
        if not self.cfg.task_arg.use_ess:
            return None
            
        if self.occupancy_grid is None:
            self.create_occupancy_grid()
        
        grid_path = self.get_grid_save_path()
        
        # 尝试加载已存在的grid
        if not force_reinit and os.path.exists(grid_path):
            try:
                print(f"Loading existing occupancy grid from {grid_path}")
                self.occupancy_grid.load_grid(grid_path)
                print("Occupancy grid loaded successfully")
                return self.occupancy_grid
            except Exception as e:
                print(f"Failed to load occupancy grid: {e}")
                print("Will initialize a new grid")
        
        # 如果没有提供模型，尝试加载
        if nerf_model is None:
            print("Loading NeRF model for occupancy grid initialization...")
            nerf_model = make_network(self.cfg)
            
            # 尝试加载预训练权重
            if hasattr(self.cfg, 'pretrain_path') and self.cfg.pretrain_path:
                checkpoint = torch.load(self.cfg.pretrain_path, map_location=self.device)
                nerf_model.load_state_dict(checkpoint['net'])
                print(f"Loaded pretrained weights from {self.cfg.pretrain_path}")
            else:
                print("Warning: No pretrained weights loaded. Grid initialization may be inaccurate.")
            
            nerf_model = nerf_model.to(self.device)
        
        # 初始化grid
        print("Initializing occupancy grid...")
        self.occupancy_grid.initialize_grid(
            nerf_model, 
            batch_size=self.cfg.task_arg.voxel_batch_size
        )
        
        # 保存grid
        try:
            self.occupancy_grid.save_grid(grid_path)
            print(f"Occupancy grid saved to {grid_path}")
        except Exception as e:
            print(f"Failed to save occupancy grid: {e}")
        
        return self.occupancy_grid
    
    def update_grid(self, nerf_model):
        """更新occupancy grid"""
        if self.occupancy_grid is not None and self.cfg.task_arg.use_ess:
            print("Updating occupancy grid...")
            self.occupancy_grid.update_grid(nerf_model, self.cfg.task_arg.voxel_batch_size)
            
            # 保存更新后的grid
            grid_path = self.get_grid_save_path()
            try:
                self.occupancy_grid.save_grid(grid_path)
                print(f"Updated occupancy grid saved to {grid_path}")
            except Exception as e:
                print(f"Failed to save updated occupancy grid: {e}")
    
    def get_occupancy_grid(self):
        """获取occupancy grid"""
        return self.occupancy_grid
    
    def should_update_grid(self, iteration):
        """判断是否应该更新grid"""
        if not self.cfg.task_arg.use_ess:
            return False
            
        update_freq = getattr(self.cfg.task_arg, 'ess_update_frequency', -1)
        if update_freq <= 0:
            return False
            
        return iteration > 0 and iteration % update_freq == 0


def create_ess_renderer(cfg, nerf_model=None):
    """创建带ESS功能的renderer"""
    from volume_renderer import Renderer
    
    # 创建ESS manager
    ess_manager = ESSManager(cfg)
    occupancy_grid = None
    
    if cfg.task_arg.use_ess:
        # 初始化occupancy grid
        occupancy_grid = ess_manager.initialize_grid(nerf_model)
    
    # 创建renderer
    if nerf_model is None:
        nerf_model = make_network(cfg)
    
    renderer = Renderer(nerf_model, occupancy_grid)
    
    return renderer, ess_manager


# 命令行工具
if __name__ == "__main__":
    import argparse
    from src.config import cfg, make_cfg
    
    parser = argparse.ArgumentParser(description="ESS Occupancy Grid Management Tool")
    parser.add_argument("--cfg_file", default="configs/nerf/lego_ess.yaml", type=str, 
                       help="Config file path")
    parser.add_argument("--action", choices=['init', 'update', 'info'], default='init',
                       help="Action to perform")
    parser.add_argument("--force", action='store_true',
                       help="Force reinitialize grid even if it exists")
    parser.add_argument("--model_path", type=str, default="",
                       help="Path to pretrained model")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    
    args = parser.parse_args()
    
    # 模拟config加载
    class Args:
        def __init__(self):
            self.cfg_file = args.cfg_file
            self.opts = args.opts or []
            self.local_rank = 0
    
    mock_args = Args()
    cfg = make_cfg(mock_args)
    
    if args.model_path:
        cfg.pretrain_path = args.model_path
    
    ess_manager = ESSManager(cfg)
    
    if args.action == 'init':
        print("Initializing occupancy grid...")
        occupancy_grid = ess_manager.initialize_grid(force_reinit=args.force)
        if occupancy_grid:
            print(f"Grid shape: {occupancy_grid.occupancy_grid.shape}")
            print(f"Occupied voxels: {(occupancy_grid.occupancy_grid > 0).sum().item()}")
            print(f"Total voxels: {occupancy_grid.occupancy_grid.numel()}")
            print(f"Occupancy ratio: {(occupancy_grid.occupancy_grid > 0).float().mean().item():.4f}")
    
    elif args.action == 'info':
        grid_path = ess_manager.get_grid_save_path()
        if os.path.exists(grid_path):
            print(f"Occupancy grid exists at: {grid_path}")
            try:
                data = torch.load(grid_path)
                grid = data['occupancy_grid']
                print(f"Grid shape: {grid.shape}")
                print(f"Occupied voxels: {(grid > 0).sum().item()}")
                print(f"Total voxels: {grid.numel()}")
                print(f"Occupancy ratio: {(grid > 0).float().mean().item():.4f}")
            except Exception as e:
                print(f"Error loading grid: {e}")
        else:
            print(f"No occupancy grid found at: {grid_path}")
    
    elif args.action == 'update':
        print("Loading model and updating grid...")
        nerf_model = make_network(cfg)
        if args.model_path or cfg.pretrain_path:
            model_path = args.model_path or cfg.pretrain_path
            checkpoint = torch.load(model_path)
            nerf_model.load_state_dict(checkpoint['net'])
            print(f"Loaded model from {model_path}")
        
        ess_manager.update_grid(nerf_model)
"""
Simplified make_renderer.py to support ESS and ERT
直接导入，避免动态加载问题
"""

import os
import torch


def make_renderer(cfg, network):
    """
    Create renderer with optional ESS and ERT support
    使用直接导入避免动态加载问题
    
    Args:
        cfg: Configuration object
        network: NeRF network
        
    Returns:
        renderer: Renderer object (with or without ESS/ERT)
    """
    # 直接导入渲染器类，避免动态加载问题
    try:
        from src.models.nerf.renderer.volume_renderer import Renderer
        print("✅ Successfully imported Renderer class")
    except Exception as e:
        print(f"❌ Failed to import Renderer: {e}")
        raise e
    
    # Check if ESS is enabled
    use_ess = getattr(cfg.task_arg, 'use_ess', False)
    use_ert = getattr(cfg.task_arg, 'use_ert', False)
    
    if not use_ess:
        # Use standard renderer without ESS/ERT
        print("🔄 Creating standard renderer")
        return Renderer(network)
    
    # ESS is enabled, create occupancy grid
    optimization_methods = []
    if use_ess:
        optimization_methods.append("ESS")
    if use_ert:
        optimization_methods.append("ERT")
    
    print(f"🚀 Creating {'+'.join(optimization_methods)}-enabled renderer...")
    
    try:
        # 导入ESS模块
        from src.models.nerf.renderer.ess_occupancy_grid import OccupancyGrid
        print("✅ Successfully imported OccupancyGrid")
        
        # Get ESS parameters from config
        resolution = getattr(cfg.task_arg, 'ess_resolution', [144, 256, 160])
        bbox_min = getattr(cfg.task_arg, 'ess_bbox_min', [-1.5, -1.5, -1.5])
        bbox_max = getattr(cfg.task_arg, 'ess_bbox_max', [1.5, 1.5, 1.5])
        subsample_resolution = getattr(cfg.task_arg, 'ess_subsample_resolution', [3, 3, 3])
        occupancy_threshold = getattr(cfg.task_arg, 'ess_occupancy_threshold', 0.01)
        voxel_batch_size = getattr(cfg.task_arg, 'voxel_batch_size', 16384)
        
        device = next(network.parameters()).device
        
        # Create occupancy grid
        occupancy_grid = OccupancyGrid(
            resolution=resolution,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            subsample_resolution=subsample_resolution,
            occupancy_threshold=occupancy_threshold,
            device=device
        )
        
        # Try to load existing grid or initialize new one
        grid_save_path = _get_ess_grid_path(cfg)
        
        if os.path.exists(grid_save_path):
            try:
                print(f"📂 Loading existing occupancy grid from {grid_save_path}")
                occupancy_grid.load_grid(grid_save_path)
                print("✅ Occupancy grid loaded successfully")
            except Exception as e:
                print(f"❌ Failed to load occupancy grid: {e}")
                print("🔄 Initializing new occupancy grid...")
                _initialize_and_save_grid(occupancy_grid, network, grid_save_path, voxel_batch_size)
        else:
            print("📋 No existing occupancy grid found, initializing new one...")
            _initialize_and_save_grid(occupancy_grid, network, grid_save_path, voxel_batch_size)
        
        # Print ESS statistics
        occupied_voxels = (occupancy_grid.occupancy_grid > 0).sum().item()
        total_voxels = occupancy_grid.occupancy_grid.numel()
        occupancy_ratio = occupied_voxels / total_voxels
        expected_speedup = 1.0 / occupancy_ratio if occupancy_ratio > 0 else 1.0
        
        print(f"✅ {'+'.join(optimization_methods)} setup complete:")
        print(f"   📏 Grid resolution: {resolution}")
        print(f"   📊 Occupied voxels: {occupied_voxels}/{total_voxels} ({occupancy_ratio:.4f})")
        print(f"   🚀 Expected speedup: {expected_speedup:.2f}x")
        
        if use_ert:
            ert_threshold = getattr(cfg.task_arg, 'ert_threshold', 0.95)
            print(f"   🎯 ERT threshold: {ert_threshold}")
        
        # Create renderer with ESS/ERT
        renderer = Renderer(network, occupancy_grid)
        
        # 验证renderer有render方法
        if hasattr(renderer, 'render'):
            print("✅ Renderer has render method")
        else:
            print("❌ Renderer missing render method")
            raise AttributeError("Renderer object has no attribute 'render'")
        
        return renderer
        
    except ImportError as e:
        print(f"⚠️  Warning: ESS/ERT modules not found ({e})")
        print("🔄 Falling back to standard renderer")
        return Renderer(network)
    except Exception as e:
        print(f"❌ Error initializing ESS/ERT: {e}")
        print("🔄 Falling back to standard renderer")
        return Renderer(network)


def _get_ess_grid_path(cfg):
    """Generate path for saving/loading occupancy grid"""
    if hasattr(cfg.task_arg, 'ess_grid_path') and cfg.task_arg.ess_grid_path:
        return cfg.task_arg.ess_grid_path
    
    # Auto-generate path based on result_dir
    result_dir = getattr(cfg, 'result_dir', 'results')
    ess_dir = os.path.join(result_dir, "ess_grids")
    os.makedirs(ess_dir, exist_ok=True)
    
    resolution = getattr(cfg.task_arg, 'ess_resolution', [144, 256, 160])
    scene = getattr(cfg, 'scene', 'default')
    filename = f"occupancy_grid_{scene}_{resolution[0]}x{resolution[1]}x{resolution[2]}.pth"
    
    return os.path.join(ess_dir, filename)


def _initialize_and_save_grid(occupancy_grid, network, save_path, batch_size):
    """Initialize occupancy grid and save to disk"""
    try:
        # Set network to eval mode (important for inference)
        was_training = network.training
        network.eval()
        
        # Initialize grid
        print("⏳ Initializing occupancy grid (this may take a few minutes)...")
        occupancy_grid.initialize_grid(network, batch_size)
        
        # Save grid
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        occupancy_grid.save_grid(save_path)
        print(f"💾 Occupancy grid saved to {save_path}")
        
        # Keep network in eval mode for inference
        if not was_training:
            network.eval()
        
    except Exception as e:
        print(f"⚠️  Warning: Failed to initialize/save occupancy grid: {e}")
        # Keep network in eval mode for inference
        network.eval()


# Backward compatibility
def make_renderer_legacy(cfg, network):
    """Legacy function for backward compatibility"""
    return make_renderer(cfg, network)


def create_renderer(cfg, network):
    """Alternative interface for creating renderer"""
    return make_renderer(cfg, network)
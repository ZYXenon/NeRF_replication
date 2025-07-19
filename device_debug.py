# device_debug.py - 专门调试设备问题

import torch
import numpy as np

def debug_tensor_devices():
    """调试tensor设备分配"""
    print("=== Debugging Tensor Devices ===")
    
    # 创建一些基本tensor
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Target device: {device}")
    
    # 测试基本操作
    try:
        # 创建rays
        rays_o = torch.rand(100, 3).to(device)
        rays_d = torch.rand(100, 3).to(device)
        near = torch.full((100, 1), 2.0).to(device)
        far = torch.full((100, 1), 6.0).to(device)
        
        print(f"rays_o device: {rays_o.device}")
        print(f"rays_d device: {rays_d.device}")
        print(f"near device: {near.device}")
        print(f"far device: {far.device}")
        
        # 创建ray batch
        rays = torch.cat([rays_o, rays_d, near, far], -1)
        print(f"ray_batch device: {rays.device}")
        
        # 测试volume rendering的各个步骤
        N_samples = 16
        
        # Step 1: t_vals
        t_vals = torch.linspace(0., 1., steps=N_samples, device=device)
        print(f"t_vals device: {t_vals.device}")
        
        # Step 2: z_vals
        z_vals = near * (1.-t_vals) + far * (t_vals)
        print(f"z_vals device: {z_vals.device}")
        
        # Step 3: expand
        z_vals = z_vals.expand([100, N_samples])
        print(f"z_vals expanded device: {z_vals.device}")
        
        # Step 4: random sampling
        t_rand = torch.rand(z_vals.shape, device=device)
        print(f"t_rand device: {t_rand.device}")
        
        # Step 5: 3D points
        pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]
        print(f"pts device: {pts.device}")
        
        # Step 6: 测试raw2outputs中的tensor创建
        raw = torch.rand(100, N_samples, 4).to(device)
        print(f"raw device: {raw.device}")
        
        # 模拟raw2outputs中的问题部分
        dists = z_vals[..., 1:] - z_vals[..., :-1]
        print(f"dists device: {dists.device}")
        
        # 这里之前有问题
        ones_tensor = torch.tensor([1e10], device=device).expand(dists[..., :1].shape)
        print(f"ones_tensor device: {ones_tensor.device}")
        
        dists = torch.cat([dists, ones_tensor], -1)
        print(f"dists concatenated device: {dists.device}")
        
        print("✓ All device operations successful!")
        return True
        
    except Exception as e:
        print(f"✗ Device operation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_network_forward():
    """测试网络前向传播的设备一致性"""
    print("\n=== Testing Network Forward ===")
    
    try:
        # 创建最小配置
        minimal_config_content = """task: "nerf_replication"
gpus: [0]
exp_name: "nerf_minimal"
scene: "lego"

train_dataset_module: src.datasets.nerf.blender
test_dataset_module: src.datasets.nerf.blender
network_module: src.models.nerf.network

task_arg:
  N_rays: 16
  chunk_size: 64
  white_bkgd: 1
  N_samples: 8
  N_importance: 8
  no_batching: False
  use_viewdirs: True

network:
  nerf:
    W: 32
    D: 2
    V_D: 1
    skips: []
  xyz_encoder:
    type: "frequency"
    input_dim: 3
    freq: 2
  dir_encoder:
    type: "frequency"
    input_dim: 3
    freq: 1

test_dataset:
  data_root: "data/nerf_synthetic"
  split: "test"
  input_ratio: 0.125
  H: 800
  W: 800
"""
        
        with open('temp_device_test.yaml', 'w') as f:
            f.write(minimal_config_content)
        
        import argparse
        
        class Args:
            cfg_file = "temp_device_test.yaml"
            test = False
            type = "evaluate"
            det = ""
            local_rank = 0
            opts = []
        
        args = Args()
        
        from src.config.config import make_cfg
        cfg = make_cfg(args)
        
        from src.models.make_network import make_network
        network = make_network(cfg)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        network = network.to(device)
        
        print(f"Network on device: {next(network.parameters()).device}")
        
        # 创建测试输入
        pts = torch.rand(10, 8, 3).to(device)  # [N_rays, N_samples, 3]
        viewdirs = torch.rand(10, 3).to(device)  # [N_rays, 3]
        
        print(f"Input pts device: {pts.device}")
        print(f"Input viewdirs device: {viewdirs.device}")
        
        # 测试网络前向传播
        with torch.no_grad():
            output = network(pts, viewdirs, model="coarse")
        
        print(f"Output device: {output.device}")
        print(f"Output shape: {output.shape}")
        
        # 清理
        import os
        if os.path.exists('temp_device_test.yaml'):
            os.remove('temp_device_test.yaml')
        
        print("✓ Network forward test successful!")
        return True
        
    except Exception as e:
        print(f"✗ Network forward test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("Device Debug Script")
    print("=" * 40)
    
    if not torch.cuda.is_available():
        print("Warning: CUDA not available, using CPU")
    
    success1 = debug_tensor_devices()
    success2 = test_network_forward()
    
    if success1 and success2:
        print("\n✓ All device tests passed!")
        print("Device consistency should be fixed now.")
    else:
        print("\n✗ Some device tests failed.")
        print("There are still device consistency issues.")

if __name__ == "__main__":
    main()
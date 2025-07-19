# test_minimal.py - 使用最小配置进行测试

import os
import sys
import torch
import numpy as np

def setup_minimal_environment():
    """设置最小内存环境"""
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    torch.backends.cudnn.benchmark = False
    
    # 清理GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"Initial GPU Memory: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")

def test_with_minimal_config():
    """使用最小配置测试"""
    print("=== Testing with Minimal Config ===")
    
    try:
        import argparse
        
        # 创建最小配置文件
        minimal_config_content = """task: "nerf_replication"
gpus: [0]
exp_name: "nerf_minimal"
scene: "lego"

train_dataset_module: src.datasets.nerf.blender
test_dataset_module: src.datasets.nerf.blender
network_module: src.models.nerf.network

task_arg:
  N_rays: 64
  chunk_size: 256
  white_bkgd: 1
  N_samples: 16
  N_importance: 16
  no_batching: False
  use_viewdirs: True
  test_skip: 32

network:
  nerf:
    W: 64
    D: 2
    V_D: 1
    skips: []
  xyz_encoder:
    type: "frequency"
    input_dim: 3
    freq: 4
  dir_encoder:
    type: "frequency"
    input_dim: 3
    freq: 2

test_dataset:
  data_root: "data/nerf_synthetic"
  split: "test"
  input_ratio: 0.0625
  H: 800
  W: 800

eval:
  whole_img: True
"""
        
        # 保存临时配置文件
        with open('temp_minimal.yaml', 'w') as f:
            f.write(minimal_config_content)
        
        class Args:
            cfg_file = "temp_minimal.yaml"
            test = False
            type = "evaluate"
            det = ""
            local_rank = 0
            opts = []
        
        args = Args()
        
        from src.config.config import make_cfg
        cfg = make_cfg(args)
        
        print("✓ Minimal config loaded")
        print(f"  N_rays: {cfg.task_arg.N_rays}")
        print(f"  Chunk size: {cfg.task_arg.chunk_size}")
        print(f"  Input ratio: {cfg.test_dataset.input_ratio}")
        print(f"  Network width: {cfg.network.nerf.W}")
        
        return cfg
        
    except Exception as e:
        print(f"✗ Minimal config failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_tiny_dataset(cfg):
    """测试极小数据集"""
    print("\n=== Testing Tiny Dataset ===")
    
    try:
        from src.datasets.nerf.blender import Dataset
        
        print("Creating tiny dataset...")
        dataset = Dataset(
            split='test',
            input_ratio=0.0625  # 50x50 images
        )
        
        print(f"✓ Tiny dataset created")
        print(f"  Samples: {len(dataset)}")
        print(f"  Image size: {dataset.H}x{dataset.W}")
        
        # 测试内存使用
        print(f"GPU Memory after dataset: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
        
        return dataset
        
    except Exception as e:
        print(f"✗ Tiny dataset failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_tiny_network(cfg):
    """测试极小网络"""
    print("\n=== Testing Tiny Network ===")
    
    try:
        from src.models.make_network import make_network
        
        print("Creating tiny network...")
        network = make_network(cfg)
        
        if torch.cuda.is_available():
            network = network.cuda()
        
        print(f"✓ Tiny network created")
        print(f"GPU Memory after network: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
        
        # 计算参数数量
        total_params = sum(p.numel() for p in network.parameters())
        print(f"  Total parameters: {total_params:,}")
        
        return network
        
    except Exception as e:
        print(f"✗ Tiny network failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_micro_inference(dataset, network):
    """测试微型推理"""
    print("\n=== Testing Micro Inference ===")
    
    try:
        # 获取样本
        sample = dataset[0]
        
        # 只测试很小的patch
        H, W = 10, 10  # 只渲染10x10的patch
        
        if torch.cuda.is_available():
            rays_o = sample['rays_o'][:H, :W].cuda()
            rays_d = sample['rays_d'][:H, :W].cuda()
        else:
            rays_o = sample['rays_o'][:H, :W]
            rays_d = sample['rays_d'][:H, :W]
        
        print(f"Testing {H}x{W} patch...")
        print(f"GPU Memory before inference: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
        
        # 创建渲染器
        from src.models.nerf.renderer.volume_renderer import Renderer
        renderer = Renderer(network)
        
        # 构造batch
        test_batch = {
            'rays_o': rays_o,
            'rays_d': rays_d,
            'near': 2.0,
            'far': 6.0
        }
        
        with torch.no_grad():
            output = renderer.render(test_batch)
        
        print(f"✓ Micro inference successful")
        print(f"GPU Memory after inference: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
        print(f"Output RGB shape: {output['rgb_map'].shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Micro inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("Minimal NeRF Test")
    print("=" * 40)
    
    setup_minimal_environment()
    
    cfg = test_with_minimal_config()
    if cfg is None:
        return
    
    dataset = test_tiny_dataset(cfg)
    if dataset is None:
        return
    
    network = test_tiny_network(cfg)
    if network is None:
        return
    
    success = test_micro_inference(dataset, network)
    
    # 清理
    if os.path.exists('temp_minimal.yaml'):
        os.remove('temp_minimal.yaml')
    
    if success:
        print("\n✓ All minimal tests passed!")
        print("The issue is likely related to configuration size.")
        print("Try updating your lego.yaml with smaller parameters.")
    else:
        print("\n✗ Even minimal test failed.")
        print("There might be a fundamental issue with the code.")

if __name__ == "__main__":
    main()
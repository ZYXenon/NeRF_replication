# debug_evaluate.py - 调试评估过程

import os
import sys
import torch
import numpy as np

def setup_environment():
    """设置环境变量以减少内存问题"""
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:256'
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    # 设置较小的缓存
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    
    # 打印GPU内存信息
    if torch.cuda.is_available():
        print(f"GPU Memory - Total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        print(f"GPU Memory - Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"GPU Memory - Cached: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

def test_config_loading():
    """测试配置加载"""
    print("=== Testing Config Loading ===")
    
    try:
        import argparse
        
        class Args:
            cfg_file = "configs/nerf/lego.yaml"
            test = False
            type = "evaluate"
            det = ""
            local_rank = 0
            opts = []
        
        args = Args()
        
        from src.config.config import make_cfg
        cfg = make_cfg(args)
        
        print("✓ Config loaded successfully")
        print(f"  Task: {cfg.task}")
        print(f"  N_rays: {cfg.task_arg.N_rays}")
        print(f"  Chunk size: {cfg.task_arg.chunk_size}")
        print(f"  Input ratio: {cfg.test_dataset.input_ratio}")
        print(f"  No batching: {cfg.task_arg.no_batching}")
        
        return cfg
        
    except Exception as e:
        print(f"✗ Config loading failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_dataset_creation(cfg):
    """测试数据集创建"""
    print("\n=== Testing Dataset Creation ===")
    
    try:
        from src.datasets.nerf.blender import Dataset
        
        # 创建测试数据集
        print("Creating test dataset...")
        dataset = Dataset(split='test')
        
        print(f"✓ Dataset created successfully")
        print(f"  Number of samples: {len(dataset)}")
        print(f"  Image size: {dataset.H}x{dataset.W}")
        print(f"  Has rays_rgb: {hasattr(dataset, 'rays_rgb')}")
        
        return dataset
        
    except Exception as e:
        print(f"✗ Dataset creation failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_network_creation(cfg):
    """测试网络创建"""
    print("\n=== Testing Network Creation ===")
    
    try:
        from src.models.make_network import make_network
        
        print("Creating network...")
        network = make_network(cfg)
        
        print(f"✓ Network created successfully")
        print(f"  Network type: {type(network)}")
        print(f"  Device: {next(network.parameters()).device}")
        
        # 移动到GPU
        if torch.cuda.is_available():
            network = network.cuda()
            print("✓ Network moved to GPU")
        
        return network
        
    except Exception as e:
        print(f"✗ Network creation failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_model_loading(cfg, network):
    """测试模型加载"""
    print("\n=== Testing Model Loading ===")
    
    try:
        model_path = os.path.join(cfg.trained_model_dir, "latest.pth")
        print(f"Loading model from: {model_path}")
        
        if not os.path.exists(model_path):
            print(f"✗ Model file not found: {model_path}")
            return False
        
        # 检查文件大小
        file_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
        print(f"  Model file size: {file_size:.2f} MB")
        
        # 尝试加载
        checkpoint = torch.load(model_path, map_location='cpu')
        print(f"✓ Checkpoint loaded successfully")
        print(f"  Keys: {list(checkpoint.keys())}")
        
        # 加载到网络
        if 'model_state_dict' in checkpoint:
            network.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            network.load_state_dict(checkpoint['state_dict'])
        else:
            # 尝试直接加载
            network.load_state_dict(checkpoint)
        
        print("✓ Model weights loaded successfully")
        return True
        
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_single_inference(dataset, network):
    """测试单次推理"""
    print("\n=== Testing Single Inference ===")
    
    try:
        # 获取一个样本
        sample = dataset[0]
        
        # 移动到GPU
        if torch.cuda.is_available():
            for key in sample:
                if isinstance(sample[key], torch.Tensor):
                    sample[key] = sample[key].cuda()
        
        print("✓ Sample loaded and moved to GPU")
        
        # 创建渲染器
        from src.models.nerf.renderer.volume_renderer import Renderer
        renderer = Renderer(network)
        
        print("✓ Renderer created")
        
        # 进行推理（使用较小的图像块）
        with torch.no_grad():
            H, W = sample['H'], sample['W']
            rays_o = sample['rays_o']
            rays_d = sample['rays_d']
            
            # 只渲染图像的一小部分进行测试
            H_test, W_test = min(H, 50), min(W, 50)
            rays_o_test = rays_o[:H_test, :W_test]
            rays_d_test = rays_d[:H_test, :W_test]
            
            test_batch = {
                'rays_o': rays_o_test,
                'rays_d': rays_d_test,
                'H': H_test,
                'W': W_test,
                'near': sample['near'],
                'far': sample['far']
            }
            
            print(f"Testing inference on {H_test}x{W_test} patch...")
            output = renderer.render(test_batch)
            
        print("✓ Inference completed successfully")
        print(f"  Output keys: {list(output.keys())}")
        
        for key, value in output.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Single inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("Debug Evaluation Script")
    print("=" * 50)
    
    # 设置环境
    setup_environment()
    
    # 测试配置加载
    cfg = test_config_loading()
    if cfg is None:
        return
    
    # 测试数据集创建
    dataset = test_dataset_creation(cfg)
    if dataset is None:
        return
    
    # 测试网络创建
    network = test_network_creation(cfg)
    if network is None:
        return
    
    # 测试模型加载
    model_loaded = test_model_loading(cfg, network)
    if not model_loaded:
        print("Warning: Model loading failed, but continuing with random weights...")
    
    # 测试单次推理
    test_single_inference(dataset, network)
    
    print("\n" + "=" * 50)
    print("Debug evaluation completed!")

if __name__ == "__main__":
    main()
# debug_nerf.py - 用于调试NeRF问题

import os
import sys
import traceback

def check_environment():
    """检查环境设置"""
    print("=== Environment Check ===")
    print(f"Python version: {sys.version}")
    print(f"Working directory: {os.getcwd()}")
    
    # 检查关键库
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU count: {torch.cuda.device_count()}")
    except ImportError as e:
        print(f"PyTorch import error: {e}")
    
    try:
        import cv2
        print(f"OpenCV version: {cv2.__version__}")
    except ImportError as e:
        print(f"OpenCV import error: {e}")
    
    print("\n=== Directory Check ===")
    # 检查关键目录
    dirs_to_check = [
        "data/trained_model/nerf_replication/lego/nerf",
        "data/nerf_synthetic/lego",
        "configs/nerf"
    ]
    
    for dir_path in dirs_to_check:
        if os.path.exists(dir_path):
            print(f"✓ {dir_path} exists")
            if os.path.isdir(dir_path):
                files = os.listdir(dir_path)
                print(f"  Files: {files[:5]}{'...' if len(files) > 5 else ''}")
        else:
            print(f"✗ {dir_path} missing")

def test_config_loading():
    """测试配置加载"""
    print("\n=== Config Loading Test ===")
    try:
        # 简化的配置加载测试
        import argparse
        
        # 模拟参数
        class Args:
            cfg_file = "configs/nerf/lego.yaml"
            test = False
            type = "evaluate"
            det = ""
            local_rank = 0
            opts = []
        
        args = Args()
        
        # 尝试加载配置
        from src.config.config import make_cfg
        cfg = make_cfg(args)
        print("✓ Config loaded successfully")
        print(f"Task: {cfg.task}")
        print(f"Scene: {cfg.scene}")
        print(f"Exp name: {cfg.exp_name}")
        print(f"Model dir: {cfg.trained_model_dir}")
        
        return cfg
        
    except Exception as e:
        print(f"✗ Config loading failed: {e}")
        traceback.print_exc()
        return None

def test_dataset_loading(cfg):
    """测试数据集加载"""
    print("\n=== Dataset Loading Test ===")
    try:
        from src.datasets.nerf.blender import Dataset
        
        # 创建测试数据集
        dataset = Dataset(split='test')
        print(f"✓ Dataset created with {len(dataset)} samples")
        
        # 测试获取一个样本
        sample = dataset[0]
        print(f"✓ Sample loaded with keys: {list(sample.keys())}")
        
        return True
        
    except Exception as e:
        print(f"✗ Dataset loading failed: {e}")
        traceback.print_exc()
        return False

def test_network_loading(cfg):
    """测试网络加载"""
    print("\n=== Network Loading Test ===")
    try:
        from src.models.make_network import make_network
        
        network = make_network(cfg)
        print("✓ Network created successfully")
        print(f"Network type: {type(network)}")
        
        return network
        
    except Exception as e:
        print(f"✗ Network loading failed: {e}")
        traceback.print_exc()
        return None

def main():
    """主调试函数"""
    print("NeRF Debug Script")
    print("=" * 50)
    
    # 步骤1: 检查环境
    check_environment()
    
    # 步骤2: 测试配置加载
    cfg = test_config_loading()
    if cfg is None:
        print("Config loading failed, stopping here.")
        return
    
    # 步骤3: 测试数据集加载
    dataset_ok = test_dataset_loading(cfg)
    
    # 步骤4: 测试网络加载
    if dataset_ok:
        network = test_network_loading(cfg)
    
    print("\n" + "=" * 50)
    print("Debug completed. Check the output above for issues.")

if __name__ == "__main__":
    main()
# simple_test.py - 简单测试脚本，逐步调试

import os
import sys
import torch
import numpy as np

def test_basic_imports():
    """测试基本导入"""
    print("=== Testing Basic Imports ===")
    try:
        from src.config.config import cfg
        print("✓ Config imported")
        
        from src.datasets.nerf.blender import Dataset
        print("✓ Dataset imported")
        
        return True
    except Exception as e:
        print(f"✗ Import failed: {e}")
        return False

def test_data_existence():
    """测试数据是否存在"""
    print("\n=== Testing Data Existence ===")
    
    data_path = "data/nerf_synthetic/lego"
    if not os.path.exists(data_path):
        print(f"✗ Data path does not exist: {data_path}")
        return False
    
    required_files = [
        "transforms_train.json",
        "transforms_test.json", 
        "transforms_val.json"
    ]
    
    for file in required_files:
        file_path = os.path.join(data_path, file)
        if os.path.exists(file_path):
            print(f"✓ Found {file}")
        else:
            print(f"✗ Missing {file}")
            return False
    
    # 检查图像目录
    for split in ['train', 'test', 'val']:
        split_dir = os.path.join(data_path, split)
        if os.path.exists(split_dir):
            files = os.listdir(split_dir)
            png_files = [f for f in files if f.endswith('.png')]
            print(f"✓ Found {len(png_files)} PNG files in {split}/")
        else:
            print(f"✗ Missing directory: {split}/")
    
    return True

def test_json_loading():
    """测试JSON文件加载"""
    print("\n=== Testing JSON Loading ===")
    
    import json
    
    try:
        json_path = "data/nerf_synthetic/lego/transforms_test.json"
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        print(f"✓ JSON loaded successfully")
        print(f"  Camera angle x: {data.get('camera_angle_x', 'N/A')}")
        print(f"  Number of frames: {len(data.get('frames', []))}")
        
        # 测试第一个frame
        if 'frames' in data and len(data['frames']) > 0:
            frame = data['frames'][0]
            print(f"  First frame file: {frame.get('file_path', 'N/A')}")
            
            # 检查对应的图像文件是否存在
            img_path = os.path.join("data/nerf_synthetic/lego", frame['file_path'] + '.png')
            if os.path.exists(img_path):
                print(f"✓ Corresponding image exists: {img_path}")
            else:
                print(f"✗ Image missing: {img_path}")
        
        return True
        
    except Exception as e:
        print(f"✗ JSON loading failed: {e}")
        return False

def test_single_image_loading():
    """测试单张图像加载"""
    print("\n=== Testing Single Image Loading ===")
    
    try:
        import imageio
        import json  # 添加这个导入
        
        # 找到第一张测试图像
        json_path = "data/nerf_synthetic/lego/transforms_test.json"
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        if 'frames' in data and len(data['frames']) > 0:
            frame = data['frames'][0]
            img_path = os.path.join("data/nerf_synthetic/lego", frame['file_path'] + '.png')
            
            print(f"Loading image: {img_path}")
            img = imageio.imread(img_path)
            print(f"✓ Image loaded successfully")
            print(f"  Shape: {img.shape}")
            print(f"  Data type: {img.dtype}")
            print(f"  Value range: [{img.min()}, {img.max()}]")
            
            return True
        else:
            print("✗ No frames found in JSON")
            return False
            
    except Exception as e:
        print(f"✗ Image loading failed: {e}")
        return False

def test_minimal_dataset():
    """测试最小数据集创建"""
    print("\n=== Testing Minimal Dataset Creation ===")
    
    try:
        # 设置较小的内存配置
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'
        
        from src.datasets.nerf.blender import Dataset
        
        print("Creating dataset with minimal settings...")
        
        # 创建数据集，使用最小配置
        dataset = Dataset(
            split='test',
            data_root='data/nerf_synthetic',
            scene='lego',
            input_ratio=0.125  # 大幅缩小图像尺寸
        )
        
        print(f"✓ Dataset created successfully")
        print(f"  Number of samples: {len(dataset)}")
        print(f"  Image size: {dataset.H}x{dataset.W}")
        
        return dataset
        
    except Exception as e:
        print(f"✗ Minimal dataset creation failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_sample_access(dataset):
    """测试样本访问"""
    print("\n=== Testing Sample Access ===")
    
    if dataset is None:
        print("✗ No dataset to test")
        return False
    
    try:
        print("Accessing first sample...")
        sample = dataset[0]
        
        print(f"✓ Sample accessed successfully")
        print(f"  Keys: {list(sample.keys())}")
        
        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape}, dtype={value.dtype}")
            else:
                print(f"  {key}: {type(value)} = {value}")
        
        return True
        
    except Exception as e:
        print(f"✗ Sample access failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("Simple NeRF Test Script")
    print("=" * 50)
    
    # 逐步测试
    if not test_basic_imports():
        return
    
    if not test_data_existence():
        return
    
    if not test_json_loading():
        return
    
    if not test_single_image_loading():
        return
    
    dataset = test_minimal_dataset()
    
    if dataset:
        test_sample_access(dataset)
    
    print("\n" + "=" * 50)
    print("Simple test completed!")

if __name__ == "__main__":
    main()
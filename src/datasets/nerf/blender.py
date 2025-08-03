import torch.utils.data as data
import torch
import numpy as np
import os
import json
import imageio
import cv2
from src.config import cfg


def trans_t(t): # 该矩阵用于沿z轴平移t个单位（相机远离目标）,即将相机移动到指定球面上
    return torch.Tensor([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, t],
        [0, 0, 0, 1]]).float()


def rot_phi(phi):   # 绕X轴旋转(俯仰)
    return torch.Tensor([
        [1, 0, 0, 0],
        [0, np.cos(phi), -np.sin(phi), 0],
        [0, np.sin(phi), np.cos(phi), 0],
        [0, 0, 0, 1]]).float()


def rot_theta(th):  # 绕Y轴旋转(左右)
    return torch.Tensor([
        [np.cos(th), 0, -np.sin(th), 0],
        [0, 1, 0, 0],
        [np.sin(th), 0, np.cos(th), 0],
        [0, 0, 0, 1]]).float()


def pose_spherical(theta, phi, radius): # 生成相机位姿
    c2w = trans_t(radius)
    c2w = rot_phi(phi/180.*np.pi) @ c2w
    c2w = rot_theta(theta/180.*np.pi) @ c2w
    c2w = torch.Tensor(np.array([
        [-1, 0, 0, 0], 
        [0, 0, 1, 0], 
        [0, 1, 0, 0], 
        [0, 0, 0, 1]])) @ c2w   # 坐标轴转换，因为Blender数据集中坐标轴跟nerf中不一样
    return c2w


def get_rays(H, W, K, c2w): # 生成图像坐标系中每个点对应的射线
    i, j = torch.meshgrid(torch.linspace(0, W-1, W), torch.linspace(0, H-1, H), indexing='ij')
    i = i.t()
    j = j.t()
    dirs = torch.stack([(i-K[0][2])/K[0][0], -(j-K[1][2])/K[1][1], -torch.ones_like(i)], -1)    # (H, W, 3)
    # Rotate ray directions from camera frame to the world frame
    rays_d = torch.sum(dirs[..., np.newaxis, :] * c2w[:3, :3], -1)  
    # np.newaxis可以在指定位置加一维，变成(H, W, 1, 3)，这样是为了与旋转矩阵(3, 3)相乘: (1, 3) @ (3, 3) = (1, 3)
    # 这里的*是逐元素相乘，即H*W个元素里的(1, 3)矩阵分别与旋转矩阵相乘
    # Translate camera frame's origin to the world frame
    rays_o = c2w[:3, -1].expand(rays_d.shape)
    return rays_o, rays_d


class Dataset(data.Dataset):
    def __init__(self, **kwargs):
        """
        Description:
            __init__ 函数负责从磁盘中 load 指定格式的文件，计算并存储为特定形式

        Input:
            @kwargs: 读取的参数
        Output:
            None
        """
        super(Dataset, self).__init__()
        
        # 获取配置参数 
        self.split = kwargs.get('split', 'test')  # 默认为test模式
        if hasattr(cfg, 'train_dataset') and hasattr(cfg.train_dataset, 'data_root'):
            data_root = kwargs.get('data_root', cfg.train_dataset.data_root)
        else:
            data_root = kwargs.get('data_root', 'data/nerf_synthetic')
            
        scene = kwargs.get('scene', getattr(cfg, 'scene', 'lego'))
        
        if hasattr(cfg, 'train_dataset') and hasattr(cfg.train_dataset, 'input_ratio'):
            input_ratio = kwargs.get('input_ratio', cfg.train_dataset.input_ratio)
        else:
            input_ratio = kwargs.get('input_ratio', 1.0)
        
        self.basedir = os.path.join(data_root, scene)
        self.input_ratio = input_ratio
        
        self.white_bkgd = getattr(cfg.task_arg, 'white_bkgd', True) if hasattr(cfg, 'task_arg') else True
        self.test_skip = getattr(cfg.task_arg, 'test_skip', 1) if hasattr(cfg, 'task_arg') else 1
        
        print(f"Dataset config: split={self.split}, scene={scene}, data_root={data_root}")
        print(f"Base directory: {self.basedir}")
        
        if not os.path.exists(self.basedir):
            raise FileNotFoundError(f"Dataset directory not found: {self.basedir}")
        
        self._load_data()
        
        print(f"Dataset initialization completed: {len(self.image_paths)} images")

    def _load_data(self):
        """Load blender dataset"""
        print("Loading blender dataset...")
        
        splits = ['train', 'val', 'test']
        metas = {}
        
        # 加载JSON文件
        for s in splits:
            json_file = os.path.join(self.basedir, f'transforms_{s}.json')
            if os.path.exists(json_file):
                with open(json_file, 'r') as fp:
                    metas[s] = json.load(fp)
                print(f"Loaded {len(metas[s]['frames'])} frames for {s}")
            else:
                print(f"Warning: {json_file} not found")

        if not metas:
            raise FileNotFoundError("No transform files found")

        # 计算相机参数
        H, W = 800, 800  # 默认尺寸
        camera_angle_x = float(metas['train']['camera_angle_x'])
        focal = 0.5 * W / np.tan(0.5 * camera_angle_x)   # 计算相机焦距，camera_angel_x是相机水平视场角
        
        # 处理图像尺寸
        if self.input_ratio != 1.0:
            H = int(H * self.input_ratio)
            W = int(W * self.input_ratio)
            focal = focal * self.input_ratio
            
        print(f"Target image size: {H}x{W}, focal: {focal}")

        # Camera intrinsics
        self.K = np.array([
            [focal, 0, 0.5*W],
            [0, focal, 0.5*H],
            [0, 0, 1]
        ])  # K @ P_camera 将相机坐标系中坐标转换成齐次坐标，前两项除以Z分别得到图像坐标系中的(u, v)坐标
        
        self.H, self.W, self.focal = H, W, focal
        self.hwf = [H, W, focal]
        
        # 提取对应split的数据（或许可以一开始就只读取对应split？）
        if self.split == 'train':
            meta = metas['train']
            skip = 1    # skip用于在数据集中抽样频率，skip=1表示加载所有数据
        elif self.split == 'val':
            meta = metas['val']  
            skip = 1
        else:  # test
            meta = metas['test']
            skip = self.test_skip
            
        # 收集文件路径和poses
        self.image_paths = []
        self.poses_list = []
        
        print(f"Processing {self.split} data with skip={skip}...")
        
        for i, frame in enumerate(meta['frames'][::skip]):
            img_path = os.path.join(self.basedir, frame['file_path'] + '.png')
            if os.path.exists(img_path):
                self.image_paths.append(img_path)
                self.poses_list.append(np.array(frame['transform_matrix'], dtype=np.float32))
            else:
                print(f"Warning: Image file not found: {img_path}")
        
        print(f"Found {len(self.image_paths)} valid images for {self.split}")
        
        if len(self.image_paths) == 0:
            raise RuntimeError("No images found")
            
        # 转换poses为tensor
        self.poses = torch.from_numpy(np.array(self.poses_list)).float()
        self.K = torch.from_numpy(self.K).float()
        
        # Generate render poses for testing
        self.render_poses = torch.stack([pose_spherical(angle, -30.0, 4.0) for angle in np.linspace(-180, 180, 41)[:-1]], 0)  
        # angle是水平方向角度
        # (..., 41)[:-1]等分成41个然后去掉以后一个
        
        print(f"Dataset setup completed: {len(self.image_paths)} images of target size {H}x{W}")

    def _load_single_image(self, index):
        """加载单张图像"""
        img_path = self.image_paths[index]
        
        try:
            img = imageio.imread(img_path)  # 读取图像，返回一个numpy数组
            
            # 调整尺寸
            if self.input_ratio != 1.0:
                img = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA)
            
            # 归一化
            img = (img / 255.).astype(np.float32)
            
            # Handle background
            if self.white_bkgd:
                img = img[..., :3] * img[..., -1:] + (1. - img[..., -1:])
            else:
                img = img[..., :3]
                
            return torch.from_numpy(img).float()
            
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # 返回黑色图像作为fallback
            return torch.zeros(self.H, self.W, 3, dtype=torch.float32)

    def __getitem__(self, index):
        """
        Description:
            __getitem__ 函数负责在运行时提供给网络一次训练需要的输入，以及 ground truth 的输出
        对 NeRF 来说，分别是 1024 条光线以及 1024 个 RGB值

        Input:
            @index: 图像下标, 范围为 [0, len-1]
        Output:
            @ret: 包含所需数据的字典
        """
        # 按需加载图像
        img = self._load_single_image(index)
        pose = self.poses[index, :3, :4]  # (3, 4)
        
        # 生成rays
        rays_o, rays_d = get_rays(self.H, self.W, self.K, pose)  # (H, W, 3), (H, W, 3)
        
        # 扁平化数据
        rays_o_flat = rays_o.view(-1, 3)  # (H*W, 3)
        rays_d_flat = rays_d.view(-1, 3)  # (H*W, 3)
        img_flat = img.view(-1, 3)        # (H*W, 3)
        
        ret = {
            'rays_o': rays_o_flat,
            'rays_d': rays_d_flat,
            'target_s': img_flat,
            'H': self.H,
            'W': self.W,
            'K': self.K,
            'pose': pose,
            'near': 2.0,
            'far': 6.0,
            'img_idx': int(index)
        }
            
        return ret
        
    def __len__(self):
        """
        Description:
            __len__ 函数返回训练或者测试的数量

        Input:
            None
        Output:
            @len: 训练或者测试的数量
        """
        return len(self.image_paths)
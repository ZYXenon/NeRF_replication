import numpy as np
import torch
import torch.nn.functional as F
from src.config import cfg


def sample_pdf(bins, weights, N_samples, det=False, pytest=False):
    """
    Hierarchical sampling (section 5.2)
    根据粗网络得到的透明度weights，在重要的地方采样更多点

    inputs:
    bin: 每段区间的中点
    weights: 每段的权重，来自粗网络输出的alpha
    N_samples: 采样点数量
    det: 是否使用确定性采样，训练不用，测试可用
    pytest: 是否为测试模式。

    测试模式强制固定随机数
    """
    device = bins.device  
    
    weights = weights + 1e-5  # 防止NaN
    pdf = weights / torch.sum(weights, -1, keepdim=True)
    cdf = torch.cumsum(pdf, -1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)  # (batch, len(bins))

    # Take uniform samples
    if det:
        u = torch.linspace(0., 1., steps=N_samples, device=device)
        u = u.expand(list(cdf.shape[:-1]) + [N_samples])
    else:
        u = torch.rand(list(cdf.shape[:-1]) + [N_samples], device=device)

    # Pytest, overwrite u with numpy's fixed random numbers
    if pytest:
        np.random.seed(0)
        new_shape = list(cdf.shape[:-1]) + [N_samples]
        if det:
            u = np.linspace(0., 1., N_samples)
            u = np.broadcast_to(u, new_shape)
        else:
            u = np.random.rand(*new_shape)
        u = torch.from_numpy(u).to(device)

    # Invert CDF
    u = u.contiguous()
    inds = torch.searchsorted(cdf, u, right=True)   # searchsorted可以查出每个u落在哪一段区间（bin）里，right=Ture表示返回的是所在区间的右边界的index
    # 找出所在区间上界和下界索引。注意searchsorted返回的索引里可能有len(cdf)，而cdf只有len(cdf)-1个元素
    below = torch.max(torch.zeros_like(inds-1), inds-1) 
    above = torch.min((cdf.shape[-1]-1) * torch.ones_like(inds), inds)
    inds_g = torch.stack([below, above], -1)  # (batch, N_samples, 2)

    matched_shape = [inds_g.shape[0], inds_g.shape[1], cdf.shape[-1]]
    cdf_g = torch.gather(cdf.unsqueeze(1).expand(matched_shape), 2, inds_g)
    bins_g = torch.gather(bins.unsqueeze(1).expand(matched_shape), 2, inds_g)

    denom = (cdf_g[..., 1]-cdf_g[..., 0])
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u-cdf_g[..., 0])/denom
    samples = bins_g[..., 0] + t * (bins_g[..., 1]-bins_g[..., 0])

    return samples


def raw2outputs(raw, z_vals, rays_d, raw_noise_std=0, white_bkgd=False, pytest=False):
    """Transforms model's predictions to semantically meaningful values.
    Args:
        raw: [num_rays, num_samples along ray, 4]. Prediction from model.
        z_vals: [num_rays, num_samples along ray]. Integration time.
        rays_d: [num_rays, 3]. Direction of each ray.
    Returns:
        rgb_map: [num_rays, 3]. Estimated RGB color of a ray.
        disp_map: [num_rays]. Disparity map. Inverse of depth map.
        acc_map: [num_rays]. Sum of weights along each ray.
        weights: [num_rays, num_samples]. Weights assigned to each sampled color.
        depth_map: [num_rays]. Estimated distance to object.
    """
    device = raw.device  # 获取设备信息
    
    # 计算透明度函数，论文中有公式
    raw2alpha = lambda raw, dists, act_fn=F.relu: 1.-torch.exp(-act_fn(raw)*dists)

    # 计算每个点之间的距离，最后加一个极大值1e10补尾
    dists = z_vals[..., 1:] - z_vals[..., :-1]
    ones_tensor = torch.tensor([1e10], device=device).expand(dists[..., :1].shape)
    dists = torch.cat([dists, ones_tensor], -1)  # [N_rays, N_samples]
    # 乘单位长度
    dists = dists * torch.norm(rays_d[..., None, :], dim=-1)
    # logits用sigmoid映射到[0,1]区间表示RGB颜色
    rgb = torch.sigmoid(raw[..., :3])  # [N_rays, N_samples, 3]
    # 添加噪声
    noise = 0.
    if raw_noise_std > 0.:
        noise = torch.randn(raw[..., 3].shape, device=device) * raw_noise_std

        # Overwrite randomly sampled data if pytest
        if pytest:
            np.random.seed(0)
            noise = torch.from_numpy(np.random.rand(*list(raw[..., 3].shape)) * raw_noise_std).to(device)
    # 计算透明度
    alpha = raw2alpha(raw[..., 3] + noise, dists)  # [N_rays, N_samples]
    
    ones_alpha = torch.ones((alpha.shape[0], 1), device=device) # 全1张量，用作累乘的初始值
    weights = alpha * torch.cumprod(torch.cat([ones_alpha, 1.-alpha + 1e-10], -1), -1)[:, :-1]  # 最后多了一位，要去掉
    rgb_map = torch.sum(weights[..., None] * rgb, -2)  # [N_rays, 3]    维度None是增加了一个维度   沿整条光线所有点求和

    depth_map = torch.sum(weights * z_vals, -1)
    
    eps_tensor = 1e-10 * torch.ones_like(depth_map)
    disp_map = 1./torch.max(eps_tensor, depth_map / torch.sum(weights, -1)) # 视差 = 1 / 深度，表示越近越大、越远越小，常用于可视化景深
    acc_map = torch.sum(weights, -1)

    if white_bkgd:
        rgb_map = rgb_map + (1.-acc_map[..., None])

    return rgb_map, disp_map, acc_map, weights, depth_map



class Renderer:
    def __init__(self, net):
        """
        Volume renderer for NeRF
        """
        # net是一个Network对象，包含完整的模型
        self.net = net
        
        # Get config parameters
        self.N_samples = cfg.task_arg.N_samples if hasattr(cfg.task_arg, 'N_samples') else 64
        self.N_importance = cfg.task_arg.N_importance if hasattr(cfg.task_arg, 'N_importance') else 128
        self.use_viewdirs = cfg.task_arg.use_viewdirs if hasattr(cfg.task_arg, 'use_viewdirs') else True
        self.white_bkgd = cfg.task_arg.white_bkgd if hasattr(cfg.task_arg, 'white_bkgd') else True
        self.raw_noise_std = cfg.task_arg.raw_noise_std if hasattr(cfg.task_arg, 'raw_noise_std') else 0.0
        self.perturb = cfg.task_arg.perturb if hasattr(cfg.task_arg, 'perturb') else 1.0
        self.lindisp = cfg.task_arg.lindisp if hasattr(cfg.task_arg, 'lindisp') else False
        self.chunk_size = cfg.task_arg.chunk_size if hasattr(cfg.task_arg, 'chunk_size') else 4096
        
    def render_rays(self, ray_batch, retraw=False, pytest=False):
        """Volumetric rendering.
        Args:
          ray_batch: array of shape [batch_size, ...]. All information necessary
            for sampling along a ray, including: ray origin, ray direction, min
            dist, max dist, and unit-magnitude viewing direction.
          retraw: 是否返回原始输出raw
        Returns:
          rgb_map: [num_rays, 3]. Estimated RGB color of a ray.
          disp_map: [num_rays]. Disparity map. Inverse of depth.
          acc_map: [num_rays]. Accumulated opacity along each ray.
          extras: dict with everything returned by render_rays().
        """
        N_rays = ray_batch.shape[0]
        device = ray_batch.device  # 获取输入tensor的设备
        
        rays_o, rays_d = ray_batch[:, 0:3], ray_batch[:, 3:6]  # [N_rays, 3] each
        viewdirs = ray_batch[:, -3:] if ray_batch.shape[-1] > 8 else None

        # 下面两行维度变换容易搞不清，总之就是先在中间加一个维度然后按最后一个维度取两个，分别是near和far。为了后面广播时维度匹配
        bounds = torch.reshape(ray_batch[..., 6:8], [-1, 1, 2])
        near, far = bounds[..., 0], bounds[..., 1]  # [-1,1]

        # 线性插值
        t_vals = torch.linspace(0., 1., steps=self.N_samples, device=device)
        if not self.lindisp:
            z_vals = near * (1.-t_vals) + far * (t_vals)
        else:   # lindisp是线性视差，采样点在近处更密集，远处更稀疏。lindisp=False是均匀采样
            z_vals = 1./(1./near * (1.-t_vals) + 1./far * (t_vals))

        z_vals = z_vals.expand([N_rays, self.N_samples])

        # 加随机扰动
        if self.perturb > 0.:
            # get intervals between samples
            mids = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
            upper = torch.cat([mids, z_vals[..., -1:]], -1)
            lower = torch.cat([z_vals[..., :1], mids], -1)
            # stratified samples in those intervals
            t_rand = torch.rand(z_vals.shape, device=device)

            # Pytest, overwrite u with numpy's fixed random numbers
            if pytest:
                np.random.seed(0)
                t_rand = torch.from_numpy(np.random.rand(*list(z_vals.shape))).to(device)

            z_vals = lower + (upper - lower) * t_rand

        # 计算采样点位置：pts = rays_o + rays_d * z_vals
        pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]  # [N_rays, N_samples, 3]

        # 确保viewdirs在正确的设备上
        if viewdirs is not None:
            viewdirs = viewdirs.to(device)

        # 先用粗网络预测结果
        raw = self.net(pts, viewdirs, model="coarse")
        rgb_map, disp_map, acc_map, weights, depth_map = raw2outputs(raw, z_vals, rays_d, self.raw_noise_std, self.white_bkgd, pytest=pytest)

        # 再加上分层采样得到的点，用细网络预测
        if self.N_importance > 0:
            rgb_map_0, disp_map_0, acc_map_0 = rgb_map, disp_map, acc_map

            z_vals_mid = .5 * (z_vals[..., 1:] + z_vals[..., :-1])  # 计算每两个采样点之间的中点
            z_samples = sample_pdf(z_vals_mid, weights[..., 1:-1], self.N_importance, det=(self.perturb == 0.), pytest=pytest)
            z_samples = z_samples.detach()  # 不参与反向传播

            z_vals, _ = torch.sort(torch.cat([z_vals, z_samples], -1), -1)
            pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]  # [N_rays, N_samples + N_importance, 3]

            raw = self.net(pts, viewdirs, model="fine")

            rgb_map, disp_map, acc_map, weights, depth_map = raw2outputs(raw, z_vals, rays_d, self.raw_noise_std, self.white_bkgd, pytest=pytest)

        ret = {'rgb_map': rgb_map, 'disp_map': disp_map, 'acc_map': acc_map}
        if retraw:
            ret['raw'] = raw
        if self.N_importance > 0:
            ret['rgb0'] = rgb_map_0
            ret['disp0'] = disp_map_0
            ret['acc0'] = acc_map_0
            ret['z_std'] = torch.std(z_samples, dim=-1, unbiased=False)  # [N_rays]

        return ret

    def batchify_rays(self, rays_flat, **kwargs):
        # 分chunk处理
        all_ret = {}
        for i in range(0, rays_flat.shape[0], self.chunk_size):
            ret = self.render_rays(rays_flat[i:i+self.chunk_size], **kwargs)
            for k in ret:
                if k not in all_ret:
                    all_ret[k] = []
                all_ret[k].append(ret[k])

        all_ret = {k: torch.cat(all_ret[k], 0) for k in all_ret}
        return all_ret

    def render(self, batch):
        """
        Main rendering function
        """
        rays_o = batch['rays_o']  # ray origins
        rays_d = batch['rays_d']  # ray directions
        near = batch.get('near', 2.0)
        far = batch.get('far', 6.0)
        
        # 处理各种输入格式，统一转换为[rays_o, rays_d, near, far, viewdirs]形式

        # Handle batch dimension added by DataLoader
        if len(rays_o.shape) == 3 and rays_o.shape[0] == 1:
            # Remove batch dimension: (1, N, 3) -> (N, 3)
            rays_o = rays_o.squeeze(0)
            rays_d = rays_d.squeeze(0)
        
        # 把near/far转换成float变量，不然后面near = near * torch.ones_like(rays_d[..., :1])就会报错shape不兼容
        if isinstance(near, torch.Tensor):
            if near.dim() == 1 and near.shape[0] == 1:
                near = near.item()  
            elif near.dim() == 0:
                near = near.item()  
        
        if isinstance(far, torch.Tensor):
            if far.dim() == 1 and far.shape[0] == 1:
                far = far.item()  
            elif far.dim() == 0:
                far = far.item()  
        
        # Handle different input shapes
        original_shape = None
        if len(rays_o.shape) == 3:  # (H, W, 3) - full image
            H, W = rays_o.shape[:2]
            original_shape = (H, W)
            rays_o = rays_o.reshape(-1, 3)  # (H*W, 3)
            rays_d = rays_d.reshape(-1, 3)  # (H*W, 3)
        # else: (N_rays, 3) - ray batch, no reshape needed

        # Create ray batch
        if isinstance(near, (int, float)):
            near = near * torch.ones_like(rays_d[..., :1])
        if isinstance(far, (int, float)):
            far = far * torch.ones_like(rays_d[..., :1])
            
        rays = torch.cat([rays_o, rays_d, near, far], -1)  # (N_rays, 8)
        
        if self.use_viewdirs:
            # Provide ray directions as input
            viewdirs = rays_d  # (N_rays, 3)
            viewdirs = viewdirs / torch.norm(viewdirs, dim=-1, keepdim=True)    # 单位化
            rays = torch.cat([rays, viewdirs], -1)  # (N_rays, 11)

        # Render rays
        all_ret = self.batchify_rays(rays)
        
        # Reshape output if needed
        if original_shape is not None:
            H, W = original_shape
            for k in all_ret:
                if len(all_ret[k].shape) > 1:
                    # Multi-channel output (like RGB)
                    all_ret[k] = all_ret[k].reshape(H, W, -1)
                else:
                    # Single-channel output (like depth)
                    all_ret[k] = all_ret[k].reshape(H, W)

        return all_ret
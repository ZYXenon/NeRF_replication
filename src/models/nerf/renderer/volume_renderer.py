import numpy as np
import torch
import torch.nn.functional as F
from src.config import cfg


def sample_pdf(bins, weights, N_samples, det=False, pytest=False):
    """Hierarchical sampling (section 5.2)"""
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
    inds = torch.searchsorted(cdf, u, right=True)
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


class FixedMultiPassERTRenderer:
    """
    修复的多Pass ERT渲染器 - 集成到你的项目
    """
    def __init__(self, net, occupancy_grid=None):
        self.net = net
        self.occupancy_grid = occupancy_grid
        
        # 从配置获取参数
        self.N_samples = cfg.task_arg.N_samples if hasattr(cfg.task_arg, 'N_samples') else 64
        self.N_importance = cfg.task_arg.N_importance if hasattr(cfg.task_arg, 'N_importance') else 128
        self.use_viewdirs = cfg.task_arg.use_viewdirs if hasattr(cfg.task_arg, 'use_viewdirs') else True
        self.white_bkgd = cfg.task_arg.white_bkgd if hasattr(cfg.task_arg, 'white_bkgd') else True
        self.raw_noise_std = cfg.task_arg.raw_noise_std if hasattr(cfg.task_arg, 'raw_noise_std') else 0.0
        self.perturb = cfg.task_arg.perturb if hasattr(cfg.task_arg, 'perturb') else 1.0
        self.lindisp = cfg.task_arg.lindisp if hasattr(cfg.task_arg, 'lindisp') else False
        self.chunk_size = cfg.task_arg.chunk_size if hasattr(cfg.task_arg, 'chunk_size') else 4096
        
        # ESS参数
        self.use_ess = cfg.task_arg.use_ess if hasattr(cfg.task_arg, 'use_ess') else False
        
        # ERT参数 - 修复版
        self.use_ert = cfg.task_arg.use_ert if hasattr(cfg.task_arg, 'use_ert') else False
        self.ert_transmittance_threshold = getattr(cfg.task_arg, 'ert_transmittance_threshold', 0.01)
        self.ert_min_samples = getattr(cfg.task_arg, 'ert_min_samples', 8)
        self.samples_per_pass = getattr(cfg.task_arg, 'ert_samples_per_pass', 8)
        
        # 统计信息
        self.total_ess_stats = {'calls_made': 0, 'calls_possible': 0, 'points_skipped': 0}
        self.total_ert_stats = {'rays_terminated': 0, 'total_rays': 0, 'termination_samples': []}
        
        print(f"✅ Fixed Multi-Pass ERT Renderer initialized:")
        print(f"   📊 ESS enabled: {self.use_ess}")
        print(f"   🎯 ERT enabled: {self.use_ert}")
        if self.use_ert:
            print(f"   ⚙️  Transmittance threshold: {self.ert_transmittance_threshold}")
            print(f"   ⚙️  Samples per pass: {self.samples_per_pass}")

    def render_rays(self, ray_batch, retraw=False, pytest=False):
        """主渲染函数"""
        N_rays = ray_batch.shape[0]
        device = ray_batch.device
        
        rays_o, rays_d = ray_batch[:, 0:3], ray_batch[:, 3:6]
        viewdirs = ray_batch[:, -3:] if ray_batch.shape[-1] > 8 else None
        bounds = torch.reshape(ray_batch[..., 6:8], [-1, 1, 2])
        near, far = bounds[..., 0], bounds[..., 1]

        if self.use_ert:
            return self._render_with_fixed_multipass_ert(rays_o, rays_d, near, far, viewdirs, retraw, pytest)
        else:
            return self._render_standard_ess(rays_o, rays_d, near, far, viewdirs, retraw, pytest)

    def _render_with_fixed_multipass_ert(self, rays_o, rays_d, near, far, viewdirs, retraw=False, pytest=False):
        """修复的多Pass ERT渲染"""
        N_rays = rays_o.shape[0]
        device = rays_o.device
        
        # === 1. 预计算所有采样深度 ===
        t_vals = torch.linspace(0., 1., steps=self.N_samples, device=device)
        if not self.lindisp:
            z_vals_full = near * (1.-t_vals) + far * (t_vals)
        else:
            z_vals_full = 1./(1./near * (1.-t_vals) + 1./far * (t_vals))
        
        z_vals_full = z_vals_full.expand([N_rays, self.N_samples])
        
        # 添加随机扰动
        if self.perturb > 0.:
            mids = .5 * (z_vals_full[..., 1:] + z_vals_full[..., :-1])
            upper = torch.cat([mids, z_vals_full[..., -1:]], -1)
            lower = torch.cat([z_vals_full[..., :1], mids], -1)
            t_rand = torch.rand(z_vals_full.shape, device=device)
            if pytest:
                np.random.seed(0)
                t_rand = torch.from_numpy(np.random.rand(*list(z_vals_full.shape))).to(device)
            z_vals_full = lower + (upper - lower) * t_rand
        
        # === 2. 初始化光线状态 ===
        ray_transmittance = torch.ones(N_rays, device=device)
        ray_rgb = torch.zeros(N_rays, 3, device=device)
        ray_depth = torch.zeros(N_rays, device=device)
        ray_weights_sum = torch.zeros(N_rays, device=device)
        samples_processed = torch.zeros(N_rays, dtype=torch.long, device=device)
        
        # 用于分层采样
        all_weights = []
        
        # === 3. 多Pass主循环 ===
        max_passes = (self.N_samples + self.samples_per_pass - 1) // self.samples_per_pass
        
        for pass_idx in range(max_passes):
            start_sample = pass_idx * self.samples_per_pass
            end_sample = min(start_sample + self.samples_per_pass, self.N_samples)
            samples_this_pass = end_sample - start_sample
            
            if samples_this_pass <= 0:
                break
            
            # === 4. ERT检查：确定活跃光线 ===
            if pass_idx == 0:
                # 第一个Pass所有光线都活跃
                active_mask = torch.ones(N_rays, dtype=torch.bool, device=device)
            else:
                # 后续Pass应用ERT条件
                transmittance_condition = ray_transmittance > self.ert_transmittance_threshold
                min_samples_condition = samples_processed >= self.ert_min_samples
                
                if samples_processed.min() < self.ert_min_samples:
                    # 还有光线没达到最小采样数
                    active_mask = transmittance_condition | (~min_samples_condition)
                else:
                    # 严格应用ERT
                    active_mask = transmittance_condition
            
            active_indices = torch.where(active_mask)[0]
            active_count = len(active_indices)
            
            if active_count == 0:
                break
            
            # === 5. 采样当前Pass的点 ===
            current_z_vals = z_vals_full[active_indices, start_sample:end_sample]
            current_pts = (
                rays_o[active_indices].unsqueeze(1) +
                rays_d[active_indices].unsqueeze(1) * 
                current_z_vals.unsqueeze(-1)
            )
            
            # === 6. ESS空间过滤 ===
            total_possible = active_count * samples_this_pass
            
            if self.use_ess and self.occupancy_grid is not None:
                pts_flat = current_pts.reshape(-1, 3)
                occupancy_values = self.occupancy_grid.sample_occupancy(pts_flat)
                valid_mask = (occupancy_values > 0).reshape(active_count, samples_this_pass)
                
                valid_points_count = valid_mask.sum().item()
                
                if valid_points_count > 0:
                    valid_pts_flat = pts_flat[occupancy_values > 0]
                    
                    if viewdirs is not None:
                        viewdirs_expanded = viewdirs[active_indices].unsqueeze(1).expand(current_pts.shape).reshape(-1, 3)
                        valid_viewdirs = viewdirs_expanded[occupancy_values > 0]
                    else:
                        valid_viewdirs = None
                    
                    # 网络推理 - 真正减少调用
                    valid_pts_input = valid_pts_flat.unsqueeze(1)
                    valid_raw = self.net(valid_pts_input, valid_viewdirs, model="coarse")
                    valid_raw = valid_raw.squeeze(1)
                    
                    # 重构完整raw
                    raw_full = torch.zeros(active_count * samples_this_pass, 4, device=device, dtype=valid_raw.dtype)
                    raw_full[occupancy_values > 0] = valid_raw
                    raw_full = raw_full.reshape(active_count, samples_this_pass, 4)
                else:
                    raw_full = torch.zeros(active_count, samples_this_pass, 4, device=device)
                    valid_mask = torch.zeros(active_count, samples_this_pass, dtype=torch.bool, device=device)
                
                # 统计
                self.total_ess_stats['calls_made'] += valid_points_count
                self.total_ess_stats['calls_possible'] += total_possible
                self.total_ess_stats['points_skipped'] += (total_possible - valid_points_count)
            else:
                # 无ESS，正常推理
                if viewdirs is not None:
                    current_viewdirs = viewdirs[active_indices].unsqueeze(1).expand(current_pts.shape)
                else:
                    current_viewdirs = None
                    
                raw_full = self.net(current_pts, current_viewdirs, model="coarse")
                valid_mask = None
                
                # 统计
                self.total_ess_stats['calls_made'] += total_possible
                self.total_ess_stats['calls_possible'] += total_possible
            
            # === 7. 修复的体积积分 ===
            pass_weights = self._integrate_pass_fixed(
                raw_full, current_z_vals, rays_d[active_indices], 
                ray_transmittance[active_indices], valid_mask
            )
            
            # === 8. 修复的状态更新 ===
            self._update_ray_states_fixed(
                active_indices, raw_full, current_z_vals, pass_weights,
                ray_transmittance, ray_rgb, ray_depth, ray_weights_sum,
                rays_d, valid_mask
            )
            
            # === 9. 收集权重用于分层采样 ===
            full_weights = torch.zeros(N_rays, samples_this_pass, device=device)
            full_weights[active_indices] = pass_weights
            all_weights.append(full_weights)
            
            # === 10. 更新采样计数 ===
            samples_processed[active_indices] += samples_this_pass
        
        # === 11. 计算最终结果 ===
        acc_map = 1.0 - ray_transmittance
        
        depth_map = torch.where(
            ray_weights_sum > 1e-10,
            ray_depth / ray_weights_sum,
            torch.zeros_like(ray_depth)
        )
        
        rgb_map = ray_rgb.clone()
        if self.white_bkgd:
            rgb_map = rgb_map + ray_transmittance.unsqueeze(-1)
        
        disp_map = 1. / torch.max(
            torch.tensor(1e-10, device=device),
            depth_map / torch.max(torch.tensor(1e-10, device=device), ray_weights_sum)
        )
        
        # === 12. 统计信息 ===
        terminated_rays = (ray_transmittance <= self.ert_transmittance_threshold).sum().item()
        self.total_ert_stats['rays_terminated'] += terminated_rays
        self.total_ert_stats['total_rays'] += N_rays
        
        if terminated_rays > 0:
            avg_termination = samples_processed[ray_transmittance <= self.ert_transmittance_threshold].float().mean()
            if not torch.isnan(avg_termination):
                self.total_ert_stats['termination_samples'].append(avg_termination.item())
        
        # 构造返回结果
        ret = {
            'rgb_map': rgb_map,
            'disp_map': disp_map,
            'acc_map': acc_map,
            'depth_map': depth_map
        }
        
        # === 13. 简化的分层采样 ===
        if self.N_importance > 0 and all_weights:
            weights_matrix = torch.cat(all_weights, dim=1)
            valid_rays_mask = weights_matrix.sum(dim=-1) > 1e-10
            
            if valid_rays_mask.any():
                ret.update({
                    'rgb0': rgb_map,
                    'disp0': disp_map,
                    'acc0': acc_map,
                    'z_std': torch.std(weights_matrix, dim=-1, unbiased=False)
                })
        
        if retraw:
            ret['raw'] = torch.zeros(N_rays, self.N_samples, 4, device=device)
        
        return ret

    def _integrate_pass_fixed(self, raw, z_vals, rays_d, current_transmittance, valid_mask=None):
        """修复的单Pass体积积分"""
        device = raw.device
        active_count, samples_this_pass = raw.shape[:2]
        
        # 计算距离
        if samples_this_pass > 1:
            dists = z_vals[..., 1:] - z_vals[..., :-1]
            last_dist = torch.full((active_count, 1), 1e10, device=device)
            dists = torch.cat([dists, last_dist], -1)
        else:
            dists = torch.full((active_count, samples_this_pass), 1e10, device=device)
        
        dists = dists * torch.norm(rays_d, dim=-1, keepdim=True)
        
        # 提取RGB和密度
        rgb = torch.sigmoid(raw[..., :3])
        density = F.relu(raw[..., 3])
        
        # 计算alpha
        alpha = 1. - torch.exp(-density * dists)
        
        if valid_mask is not None:
            alpha = alpha * valid_mask.float()
        
        # 修复的权重计算
        transmittance_seq = current_transmittance.unsqueeze(-1)
        alpha_complement = 1. - alpha + 1e-10
        internal_transmittance = torch.cumprod(
            torch.cat([torch.ones_like(alpha[..., :1]), alpha_complement], -1), -1
        )[..., :-1]
        
        global_transmittance = transmittance_seq * internal_transmittance
        weights = alpha * global_transmittance
        
        return weights

    def _update_ray_states_fixed(self, active_indices, raw, z_vals, weights, 
                                ray_transmittance, ray_rgb, ray_depth, ray_weights_sum,
                                rays_d, valid_mask=None):
        """修复的光线状态更新"""
        active_count, samples_this_pass = raw.shape[:2]
        
        rgb = torch.sigmoid(raw[..., :3])
        density = F.relu(raw[..., 3])
        
        # 计算距离
        if samples_this_pass > 1:
            dists = z_vals[..., 1:] - z_vals[..., :-1]
            last_dist = torch.full((active_count, 1), 1e10, device=z_vals.device)
            dists = torch.cat([dists, last_dist], -1)
        else:
            dists = torch.full((active_count, samples_this_pass), 1e10, device=z_vals.device)
        
        dists = dists * torch.norm(rays_d[active_indices], dim=-1, keepdim=True)
        
        alpha = 1. - torch.exp(-density * dists)
        if valid_mask is not None:
            alpha = alpha * valid_mask.float()
        
        # 累积贡献
        rgb_contrib = torch.sum(weights.unsqueeze(-1) * rgb, dim=1)
        ray_rgb[active_indices] += rgb_contrib
        
        depth_contrib = torch.sum(weights * z_vals, dim=1)
        ray_depth[active_indices] += depth_contrib
        
        weights_sum_contrib = torch.sum(weights, dim=1)
        ray_weights_sum[active_indices] += weights_sum_contrib
        
        # 修复的transmittance更新
        total_alpha_this_pass = 1. - torch.prod(1. - alpha + 1e-10, dim=1)
        ray_transmittance[active_indices] *= (1. - total_alpha_this_pass)

    def _render_standard_ess(self, rays_o, rays_d, near, far, viewdirs, retraw=False, pytest=False):
        """标准ESS渲染（不使用ERT）"""
        N_rays = rays_o.shape[0]
        device = rays_o.device
        
        # 标准采样
        t_vals = torch.linspace(0., 1., steps=self.N_samples, device=device)
        if not self.lindisp:
            z_vals = near * (1.-t_vals) + far * (t_vals)
        else:
            z_vals = 1./(1./near * (1.-t_vals) + 1./far * (t_vals))

        z_vals = z_vals.expand([N_rays, self.N_samples])

        if self.perturb > 0.:
            mids = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
            upper = torch.cat([mids, z_vals[..., -1:]], -1)
            lower = torch.cat([z_vals[..., :1], mids], -1)
            t_rand = torch.rand(z_vals.shape, device=device)
            if pytest:
                np.random.seed(0)
                t_rand = torch.from_numpy(np.random.rand(*list(z_vals.shape))).to(device)
            z_vals = lower + (upper - lower) * t_rand

        pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]

        if viewdirs is not None:
            viewdirs = viewdirs.to(device)

        # ESS优化
        if self.use_ess and self.occupancy_grid is not None:
            pts_flat = pts.reshape(-1, 3)
            occupancy_values = self.occupancy_grid.sample_occupancy(pts_flat)
            valid_mask = (occupancy_values > 0).reshape(N_rays, self.N_samples)
            
            total_points = N_rays * self.N_samples
            valid_points = valid_mask.sum().item()
            
            if valid_points > 0:
                valid_pts = pts_flat[occupancy_values > 0]
                
                if viewdirs is not None:
                    viewdirs_expanded = viewdirs[:, None, :].expand(pts.shape).reshape(-1, 3)
                    valid_viewdirs = viewdirs_expanded[occupancy_values > 0]
                else:
                    valid_viewdirs = None
                
                valid_pts_input = valid_pts.unsqueeze(1)
                valid_raw = self.net(valid_pts_input, valid_viewdirs, model="coarse")
                valid_raw = valid_raw.squeeze(1)
                
                raw = torch.zeros(N_rays * self.N_samples, 4, device=device, dtype=valid_raw.dtype)
                raw[occupancy_values > 0] = valid_raw
                raw = raw.reshape(N_rays, self.N_samples, 4)
            else:
                raw = torch.zeros(N_rays, self.N_samples, 4, device=device)
            
            self.total_ess_stats['calls_made'] += valid_points
            self.total_ess_stats['calls_possible'] += total_points
            self.total_ess_stats['points_skipped'] += (total_points - valid_points)
        else:
            raw = self.net(pts, viewdirs, model="coarse")

        # 标准体渲染
        rgb_map, disp_map, acc_map, weights, depth_map = self._standard_raw2outputs(
            raw, z_vals, rays_d, self.raw_noise_std, self.white_bkgd, pytest=pytest
        )

        # 分层采样
        if self.N_importance > 0:
            rgb_map_0, disp_map_0, acc_map_0 = rgb_map, disp_map, acc_map

            z_vals_mid = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
            z_samples = sample_pdf(z_vals_mid, weights[..., 1:-1], self.N_importance, 
                                 det=(self.perturb == 0.), pytest=pytest)
            z_samples = z_samples.detach()

            z_vals, _ = torch.sort(torch.cat([z_vals, z_samples], -1), -1)
            pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]

            if self.use_ess and self.occupancy_grid is not None:
                pts_flat_fine = pts.reshape(-1, 3)
                occupancy_values_fine = self.occupancy_grid.sample_occupancy(pts_flat_fine)
                
                fine_valid_points = (occupancy_values_fine > 0).sum().item()
                fine_total_points = pts_flat_fine.shape[0]
                
                if fine_valid_points > 0:
                    valid_pts_fine = pts_flat_fine[occupancy_values_fine > 0]
                    
                    if viewdirs is not None:
                        viewdirs_expanded_fine = viewdirs[:, None, :].expand(pts.shape).reshape(-1, 3)
                        valid_viewdirs_fine = viewdirs_expanded_fine[occupancy_values_fine > 0]
                    else:
                        valid_viewdirs_fine = None
                    
                    valid_pts_fine_input = valid_pts_fine.unsqueeze(1)
                    valid_raw_fine = self.net(valid_pts_fine_input, valid_viewdirs_fine, model="fine")
                    valid_raw_fine = valid_raw_fine.squeeze(1)
                    
                    raw_fine = torch.zeros(fine_total_points, 4, device=device, dtype=valid_raw_fine.dtype)
                    raw_fine[occupancy_values_fine > 0] = valid_raw_fine
                    raw_fine = raw_fine.reshape(N_rays, self.N_samples + self.N_importance, 4)
                else:
                    raw_fine = torch.zeros(N_rays, self.N_samples + self.N_importance, 4, device=device)
                
                self.total_ess_stats['calls_made'] += fine_valid_points
                self.total_ess_stats['calls_possible'] += fine_total_points
                self.total_ess_stats['points_skipped'] += (fine_total_points - fine_valid_points)
            else:
                raw_fine = self.net(pts, viewdirs, model="fine")

            rgb_map, disp_map, acc_map, weights, depth_map = self._standard_raw2outputs(
                raw_fine, z_vals, rays_d, self.raw_noise_std, self.white_bkgd, pytest=pytest
            )

        ret = {'rgb_map': rgb_map, 'disp_map': disp_map, 'acc_map': acc_map}
        if retraw:
            ret['raw'] = raw_fine if self.N_importance > 0 else raw
        if self.N_importance > 0:
            ret['rgb0'] = rgb_map_0
            ret['disp0'] = disp_map_0
            ret['acc0'] = acc_map_0
            ret['z_std'] = torch.std(z_samples, dim=-1, unbiased=False)

        return ret

    def _standard_raw2outputs(self, raw, z_vals, rays_d, raw_noise_std=0, white_bkgd=False, pytest=False):
        """标准的raw2outputs函数"""
        device = raw.device
        
        raw2alpha = lambda raw, dists, act_fn=F.relu: 1.-torch.exp(-act_fn(raw)*dists)

        dists = z_vals[..., 1:] - z_vals[..., :-1]
        ones_tensor = torch.tensor([1e10], device=device).expand(dists[..., :1].shape)
        dists = torch.cat([dists, ones_tensor], -1)
        dists = dists * torch.norm(rays_d[..., None, :], dim=-1)
        
        rgb = torch.sigmoid(raw[..., :3])
        
        noise = 0.
        if raw_noise_std > 0.:
            noise = torch.randn(raw[..., 3].shape, device=device) * raw_noise_std
            if pytest:
                np.random.seed(0)
                noise = torch.from_numpy(np.random.rand(*list(raw[..., 3].shape)) * raw_noise_std).to(device)
        
        alpha = raw2alpha(raw[..., 3] + noise, dists)
        
        ones_alpha = torch.ones((alpha.shape[0], 1), device=device)
        weights = alpha * torch.cumprod(torch.cat([ones_alpha, 1.-alpha + 1e-10], -1), -1)[:, :-1]
        rgb_map = torch.sum(weights[..., None] * rgb, -2)

        depth_map = torch.sum(weights * z_vals, -1)
        
        eps_tensor = 1e-10 * torch.ones_like(depth_map)
        disp_map = 1./torch.max(eps_tensor, depth_map / torch.sum(weights, -1))
        acc_map = torch.sum(weights, -1)

        if white_bkgd:
            rgb_map = rgb_map + (1.-acc_map[..., None])

        return rgb_map, disp_map, acc_map, weights, depth_map

    def batchify_rays(self, rays_flat, **kwargs):
        """分chunk处理"""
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
        """主渲染函数 - 完全兼容你的接口"""
        rays_o = batch['rays_o']
        rays_d = batch['rays_d']
        near = batch.get('near', 2.0)
        far = batch.get('far', 6.0)
        
        # Handle batch dimension
        if len(rays_o.shape) == 3 and rays_o.shape[0] == 1:
            rays_o = rays_o.squeeze(0)
            rays_d = rays_d.squeeze(0)
        
        # Convert near/far to scalars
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
        if len(rays_o.shape) == 3:  # (H, W, 3)
            H, W = rays_o.shape[:2]
            original_shape = (H, W)
            rays_o = rays_o.reshape(-1, 3)
            rays_d = rays_d.reshape(-1, 3)

        # Create ray batch
        if isinstance(near, (int, float)):
            near = near * torch.ones_like(rays_d[..., :1])
        if isinstance(far, (int, float)):
            far = far * torch.ones_like(rays_d[..., :1])
            
        rays = torch.cat([rays_o, rays_d, near, far], -1)
        
        if self.use_viewdirs:
            viewdirs = rays_d
            viewdirs = viewdirs / torch.norm(viewdirs, dim=-1, keepdim=True)
            rays = torch.cat([rays, viewdirs], -1)

        # Render rays
        all_ret = self.batchify_rays(rays)
        
        # Reshape output
        if original_shape is not None:
            H, W = original_shape
            for k in all_ret:
                if len(all_ret[k].shape) > 1:
                    all_ret[k] = all_ret[k].reshape(H, W, -1)
                else:
                    all_ret[k] = all_ret[k].reshape(H, W)

        return all_ret

    # === 统计方法 - 兼容你的run.py ===
    def get_ess_statistics(self):
        """获取ESS统计信息"""
        if self.total_ess_stats['calls_possible'] > 0:
            calls_made = self.total_ess_stats['calls_made']
            calls_possible = self.total_ess_stats['calls_possible']
            points_skipped = self.total_ess_stats['points_skipped']
            
            skip_percentage = (points_skipped / calls_possible) * 100
            actual_speedup = calls_possible / calls_made if calls_made > 0 else 1.0
            
            return {
                'total_network_calls': calls_made,
                'total_possible_calls': calls_possible,
                'skip_percentage': skip_percentage,
                'actual_speedup': actual_speedup,
                'points_skipped': points_skipped
            }
        return None
    
    def get_ert_statistics(self):
        """获取ERT统计信息"""
        if self.total_ert_stats['total_rays'] > 0:
            terminated = self.total_ert_stats['rays_terminated']
            total = self.total_ert_stats['total_rays']
            termination_samples = self.total_ert_stats['termination_samples']
            
            termination_rate = (terminated / total) * 100
            avg_termination_sample = np.mean(termination_samples) if termination_samples else self.N_samples
            
            samples_saved_per_ray = max(0, self.N_samples - avg_termination_sample)
            total_samples_saved = samples_saved_per_ray * terminated
            ert_speedup = self.N_samples / avg_termination_sample if avg_termination_sample > 0 else 1.0
            
            return {
                'total_terminated_rays': terminated,
                'total_processed_rays': total,
                'termination_percentage': termination_rate,
                'avg_termination_sample': avg_termination_sample,
                'samples_saved_per_ray': samples_saved_per_ray,
                'total_samples_saved': total_samples_saved,
                'estimated_ert_speedup': ert_speedup,
                'average_termination_ratio': terminated / total
            }
        return None

    def reset_ess_statistics(self):
        """重置ESS统计信息"""
        self.total_ess_stats = {'calls_made': 0, 'calls_possible': 0, 'points_skipped': 0}
    
    def reset_ert_statistics(self):
        """重置ERT统计信息"""
        self.total_ert_stats = {'rays_terminated': 0, 'total_rays': 0, 'termination_samples': []}
        
    def print_performance_summary(self):
        """打印完整的性能摘要 - 兼容你的run.py输出格式"""
        print(f"\n🚀 Fixed Multi-Pass ESS+ERT Performance Summary:")
        
        # ESS统计
        ess_stats = self.get_ess_statistics()
        if ess_stats:
            print(f"   📊 ESS Spatial Optimization:")
            print(f"       • Network calls skipped: {ess_stats['skip_percentage']:.1f}%")
            print(f"       • Spatial speedup: {ess_stats['actual_speedup']:.2f}x")
            print(f"       • Total network calls: {ess_stats['total_network_calls']:,}")
            print(f"       • Calls without ESS: {ess_stats['total_possible_calls']:,}")
            print(f"       • Points skipped: {ess_stats['points_skipped']:,}")
        
        # ERT统计
        ert_stats = self.get_ert_statistics()
        if ert_stats:
            print(f"   🎯 ERT Temporal Optimization:")
            print(f"       • Ray termination rate: {ert_stats['termination_percentage']:.1f}%")
            print(f"       • Avg termination sample: {ert_stats['avg_termination_sample']:.1f}/{self.N_samples}")
            print(f"       • Samples saved per terminated ray: {ert_stats['samples_saved_per_ray']:.1f}")
            print(f"       • Total samples saved: {ert_stats['total_samples_saved']:,.0f}")
            print(f"       • ERT speedup contribution: {ert_stats['estimated_ert_speedup']:.2f}x")
            
        # 组合效果
        if ess_stats and ert_stats:
            ess_speedup = ess_stats['actual_speedup']
            ert_speedup = ert_stats['estimated_ert_speedup']
            combined_speedup = ess_speedup * ert_speedup
            
            total_calls_saved = ess_stats['points_skipped'] + ert_stats['total_samples_saved']
            total_possible_calls = ess_stats['total_possible_calls'] + ert_stats['total_processed_rays'] * self.N_samples
            total_reduction = (total_calls_saved / total_possible_calls) * 100 if total_possible_calls > 0 else 0
            
            print(f"   🌟 Combined Multi-Pass Performance:")
            print(f"       • Total theoretical speedup: {combined_speedup:.2f}x")
            print(f"       • ESS contribution: {ess_speedup:.2f}x")
            print(f"       • ERT contribution: {ert_speedup:.2f}x")
            print(f"       • Total computation reduction: {total_reduction:.1f}%")
        
        if not ess_stats and not ert_stats:
            print("   ℹ️  No optimization statistics available")


# 为了保持向后兼容性，创建别名
Renderer = FixedMultiPassERTRenderer
MultiPassERTRenderer = FixedMultiPassERTRenderer
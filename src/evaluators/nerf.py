import numpy as np
from src.config import cfg
import os
import torch.nn.functional as F
from skimage.metrics import structural_similarity as compare_ssim
import cv2
import json
import warnings
import torch

warnings.filterwarnings("ignore", category=UserWarning)


def to8b(x):    # 将图像从 [0, 1] 范围的浮点数变为 0~255 的整数格式（8-bit 图像），用于保存图像
    return (255*np.clip(x, 0, 1)).astype(np.uint8)


class Evaluator:
    def __init__(self):
        self.mse = []
        self.psnr = []
        self.ssim = []
        self.imgs = []
        self.img_names = []

    def psnr_metric(self, img_pred, img_gt):
        """Calculate PSNR metric"""
        mse = np.mean((img_pred - img_gt) ** 2)
        if mse == 0:
            return float('inf')
        psnr = -10 * np.log10(mse)
        return psnr

    def ssim_metric(self, img_pred, img_gt, batch, id, num_imgs):
        """Calculate SSIM metric and save images"""
        # 修复：确保 id 是 Python 整数
        if isinstance(id, torch.Tensor):
            if id.dim() == 0:  # 标量张量
                id = id.item()
            else:  # 多维张量，取第一个元素
                id = id.flatten()[0].item()
        id = int(id)
        
        result_dir = os.path.join(cfg.result_dir, "images")
        os.makedirs(result_dir, exist_ok=True)
        
        # Ensure images are in correct format
        if isinstance(img_pred, torch.Tensor):
            img_pred = img_pred.detach().cpu().numpy()
        if isinstance(img_gt, torch.Tensor):
            img_gt = img_gt.detach().cpu().numpy()
        
        # 确保形状匹配
        # print(f"Debug SSIM - Input shapes: img_pred={img_pred.shape}, img_gt={img_gt.shape}")
        
        if img_pred.shape != img_gt.shape:
            raise ValueError(f"Shape mismatch in SSIM: pred={img_pred.shape}, gt={img_gt.shape}")
            
        # Clip to valid range
        img_pred = np.clip(img_pred, 0, 1)
        img_gt = np.clip(img_gt, 0, 1)
        
        # Save images (convert RGB to BGR for OpenCV)
        cv2.imwrite(
            "{}/view{:03d}_pred.png".format(result_dir, id),
            to8b(img_pred[..., [2, 1, 0]])
        )
        cv2.imwrite(
            "{}/view{:03d}_gt.png".format(result_dir, id),
            to8b(img_gt[..., [2, 1, 0]])
        )
        
        # Convert to uint8 for SSIM calculation
        img_pred_uint8 = to8b(img_pred)
        img_gt_uint8 = to8b(img_gt)
        
        # Calculate SSIM
        if img_pred_uint8.ndim == 3:
            # For color images
            ssim_val = compare_ssim(
                img_pred_uint8, img_gt_uint8, 
                data_range=255, 
                multichannel=True,
                channel_axis=-1
            )
        else:
            # For grayscale images
            ssim_val = compare_ssim(
                img_pred_uint8, img_gt_uint8, 
                data_range=255
            )
        
        return ssim_val

    def evaluate(self, output, batch):
        """
        Evaluate the model output against ground truth
        
        Args:
            output: Dictionary containing model predictions
            batch: Dictionary containing ground truth data
        """
        # Extract predictions and ground truth
        if 'rgb_map' in output:
            img_pred = output['rgb_map']
        else:
            raise KeyError("No RGB prediction found in output")
            
        if 'target_s' in batch:
            img_gt = batch['target_s']
        else:
            raise KeyError("No ground truth target found in batch")
        
        # Convert to numpy if needed
        if isinstance(img_pred, torch.Tensor):
            img_pred = img_pred.detach().cpu().numpy()
        if isinstance(img_gt, torch.Tensor):
            img_gt = img_gt.detach().cpu().numpy()
        
        # print(f"Debug - Original shapes: img_pred={img_pred.shape}, img_gt={img_gt.shape}")
        
        # 修复形状不匹配问题
        H = batch.get('H', 400)
        W = batch.get('W', 400)
        
        # 确保两个图像都是相同的形状
        if img_pred.ndim == 3 and img_pred.shape[0] == H and img_pred.shape[1] == W:
            # img_pred 已经是 (H, W, 3) 形状
            target_shape = (H, W, 3)
        elif img_pred.ndim == 2 and img_pred.shape[0] == H * W:
            # img_pred 是 (H*W, 3) 形状，需要重塑
            img_pred = img_pred.reshape(H, W, 3)
            target_shape = (H, W, 3)
        else:
            if img_pred.size == H * W * 3:
                img_pred = img_pred.reshape(H, W, 3)
                target_shape = (H, W, 3)
            else:
                raise ValueError(f"Cannot reshape img_pred with shape {img_pred.shape} to ({H}, {W}, 3)")
        
        # 确保 img_gt 也是相同形状
        if img_gt.shape != target_shape:
            if img_gt.size == H * W * 3:
                img_gt = img_gt.reshape(H, W, 3)
            else:
                raise ValueError(f"Cannot reshape img_gt with shape {img_gt.shape} to {target_shape}")
        
        # print(f"Debug - After reshaping: img_pred={img_pred.shape}, img_gt={img_gt.shape}")
        
        # Ensure images are in valid range
        img_pred = np.clip(img_pred, 0, 1)
        img_gt = np.clip(img_gt, 0, 1)
        
        # Calculate metrics
        mse = np.mean((img_pred - img_gt) ** 2)
        psnr = self.psnr_metric(img_pred, img_gt)
        
        img_idx = batch.get('img_idx', len(self.imgs))
        if isinstance(img_idx, torch.Tensor):
            if img_idx.dim() == 0:  # 标量张量
                img_idx = img_idx.item()
            else:  # 多维张量，取第一个元素
                img_idx = img_idx.flatten()[0].item()
        img_idx = int(img_idx)
        
        # Calculate SSIM and save images
        ssim_val = self.ssim_metric(img_pred, img_gt, batch, img_idx, len(self.imgs))
        
        # Store metrics
        self.mse.append(mse)
        self.psnr.append(psnr)
        self.ssim.append(ssim_val)
        self.imgs.append(img_pred)
        self.img_names.append(f"view{img_idx:03d}")
        
        # Print current metrics
        print(f"Image {img_idx:03d}: MSE={mse:.6f}, PSNR={psnr:.2f}, SSIM={ssim_val:.4f}")
        
        return {
            'mse': mse,
            'psnr': psnr,
            'ssim': ssim_val
        }

    def summarize(self):
        """
        Summarize evaluation results and save to file
        """
        if len(self.mse) == 0:
            print("No evaluation results to summarize")
            return {}
        
        # Calculate mean metrics
        mean_mse = np.mean(self.mse)
        mean_psnr = np.mean(self.psnr)
        mean_ssim = np.mean(self.ssim)
        
        # Calculate std metrics
        std_mse = np.std(self.mse)
        std_psnr = np.std(self.psnr)
        std_ssim = np.std(self.ssim)
        
        # Print summary
        print("\n" + "="*50)
        print("EVALUATION SUMMARY")
        print("="*50)
        print(f"Number of images: {len(self.mse)}")
        print(f"MSE:  {mean_mse:.6f} ± {std_mse:.6f}")
        print(f"PSNR: {mean_psnr:.2f} ± {std_psnr:.2f} dB")
        print(f"SSIM: {mean_ssim:.4f} ± {std_ssim:.4f}")
        print("="*50)
        
        # Save detailed results to JSON
        results = {
            'summary': {
                'mean_mse': float(mean_mse),
                'mean_psnr': float(mean_psnr),
                'mean_ssim': float(mean_ssim),
                'std_mse': float(std_mse),
                'std_psnr': float(std_psnr),
                'std_ssim': float(std_ssim),
                'num_images': len(self.mse)
            },
            'per_image': []
        }
        
        for i in range(len(self.mse)):
            results['per_image'].append({
                'image_name': self.img_names[i],
                'mse': float(self.mse[i]),
                'psnr': float(self.psnr[i]),
                'ssim': float(self.ssim[i])
            })
        
        # Save to file
        result_file = os.path.join(cfg.result_dir, "evaluation_results.json")
        os.makedirs(cfg.result_dir, exist_ok=True)
        with open(result_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Detailed results saved to: {result_file}")
        
        return results['summary']
    
    def reset(self):
        """Reset evaluation metrics"""
        self.mse = []
        self.psnr = []
        self.ssim = []
        self.imgs = []
        self.img_names = []
import os
import cv2

img_folder = r'data\result\nerf_replication\lego\nerf\default\images'
output_video = r'data\result\lego_result.mp4'

# 只筛选出符合命名规则的图片
img_files = [f for f in os.listdir(img_folder) if f.startswith('view') and f.endswith('_pred.png')]
img_files.sort()  # 字符串排序即可

# 读取第一张图片确定尺寸
first_img = cv2.imread(os.path.join(img_folder, img_files[0]))
height, width, layers = first_img.shape

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = 24
video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

for img_file in img_files:
    img_path = os.path.join(img_folder, img_file)
    frame = cv2.imread(img_path)
    video.write(frame)

video.release()
print(f'视频已保存到: {output_video}')
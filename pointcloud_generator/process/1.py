import open3d as o3d
import numpy as np  # 引入 numpy 进行加速
import glob
import os
import time

# ================= 配置区域 =================
INPUT_DIR = "/home/lpn/pcd_verify_safety"
OUTPUT_FILE = "/home/lpn/final_optimized_map.pcd"
VOXEL_SIZE = 0.05  # 5cm 降采样 (优化点云密度，防止文件过大)
# ===========================================

def optimized_merge():
    # 1. 扫描文件
    if not os.path.exists(INPUT_DIR):
        print(f"[Error] 找不到文件！请检查路径: {INPUT_DIR}")
        return

    # 按修改时间排序
    pcd_files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.pcd")), 
                       key=lambda x: os.path.getmtime(x))
    
    if not pcd_files:
        print("[Error] 文件夹是空的！")
        return

    print(f"[Info] 发现 {len(pcd_files)} 个子地图，准备进行鲁棒拼接 (极速版)...")
    
    # 2. 极速加载 (使用列表存储数据，而不是 +=)
    all_points = []
    all_colors = []
    
    start_time = time.time()
    
    for i, f in enumerate(pcd_files):
        try:
            # 读取
            curr_cloud = o3d.io.read_point_cloud(f)
            if curr_cloud.is_empty():
                continue
            
            # --- 优化点：只取数据，不进行对象合并 ---
            # 将点云数据转为 numpy 数组暂存
            all_points.append(np.asarray(curr_cloud.points))
            all_colors.append(np.asarray(curr_cloud.colors))
            
            # --- 保持原本的日志风格 ---
            if i == 0:
                print(" -> [First] 初始帧已载入")
            
            # 打印进度 (每 10 帧刷新一次，避免刷屏太快看不到)
            if i % 10 == 0 or i == len(pcd_files) - 1:
                print(f"[Process] 已加载 {i+1}/{len(pcd_files)} 帧...", end='\r')
            
        except Exception as e:
            print(f"\n[Warn] 文件 {f} 读取失败: {e}")

    load_time = time.time() - start_time
    print(f"\n[Info] 数据加载完毕，耗时 {load_time:.2f}s。正在执行矩阵堆叠...")

    # 3. 矩阵合并 (瞬间完成)
    if not all_points:
        print("[Error] 没有有效数据")
        return

    # 使用 NumPy 一次性合并内存
    merged_points = np.vstack(all_points)
    merged_colors = np.vstack(all_colors) if all_colors else None
    
    # 4. 构建全图对象
    global_cloud = o3d.geometry.PointCloud()
    global_cloud.points = o3d.utility.Vector3dVector(merged_points)
    if merged_colors is not None:
        global_cloud.colors = o3d.utility.Vector3dVector(merged_colors)

    print(f"[Info] 全图构建完成 (共 {len(merged_points)} 点)，正在降采样优化...")

    # 5. 降采样优化 (这一步能把重叠变厚的地方修整齐)
    global_cloud = global_cloud.voxel_down_sample(voxel_size=VOXEL_SIZE)

    # 6. 保存
    print(f"[Info] 拼接完成，正在保存至 {OUTPUT_FILE} ...")
    o3d.io.write_point_cloud(OUTPUT_FILE, global_cloud)
    print(f"[Success] 保存成功！文件大小优化完毕。")

if __name__ == "__main__":
    optimized_merge()
import open3d as o3d
import glob
import os
import numpy as np

# ==== 配置 ====
INPUT_DIR = "/home/lpn/pcd_verify_safety"  # 你的数据路径
OUTPUT_FILE = os.path.join(INPUT_DIR, "Global_Map_Merged.ply")
VOXEL_SIZE = 0.05  # 5cm 的体素下采样（设为 0 则不压缩）

def main():
    # 1. 获取所有 pcd 文件
    pcd_files = glob.glob(os.path.join(INPUT_DIR, "*submap*.pcd"))
    if not pcd_files:
        print(f"在 {INPUT_DIR} 没找到带 submap 的 pcd 文件！")
        return

    pcd_files.sort()
    print(f"找到 {len(pcd_files)} 个子地图，开始合并...")

    global_cloud = o3d.geometry.PointCloud()

    # 2. 循环读取并累加
    for i, f in enumerate(pcd_files):
        try:
            # 读取
            pcd = o3d.io.read_point_cloud(f)
            
            if pcd.is_empty():
                continue
                
            # 【关键】因为你的C++代码已经转到世界系了，这里直接加
            global_cloud += pcd
            
            # 打印进度
            if i % 10 == 0:
                print(f"已合并 {i+1}/{len(pcd_files)} 帧...")
                
        except Exception as e:
            print(f"跳过损坏文件 {f}: {e}")

    print(f"合并完成！原始点数: {len(global_cloud.points)}")

    # 3. (可选) 下采样去重
    # 因为子地图之间有重叠，如果不下采样，重叠区域会很厚，文件也会巨大
    if VOXEL_SIZE > 0:
        print(f"正在进行体素滤波 (Grid={VOXEL_SIZE}m)...")
        global_cloud = global_cloud.voxel_down_sample(VOXEL_SIZE)
        print(f"滤波后点数: {len(global_cloud.points)}")

    # 4. 保存为 PLY (解决 CloudCompare 打不开的问题)
    print(f"正在保存至 {OUTPUT_FILE} ...")
    o3d.io.write_point_cloud(OUTPUT_FILE, global_cloud, write_ascii=True)
    print("完成！")

if __name__ == "__main__":
    main()
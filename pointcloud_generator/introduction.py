./point_cloud_gen /home/lpn/1.mcap   --output /home/lpn/pcd_verify_safety   --config /home/lpn/vk_pointcloud_lpn/pointcloud_generator/json/config_submap.json   --pose-file /home/lpn/poses.txt   --device-version 180-P   --store-clouds   --manual-offset 0.0

make point_cloud_gen -j$(nproc)

./trajectory_optimizer /home/lpn/2.mcap /home/lpn/vk_pointcloud_lpn/pointcloud_generator/json/saved_calib.json /home/lpn/poses.txt
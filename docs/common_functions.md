1. read_binary_pcd_xyz
read .bin pointcloud file
build_gicp_odometry.py: read_binary_pcd_xyz

2. downsample
a wrapper for pygicp.downsample() to remove some points in a pointcloud
build_gicp_odometry.py: downsample

3. 
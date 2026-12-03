
"""Project synchronized LiDAR points onto RGB camera images."""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


camera_dir = Path("outputs/camera_debug")
lidar_dir = Path("outputs/lidar_debug")
output_dir = Path("outputs/projection_debug")

output_dir.mkdir(parents=True, exist_ok=True)

# Identify synchronized frames
camera_frames = {
    p.stem.split("_")[-1]
    for p in camera_dir.glob("camera_*.png")
}

lidar_frames = {
    p.stem.split("_")[-1]
    for p in lidar_dir.glob("lidar_*.npz")
}

common = sorted(camera_frames & lidar_frames)

if not common:
    raise RuntimeError("No synchronized frames found")

# Select a synchronized scan
index = int(sys.argv[1]) if len(sys.argv) > 1 else 8
frame = common[index]

# Load RGB image
rgb = np.array(
    Image.open(camera_dir / f"camera_{frame}.png").convert("RGB")
)

# Load camera calibration and transform
with np.load(camera_dir / f"camera_{frame}.npz") as data:
    T_camera = data["transform"]

    # Get image dimensions directly from RGB image
    height, width = rgb.shape[:2]

    # Use saved FOV if available
    fov = float(data["fov"]) if "fov" in data.files else 90.0

# Load LiDAR points and transform
with np.load(lidar_dir / f"lidar_{frame}.npz") as data:
    points = data["points"]
    T_lidar = data["transform"]

# Camera intrinsic matrix
focal = width / (2 * np.tan(np.radians(fov / 2)))

K = np.array([
    [focal, 0, width / 2],
    [0, focal, height / 2],
    [0, 0, 1]
])

# Convert LiDAR points to homogeneous coordinates
xyz = points[:, :3]

homogeneous = np.column_stack(
    (xyz, np.ones(len(xyz)))
)

# LiDAR coordinates -> CARLA world coordinates
world_points = (
    T_lidar @ homogeneous.T
).T

# World coordinates -> camera coordinates
camera_points = (
    np.linalg.inv(T_camera) @ world_points.T
).T

# Convert CARLA axes to standard camera axes
camera_xyz = np.column_stack((
    camera_points[:, 1],
    -camera_points[:, 2],
    camera_points[:, 0]
))

# Keep only points in front of camera
front = camera_xyz[:, 2] > 0.1

camera_xyz = camera_xyz[front]

depth = camera_xyz[:, 2]

# Project 3D points onto the image plane
pixels = (K @ camera_xyz.T).T

u = pixels[:, 0] / pixels[:, 2]
v = pixels[:, 1] / pixels[:, 2]

# Keep points inside image boundaries
valid = (
    (u >= 0) &
    (u < width) &
    (v >= 0) &
    (v < height)
)

u = u[valid]
v = v[valid]
depth = depth[valid]

# Draw distant points first
order = np.argsort(depth)[::-1]

u = u[order]
v = v[order]
depth = depth[order]

print("Synchronized frame:", frame)
print("Camera resolution:", width, "x", height)
print("Horizontal FOV:", fov)
print("Total LiDAR points:", len(points))
print("Projected points:", len(u))
print("Camera intrinsic matrix:\n", K)

# Display original and projected image
fig, axes = plt.subplots(2, 1, figsize=(14, 11))

axes[0].imshow(rgb)
axes[0].set_title("Original RGB Camera Image")
axes[0].axis("off")

axes[1].imshow(rgb)

scatter = axes[1].scatter(
    u,
    v,
    c=depth,
    cmap="turbo",
    s=2,
    alpha=0.75,
    vmin=0,
    vmax=60
)

axes[1].set_title(
    f"LiDAR Projection - Frame {frame}"
)

axes[1].set_xlim(0, width)
axes[1].set_ylim(height, 0)
axes[1].axis("off")

fig.colorbar(
    scatter,
    ax=axes[1],
    label="Forward depth (m)"
)

plt.tight_layout()

filename = output_dir / f"projection_{frame}.png"

plt.savefig(filename, dpi=150)

print("Saved:", filename)

plt.show()

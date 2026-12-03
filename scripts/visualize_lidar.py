
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

files = sorted(
    Path("outputs/lidar_debug").glob("*.npz")
)

scan_indices = [5, 10, 15, 20]

fig, axes = plt.subplots(
    2, 2, figsize=(12, 12)
)

for ax, index in zip(axes.flat, scan_indices):

    if index >= len(files):
        ax.set_visible(False)
        continue

    data = np.load(files[index])
    points = data["points"]

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    # Estimate road surface height
    road_mask = (
        (x > 7) &
        (x < 20) &
        (np.abs(y) < 1.5)
    )

    if not np.any(road_mask):
        print("No ground estimate:", files[index].name)
        continue

    ground_z = np.median(z[road_mask])
    height = z - ground_z

    # Retain potential cone points
    mask = (
        (x > 2) &
        (x < 40) &
        (np.abs(y) < 6) &
        (height > 0.05) &
        (height < 0.90)
    )

    ax.scatter(
        y[mask],
        x[mask],
        c=height[mask],
        cmap="plasma",
        s=12,
        vmin=0,
        vmax=0.9
    )

    ax.scatter(
        0, 0,
        marker="^",
        color="blue",
        s=100,
        label="Ego vehicle"
    )

    ax.set_title(f"Scan {index}")
    ax.set_xlim(-6, 6)
    ax.set_ylim(0, 40)
    ax.set_xlabel("Lateral distance (m)")
    ax.set_ylabel("Forward distance (m)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()

    print(
        f"Scan {index}: "
        f"Ground Z = {ground_z:.2f} m, "
        f"Candidate points = {np.sum(mask)}"
    )

plt.tight_layout()
plt.show()

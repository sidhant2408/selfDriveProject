
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

folder = Path("outputs/lidar_debug")

# Load known cone positions (evaluation only)
with (folder / "cone_registry.json").open() as f:
    registry = json.load(f)

cones = []

for record in registry:
    if not record["visual"]:
        continue

    pos = (
        record.get("actual_carla")
        or record["requested_carla"]
    )

    cones.append({
        "id": record["cone_id"],
        "x": pos["x"],
        "y": pos["y"],
        "z": pos["z"]
    })

files = sorted(folder.glob("lidar_*.npz"))

if not files:
    raise RuntimeError("No LiDAR scans found")

results = []
best_score = -1
best_scan = None

print("\nLiDAR cone return validation")
print("-" * 70)

for index, file in enumerate(files):

    with np.load(file) as data:
        points = data["points"]
        T = data["transform"]

    # Convert LiDAR points into CARLA world frame
    world_points = (
        points[:, :3] @ T[:3, :3].T
        + T[:3, 3]
    )

    counts = []
    masks = []
    distances = []

    for cone in cones:

        # Horizontal distance from cone center
        distance = np.hypot(
            world_points[:, 0] - cone["x"],
            world_points[:, 1] - cone["y"]
        )

        height = world_points[:, 2] - cone["z"]

        # Evaluation region around the cone
        mask = (
            (distance < 0.30)
            & (height > 0.04)
            & (height < 1.0)
        )

        counts.append(int(np.sum(mask)))
        masks.append(mask)

        sensor_distance = np.hypot(
            T[0, 3] - cone["x"],
            T[1, 3] - cone["y"]
        )

        distances.append(sensor_distance)

    results.append(counts)

    count_text = "  ".join(
        f"{cone['id']}={count}"
        for cone, count in zip(cones, counts)
    )

    print(
        f"Scan {index:02d} | "
        f"Range={np.mean(distances):5.1f} m | "
        f"{count_text}"
    )

    score = sum(counts)

    if score > best_score:
        best_score = score
        best_scan = (
            index,
            world_points,
            masks
        )

results = np.array(results)

print("\nMaximum candidate returns per cone:")

for i, cone in enumerate(cones):
    print(
        cone["id"],
        ":", results[:, i].max()
    )

# Plot scan with most candidate returns
index, world_points, masks = best_scan

fig, ax = plt.subplots(figsize=(10, 9))

for cone, mask in zip(cones, masks):

    cx = cone["x"]
    cy = cone["y"]

    nearby = np.hypot(
        world_points[:, 0] - cx,
        world_points[:, 1] - cy
    ) < 0.5

    # Nearby raw LiDAR points
    ax.scatter(
        world_points[nearby, 1],
        world_points[nearby, 0],
        c="gray",
        s=5,
        alpha=0.25
    )

    # Potential cone returns
    ax.scatter(
        world_points[mask, 1],
        world_points[mask, 0],
        c="blue",
        s=25
    )

    # Known cone center
    ax.scatter(
        cy, cx,
        c="red",
        marker="x",
        s=100
    )

    circle = plt.Circle(
        (cy, cx),
        0.30,
        fill=False,
        linestyle="--",
        color="orange"
    )

    ax.add_patch(circle)

    ax.text(
        cy,
        cx + 0.4,
        f"{cone['id']}: {np.sum(mask)}",
        ha="center"
    )

ax.set_xlim(
    min(c["y"] for c in cones) - 1,
    max(c["y"] for c in cones) + 1
)

ax.set_ylim(
    min(c["x"] for c in cones) - 1,
    max(c["x"] for c in cones) + 1
)

ax.set_xlabel("CARLA world Y (m)")
ax.set_ylabel("CARLA world X (m)")
ax.set_title(f"LiDAR Cone Validation - Scan {index}")
ax.set_aspect("equal")
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(folder / "cone_validation.png", dpi=200)
plt.show()

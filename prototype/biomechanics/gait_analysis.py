
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

MOTION_FILE = (
    Path.home()
    / "Documents"
    / "OpenSim"
    / "4.6"
    / "Models"
    / "Gait2392_Simbody"
    / "Tutorial1"
    / "normal.mot"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD OPENSIM MOTION DATA
# --------------------------------------------------

if not MOTION_FILE.exists():
    raise FileNotFoundError(
        f"OpenSim motion file not found:\n{MOTION_FILE}"
    )

with MOTION_FILE.open("r") as file:
    lines = file.readlines()

header_end = next(
    (
        i for i, line in enumerate(lines)
        if line.strip().lower() == "endheader"
    ),
    None
)

if header_end is None:
    raise ValueError("Invalid .mot file: endheader not found.")

df = pd.read_csv(
    MOTION_FILE,
    sep=r"\s+",
    skiprows=header_end + 1
)

if "time" not in df.columns:
    raise ValueError("Motion file has no time column.")

print("\nGAIT GUARD AI — BIOMECHANICS ANALYSIS")
print("=" * 45)
print(f"Source: {MOTION_FILE.name}")
print(f"Frames: {len(df)}")
print(f"Duration: {df['time'].iloc[-1] - df['time'].iloc[0]:.3f} seconds")


# --------------------------------------------------
# SELECT LOWER-LIMB COORDINATES
# --------------------------------------------------

joints = [
    "hip_flexion_r",
    "knee_angle_r",
    "ankle_angle_r"
]

available = [joint for joint in joints if joint in df.columns]

if not available:
    print("\nAvailable coordinates:")
    print(df.columns.tolist())
    raise ValueError("Expected right-side joint coordinates missing.")

print("\nSelected coordinates:")
for joint in available:
    print(f" - {joint}")


# --------------------------------------------------
# EXPORT JOINT-ANGLE DATA
# --------------------------------------------------

joint_data = df[["time"] + available].copy()

csv_path = OUTPUT_DIR / "normal_gait_joint_angles.csv"
joint_data.to_csv(csv_path, index=False)

print("\nGAIT KINEMATICS SUMMARY")
print("-" * 40)

for joint in available:
    minimum = df[joint].min()
    maximum = df[joint].max()
    rom = maximum - minimum

    print(f"\n{joint}")
    print(f"  Minimum angle: {minimum:.2f} degrees")
    print(f"  Maximum angle: {maximum:.2f} degrees")
    print(f"  Range of motion: {rom:.2f} degrees")


# --------------------------------------------------
# PLOT GAIT KINEMATICS
# --------------------------------------------------

fig, axes = plt.subplots(
    len(available),
    1,
    figsize=(11, 8),
    sharex=True
)

if len(available) == 1:
    axes = [axes]

for ax, joint in zip(axes, available):
    ax.plot(
        df["time"],
        df[joint],
        linewidth=1.8
    )

    ax.set_title(joint.replace("_", " ").title())
    ax.set_ylabel("Angle (degrees)")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    "Gait Guard AI — Normal Gait Kinematics",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

plot_path = OUTPUT_DIR / "normal_gait_kinematics.png"

plt.savefig(
    plot_path,
    dpi=200,
    bbox_inches="tight"
)

print("\nOUTPUT FILES")
print(f"Plot: {plot_path}")
print(f"Data: {csv_path}")

plt.show()

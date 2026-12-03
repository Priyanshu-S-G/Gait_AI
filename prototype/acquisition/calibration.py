"""
Gait Guard AI — IMU Sensor Calibration Utility
Computes stationary zero-g accelerometer biases and stationary gyroscope drift
offsets from recorded resting windows.
"""

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd


class IMUCalibrator:
    """
    Computes and stores static calibration offsets for MPU6050:
    - Accelerometer biases (ax_offset, ay_offset, az_offset) in milli-g.
    - Gyroscope zero-rate offsets (gx_offset, gy_offset, gz_offset) in deg/s.
    
    Expected resting condition:
    Device stationary on a flat horizontal surface with Z-axis pointing up (experiencing 1g = +1000 mg)
    or aligned to user mounting preference.
    """

    def __init__(self):
        # Offsets in physical units
        self.accel_bias_mg = np.array([0.0, 0.0, 0.0])  # [ax, ay, az]
        self.gyro_bias_dps = np.array([0.0, 0.0, 0.0])  # [gx, gy, gz]
        self.is_calibrated = False

    def compute_from_dataframe(
        self,
        df: pd.DataFrame,
        target_gravity_axis: str = 'az',
        target_gravity_mg: float = 1000.0
    ) -> dict:
        """
        Computes mean stationary offsets from a resting calibration dataframe.
        - Resting target on non-gravity axes: 0 mg.
        - Resting target on gravity axis: target_gravity_mg (typically +1000 mg on Z).
        - Resting target for all gyroscope axes: 0 deg/s.
        """
        ax = df['ax_mg'].to_numpy()
        ay = df['ay_mg'].to_numpy()
        az = df['az_mg'].to_numpy()

        gx = df['gx_dps'].to_numpy()
        gy = df['gy_dps'].to_numpy()
        gz = df['gz_dps'].to_numpy()

        mean_ax = float(np.mean(ax))
        mean_ay = float(np.mean(ay))
        mean_az = float(np.mean(az))

        mean_gx = float(np.mean(gx))
        mean_gy = float(np.mean(gy))
        mean_gz = float(np.mean(gz))

        # Assign biases
        bias_x = mean_ax - (target_gravity_mg if target_gravity_axis == 'ax' else 0.0)
        bias_y = mean_ay - (target_gravity_mg if target_gravity_axis == 'ay' else 0.0)
        bias_z = mean_az - (target_gravity_mg if target_gravity_axis == 'az' else 0.0)

        self.accel_bias_mg = np.array([bias_x, bias_y, bias_z])
        self.gyro_bias_dps = np.array([mean_gx, mean_gy, mean_gz])
        self.is_calibrated = True

        return {
            "accel_bias_mg": {
                "ax": round(bias_x, 2),
                "ay": round(bias_y, 2),
                "az": round(bias_z, 2)
            },
            "gyro_bias_dps": {
                "gx": round(mean_gx, 3),
                "gy": round(mean_gy, 3),
                "gz": round(mean_gz, 3)
            },
            "noise_std_mg": {
                "ax": round(float(np.std(ax)), 2),
                "ay": round(float(np.std(ay)), 2),
                "az": round(float(np.std(az)), 2)
            },
            "noise_std_dps": {
                "gx": round(float(np.std(gx)), 3),
                "gy": round(float(np.std(gy)), 3),
                "gz": round(float(np.std(gz)), 3)
            }
        }

    def apply_calibration(
        self,
        ax_mg: float, ay_mg: float, az_mg: float,
        gx_dps: float, gy_dps: float, gz_dps: float
    ) -> Tuple[float, float, float, float, float, float]:
        """Subtracts static biases from input readings."""
        if not self.is_calibrated:
            return ax_mg, ay_mg, az_mg, gx_dps, gy_dps, gz_dps

        cal_ax = ax_mg - self.accel_bias_mg[0]
        cal_ay = ay_mg - self.accel_bias_mg[1]
        cal_az = az_mg - self.accel_bias_mg[2]

        cal_gx = gx_dps - self.gyro_bias_dps[0]
        cal_gy = gy_dps - self.gyro_bias_dps[1]
        cal_gz = gz_dps - self.gyro_bias_dps[2]

        return cal_ax, cal_ay, cal_az, cal_gx, cal_gy, cal_gz

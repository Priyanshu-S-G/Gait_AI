"""
Gait Guard AI — Acquisition Subsystem
Module initialization for hardware serial acquisition, parsing, calibration, and session recording.
"""

from .serial_client import (
    SerialAcquisitionClient,
    GGTelemetryFrame,
    parse_gg_frame,
    calculate_checksum,
    find_available_ports,
)
from .calibration import IMUCalibrator
from .session_recorder import SessionRecorder, CSV_HEADER

__all__ = [
    "SerialAcquisitionClient",
    "GGTelemetryFrame",
    "parse_gg_frame",
    "calculate_checksum",
    "find_available_ports",
    "IMUCalibrator",
    "SessionRecorder",
    "CSV_HEADER",
]

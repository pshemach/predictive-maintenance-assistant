"""Column definitions and the feature step shared by training and inference."""

import math

import pandas as pd

TARGET = "machine_failure"

RAW_FEATURES = [
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]

# Source column -> name used in this project.
RENAME = {
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": TARGET,
}

# Never used as inputs: identifiers, and failure types that determine the label.
EXCLUDED = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]

PRODUCT_TYPES = ["L", "M", "H"]


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the raw inputs plus three physical quantities derived from them."""
    out = frame[RAW_FEATURES].copy()
    out["temperature_difference_k"] = out["process_temperature_k"] - out["air_temperature_k"]
    out["power_w"] = out["torque_nm"] * out["rotational_speed_rpm"] * 2 * math.pi / 60
    out["wear_torque"] = out["tool_wear_min"] * out["torque_nm"]
    return out

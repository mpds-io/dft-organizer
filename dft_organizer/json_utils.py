"""Prepare report values for strict JSON encoders."""

import math

import numpy as np


def json_safe(value):
    """Replace non-finite floats with None: strict JSON parsers reject NaN
    and Infinity literals, so the report holds null instead."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.floating):
        value = float(value)
    elif isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value

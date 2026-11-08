"""Host-only potential-table construction and atomic HDF5 publication."""

import hashlib
import json
import math
import os
from pathlib import Path

import h5py
import numpy as np


def derivative(values, axis, dimension, order):
    result = np.zeros_like(values)
    width = min(7, len(axis))
    for index, coordinate in enumerate(axis):
        first = max(0, min(index - width // 2, len(axis) - width))
        selected = np.arange(first, first + width)
        scale = max(abs(axis[selected] - coordinate))
        nodes = (axis[selected] - coordinate) / scale
        matrix = np.array([nodes**power for power in range(width)])
        target = np.zeros(width)
        target[order] = math.factorial(order)
        weights = np.linalg.solve(matrix, target) / scale**order
        if dimension == 0:
            result[index, :] = weights @ values[selected, :]
        else:
            result[:, index] = values[:, selected] @ weights
    return result


def finish_jets(x, y, potential, electrons):
    potential[:, :, 2, 1] = derivative(potential[:, :, 2, 0], y, 1, 1)
    potential[:, :, 1, 2] = derivative(potential[:, :, 0, 2], x, 0, 1)
    potential[:, :, 2, 2] = 0.5 * (
        derivative(potential[:, :, 2, 0], y, 1, 2)
        + derivative(potential[:, :, 0, 2], x, 0, 2)
    )
    electrons[:, :, 3] = 0.5 * (
        derivative(electrons[:, :, 2], y, 1, 1)
        + derivative(electrons[:, :, 1], x, 0, 1)
    )


def publish_table(path, metadata, x, y, potential, electrons, valid, reasons):
    path = Path(path)
    if path.exists():
        raise ValueError("EOS output exists; choose a versioned filename")
    temporary = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with h5py.File(temporary, "x") as output:
            encoded = json.dumps(
                metadata, sort_keys=True, separators=(",", ":")
            ).encode()
            output.create_dataset(
                "metadata",
                data=np.frombuffer(encoded, dtype=np.uint8),
                track_times=False,
            )
            fields = dict(
                logrho=x,
                logT=y,
                potential_jets=potential.reshape(len(x), len(y), 9),
                electron_jets=electrons,
                valid=np.asarray(valid, dtype=np.uint8),
                mask_reason_flags=np.asarray(reasons, dtype="<u2"),
            )
            for name, array in fields.items():
                output.create_dataset(name, data=array, track_times=False)
            output.flush()
        os.link(temporary, path)
        temporary.unlink()
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return hashlib.sha256(path.read_bytes()).hexdigest()

"""Read the pose-3d CSV that Anipose writes."""

from pathlib import Path

import numpy as np
import pandas as pd

# Anipose writes these six columns for every keypoint, in this order, from version 0.1.0 on.
_KEYPOINT_SUFFIXES = ("x", "y", "z", "error", "ncams", "score")
_TRANSFORM_MATRIX_COLUMNS = [f"M_{row}{column}" for row in range(3) for column in range(3)]
_TRANSFORM_CENTER_COLUMNS = [f"center_{axis}" for axis in range(3)]


def _read_pose_3d(file_path: Path) -> dict:
    """Return the keypoints, frame indices, positions, scores and frame transform of a pose-3d CSV.

    The CSV has one row per frame and, for each keypoint, the columns ``<keypoint>_x``, ``_y``, ``_z``, ``_error``,
    ``_ncams`` and ``_score``, then the frame transform ``M_00`` to ``M_22`` and ``center_0`` to ``center_2`` (from
    Anipose 0.5.3 on), then the frame index ``fnum``. The transform columns are matched by their exact names, since
    a keypoint can itself be called ``pad(center)``. Anipose writes each point as ``X @ M.T - center``, where ``X``
    is the point in the world frame of the calibration, so ``transform`` is ``None`` for the older files that do not
    record it.
    """
    # Round-trip parsing reads each value as the float Anipose wrote, whatever the pandas version
    table = pd.read_csv(file_path, float_precision="round_trip")
    columns = set(table.columns)
    keypoint_names = []
    for column in table.columns:
        keypoint_name, _, suffix = column.rpartition("_")
        if suffix == "x" and all(f"{keypoint_name}_{other}" in columns for other in _KEYPOINT_SUFFIXES):
            keypoint_names.append(keypoint_name)
    if not keypoint_names or "fnum" not in columns:
        raise ValueError(
            f"'{file_path}' is not an Anipose pose-3d CSV: expected the columns '<keypoint>_x', '_y', '_z', "
            "'_error', '_ncams' and '_score' for every keypoint, and an 'fnum' column."
        )

    positions = np.stack(
        [table[[f"{name}_{axis}" for axis in "xyz"]].to_numpy(dtype="float64") for name in keypoint_names], axis=1
    )
    scores = table[[f"{name}_score" for name in keypoint_names]].to_numpy(dtype="float64")

    transform = None
    if columns.issuperset(_TRANSFORM_MATRIX_COLUMNS + _TRANSFORM_CENTER_COLUMNS):
        # The same value is written in every row.
        matrix = table[_TRANSFORM_MATRIX_COLUMNS].iloc[0].to_numpy(dtype="float64").reshape(3, 3)
        center = table[_TRANSFORM_CENTER_COLUMNS].iloc[0].to_numpy(dtype="float64")
        transform = (matrix, center)

    return dict(
        keypoint_names=keypoint_names,
        frame_indices=table["fnum"].to_numpy(dtype="int64"),
        positions=positions,  # (n_frames, n_keypoints, 3)
        scores=scores,  # (n_frames, n_keypoints)
        transform=transform,
    )

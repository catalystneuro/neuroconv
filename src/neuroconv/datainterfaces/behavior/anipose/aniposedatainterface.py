import warnings
from pathlib import Path

import numpy as np
from pydantic import FilePath, validate_call

from ..basemulticameraposeestimationinterface import (
    BaseMultiCameraPoseEstimationInterface,
)
from ....utils import DeepDict, to_camel_case, to_snake_case


class AniposeInterface(BaseMultiCameraPoseEstimationInterface):
    """
    Data interface for the 3D pose that Anipose triangulates from several calibrated cameras.

    Anipose writes one pose-3d CSV per recording. Each keypoint is written as a 3D ``PoseEstimationSeries`` of
    an ``ndx_pose.MultiCameraPoseEstimation``, with its ``_score`` column as the confidence. The ``_error`` and
    ``_ncams`` columns have no field in ``ndx-pose`` and are not written. When the ``calibration.toml`` is given,
    each of its cameras is written as an ``ndx_pose.CalibratedCamera``, linked from the container through an
    empty per-camera ``PoseEstimation``.
    """

    display_name = "Anipose"
    keywords = BaseMultiCameraPoseEstimationInterface.keywords + ("Anipose", "3D pose estimation", "triangulation")
    associated_suffixes = (".csv", ".toml")
    info = "Interface for the 3D pose that Anipose triangulates (pose-3d CSV and calibration.toml)."

    @validate_call
    def __init__(
        self,
        file_path: FilePath,
        *,
        calibration_file_path: FilePath | None = None,
        sampling_rate: float | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """
        Interface for an Anipose pose-3d CSV and, optionally, its ``calibration.toml``.

        Parameters
        ----------
        file_path : FilePath
            Path to a CSV in ``pose-3d`` (written by ``anipose triangulate``) or ``pose-3d-filtered`` (written by
            ``anipose filter-3d``), one per recording.
        calibration_file_path : FilePath, optional
            Path to the ``calibration.toml`` the recording was triangulated with. Each of its cameras is written as
            an ``ndx_pose.CalibratedCamera``. Without it, no cameras are written.
        sampling_rate : float, optional
            The frame rate of the videos, in Hz. The CSV records frame indices (``fnum``) and no times, so each
            time is ``fnum / sampling_rate``. Without it, set the times with
            ``interface.temporal_alignment[interface.metadata_key].set_times(times)`` before writing.
        metadata_key : str, optional
            The key of this interface's entries in ``metadata["Pose"]["Skeletons"]`` and
            ``metadata["Pose"]["MultiCameraPoseEstimations"]``, and its temporal alignment key. Defaults to
            ``"anipose"``.
        verbose : bool, default: False
            Controls verbosity of the conversion process.
        """
        import ndx_pose  # noqa: F401

        from ._anipose_reader import _read_calibration, _read_pose_3d

        self.metadata_key = metadata_key or "anipose"
        self._sampling_rate = sampling_rate

        pose_3d = _read_pose_3d(Path(file_path))
        self._keypoint_names = pose_3d["keypoint_names"]
        self._frame_indices = pose_3d["frame_indices"]
        self._positions = pose_3d["positions"]
        self._scores = pose_3d["scores"]
        self._transform = pose_3d["transform"]
        self._cameras = _read_calibration(Path(calibration_file_path)) if calibration_file_path is not None else {}

        if sampling_rate is None:
            warnings.warn(
                "No timing information is available for this Anipose output: the pose-3d CSV records frame "
                "indices and no times. Pass 'sampling_rate', or call "
                "'interface.temporal_alignment[interface.metadata_key].set_times(times)' with one time per row "
                "before writing.",
                UserWarning,
                stacklevel=4,  # __init__, two validate_call frames, caller
            )

        super().__init__(
            file_path=file_path,
            calibration_file_path=calibration_file_path,
            sampling_rate=sampling_rate,
            metadata_key=self.metadata_key,
            verbose=verbose,
        )

    def _get_original_timestamps(self) -> np.ndarray:
        if self._sampling_rate is None:
            raise ValueError(
                "No timing information is available for this Anipose output. The pose-3d CSV records frame "
                "indices and no times. Pass 'sampling_rate' to AniposeInterface, or call "
                "'interface.temporal_alignment[interface.metadata_key].set_times(times)' with one time per row."
            )
        # From `fnum` and not the row number, since a CSV trimmed by its user keeps the frame indices of its rows.
        return self._frame_indices / self._sampling_rate

    def _get_keypoint_names(self) -> list[str]:
        return list(self._keypoint_names)

    def _get_keypoint_data(self) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
        return {
            keypoint_name: (self._positions[:, keypoint_index, :], self._scores[:, keypoint_index])
            for keypoint_index, keypoint_name in enumerate(self._keypoint_names)
        }

    def _get_cameras(self) -> dict[str, dict]:
        return self._cameras

    def _get_reference_frame(self) -> str | None:
        """The frame of the points, from the transform the CSV records, or ``None`` for files without it."""
        if self._transform is None:
            return None
        matrix, center = self._transform
        if np.array_equal(matrix, np.eye(3)) and not center.any():
            return "The world frame of the camera calibration that Anipose triangulated with."
        return (
            "The world frame of the camera calibration that Anipose triangulated with, transformed by the axes set "
            f"in the Anipose config: each point is X @ M.T - center, where X is the point in the calibration frame, "
            f"M = {matrix.tolist()} and center = {center.tolist()}."
        )

    def get_metadata(self) -> DeepDict:
        """Build the pose registries, with the frame transform in each series' ``reference_frame``."""
        metadata = super().get_metadata()
        metadata_key = self.metadata_key
        container_name = "PoseEstimationAnipose"

        metadata["Pose"]["Skeletons"][metadata_key]["name"] = f"Skeleton{container_name}"

        reference_frame = self._get_reference_frame()
        series_metadata = {}
        for keypoint_name in self._keypoint_names:
            series_metadata[keypoint_name] = dict(
                name=f"PoseEstimationSeries{to_camel_case(to_snake_case(keypoint_name))}",
                confidence_definition=(
                    "The lowest 2D detection score among the cameras the point was triangulated from."
                ),
            )
            if reference_frame is not None:
                series_metadata[keypoint_name]["reference_frame"] = reference_frame

        metadata["Pose"]["MultiCameraPoseEstimations"][metadata_key].update(
            name=container_name,
            source_software="Anipose",
            PoseEstimationSeries=series_metadata,
        )
        return metadata

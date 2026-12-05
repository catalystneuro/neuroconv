from abc import abstractmethod

from pynwb.file import NWBFile

from ._pose_metadata_template import _get_skeleton_template_entry
from .baseposeestimationinterface import BasePoseEstimationInterface
from ...tools.nwb_helpers._metadata_and_file_helpers import (
    _get_device_model_template_entry,
    _get_device_template_entry,
)
from ...tools.pose_estimation import _add_multi_camera_pose_estimation_to_nwbfile
from ...utils import DeepDict

__all__ = ["BaseMultiCameraPoseEstimationInterface"]

_STUB_FRAMES = 100


class BaseMultiCameraPoseEstimationInterface(BasePoseEstimationInterface):
    """Base class for interfaces writing 3D keypoints triangulated from several cameras, as one ``ndx-pose``
    ``MultiCameraPoseEstimation`` container.

    The container holds one 3D ``PoseEstimationSeries`` per keypoint and one per-camera ``PoseEstimation`` without
    series per camera, linking that camera's ``Device``. A camera with a calibration is written as an
    ``ndx_pose.CalibratedCamera``. A subclass supplies the keypoints, as for :class:`BasePoseEstimationInterface`,
    and the cameras through :meth:`_get_cameras`.
    """

    @abstractmethod
    def _get_cameras(self) -> dict[str, dict]:
        """Return ``{camera name: calibration fields}``, in camera order, and an empty dict when there are no cameras.

        The fields are the ``CalibratedCamera`` arguments the source records (``intrinsic_matrix``,
        ``rotation_matrix``, ``translation_vector``, ``distortion_coefficients``, ``description``), and an empty
        dict for a camera without a calibration.
        """

    def _get_camera_pose_estimation_metadata_key(self, camera_name: str) -> str:
        return f"{self.metadata_key}_{camera_name}_pose_estimation"

    def get_metadata(self) -> DeepDict:
        """Build the camera devices and the pose registries, with generic names and no free text.

        One ``metadata["Devices"]`` entry per camera, keyed and named by the camera's name, with
        ``type="CalibratedCamera"`` and its calibration fields when it has a calibration. One per-camera entry
        without series in ``metadata["Pose"]["PoseEstimations"]`` linking each camera, and the container in
        ``metadata["Pose"]["MultiCameraPoseEstimations"]`` listing them.
        """
        metadata = self._get_base_metadata()
        metadata_key = self.metadata_key
        keypoint_names = self._get_keypoint_names()

        pose_estimation_metadata_keys = []
        for camera_name, calibration in self._get_cameras().items():
            device_entry = dict(name=camera_name)
            if calibration:
                # Editing this entry, or adding type="CalibratedCamera" to a camera without one, before the write
                # is how a calibration is overridden or supplied.
                device_entry.update(type="CalibratedCamera", **calibration)
            metadata["Devices"][camera_name] = device_entry

            camera_metadata_key = self._get_camera_pose_estimation_metadata_key(camera_name)
            metadata["Pose"]["PoseEstimations"][camera_metadata_key] = dict(
                name=f"{camera_name}PoseEstimation", device_metadata_key=camera_name
            )
            pose_estimation_metadata_keys.append(camera_metadata_key)

        container_name = "MultiCameraPoseEstimation"
        metadata["Pose"]["Skeletons"][metadata_key] = dict(name=f"Skeleton{container_name}", nodes=list(keypoint_names))
        metadata["Pose"]["MultiCameraPoseEstimations"][metadata_key] = dict(
            name=container_name,
            skeleton_metadata_key=metadata_key,
            pose_estimation_metadata_keys=pose_estimation_metadata_keys,
            PoseEstimationSeries={
                keypoint_name: dict(name=f"PoseEstimationSeries{keypoint_name}") for keypoint_name in keypoint_names
            },
        )
        return metadata

    def get_metadata_template(self) -> DeepDict:
        """Return the container, skeleton, per-camera entries and cameras this interface can write, with the blanks
        marked.

        The multi-camera counterpart of :meth:`BasePoseEstimationInterface.get_metadata_template`: one
        ``MultiCameraPoseEstimation`` container and one skeleton under this interface's ``metadata_key``, one
        per-camera ``PoseEstimation`` entry per camera, and one camera ``Device`` per entry, all already
        cross-referenced. Fill in the blanks and pass the result to ``add_to_nwbfile`` or ``run_conversion``.

        Not every blank can stay blank. Each series' ``description`` and ``reference_frame`` have to be filled,
        since ndx-pose requires both, and the ``camera_model`` entry needs a ``name`` and a ``manufacturer``; to go
        without a camera model, delete that entry and the ``device_model_metadata_key`` pointing at it. Any other
        field left blank is skipped instead of written.
        """
        metadata_key = self.metadata_key
        keypoint_names = self._get_keypoint_names()
        camera_names = list(self._get_cameras())
        device_model_metadata_key = "camera_model"

        camera_entries = {
            self._get_camera_pose_estimation_metadata_key(camera_name): dict(
                name=None, device_metadata_key=camera_name, source_video_metadata_key=None
            )
            for camera_name in camera_names
        }
        series_template = {
            keypoint_name: dict(
                name=None, description=None, unit=None, reference_frame=None, confidence_definition=None
            )
            for keypoint_name in keypoint_names
        }
        template = DeepDict(
            dict(
                DeviceModels={device_model_metadata_key: _get_device_model_template_entry()},
                Devices={
                    camera_name: _get_device_template_entry(device_model_metadata_key=device_model_metadata_key)
                    for camera_name in camera_names
                },
                Pose=dict(
                    Skeletons={metadata_key: _get_skeleton_template_entry(keypoint_names=keypoint_names)},
                    PoseEstimations=camera_entries,
                    MultiCameraPoseEstimations={
                        metadata_key: dict(
                            name=None,
                            description=None,
                            source_software=None,
                            source_software_version=None,
                            scorer=None,
                            skeleton_metadata_key=metadata_key,
                            pose_estimation_metadata_keys=list(camera_entries),
                            PoseEstimationSeries=series_template,
                        )
                    },
                ),
            )
        )

        # Whatever the source recorded wins over the template, as in the base class.
        template.deep_update(self.get_metadata())
        return template

    def add_to_nwbfile(self, nwbfile: NWBFile, metadata: dict | None = None, *, stub_test: bool = False) -> None:
        """Write this interface's ``MultiCameraPoseEstimation`` container, and its cameras, to the file's behavior
        module.

        The caller's metadata reaches the writer as they wrote it, not merged over this interface's defaults, as in
        :meth:`BasePoseEstimationInterface.add_to_nwbfile`. A camera whose ``Device`` is already in the file is
        reused unchanged. Each camera's source video is linked by setting ``source_video_metadata_key`` on its entry
        in ``metadata["Pose"]["PoseEstimations"]``, and the video has to be written first.

        Parameters
        ----------
        nwbfile : NWBFile
            The NWB file to add the pose estimation data to.
        metadata : dict, optional
            Metadata dictionary. When ``None``, ``get_metadata()`` is used.
        stub_test : bool, default: False
            If True, write only the first 100 frames. The interface's data is not changed.
        """
        keypoint_data = self._get_keypoint_data()
        timestamps = self._get_timestamps()
        if stub_test:
            # The pose times are already in memory, so the stub is a slice of the aligned times.
            keypoint_data = {
                keypoint_name: (positions[:_STUB_FRAMES], None if confidence is None else confidence[:_STUB_FRAMES])
                for keypoint_name, (positions, confidence) in keypoint_data.items()
            }
            timestamps = timestamps[:_STUB_FRAMES]
        _add_multi_camera_pose_estimation_to_nwbfile(
            nwbfile=nwbfile,
            keypoint_data=keypoint_data,
            timestamps=timestamps,
            metadata=metadata if metadata is not None else self.get_metadata(),
            metadata_key=self.metadata_key,
        )

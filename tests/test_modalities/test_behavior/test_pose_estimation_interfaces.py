from datetime import datetime, timezone

import numpy as np
import pytest
from pynwb import read_nwb
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv import NWBConverter
from neuroconv.tools.testing.data_interface_mixins import (
    MultiCameraPoseEstimationInterfaceTestMixin,
    PoseEstimationInterfaceTestMixin,
)
from neuroconv.tools.testing.mock_interfaces import (
    MockExternalVideoInterface,
    MockMultiCameraPoseEstimationInterface,
    MockPoseEstimationInterface,
)


class TestMockPoseEstimationInterface(PoseEstimationInterfaceTestMixin):
    data_interface_cls = MockPoseEstimationInterface
    expected_session_start_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
    expected_temporal_alignment_keys = ("mock_pose_key",)
    interface_kwargs = dict(num_samples=100, num_nodes=3, seed=42, metadata_key="mock_pose_key")

    # The first three of the mock's body parts
    expected_keypoint_names = ["head", "neck", "left_shoulder"]
    expected_number_of_frames = 100
    # 100 timestamps from 0 to 100 / 30 seconds, both ends included
    expected_rate = 29.7
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSeriesHead"
    # The center of the trajectory at time 0, (320, 240 + 60 * sin(pi / 3)), plus the head's offset of (50, 0)
    expected_first_position = [370.0, 291.9615242270663]
    expected_first_confidence = 1.0
    expected_reference_frame = (
        "(0,0) is the top-left pixel of the video frame, with x increasing to the right and y increasing downward."
    )

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        container_name = metadata_key
        skeleton_name = f"Skeleton{container_name}"

        assert "Devices" not in metadata

        pose_metadata = metadata["Pose"]

        skeleton = pose_metadata["Skeletons"][metadata_key]
        assert skeleton["name"] == skeleton_name
        assert skeleton["nodes"] == self.interface.nodes

        container = pose_metadata["PoseEstimations"][metadata_key]
        assert container["name"] == container_name
        assert container["source_software"] == self.interface.source_software
        assert container["skeleton_metadata_key"] == metadata_key
        assert set(container["PoseEstimationSeries"].keys()) == set(self.interface.nodes)


class TestMockMultiCameraPoseEstimationInterface(MultiCameraPoseEstimationInterfaceTestMixin):
    data_interface_cls = MockMultiCameraPoseEstimationInterface
    expected_session_start_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
    expected_temporal_alignment_keys = ("mock_multi_camera_key",)
    interface_kwargs = dict(num_samples=100, num_cameras=2, metadata_key="mock_multi_camera_key")

    expected_keypoint_names = ["head", "neck", "tail"]
    expected_number_of_frames = 100
    # Two cameras, named from 0, each with an identity intrinsic and rotation matrix and its index as x translation
    expected_camera_setup = {
        "Camera0": dict(
            intrinsic_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation_vector=[0.0, 0.0, 0.0],
        ),
        "Camera1": dict(
            intrinsic_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation_vector=[1.0, 0.0, 0.0],
        ),
    }
    expected_rate = 30.0
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSerieshead"
    # The head starts at the origin
    expected_first_position = [0.0, 0.0, 0.0]
    expected_first_confidence = 1.0
    expected_reference_frame = "The world frame of the camera calibration."


class TestPoseEstimationMetadata:
    """How the dict-based pose-estimation metadata schema links components via ``metadata_key``.

    These tests exercise the linking patterns the schema enables: shared devices across
    containers, shared skeletons across containers, fully decoupled references, and a mixed
    scenario. The pose modality lives at the top-level ``metadata["Pose"]`` and holds the
    ``Skeletons`` and ``PoseEstimation`` registries. Each test constructs its full ``metadata``
    dict inline, with the same ``metadata_key`` variables passed to the interface and used in
    the metadata dict, so the cross-references between interfaces and entries are visible at a
    glance.
    """

    def test_two_containers_share_a_single_device(self):
        """Two containers reference one shared camera via the same ``device_metadata_key``.

        Mirrors the "multi-shank probe" pattern from the ecephys docs: multiple electrode groups
        reference the same ``device_metadata_key``. Here, two pose-estimation containers share
        one camera device. The shared device is created once and reused by both containers.
        """
        metadata_key_top = "view_top"
        metadata_key_side = "view_side"
        shared_device_key = "shared_camera"
        bodyparts = ["head", "neck", "left_shoulder"]

        interface_top = MockPoseEstimationInterface(num_samples=50, num_nodes=3, metadata_key=metadata_key_top)
        interface_side = MockPoseEstimationInterface(num_samples=50, num_nodes=3, metadata_key=metadata_key_side)

        metadata = {
            "Devices": {
                shared_device_key: {"name": "SharedCamera", "description": "Shared multi-view camera."},
            },
            "Pose": {
                "Skeletons": {
                    metadata_key_top: {"name": "SkeletonViewTop", "nodes": bodyparts},
                    metadata_key_side: {"name": "SkeletonViewSide", "nodes": bodyparts},
                },
                "PoseEstimations": {
                    metadata_key_top: {
                        "name": "ViewTop",
                        "description": "Top-view pose estimation container.",
                        "source_software": "MockSourceSoftware",
                        "scorer": "MockScorer",
                        "dimensions": [[640, 480]],
                        "original_videos": ["mock_video_top.mp4"],
                        "device_metadata_key": shared_device_key,
                        "skeleton_metadata_key": metadata_key_top,
                        "PoseEstimationSeries": {
                            bodypart: {
                                "name": f"PoseEstimationSeries{bodypart.capitalize()}",
                                "description": f"Mock pose estimation series for {bodypart}.",
                                "unit": "pixels",
                                "reference_frame": "(0,0) corresponds to the bottom left corner of the video.",
                                "confidence_definition": "Softmax output of the deep neural network.",
                            }
                            for bodypart in bodyparts
                        },
                    },
                    metadata_key_side: {
                        "name": "ViewSide",
                        "description": "Side-view pose estimation container.",
                        "source_software": "MockSourceSoftware",
                        "scorer": "MockScorer",
                        "dimensions": [[640, 480]],
                        "original_videos": ["mock_video_side.mp4"],
                        "device_metadata_key": shared_device_key,
                        "skeleton_metadata_key": metadata_key_side,
                        "PoseEstimationSeries": {
                            bodypart: {
                                "name": f"PoseEstimationSeries{bodypart.capitalize()}",
                                "description": f"Mock pose estimation series for {bodypart}.",
                                "unit": "pixels",
                                "reference_frame": "(0,0) corresponds to the bottom left corner of the video.",
                                "confidence_definition": "Softmax output of the deep neural network.",
                            }
                            for bodypart in bodyparts
                        },
                    },
                },
            },
        }

        nwbfile = mock_NWBFile()
        interface_top.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        interface_side.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        # Exactly one device was created; both pose-estimation containers reference it.
        assert list(nwbfile.devices.keys()) == ["SharedCamera"]
        behavior_module = nwbfile.processing["behavior"]
        assert "ViewTop" in behavior_module.data_interfaces
        assert "ViewSide" in behavior_module.data_interfaces
        for container_name in ("ViewTop", "ViewSide"):
            container = behavior_module[container_name]
            assert len(container.devices) == 1
            assert container.devices[0].name == "SharedCamera"

    def test_two_containers_share_a_single_skeleton(self):
        """Two containers reference one shared skeleton via the same ``skeleton_metadata_key``.

        The shared skeleton is added to the behavior module's ``Skeletons`` collection once and
        reused by both pose-estimation containers.
        """
        metadata_key_a = "dlc_run_a"
        metadata_key_b = "dlc_run_b"
        device_key_a = "camera_a"
        device_key_b = "camera_b"
        shared_skeleton_key = "shared_skeleton"
        bodyparts = ["head", "neck", "left_shoulder"]

        interface_a = MockPoseEstimationInterface(num_samples=50, num_nodes=3, metadata_key=metadata_key_a)
        interface_b = MockPoseEstimationInterface(num_samples=50, num_nodes=3, metadata_key=metadata_key_b)

        metadata = {
            "Devices": {
                device_key_a: {"name": "CameraA", "description": "Camera for run A."},
                device_key_b: {"name": "CameraB", "description": "Camera for run B."},
            },
            "Pose": {
                "Skeletons": {
                    shared_skeleton_key: {"name": "SharedSkeleton", "nodes": bodyparts},
                },
                "PoseEstimations": {
                    metadata_key_a: {
                        "name": "DlcRunA",
                        "description": "Pose estimation container for DLC run A.",
                        "source_software": "MockSourceSoftware",
                        "scorer": "MockScorer",
                        "dimensions": [[640, 480]],
                        "original_videos": ["mock_video_a.mp4"],
                        "device_metadata_key": device_key_a,
                        "skeleton_metadata_key": shared_skeleton_key,
                        "PoseEstimationSeries": {
                            bodypart: {
                                "name": f"PoseEstimationSeries{bodypart.capitalize()}",
                                "description": f"Mock pose estimation series for {bodypart}.",
                                "unit": "pixels",
                                "reference_frame": "(0,0) corresponds to the bottom left corner of the video.",
                                "confidence_definition": "Softmax output of the deep neural network.",
                            }
                            for bodypart in bodyparts
                        },
                    },
                    metadata_key_b: {
                        "name": "DlcRunB",
                        "description": "Pose estimation container for DLC run B.",
                        "source_software": "MockSourceSoftware",
                        "scorer": "MockScorer",
                        "dimensions": [[640, 480]],
                        "original_videos": ["mock_video_b.mp4"],
                        "device_metadata_key": device_key_b,
                        "skeleton_metadata_key": shared_skeleton_key,
                        "PoseEstimationSeries": {
                            bodypart: {
                                "name": f"PoseEstimationSeries{bodypart.capitalize()}",
                                "description": f"Mock pose estimation series for {bodypart}.",
                                "unit": "pixels",
                                "reference_frame": "(0,0) corresponds to the bottom left corner of the video.",
                                "confidence_definition": "Softmax output of the deep neural network.",
                            }
                            for bodypart in bodyparts
                        },
                    },
                },
            },
        }

        nwbfile = mock_NWBFile()
        interface_a.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        interface_b.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        skeletons = nwbfile.processing["behavior"]["Skeletons"]
        assert list(skeletons.skeletons.keys()) == ["SharedSkeleton"]
        for container_name in ("DlcRunA", "DlcRunB"):
            container = nwbfile.processing["behavior"][container_name]
            assert container.skeleton.name == "SharedSkeleton"

    def test_two_containers_with_independent_devices_and_skeletons(self):
        """Two containers point at distinct ``device_metadata_key`` and ``skeleton_metadata_key`` entries.

        Mirrors the "multiple probes" pattern from the ecephys docs: each container has its own
        device and its own skeleton, and nothing is shared between them.
        """
        metadata_key_a = "session_a"
        metadata_key_b = "session_b"
        device_key_a = "camera_a"
        device_key_b = "camera_b"
        skeleton_key_a = "skeleton_a"
        skeleton_key_b = "skeleton_b"
        bodyparts = ["head", "neck", "left_shoulder"]

        interface_a = MockPoseEstimationInterface(num_samples=50, num_nodes=3, metadata_key=metadata_key_a)
        interface_b = MockPoseEstimationInterface(num_samples=50, num_nodes=3, metadata_key=metadata_key_b)

        metadata = {
            "Devices": {
                device_key_a: {"name": "CameraA", "description": "Camera for session A."},
                device_key_b: {"name": "CameraB", "description": "Camera for session B."},
            },
            "Pose": {
                "Skeletons": {
                    skeleton_key_a: {"name": "SkeletonA", "nodes": bodyparts},
                    skeleton_key_b: {"name": "SkeletonB", "nodes": bodyparts},
                },
                "PoseEstimations": {
                    metadata_key_a: {
                        "name": "SessionA",
                        "description": "Pose estimation for session A.",
                        "source_software": "MockSourceSoftware",
                        "scorer": "MockScorer",
                        "dimensions": [[640, 480]],
                        "original_videos": ["mock_video_a.mp4"],
                        "device_metadata_key": device_key_a,
                        "skeleton_metadata_key": skeleton_key_a,
                        "PoseEstimationSeries": {
                            bodypart: {
                                "name": f"PoseEstimationSeries{bodypart.capitalize()}",
                                "description": f"Mock pose estimation series for {bodypart}.",
                                "unit": "pixels",
                                "reference_frame": "(0,0) corresponds to the bottom left corner of the video.",
                                "confidence_definition": "Softmax output of the deep neural network.",
                            }
                            for bodypart in bodyparts
                        },
                    },
                    metadata_key_b: {
                        "name": "SessionB",
                        "description": "Pose estimation for session B.",
                        "source_software": "MockSourceSoftware",
                        "scorer": "MockScorer",
                        "dimensions": [[640, 480]],
                        "original_videos": ["mock_video_b.mp4"],
                        "device_metadata_key": device_key_b,
                        "skeleton_metadata_key": skeleton_key_b,
                        "PoseEstimationSeries": {
                            bodypart: {
                                "name": f"PoseEstimationSeries{bodypart.capitalize()}",
                                "description": f"Mock pose estimation series for {bodypart}.",
                                "unit": "pixels",
                                "reference_frame": "(0,0) corresponds to the bottom left corner of the video.",
                                "confidence_definition": "Softmax output of the deep neural network.",
                            }
                            for bodypart in bodyparts
                        },
                    },
                },
            },
        }

        nwbfile = mock_NWBFile()
        interface_a.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        interface_b.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        assert set(nwbfile.devices.keys()) == {"CameraA", "CameraB"}
        behavior_module = nwbfile.processing["behavior"]
        assert {"SessionA", "SessionB"} <= set(behavior_module.data_interfaces.keys())
        assert set(behavior_module["Skeletons"].skeletons.keys()) == {"SkeletonA", "SkeletonB"}

        container_a = behavior_module["SessionA"]
        container_b = behavior_module["SessionB"]
        assert container_a.devices[0].name == "CameraA"
        assert container_b.devices[0].name == "CameraB"
        assert container_a.skeleton.name == "SkeletonA"
        assert container_b.skeleton.name == "SkeletonB"

    def test_device_omitted_and_skeleton_set_to_none_are_not_written(self):
        """A container that references no device or skeleton writes neither object.

        ndx-pose makes ``devices`` and ``skeleton`` optional, so the writer only creates objects the
        metadata references, and never fabricates a placeholder. The two are suppressed differently
        because the interface's own defaults are merged underneath whatever the caller passes: no
        interface emits a ``device_metadata_key``, so omitting it is enough, while a skeleton is
        defaulted from the keypoints and has to be refused with an explicit ``None``.
        """
        metadata_key = "no_device_no_skeleton"
        bodyparts = ["head", "neck", "left_shoulder"]

        interface = MockPoseEstimationInterface(num_samples=50, num_nodes=3, metadata_key=metadata_key)

        metadata = {
            "Pose": {
                "PoseEstimations": {
                    metadata_key: {
                        "name": "PoseNoDeviceNoSkeleton",
                        "description": "Pose estimation without a device or skeleton.",
                        "source_software": "MockSourceSoftware",
                        "scorer": "MockScorer",
                        "skeleton_metadata_key": None,
                        # No device, so the per-camera fields (dimensions, original_videos,
                        # labeled_videos) are suppressed too: they are parallel to the cameras.
                        "dimensions": None,
                        "original_videos": None,
                        "PoseEstimationSeries": {
                            bodypart: {
                                "name": f"PoseEstimationSeries{bodypart.capitalize()}",
                                "description": f"Mock pose estimation series for {bodypart}.",
                                "unit": "pixels",
                                "reference_frame": "(0,0) corresponds to the bottom left corner of the video.",
                                "confidence_definition": "Softmax output of the deep neural network.",
                            }
                            for bodypart in bodyparts
                        },
                    },
                },
            },
        }

        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        assert len(nwbfile.devices) == 0
        behavior_module = nwbfile.processing["behavior"]
        assert "Skeletons" not in behavior_module.data_interfaces
        container = behavior_module["PoseNoDeviceNoSkeleton"]
        assert container.skeleton is None
        assert not container.devices


class TestPoseEstimationVideoLink:
    """A container naming the video its keypoints were tracked from, via ``source_video_metadata_key``.

    The link addresses an entry in ``metadata["Behavior"]["ExternalVideos"]`` and is resolved against the
    ``ImageSeries`` already in the file rather than created, so it is the converter, and the order the
    interfaces are declared in, that decides whether it can be followed.
    """

    def test_link_resolves_to_the_written_image_series(self):
        """The container holds the very ``ImageSeries`` object the video interface added."""

        class VideoThenPoseConverter(NWBConverter):
            data_interface_classes = dict(Video=MockExternalVideoInterface, Pose=MockPoseEstimationInterface)

        converter = VideoThenPoseConverter(
            source_data=dict(
                Video=dict(file_paths=["top_camera.mp4"], metadata_key="top_video"),
                Pose=dict(num_samples=50, num_nodes=3, metadata_key="top_pose"),
            )
        )
        metadata = converter.get_metadata()
        metadata["Pose"]["PoseEstimations"]["top_pose"]["source_video_metadata_key"] = "top_video"

        nwbfile = mock_NWBFile()
        converter.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        image_series_name = metadata["Behavior"]["ExternalVideos"]["top_video"]["name"]
        container = nwbfile.processing["behavior"]["top_pose"]
        assert container.source_video is nwbfile.acquisition[image_series_name]
        # The camera reaches the file through the ImageSeries, so the container names no device of its own.
        assert not container.devices

    def test_link_resolves_when_the_video_is_in_the_behavior_module(self):
        """Both containers are searched, since it is the video interface that chooses which one it writes to."""

        class VideoThenPoseConverter(NWBConverter):
            data_interface_classes = dict(Video=MockExternalVideoInterface, Pose=MockPoseEstimationInterface)

        converter = VideoThenPoseConverter(
            source_data=dict(
                Video=dict(file_paths=["top_camera.mp4"], metadata_key="top_video"),
                Pose=dict(num_samples=50, num_nodes=3, metadata_key="top_pose"),
            )
        )
        metadata = converter.get_metadata()
        metadata["Pose"]["PoseEstimations"]["top_pose"]["source_video_metadata_key"] = "top_video"

        nwbfile = mock_NWBFile()
        converter.add_to_nwbfile(
            nwbfile=nwbfile,
            metadata=metadata,
            conversion_options=dict(Video=dict(parent_container="processing/behavior")),
        )

        image_series_name = metadata["Behavior"]["ExternalVideos"]["top_video"]["name"]
        behavior_module = nwbfile.processing["behavior"]
        assert image_series_name not in nwbfile.acquisition
        assert behavior_module["top_pose"].source_video is behavior_module[image_series_name]

    def test_pose_written_before_the_video_raises(self):
        """Declaring the pose interface first leaves nothing for the link to resolve against."""

        class PoseThenVideoConverter(NWBConverter):
            data_interface_classes = dict(Pose=MockPoseEstimationInterface, Video=MockExternalVideoInterface)

        converter = PoseThenVideoConverter(
            source_data=dict(
                Video=dict(file_paths=["top_camera.mp4"], metadata_key="top_video"),
                Pose=dict(num_samples=50, num_nodes=3, metadata_key="top_pose"),
            )
        )
        metadata = converter.get_metadata()
        metadata["Pose"]["PoseEstimations"]["top_pose"]["source_video_metadata_key"] = "top_video"

        nwbfile = mock_NWBFile()
        with pytest.raises(ValueError, match="The video has to be written before the pose that links it"):
            converter.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

    def test_key_naming_no_video_entry_raises(self):
        """A key that is in no ``ExternalVideos`` registry is a metadata error rather than an ordering one."""
        interface = MockPoseEstimationInterface(num_samples=50, num_nodes=3, metadata_key="top_pose")
        metadata = interface.get_metadata()
        metadata["Pose"]["PoseEstimations"]["top_pose"]["source_video_metadata_key"] = "absent_video"

        nwbfile = mock_NWBFile()
        with pytest.raises(ValueError, match=r"was not found in metadata\['Behavior'\]\['ExternalVideos'\]"):
            interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)


class TestPoseEstimationTimestamps:
    """How the series inside one container carry their times.

    Every series in a container is a keypoint of the same animal on the same frames, so the times are
    identical by construction. A regular series is stored as a rate and carries no timestamps dataset at
    all, and an irregular one is stored once and linked, which is the case a SLEAP file produces.
    """

    def test_regular_timestamps_are_written_as_a_rate(self):
        """Nothing is duplicated on the regular path, since no series holds a timestamps dataset."""
        interface = MockPoseEstimationInterface(num_samples=50, num_nodes=3, metadata_key="regular_pose")

        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        container = nwbfile.processing["behavior"]["regular_pose"]
        for series in container.pose_estimation_series.values():
            assert series.timestamps is None
            assert series.rate is not None

    def test_equal_timestamps_are_linked_in_pose_series(self, tmp_path):
        """Every series after the first takes the first one as its ``timestamps``, in memory and on disk."""
        interface = MockPoseEstimationInterface(
            num_samples=50, num_nodes=3, sampling="irregular", metadata_key="irregular_pose"
        )

        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        container = nwbfile.processing["behavior"]["irregular_pose"]
        series = list(container.pose_estimation_series.values())
        assert len(series) == 3
        # ``TimeSeries.timestamps`` resolves a link back to the values, so the link itself reads off the
        # series that owns the dataset and every series still reports the same times.
        assert series[0].timestamp_link == set(series[1:])
        for linked_series in series:
            assert np.array_equal(linked_series.timestamps, interface.get_timestamps())

        nwbfile_path = tmp_path / "irregular_pose.nwb"
        metadata = interface.get_metadata()
        metadata["NWBFile"]["session_start_time"] = datetime(2026, 9, 9, tzinfo=timezone.utc)
        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

        read_nwbfile = read_nwb(nwbfile_path)
        read_series = read_nwbfile.processing["behavior"]["irregular_pose"].pose_estimation_series
        assert read_series[series[0].name].timestamp_link == {read_series[other.name] for other in series[1:]}
        for read_one in read_series.values():
            assert np.array_equal(read_one.timestamps[:], interface.get_timestamps())
        read_nwbfile.read_io.close()

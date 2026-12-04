import numpy as np
from numpy.testing import assert_array_equal
from pynwb import read_nwb

from neuroconv.datainterfaces import AniposeInterface
from neuroconv.tools.testing.data_interface_mixins import (
    PoseEstimationInterfaceTestMixin,
)

try:
    from ..setup_paths import BEHAVIOR_DATA_PATH, OUTPUT_PATH
except ImportError:
    from setup_paths import BEHAVIOR_DATA_PATH, OUTPUT_PATH

ANIPOSE_DATA_PATH = BEHAVIOR_DATA_PATH / "anipose"
MOUSE_SESSION_PATH = ANIPOSE_DATA_PATH / "pose_input_format" / "deeplabcut_h5" / "020920_preDTreaches_day2" / "JiDT12"
MOUSE_FILE_NAME = "preDT2_JiDT12_reach14_miss.csv"
FLY_FILE_NAME = "05272019_fly1_0 R3C2  str-cw-0.03 sec.csv"


class TestAniposeInterfaceOptimizationReflectedAxes(PoseEstimationInterfaceTestMixin):
    """Points in axes that reflect the calibration's world frame, with the transform stated in their reference frame.

    The paper fly: six cameras, spatiotemporal optimization.
    """

    data_interface_cls = AniposeInterface
    interface_kwargs = dict(
        file_path=str(
            ANIPOSE_DATA_PATH / "triangulation" / "optimization_reflected_axes" / "Fly 1_0" / "pose-3d" / FLY_FILE_NAME
        ),
        calibration_file_path=str(
            ANIPOSE_DATA_PATH / "triangulation" / "optimization_reflected_axes" / "Calibration" / "calibration.toml"
        ),
        sampling_rate=300.0,
    )
    save_directory = OUTPUT_PATH

    expected_temporal_alignment_keys = ("anipose",)
    expected_keypoint_names = [
        "L1A",
        "L1B",
        "L1C",
        "L1D",
        "L1E",
        "L2A",
        "L2B",
        "L2C",
        "L2D",
        "L2E",
        "L3A",
        "L3B",
        "L3C",
        "L3D",
        "L3E",
        "R1A",
        "R1B",
        "R1C",
        "R1D",
        "R1E",
        "R2A",
        "R2B",
        "R2C",
        "R2D",
        "R2E",
        "R3A",
        "R3B",
        "R3C",
        "R3D",
        "R3E",
    ]
    # Rows of the pose-3d CSV
    expected_number_of_frames = 100
    expected_camera_names = ["A", "B", "C", "D", "E", "F"]
    expected_rate = 300.0
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSeriesL1A"
    # Frame 0 of keypoint L1A: L1A_x, L1A_y, L1A_z and L1A_score
    expected_first_position = [0.0029918028152885467, -0.0014553043929743659, -0.003765270501074891]
    expected_first_confidence = 0.9975504875183105
    # M and center are the `M_*` and `center_*` columns of frame 0. M is a reflection: its determinant is -1.
    expected_reference_frame = (
        "The world frame of the camera calibration that Anipose triangulated with, transformed by the axes set in "
        "the Anipose config: each point is X @ M.T - center, where X is the point in the calibration frame, "
        "M = [[0.8830588444097645, 0.40569328794031373, 0.2358389989587584], "
        "[-0.11863945342991859, 0.6792593058775759, -0.7242454525011282], "
        "[0.45401735363259155, -0.611571542420747, -0.6479571676442564]] "
        "and center = [-0.8116521855736445, -2.271989563962612, -3.245917418267869]."
    )

    def check_extracted_metadata(self, metadata: dict):
        container_entry = metadata["Pose"]["MultiCameraPoseEstimations"]["anipose"]

        keypoint_names = metadata["Pose"]["Skeletons"]["anipose"]["nodes"]
        assert keypoint_names == self.expected_keypoint_names

        camera_names = [
            metadata["Pose"]["PoseEstimations"][key]["device_metadata_key"]
            for key in container_entry["pose_estimation_metadata_keys"]
        ]
        assert camera_names == self.expected_camera_names

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        container = nwbfile.processing["behavior"]["PoseEstimationAnipose"]
        series = container.pose_estimation_series[self.expected_first_series_name]

        data_shape = series.data.shape
        assert data_shape == (self.expected_number_of_frames, 3)

        rate = series.rate
        assert rate == self.expected_rate

        starting_time = series.get_starting_time()
        assert starting_time == self.expected_starting_time

        first_position = series.data[0]
        assert_array_equal(first_position, self.expected_first_position)

        first_confidence = series.confidence[0]
        assert first_confidence == self.expected_first_confidence

        # Every keypoint is in the same frame
        reference_frames = {
            keypoint_series.reference_frame for keypoint_series in container.pose_estimation_series.values()
        }
        assert reference_frames == {self.expected_reference_frame}
        nwbfile.read_io.close()


class TestAniposeInterfaceOptimizationWithoutAxes(PoseEstimationInterfaceTestMixin):
    """Points in the calibration's world frame, from a session whose Anipose config sets no axes.

    The marmoset: two cameras named "1" and "2", spatiotemporal optimization.
    """

    data_interface_cls = AniposeInterface
    interface_kwargs = dict(
        file_path=str(
            ANIPOSE_DATA_PATH
            / "triangulation"
            / "optimization_without_axes"
            / "2019_04_15"
            / "pose-3d"
            / "2019_04_15_session1_event013_.csv"
        ),
        calibration_file_path=str(
            ANIPOSE_DATA_PATH
            / "triangulation"
            / "optimization_without_axes"
            / "2019_04_15"
            / "calibration"
            / "calibration.toml"
        ),
        sampling_rate=200.0,
    )
    save_directory = OUTPUT_PATH

    expected_temporal_alignment_keys = ("anipose",)
    expected_keypoint_names = [
        "hand_d",
        "hand_p_right",
        "hand_p_left",
        "fore_d",
        "fore_m",
        "fore_p",
        "upper_d",
        "upper_m",
        "upper_p",
        "torso_ant",
        "torso_post",
    ]
    # Rows of the pose-3d CSV
    expected_number_of_frames = 100
    expected_camera_names = ["1", "2"]
    expected_rate = 200.0
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSeriesHandD"
    # Frame 0 of keypoint hand_d: hand_d_x, hand_d_y, hand_d_z and hand_d_score
    expected_first_position = [8.53072311888649, 6.1531985167026155, 0.7558163066758957]
    expected_first_confidence = 0.879741273565824
    # The `M_*` columns hold the identity and the `center_*` columns zeros
    expected_reference_frame = "The world frame of the camera calibration that Anipose triangulated with."

    def check_extracted_metadata(self, metadata: dict):
        container_entry = metadata["Pose"]["MultiCameraPoseEstimations"]["anipose"]

        keypoint_names = metadata["Pose"]["Skeletons"]["anipose"]["nodes"]
        assert keypoint_names == self.expected_keypoint_names

        camera_names = [
            metadata["Pose"]["PoseEstimations"][key]["device_metadata_key"]
            for key in container_entry["pose_estimation_metadata_keys"]
        ]
        assert camera_names == self.expected_camera_names

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        container = nwbfile.processing["behavior"]["PoseEstimationAnipose"]
        series = container.pose_estimation_series[self.expected_first_series_name]

        data_shape = series.data.shape
        assert data_shape == (self.expected_number_of_frames, 3)

        rate = series.rate
        assert rate == self.expected_rate

        starting_time = series.get_starting_time()
        assert starting_time == self.expected_starting_time

        first_position = series.data[0]
        assert_array_equal(first_position, self.expected_first_position)

        first_confidence = series.confidence[0]
        assert first_confidence == self.expected_first_confidence

        # Every keypoint is in the same frame
        reference_frames = {
            keypoint_series.reference_frame for keypoint_series in container.pose_estimation_series.values()
        }
        assert reference_frames == {self.expected_reference_frame}
        nwbfile.read_io.close()


class TestAniposeInterfaceRansacNonOrthogonalAxes(PoseEstimationInterfaceTestMixin):
    """Points in axes whose transform is not orthogonal, with the transform stated as given in their reference frame.

    The paper fly triangulated with RANSAC by Anipose 1.1.24.
    """

    data_interface_cls = AniposeInterface
    interface_kwargs = dict(
        file_path=str(
            ANIPOSE_DATA_PATH
            / "triangulation"
            / "ransac_non_orthogonal_axes_version_1_1_24"
            / "Fly 1_0"
            / "pose-3d"
            / FLY_FILE_NAME
        ),
        calibration_file_path=str(
            ANIPOSE_DATA_PATH
            / "triangulation"
            / "ransac_non_orthogonal_axes_version_1_1_24"
            / "Calibration"
            / "calibration.toml"
        ),
        sampling_rate=300.0,
    )
    save_directory = OUTPUT_PATH

    expected_temporal_alignment_keys = ("anipose",)
    expected_keypoint_names = [
        "L1A",
        "L1B",
        "L1C",
        "L1D",
        "L1E",
        "L2A",
        "L2B",
        "L2C",
        "L2D",
        "L2E",
        "L3A",
        "L3B",
        "L3C",
        "L3D",
        "L3E",
        "R1A",
        "R1B",
        "R1C",
        "R1D",
        "R1E",
        "R2A",
        "R2B",
        "R2C",
        "R2D",
        "R2E",
        "R3A",
        "R3B",
        "R3C",
        "R3D",
        "R3E",
    ]
    # Rows of the pose-3d CSV
    expected_number_of_frames = 100
    expected_camera_names = ["A", "B", "C", "D", "E", "F"]
    expected_rate = 300.0
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSeriesL1A"
    # Frame 0 of keypoint L1A: L1A_x, L1A_y, L1A_z and L1A_score
    expected_first_position = [-0.004789829481567476, 0.001589142109117203, 0.0015655430903009915]
    expected_first_confidence = 0.9975504875183105
    # M and center are the `M_*` and `center_*` columns of frame 0. Rows x and z of M are not perpendicular.
    expected_reference_frame = (
        "The world frame of the camera calibration that Anipose triangulated with, transformed by the axes set in "
        "the Anipose config: each point is X @ M.T - center, where X is the point in the calibration frame, "
        "M = [[0.8868247048972157, 0.3900656849583827, 0.24777147576328132], "
        "[0.14307721437910037, -0.7416042643480454, 0.65540218631487], "
        "[-0.22913477849486263, -0.6690444273879752, -0.7070196655434745]] "
        "and center = [-0.77157054223652, 1.9727287118267673, -2.155271123087015]."
    )

    def check_extracted_metadata(self, metadata: dict):
        container_entry = metadata["Pose"]["MultiCameraPoseEstimations"]["anipose"]

        keypoint_names = metadata["Pose"]["Skeletons"]["anipose"]["nodes"]
        assert keypoint_names == self.expected_keypoint_names

        camera_names = [
            metadata["Pose"]["PoseEstimations"][key]["device_metadata_key"]
            for key in container_entry["pose_estimation_metadata_keys"]
        ]
        assert camera_names == self.expected_camera_names

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        container = nwbfile.processing["behavior"]["PoseEstimationAnipose"]
        series = container.pose_estimation_series[self.expected_first_series_name]

        data_shape = series.data.shape
        assert data_shape == (self.expected_number_of_frames, 3)

        rate = series.rate
        assert rate == self.expected_rate

        starting_time = series.get_starting_time()
        assert starting_time == self.expected_starting_time

        first_position = series.data[0]
        assert_array_equal(first_position, self.expected_first_position)

        first_confidence = series.confidence[0]
        assert first_confidence == self.expected_first_confidence

        # Every keypoint is in the same frame
        reference_frames = {
            keypoint_series.reference_frame for keypoint_series in container.pose_estimation_series.values()
        }
        assert reference_frames == {self.expected_reference_frame}
        nwbfile.read_io.close()


class TestAniposeInterfacePlainTriangulation(PoseEstimationInterfaceTestMixin):
    """Positions of hyphenated keypoints with half the points missing, written as NaN.

    The paper mouse: two cameras, plain triangulation.
    """

    data_interface_cls = AniposeInterface
    interface_kwargs = dict(
        file_path=str(MOUSE_SESSION_PATH / "pose-3d" / MOUSE_FILE_NAME),
        calibration_file_path=str(MOUSE_SESSION_PATH / "calibration" / "calibration.toml"),
        sampling_rate=200.0,
    )
    save_directory = OUTPUT_PATH

    expected_temporal_alignment_keys = ("anipose",)
    expected_keypoint_names = ["l-base", "l-edge", "l-middle", "r-base", "r-edge", "r-middle"]
    # Rows of the pose-3d CSV
    expected_number_of_frames = 112
    expected_camera_names = ["cam1", "cam2"]
    expected_rate = 200.0
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSeriesLBase"
    # Frame 0 of keypoint l-base: l-base_x, l-base_y, l-base_z and l-base_score
    expected_first_position = [3.718712567602676, 23.39811090916537, 645.528881281094]
    expected_first_confidence = 0.9983834624290466
    # The share of the `_x`, `_y` and `_z` values of the CSV that are missing
    expected_fraction_of_missing_positions = 0.5
    # The `M_*` columns hold the identity and the `center_*` columns zeros
    expected_reference_frame = "The world frame of the camera calibration that Anipose triangulated with."

    def check_extracted_metadata(self, metadata: dict):
        container_entry = metadata["Pose"]["MultiCameraPoseEstimations"]["anipose"]

        keypoint_names = metadata["Pose"]["Skeletons"]["anipose"]["nodes"]
        assert keypoint_names == self.expected_keypoint_names

        camera_names = [
            metadata["Pose"]["PoseEstimations"][key]["device_metadata_key"]
            for key in container_entry["pose_estimation_metadata_keys"]
        ]
        assert camera_names == self.expected_camera_names

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        container = nwbfile.processing["behavior"]["PoseEstimationAnipose"]
        series = container.pose_estimation_series[self.expected_first_series_name]

        data_shape = series.data.shape
        assert data_shape == (self.expected_number_of_frames, 3)

        rate = series.rate
        assert rate == self.expected_rate

        starting_time = series.get_starting_time()
        assert starting_time == self.expected_starting_time

        first_position = series.data[0]
        assert_array_equal(first_position, self.expected_first_position)

        first_confidence = series.confidence[0]
        assert first_confidence == self.expected_first_confidence

        # Every keypoint is in the same frame
        reference_frames = {
            keypoint_series.reference_frame for keypoint_series in container.pose_estimation_series.values()
        }
        assert reference_frames == {self.expected_reference_frame}

        positions = np.stack([keypoint_series.data[:] for keypoint_series in container.pose_estimation_series.values()])
        fraction_of_missing_positions = np.isnan(positions).mean()
        assert fraction_of_missing_positions == self.expected_fraction_of_missing_positions
        nwbfile.read_io.close()


class TestAniposeInterfaceFiltered3D(PoseEstimationInterfaceTestMixin):
    """Points without cameras, from a `pose-3d-filtered` CSV converted with no calibration.

    The paper mouse filtered by Anipose 1.1.24. The filtered CSV has the columns of a pose-3d CSV.
    """

    data_interface_cls = AniposeInterface
    interface_kwargs = dict(
        file_path=str(
            ANIPOSE_DATA_PATH
            / "pipeline_stages"
            / "filtered_3d_version_1_1_24"
            / "020920_preDTreaches_day2"
            / "JiDT12"
            / "pose-3d-filtered"
            / MOUSE_FILE_NAME
        ),
        sampling_rate=200.0,
    )
    save_directory = OUTPUT_PATH

    expected_temporal_alignment_keys = ("anipose",)
    expected_keypoint_names = ["l-base", "l-edge", "l-middle", "r-base", "r-edge", "r-middle"]
    # Rows of the pose-3d-filtered CSV
    expected_number_of_frames = 112
    expected_rate = 200.0
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSeriesLBase"
    # Frame 0 of keypoint l-base: l-base_x, l-base_y, l-base_z and l-base_score
    expected_first_position = [3.649568556358379, 23.37080236936909, 645.318513010053]
    expected_first_confidence = 0.9983834624290466

    def check_extracted_metadata(self, metadata: dict):
        container_entry = metadata["Pose"]["MultiCameraPoseEstimations"]["anipose"]

        keypoint_names = metadata["Pose"]["Skeletons"]["anipose"]["nodes"]
        assert keypoint_names == self.expected_keypoint_names

        # No calibration is given, so the container lists no camera and no per-camera entry exists
        pose_estimation_metadata_keys = container_entry.get("pose_estimation_metadata_keys")
        assert pose_estimation_metadata_keys is None

        camera_pose_estimation_entries = dict(metadata["Pose"]["PoseEstimations"])
        assert camera_pose_estimation_entries == {}

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        container = nwbfile.processing["behavior"]["PoseEstimationAnipose"]
        series = container.pose_estimation_series[self.expected_first_series_name]

        data_shape = series.data.shape
        assert data_shape == (self.expected_number_of_frames, 3)

        rate = series.rate
        assert rate == self.expected_rate

        starting_time = series.get_starting_time()
        assert starting_time == self.expected_starting_time

        first_position = series.data[0]
        assert_array_equal(first_position, self.expected_first_position)

        first_confidence = series.confidence[0]
        assert first_confidence == self.expected_first_confidence
        nwbfile.read_io.close()


class TestAniposeInterfaceWithoutTransformColumns(PoseEstimationInterfaceTestMixin):
    """Points with an unknown reference frame, from a pose-3d CSV without the `M_*` and `center_*` columns.

    The paper mouse triangulated by Anipose 0.5.2, which predates those columns.
    """

    data_interface_cls = AniposeInterface
    interface_kwargs = dict(
        file_path=str(
            ANIPOSE_DATA_PATH
            / "binary_data_layout"
            / "without_transform_columns_version_0_5_2"
            / "020920_preDTreaches_day2"
            / "JiDT12"
            / "pose-3d"
            / MOUSE_FILE_NAME
        ),
        calibration_file_path=str(
            ANIPOSE_DATA_PATH
            / "binary_data_layout"
            / "without_transform_columns_version_0_5_2"
            / "020920_preDTreaches_day2"
            / "JiDT12"
            / "calibration"
            / "calibration.toml"
        ),
        sampling_rate=200.0,
    )
    save_directory = OUTPUT_PATH

    expected_temporal_alignment_keys = ("anipose",)
    expected_keypoint_names = ["l-base", "l-edge", "l-middle", "r-base", "r-edge", "r-middle"]
    # Rows of the pose-3d CSV
    expected_number_of_frames = 112
    expected_camera_names = ["cam1", "cam2"]
    expected_rate = 200.0
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSeriesLBase"
    # Frame 0 of keypoint l-base: l-base_x, l-base_y, l-base_z and l-base_score
    expected_first_position = [3.718712567602676, 23.39811090916537, 645.528881281094]
    expected_first_confidence = 0.9983834624290466
    # The file does not record the frame transform, so the pose writer fills the field ndx-pose requires
    expected_reference_frame = "unknown"

    def check_extracted_metadata(self, metadata: dict):
        container_entry = metadata["Pose"]["MultiCameraPoseEstimations"]["anipose"]

        keypoint_names = metadata["Pose"]["Skeletons"]["anipose"]["nodes"]
        assert keypoint_names == self.expected_keypoint_names

        camera_names = [
            metadata["Pose"]["PoseEstimations"][key]["device_metadata_key"]
            for key in container_entry["pose_estimation_metadata_keys"]
        ]
        assert camera_names == self.expected_camera_names

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        container = nwbfile.processing["behavior"]["PoseEstimationAnipose"]
        series = container.pose_estimation_series[self.expected_first_series_name]

        data_shape = series.data.shape
        assert data_shape == (self.expected_number_of_frames, 3)

        rate = series.rate
        assert rate == self.expected_rate

        starting_time = series.get_starting_time()
        assert starting_time == self.expected_starting_time

        first_position = series.data[0]
        assert_array_equal(first_position, self.expected_first_position)

        first_confidence = series.confidence[0]
        assert first_confidence == self.expected_first_confidence

        # Every keypoint is in the same frame
        reference_frames = {
            keypoint_series.reference_frame for keypoint_series in container.pose_estimation_series.values()
        }
        assert reference_frames == {self.expected_reference_frame}
        nwbfile.read_io.close()


class TestAniposeInterfaceParenthesizedKeypointNames(PoseEstimationInterfaceTestMixin):
    """Keypoints named with parentheses, `pad(center)` among them kept as a keypoint and not read as the transform.

    A Cheese3D mouse face, converted with no calibration.
    """

    data_interface_cls = AniposeInterface
    interface_kwargs = dict(
        file_path=str(
            ANIPOSE_DATA_PATH
            / "keypoint_names"
            / "parenthesized"
            / "pose-3d"
            / "20231102_B15_3D-structure_anes_000_10-42-30.csv"
        ),
        # The CSV records no frame rate, so this one is only a test input
        sampling_rate=100.0,
    )
    save_directory = OUTPUT_PATH

    expected_temporal_alignment_keys = ("anipose",)
    # `pad(center)` is a keypoint, not the frame transform's `center_*` columns
    expected_keypoint_names = [
        "nose(bottom)",
        "nose(tip)",
        "nose(top)",
        "pad(top)(left)",
        "pad(side)(left)",
        "pad(center)",
        "pad(top)(right)",
        "pad(side)(right)",
        "lowerlip",
        "upperlip(left)",
        "upperlip(right)",
        "eye(front)(left)",
        "eye(top)(left)",
        "eye(back)(left)",
        "eye(bottom)(left)",
        "eye(front)(right)",
        "eye(top)(right)",
        "eye(back)(right)",
        "eye(bottom)(right)",
        "ear(base)(left)",
        "ear(top)(left)",
        "ear(tip)(left)",
        "ear(bottom)(left)",
        "ear(base)(right)",
        "ear(top)(right)",
        "ear(tip)(right)",
        "ear(bottom)(right)",
        "ref(head-post)",
    ]
    # Rows of the pose-3d CSV
    expected_number_of_frames = 300
    expected_rate = 100.0
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSeriesNoseBottom"
    # Frame 0 of keypoint nose(bottom): nose(bottom)_x, nose(bottom)_y, nose(bottom)_z and nose(bottom)_score
    expected_first_position = [0.9602760377116142, -9.289249638960847, 20.603071687685034]
    expected_first_confidence = 0.9997912049293518

    def check_extracted_metadata(self, metadata: dict):
        container_entry = metadata["Pose"]["MultiCameraPoseEstimations"]["anipose"]

        keypoint_names = metadata["Pose"]["Skeletons"]["anipose"]["nodes"]
        assert keypoint_names == self.expected_keypoint_names

        series_keypoint_names = list(container_entry["PoseEstimationSeries"])
        assert series_keypoint_names == self.expected_keypoint_names

        # No calibration is given, so no per-camera entry exists
        camera_pose_estimation_entries = dict(metadata["Pose"]["PoseEstimations"])
        assert camera_pose_estimation_entries == {}

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        container = nwbfile.processing["behavior"]["PoseEstimationAnipose"]
        series = container.pose_estimation_series[self.expected_first_series_name]

        data_shape = series.data.shape
        assert data_shape == (self.expected_number_of_frames, 3)

        rate = series.rate
        assert rate == self.expected_rate

        starting_time = series.get_starting_time()
        assert starting_time == self.expected_starting_time

        first_position = series.data[0]
        assert_array_equal(first_position, self.expected_first_position)

        first_confidence = series.confidence[0]
        assert first_confidence == self.expected_first_confidence
        nwbfile.read_io.close()


class TestAniposeCalibrationFiles:
    """The calibration files on gin without pose files of their own, read beside the paper mouse's pose-3d CSV."""

    file_path = MOUSE_SESSION_PATH / "pose-3d" / MOUSE_FILE_NAME

    def test_fisheye_cameras_say_so_in_their_description(self):
        calibration_file_path = (
            ANIPOSE_DATA_PATH / "acquisition_setup" / "fisheye_five_cameras" / "calibration" / "calibration.toml"
        )
        interface = AniposeInterface(
            file_path=self.file_path, calibration_file_path=calibration_file_path, sampling_rate=200.0
        )
        devices = interface.get_metadata()["Devices"]

        expected_camera_names = [
            "CAMERA_192_168_10_14",
            "CAMERA_192_168_10_18",
            "CAMERA_192_168_10_20",
            "CAMERA_192_168_10_32",
            "CAMERA_192_168_10_38",
        ]
        camera_names = list(devices)
        assert camera_names == expected_camera_names

        expected_descriptions = [
            "Fisheye lens model (OpenCV fisheye): the distortion coefficients are k1, k2, k3 and k4.",
            "Fisheye lens model (OpenCV fisheye): the distortion coefficients are k1, k2, k3 and k4.",
            "Fisheye lens model (OpenCV fisheye): the distortion coefficients are k1, k2, k3 and k4.",
            "Fisheye lens model (OpenCV fisheye): the distortion coefficients are k1, k2, k3 and k4.",
            "Fisheye lens model (OpenCV fisheye): the distortion coefficients are k1, k2, k3 and k4.",
        ]
        descriptions = [device["description"] for device in devices.values()]
        assert descriptions == expected_descriptions

        # The `dist` list of each camera in the calibration file holds k1 to k4
        expected_numbers_of_distortion_coefficients = [4, 4, 4, 4, 4]
        numbers_of_distortion_coefficients = [len(device["distortion_coefficients"]) for device in devices.values()]
        assert numbers_of_distortion_coefficients == expected_numbers_of_distortion_coefficients

    def test_twelve_cameras_keep_the_order_of_the_file(self):
        calibration_file_path = (
            ANIPOSE_DATA_PATH / "acquisition_setup" / "twelve_cameras" / "calibration" / "calibration.toml"
        )
        interface = AniposeInterface(
            file_path=self.file_path, calibration_file_path=calibration_file_path, sampling_rate=200.0
        )
        devices = interface.get_metadata()["Devices"]

        # The tables cam_0 to cam_11 in file order, not sorted as strings (cam_0, cam_1, cam_10, ...)
        expected_camera_names = [
            "cam088",
            "cam091",
            "cam574",
            "cam581",
            "cam592",
            "cam593",
            "cam678",
            "cam680",
            "cam712",
            "cam746",
            "cam898",
            "cam899",
        ]
        camera_names = list(devices)
        assert camera_names == expected_camera_names

    def test_matlab_written_calibration(self):
        calibration_file_path = (
            ANIPOSE_DATA_PATH
            / "calibration_writer"
            / "matlab_without_metadata_table"
            / "calibration"
            / "calibration.toml"
        )
        interface = AniposeInterface(
            file_path=self.file_path, calibration_file_path=calibration_file_path, sampling_rate=200.0
        )
        devices = interface.get_metadata()["Devices"]

        expected_camera_names = ["1", "2", "3", "4", "5", "6", "7", "8"]
        camera_names = list(devices)
        assert camera_names == expected_camera_names

        # Camera "1": `matrix` of the calibration file, with its skew term
        expected_first_intrinsic_matrix = [
            [1532.121059, 0.001715, 621.975895],
            [0.0, 1531.009154, 371.073227],
            [0.0, 0.0, 1.0],
        ]
        first_intrinsic_matrix = devices["1"]["intrinsic_matrix"]
        assert_array_equal(first_intrinsic_matrix, expected_first_intrinsic_matrix)

        # Camera "1": `translation` of the calibration file, in metres
        expected_first_translation_vector = [-0.274234, 0.845163, 5.908844]
        first_translation_vector = devices["1"]["translation_vector"]
        assert_array_equal(first_translation_vector, expected_first_translation_vector)

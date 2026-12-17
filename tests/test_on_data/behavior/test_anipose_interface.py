import numpy as np
from numpy.testing import assert_array_equal
from pynwb import read_nwb

from neuroconv.datainterfaces import AniposeInterface
from neuroconv.tools.testing.data_interface_mixins import (
    MultiCameraPoseEstimationInterfaceTestMixin,
)

try:
    from ..setup_paths import BEHAVIOR_DATA_PATH, OUTPUT_PATH
except ImportError:
    from setup_paths import BEHAVIOR_DATA_PATH, OUTPUT_PATH

ANIPOSE_DATA_PATH = BEHAVIOR_DATA_PATH / "anipose"
MOUSE_SESSION_PATH = ANIPOSE_DATA_PATH / "pose_input_format" / "deeplabcut_h5" / "020920_preDTreaches_day2" / "JiDT12"
MOUSE_FILE_NAME = "preDT2_JiDT12_reach14_miss.csv"
FLY_FILE_NAME = "05272019_fly1_0 R3C2  str-cw-0.03 sec.csv"


class TestAniposeInterfaceOptimizationReflectedAxes(MultiCameraPoseEstimationInterfaceTestMixin):
    """Points in axes that reflect the calibration's world frame, with the transform stated in their reference frame.

    The paper fly: six cameras, spatiotemporal optimization.
    """

    data_interface_cls = AniposeInterface
    expected_session_start_time = None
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
    # Per camera of the calibration.toml: `matrix`, the rotation matrix of the Rodrigues vector `rotation` as
    # `cv2.Rodrigues` computes it, `translation`, and `distortions`
    expected_camera_setup = {
        "A": dict(
            intrinsic_matrix=[[83630.82401000882, 0.0, 416.0], [0.0, 83630.82401000882, 316.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.784842963317389, -0.14043416417599902, 0.6035725047277817],
                [-0.02578175293359814, 0.9657406808970751, 0.25822517010571333],
                [-0.619158157619562, -0.2182273649033096, 0.7543341388671915],
            ],
            translation_vector=[-1.346478745000883, -1.281072614112934, 272.5000926682519],
            distortion_coefficients=[-382.2615185185141, 0.0, 0.0, 0.0, 0.0],
        ),
        "B": dict(
            intrinsic_matrix=[[28566.13948406662, 0.0, 416.0], [0.0, 28566.13948406662, 316.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.9628095611951194, 0.13515443465403476, 0.2339466342237262],
                [-0.12583965389541252, 0.9905597589749203, -0.05436676748741428],
                [-0.2390860313333769, 0.022905080067444093, 0.9707281941554802],
            ],
            translation_vector=[1.282685678143543, 0.1697268702256969, 116.7999635710155],
            distortion_coefficients=[-193.9798509054391, 0.0, 0.0, 0.0, 0.0],
        ),
        "C": dict(
            intrinsic_matrix=[[51249.7799166655, 0.0, 416.0], [0.0, 51249.7799166655, 316.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.7705421056936093, 0.3988654131685639, -0.4971631980860303],
                [-0.3801036884690447, 0.9136792194108374, 0.14391480128544878],
                [0.511650319422832, 0.07808115134059934, 0.8556385244014205],
            ],
            translation_vector=[3.176364103707726, -1.512155274426663, 114.6052336212577],
            distortion_coefficients=[-926.4216760508087, 0.0, 0.0, 0.0, 0.0],
        ),
        "D": dict(
            intrinsic_matrix=[[185362.3807158913, 0.0, 416.0], [0.0, 185362.3807158913, 316.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [-0.1545273615494387, 0.4787170570106803, -0.8642634285098507],
                [-0.961418895648718, -0.2743658771569141, 0.019926679139198877],
                [-0.22758515246423378, 0.8339984081393381, 0.5026446593756678],
            ],
            translation_vector=[2.512258200477775, -1.974674007558714, 610.842142994706],
            distortion_coefficients=[-12321.80037437405, 0.0, 0.0, 0.0, 0.0],
        ),
        "E": dict(
            intrinsic_matrix=[[19001.46361153924, 0.0, 416.0], [0.0, 19001.46361153924, 316.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [-0.9412277547035733, -0.007224867523966727, -0.33769529914544427],
                [-0.29641345779986494, 0.49703674657395747, 0.8155326692354531],
                [0.16195485732387785, 0.8676994144543583, -0.4699663289479002],
            ],
            translation_vector=[-0.7129205808380553, -3.562537326342272, 72.12305946638604],
            distortion_coefficients=[-64.16426932835044, 0.0, 0.0, 0.0, 0.0],
        ),
        "F": dict(
            intrinsic_matrix=[[81194.35298572075, 0.0, 416.0], [0.0, 81194.35298572075, 316.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [-0.7766527191813417, -0.4632096617233578, 0.4269043957074701],
                [-0.13903267123060475, 0.7870382747503335, 0.6010330027614958],
                [-0.6143943929746676, 0.40744025741714585, -0.6756566927938621],
            ],
            translation_vector=[-2.227337804740284, -2.056692098411848, 380.8449544143373],
            distortion_coefficients=[2036.230541611134, 0.0, 0.0, 0.0, 0.0],
        ),
    }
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


class TestAniposeInterfaceOptimizationWithoutAxes(MultiCameraPoseEstimationInterfaceTestMixin):
    """Points in the calibration's world frame, from a session whose Anipose config sets no axes.

    The marmoset: two cameras named "1" and "2", spatiotemporal optimization.
    """

    data_interface_cls = AniposeInterface
    expected_session_start_time = None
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
    # Per camera of the calibration.toml: `matrix`, the rotation matrix of the Rodrigues vector `rotation` as
    # `cv2.Rodrigues` computes it, `translation`, and `distortions`
    expected_camera_setup = {
        "1": dict(
            intrinsic_matrix=[[2408.31086, 0.0, 744.606275], [0.0, 2410.48885, 521.416025], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.9191874334800237, 0.0192889298274984, -0.3933476824877919],
                [-0.2101280725773454, 0.868766567318383, -0.4484315383921647],
                [0.3330775514010766, 0.49484602524011795, 0.8026124569533666],
            ],
            translation_vector=[-4.30049433, 1.40030132, 34.64523522],
            distortion_coefficients=[-0.295935491, -0.682596812, -0.0018305334, -0.0019563378, -2.45871901],
        ),
        "2": dict(
            intrinsic_matrix=[[1618.88246, 0.0, 787.789688], [0.0, 1604.08944, 556.23672], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.5783287728213994, -0.1816467169399556, 0.7953240224913554],
                [0.4772849559255308, 0.8659760821067362, -0.14927992519502237],
                [-0.6616153726857157, 0.46592906696621, 0.5875161301461762],
            ],
            translation_vector=[-7.1677885, -5.4567031, 33.9316818],
            distortion_coefficients=[-0.34279323, -0.55180567, 0.00208599118, -0.00220793974, 5.36952758],
        ),
    }
    expected_rate = 200.0
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSeriesHandD"
    # Frame 0 of keypoint hand_d: hand_d_x, hand_d_y, hand_d_z and hand_d_score
    expected_first_position = [8.53072311888649, 6.1531985167026155, 0.7558163066758957]
    expected_first_confidence = 0.879741273565824
    # The `M_*` columns hold the identity and the `center_*` columns zeros
    expected_reference_frame = "The world frame of the camera calibration that Anipose triangulated with."


class TestAniposeInterfaceRansacNonOrthogonalAxes(MultiCameraPoseEstimationInterfaceTestMixin):
    """Points in axes whose transform is not orthogonal, with the transform stated as given in their reference frame.

    The paper fly triangulated with RANSAC by Anipose 1.1.24, the current release.
    """

    data_interface_cls = AniposeInterface
    expected_session_start_time = None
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
    # Per camera of the calibration.toml: `matrix`, the rotation matrix of the Rodrigues vector `rotation` as
    # `cv2.Rodrigues` computes it, `translation`, and `distortions`
    expected_camera_setup = {
        "A": dict(
            intrinsic_matrix=[[83630.82401000882, 0.0, 416.0], [0.0, 83630.82401000882, 316.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.784842963317389, -0.14043416417599902, 0.6035725047277817],
                [-0.02578175293359814, 0.9657406808970751, 0.25822517010571333],
                [-0.619158157619562, -0.2182273649033096, 0.7543341388671915],
            ],
            translation_vector=[-1.346478745000883, -1.281072614112934, 272.5000926682519],
            distortion_coefficients=[-382.2615185185141, 0.0, 0.0, 0.0, 0.0],
        ),
        "B": dict(
            intrinsic_matrix=[[28566.13948406662, 0.0, 416.0], [0.0, 28566.13948406662, 316.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.9628095611951194, 0.13515443465403476, 0.2339466342237262],
                [-0.12583965389541252, 0.9905597589749203, -0.05436676748741428],
                [-0.2390860313333769, 0.022905080067444093, 0.9707281941554802],
            ],
            translation_vector=[1.282685678143543, 0.1697268702256969, 116.7999635710155],
            distortion_coefficients=[-193.9798509054391, 0.0, 0.0, 0.0, 0.0],
        ),
        "C": dict(
            intrinsic_matrix=[[51249.7799166655, 0.0, 416.0], [0.0, 51249.7799166655, 316.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.7705421056936093, 0.3988654131685639, -0.4971631980860303],
                [-0.3801036884690447, 0.9136792194108374, 0.14391480128544878],
                [0.511650319422832, 0.07808115134059934, 0.8556385244014205],
            ],
            translation_vector=[3.176364103707726, -1.512155274426663, 114.6052336212577],
            distortion_coefficients=[-926.4216760508087, 0.0, 0.0, 0.0, 0.0],
        ),
        "D": dict(
            intrinsic_matrix=[[185362.3807158913, 0.0, 416.0], [0.0, 185362.3807158913, 316.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [-0.1545273615494387, 0.4787170570106803, -0.8642634285098507],
                [-0.961418895648718, -0.2743658771569141, 0.019926679139198877],
                [-0.22758515246423378, 0.8339984081393381, 0.5026446593756678],
            ],
            translation_vector=[2.512258200477775, -1.974674007558714, 610.842142994706],
            distortion_coefficients=[-12321.80037437405, 0.0, 0.0, 0.0, 0.0],
        ),
        "E": dict(
            intrinsic_matrix=[[19001.46361153924, 0.0, 416.0], [0.0, 19001.46361153924, 316.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [-0.9412277547035733, -0.007224867523966727, -0.33769529914544427],
                [-0.29641345779986494, 0.49703674657395747, 0.8155326692354531],
                [0.16195485732387785, 0.8676994144543583, -0.4699663289479002],
            ],
            translation_vector=[-0.7129205808380553, -3.562537326342272, 72.12305946638604],
            distortion_coefficients=[-64.16426932835044, 0.0, 0.0, 0.0, 0.0],
        ),
        "F": dict(
            intrinsic_matrix=[[81194.35298572075, 0.0, 416.0], [0.0, 81194.35298572075, 316.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [-0.7766527191813417, -0.4632096617233578, 0.4269043957074701],
                [-0.13903267123060475, 0.7870382747503335, 0.6010330027614958],
                [-0.6143943929746676, 0.40744025741714585, -0.6756566927938621],
            ],
            translation_vector=[-2.227337804740284, -2.056692098411848, 380.8449544143373],
            distortion_coefficients=[2036.230541611134, 0.0, 0.0, 0.0, 0.0],
        ),
    }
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


class TestAniposeInterfaceHyphenatedNamesMissingPoints(MultiCameraPoseEstimationInterfaceTestMixin):
    """Positions of hyphenated keypoints with half the points missing, written as NaN.

    The paper mouse: two cameras, plain triangulation.
    """

    data_interface_cls = AniposeInterface
    expected_session_start_time = None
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
    # Per camera of the calibration.toml: `matrix`, the rotation matrix of the Rodrigues vector `rotation` as
    # `cv2.Rodrigues` computes it, `translation`, and `distortions`
    expected_camera_setup = {
        "cam1": dict(
            intrinsic_matrix=[[2485.950274473837, 0.0, 512.0], [0.0, 2485.950274473837, 384.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.9603935654827112, 0.22846625204366433, -0.15952232149930118],
                [-0.21227336835581567, 0.9707361016963908, 0.11230065872545344],
                [0.18051098710682895, -0.0739904895267994, 0.9807860067279217],
            ],
            translation_vector=[91.1988779874646, -72.90394960179236, -403.6933569731253],
            distortion_coefficients=[-0.1571633978596249, 0.0, 0.0, 0.0, 0.0],
        ),
        "cam2": dict(
            intrinsic_matrix=[[2621.575666944569, 0.0, 512.0], [0.0, 2621.575666944569, 384.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.6228245836171408, 0.033525217028993214, 0.7816428838448501],
                [-0.043741838541722707, 0.9990108834505516, -0.00799414212648245],
                [-0.7811377532824315, -0.029211548581125284, 0.6236749921444401],
            ],
            translation_vector=[-486.2412326015878, -8.682945360190255, -204.9069068457088],
            distortion_coefficients=[-0.1371355266458318, 0.0, 0.0, 0.0, 0.0],
        ),
    }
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

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        container = nwbfile.processing["behavior"]["PoseEstimationAnipose"]

        positions = np.stack([keypoint_series.data[:] for keypoint_series in container.pose_estimation_series.values()])
        fraction_of_missing_positions = np.isnan(positions).mean()
        assert fraction_of_missing_positions == self.expected_fraction_of_missing_positions
        nwbfile.read_io.close()


class TestAniposeInterfaceWithoutTransformColumns(MultiCameraPoseEstimationInterfaceTestMixin):
    """Points with an unknown reference frame, from a pose-3d CSV without the `M_*` and `center_*` columns.

    The paper mouse triangulated by Anipose 0.5.2, which predates those columns.
    """

    data_interface_cls = AniposeInterface
    expected_session_start_time = None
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
    # Per camera of the calibration.toml: `matrix`, the rotation matrix of the Rodrigues vector `rotation` as
    # `cv2.Rodrigues` computes it, `translation`, and `distortions`
    expected_camera_setup = {
        "cam1": dict(
            intrinsic_matrix=[[2485.950274473837, 0.0, 512.0], [0.0, 2485.950274473837, 384.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.9603935654827112, 0.22846625204366433, -0.15952232149930118],
                [-0.21227336835581567, 0.9707361016963908, 0.11230065872545344],
                [0.18051098710682895, -0.0739904895267994, 0.9807860067279217],
            ],
            translation_vector=[91.1988779874646, -72.90394960179236, -403.6933569731253],
            distortion_coefficients=[-0.1571633978596249, 0.0, 0.0, 0.0, 0.0],
        ),
        "cam2": dict(
            intrinsic_matrix=[[2621.575666944569, 0.0, 512.0], [0.0, 2621.575666944569, 384.0], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.6228245836171408, 0.033525217028993214, 0.7816428838448501],
                [-0.043741838541722707, 0.9990108834505516, -0.00799414212648245],
                [-0.7811377532824315, -0.029211548581125284, 0.6236749921444401],
            ],
            translation_vector=[-486.2412326015878, -8.682945360190255, -204.9069068457088],
            distortion_coefficients=[-0.1371355266458318, 0.0, 0.0, 0.0, 0.0],
        ),
    }
    expected_rate = 200.0
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSeriesLBase"
    # Frame 0 of keypoint l-base: l-base_x, l-base_y, l-base_z and l-base_score
    expected_first_position = [3.718712567602676, 23.39811090916537, 645.528881281094]
    expected_first_confidence = 0.9983834624290466
    # The file does not record the frame transform, so the pose writer fills the field ndx-pose requires
    expected_reference_frame = "unknown"


class TestAniposeInterfaceParenthesizedKeypointNames(MultiCameraPoseEstimationInterfaceTestMixin):
    """Keypoints named with parentheses, `pad(center)` among them kept as a keypoint and not read as the transform.

    A Cheese3D mouse face.
    """

    data_interface_cls = AniposeInterface
    expected_session_start_time = None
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
    # No calibration is given
    expected_camera_setup = None
    expected_rate = 100.0
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSeriesNoseBottom"
    # Frame 0 of keypoint nose(bottom): nose(bottom)_x, nose(bottom)_y, nose(bottom)_z and nose(bottom)_score
    expected_first_position = [0.9602760377116142, -9.289249638960847, 20.603071687685034]
    expected_first_confidence = 0.9997912049293518
    # M and center are the `M_*` and `center_*` columns of frame 0, not the columns of the keypoint `pad(center)`
    expected_reference_frame = (
        "The world frame of the camera calibration that Anipose triangulated with, transformed by the axes set in "
        "the Anipose config: each point is X @ M.T - center, where X is the point in the calibration frame, "
        "M = [[-0.9979247084912395, 0.064050283637288, -0.006620977923085717], "
        "[0.025067170136008097, 0.4811379411628233, 0.876286436363688], "
        "[0.0593119984830005, 0.8743019173829955, -0.48174499903618095]] "
        "and center = [-0.7555083483460601, 66.27476531405773, -50.11872852005378]."
    )


class TestAniposeInterfaceFisheyeCamerasWithFarOffPoints(MultiCameraPoseEstimationInterfaceTestMixin):
    """Fisheye cameras, and the reprojection error and number of cameras of each point, which flag the points
    Anipose triangulated far off.

    Five generated fisheye cameras, plain triangulation by Anipose 1.1.24 with aniposelib 0.7.2. Where camera
    `CAMERA_192_168_10_32` missed a point, aniposelib triangulated it from (-1e6, -1e6), see
    https://github.com/lambdaloop/aniposelib/issues/30.
    """

    data_interface_cls = AniposeInterface
    expected_session_start_time = None
    interface_kwargs = dict(
        file_path=str(
            ANIPOSE_DATA_PATH
            / "acquisition_setup"
            / "fisheye_five_cameras_triangulated_version_1_1_24"
            / "session_01"
            / "pose-3d"
            / "recording_01.csv"
        ),
        calibration_file_path=str(
            ANIPOSE_DATA_PATH
            / "acquisition_setup"
            / "fisheye_five_cameras_triangulated_version_1_1_24"
            / "calibration"
            / "calibration.toml"
        ),
        # The frames were generated at a nominal 30 fps
        sampling_rate=30.0,
    )
    save_directory = OUTPUT_PATH

    expected_temporal_alignment_keys = ("anipose",)
    expected_keypoint_names = ["nose", "left_ear", "right_ear", "neck", "back", "tail_base"]
    # Rows of the pose-3d CSV
    expected_number_of_frames = 100
    # Per camera of the calibration.toml: `matrix`, the rotation matrix of the Rodrigues vector `rotation` as
    # `cv2.Rodrigues` computes it, `translation`, and the four `distortions` of the fisheye model
    expected_camera_setup = {
        "CAMERA_192_168_10_14": dict(
            intrinsic_matrix=[[841.8251649290416, 0.0, 959.5], [0.0, 841.8251649290416, 539.5], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.9989462585854456, -0.02860280644104224, 0.035892226482014705],
                [0.02995630713148255, 0.9988378468598511, -0.037756792017077906],
                [-0.03477056400440254, 0.03879220468177676, 0.9986421645087609],
            ],
            translation_vector=[-0.13879386603167532, 0.12118513472850695, -0.38706479500130875],
            distortion_coefficients=[0.18458123014046396, 0.0, 0.0, 0.0],
        ),
        "CAMERA_192_168_10_18": dict(
            intrinsic_matrix=[[875.0969465248666, 0.0, 959.5], [0.0, 875.0969465248666, 539.5], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.8367659141204817, -0.2682729238396773, 0.4773389186946999],
                [0.14662886982659037, 0.9497005016267976, 0.27671091728225294],
                [-0.5275630573680188, -0.1615505974743508, 0.8340135640121141],
            ],
            translation_vector=[-2.9761897232024945, -0.45397043218489375, -0.542057892878073],
            distortion_coefficients=[0.08070586829528255, 0.0, 0.0, 0.0],
        ),
        "CAMERA_192_168_10_20": dict(
            intrinsic_matrix=[[879.7258896572542, 0.0, 959.5], [0.0, 879.7258896572542, 539.5], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.1652897673452463, 0.4254647729673179, -0.8897522238099903],
                [-0.462938956802744, 0.8300683545440526, 0.3109245070092037],
                [0.8708425891545163, 0.3605083268780319, 0.3341660233570444],
            ],
            translation_vector=[3.8281928892197463, -0.7835358369610753, 1.6233685527222617],
            distortion_coefficients=[-0.015572975246351997, 0.0, 0.0, 0.0],
        ),
        "CAMERA_192_168_10_32": dict(
            intrinsic_matrix=[[863.9157725238266, 0.0, 959.5], [0.0, 863.9157725238266, 539.5], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [0.2405649068306076, -0.4597432407328585, 0.8548477514750974],
                [0.37999737847041287, 0.855022152221922, 0.3529009939988922],
                [-0.8931576109272064, 0.23994430981009174, 0.3803895506353504],
            ],
            translation_vector=[-3.9167182553160185, -1.3388716665972897, 2.3767670181106153],
            distortion_coefficients=[-0.1539080161193356, 0.0, 0.0, 0.0],
        ),
        "CAMERA_192_168_10_38": dict(
            intrinsic_matrix=[[885.5195005258331, 0.0, 959.5], [0.0, 885.5195005258331, 539.5], [0.0, 0.0, 1.0]],
            rotation_matrix=[
                [-0.8526395908095236, -0.2564996836704743, 0.45520725000939377],
                [0.2069747678148003, 0.6341379786066168, 0.7450036708478177],
                [-0.4797574112738412, 0.7294360399415843, -0.487602184123658],
            ],
            translation_vector=[-2.3088846447942513, -2.587946202946848, 5.355041870300377],
            distortion_coefficients=[0.056210788114123784, 0.0, 0.0, 0.0],
        ),
    }
    expected_rate = 30.0
    expected_starting_time = 0.0
    expected_first_series_name = "PoseEstimationSeriesNose"
    # Frame 0 of keypoint nose: nose_x, nose_y, nose_z and nose_score
    expected_first_position = [-0.06494552485297282, -0.7937713864799928, 4.814035847854131]
    expected_first_confidence = 0.9118977564501425
    # The `M_*` columns hold the identity and the `center_*` columns zeros
    expected_reference_frame = "The world frame of the camera calibration that Anipose triangulated with."

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        behavior_module = nwbfile.processing["behavior"]
        container = behavior_module["PoseEstimationAnipose"]
        reprojection_error = behavior_module["ReprojectionErrorAnipose"]
        number_of_cameras = behavior_module["NumberOfCamerasAnipose"]

        # Every camera table of the calibration.toml has `fisheye = true`
        expected_camera_descriptions = {
            "CAMERA_192_168_10_14": (
                "Fisheye lens model (OpenCV fisheye): the distortion coefficients are k1, k2, k3 and k4."
            ),
            "CAMERA_192_168_10_18": (
                "Fisheye lens model (OpenCV fisheye): the distortion coefficients are k1, k2, k3 and k4."
            ),
            "CAMERA_192_168_10_20": (
                "Fisheye lens model (OpenCV fisheye): the distortion coefficients are k1, k2, k3 and k4."
            ),
            "CAMERA_192_168_10_32": (
                "Fisheye lens model (OpenCV fisheye): the distortion coefficients are k1, k2, k3 and k4."
            ),
            "CAMERA_192_168_10_38": (
                "Fisheye lens model (OpenCV fisheye): the distortion coefficients are k1, k2, k3 and k4."
            ),
        }
        camera_descriptions = {
            camera_pose_estimation.device.name: camera_pose_estimation.device.description
            for camera_pose_estimation in container.pose_estimations.values()
        }
        assert camera_descriptions == expected_camera_descriptions

        expected_reprojection_error_description = (
            "The reprojection error of each 3D point, from the '_error' columns of the Anipose pose-3d CSV: the mean "
            "distance between the 2D detections of the point and its projection into the cameras that detected it. "
            "One column per keypoint, in the order of the skeleton nodes."
        )
        reprojection_error_description = reprojection_error.description
        assert reprojection_error_description == expected_reprojection_error_description

        expected_reprojection_error_unit = "pixels"
        reprojection_error_unit = reprojection_error.unit
        assert reprojection_error_unit == expected_reprojection_error_unit

        # The pose times: frame index over the sampling rate
        expected_reprojection_error_rate = 30.0
        reprojection_error_rate = reprojection_error.rate
        assert reprojection_error_rate == expected_reprojection_error_rate

        # Frame 0 of the `_error` columns. The tail base is one of the points camera `CAMERA_192_168_10_32` missed,
        # triangulated far off.
        expected_first_reprojection_errors = [
            1.262916765327955,
            0.8440288178550228,
            0.978038711980522,
            1.3700135875297044,
            1.1078181474227973,
            814.2619932247487,
        ]
        first_reprojection_errors = reprojection_error.data[0, :]
        assert_array_equal(first_reprojection_errors, expected_first_reprojection_errors)

        # Frame 60 of `tail_base_error`: NaN, while `tail_base_x`, `_y` and `_z` are finite
        expected_tail_base_reprojection_error_at_frame_60 = np.nan
        tail_base_reprojection_error_at_frame_60 = reprojection_error.data[60, 5]
        assert_array_equal(tail_base_reprojection_error_at_frame_60, expected_tail_base_reprojection_error_at_frame_60)

        expected_number_of_cameras_description = (
            "The number of cameras whose 2D detections Anipose triangulated each 3D point from, from the '_ncams' "
            "columns of the Anipose pose-3d CSV. One column per keypoint, in the order of the skeleton nodes."
        )
        number_of_cameras_description = number_of_cameras.description
        assert number_of_cameras_description == expected_number_of_cameras_description

        expected_number_of_cameras_unit = "cameras"
        number_of_cameras_unit = number_of_cameras.unit
        assert number_of_cameras_unit == expected_number_of_cameras_unit

        # The pose times: frame index over the sampling rate
        expected_number_of_cameras_rate = 30.0
        number_of_cameras_rate = number_of_cameras.rate
        assert number_of_cameras_rate == expected_number_of_cameras_rate

        # Frame 0 of the `_ncams` columns
        expected_first_numbers_of_cameras = [4.0, 5.0, 5.0, 5.0, 5.0, 4.0]
        first_numbers_of_cameras = number_of_cameras.data[0, :]
        assert_array_equal(first_numbers_of_cameras, expected_first_numbers_of_cameras)

        # Frame 60 of `tail_base_ncams`: NaN, while `tail_base_x`, `_y` and `_z` are finite
        expected_tail_base_number_of_cameras_at_frame_60 = np.nan
        tail_base_number_of_cameras_at_frame_60 = number_of_cameras.data[60, 5]
        assert_array_equal(tail_base_number_of_cameras_at_frame_60, expected_tail_base_number_of_cameras_at_frame_60)

        # Frame 60 of `tail_base_x`, `_y` and `_z`
        expected_tail_base_position_at_frame_60 = [4.588761269674214, -2.889891283172821, 6.349099077637597]
        tail_base_position_at_frame_60 = container.pose_estimation_series["PoseEstimationSeriesTailBase"].data[60, :]
        assert_array_equal(tail_base_position_at_frame_60, expected_tail_base_position_at_frame_60)
        nwbfile.read_io.close()

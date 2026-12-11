import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO, read_nwb
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.datainterfaces import DeepLabCutInterface

SCORER = "DLC_resnet50_testShuffle1_1000"
NUMBER_OF_FRAMES = 10


def _make_deeplabcut_dataframe(individuals: list[str] | None) -> pd.DataFrame:
    """Build the table DeepLabCut writes: one row per frame, one column per (bodypart, coordinate).

    A multi-animal project adds an ``individuals`` level to the columns, which DeepLabCut writes as a fourth
    header row in its CSV output.
    """
    bodyparts = ["nose", "tail"]
    coords = ["x", "y", "likelihood"]
    if individuals is None:
        columns = pd.MultiIndex.from_product([[SCORER], bodyparts, coords], names=["scorer", "bodyparts", "coords"])
    else:
        columns = pd.MultiIndex.from_product(
            [[SCORER], individuals, bodyparts, coords], names=["scorer", "individuals", "bodyparts", "coords"]
        )
    rng = np.random.default_rng(seed=0)
    return pd.DataFrame(rng.uniform(0.0, 1.0, size=(NUMBER_OF_FRAMES, len(columns))) * 100, columns=columns)


@pytest.mark.parametrize("suffix", [".h5", ".csv"])
@pytest.mark.parametrize("individuals", [None, ["mouse1", "mouse2"]], ids=["single_animal", "multi_animal"])
def test_conversion_writes_the_values_of_the_output_file(tmp_path, suffix, individuals):
    dataframe = _make_deeplabcut_dataframe(individuals=individuals)
    file_path = tmp_path / f"videoDLC_resnet50_testShuffle1_1000{suffix}"
    if suffix == ".h5":
        dataframe.to_hdf(file_path, key="df_with_missing", format="table", mode="w")
    else:
        dataframe.to_csv(file_path)
    subject_name = "ind1" if individuals is None else "mouse2"

    interface = DeepLabCutInterface(file_path=file_path, subject_name=subject_name, sampling_frequency=30.0)
    nwbfile = mock_NWBFile()
    interface.add_to_nwbfile(nwbfile=nwbfile)
    nwbfile_path = tmp_path / "test.nwb"
    with NWBHDF5IO(nwbfile_path, mode="w") as io:
        io.write(nwbfile)

    read_nwbfile = read_nwb(nwbfile_path)
    (pose_estimation,) = [
        container
        for container in read_nwbfile.processing["behavior"].data_interfaces.values()
        if container.neurodata_type == "PoseEstimation"
    ]
    animal = dataframe if individuals is None else dataframe.xs(subject_name, level="individuals", axis=1)
    for bodypart in ["nose", "tail"]:
        series = pose_estimation.pose_estimation_series[f"PoseEstimationSeries{bodypart.capitalize()}"]
        expected = animal.xs(bodypart, level="bodyparts", axis=1).droplevel("scorer", axis=1)
        np.testing.assert_array_equal(series.data[:], expected[["x", "y"]].to_numpy())
        np.testing.assert_array_equal(series.confidence[:], expected["likelihood"].to_numpy())

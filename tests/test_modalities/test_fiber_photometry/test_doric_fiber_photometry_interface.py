from datetime import datetime, timezone

import h5py
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from pynwb import NWBFile

from neuroconv.datainterfaces import DoricFiberPhotometryInterface


@pytest.mark.parametrize(
    "second_timestamps",
    [[0.001, 0.035, 0.068], [0.018, 0.051, 0.084], [0.001, 0.035]],
    ids=["shared", "offset", "shorter"],
)
def test_doric_multiple_streams_share_timestamps(tmp_path, second_timestamps):
    file_path = tmp_path / "test.doric"
    timestamps = [0.001, 0.035, 0.068]
    time_by_stream = {"EXC1": timestamps, "EXC2": second_timestamps}
    with h5py.File(file_path, "w") as file:
        for index, (stream, stream_times) in enumerate(time_by_stream.items()):
            group = file.create_group(f"DataAcquisition/{stream}")
            group["Time"] = stream_times
            group["ROI"] = np.arange(len(stream_times)) + 10 * index
    interface = DoricFiberPhotometryInterface(file_path=file_path, stream_names=["EXC1_ROI", "EXC2_ROI"])
    nwbfile = NWBFile(
        session_description="Doric test",
        identifier="test",
        session_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    if second_timestamps != timestamps:
        with pytest.raises(ValueError, match="EXC2_ROI.*EXC1_ROI.*separate interfaces"):
            interface.add_to_nwbfile(nwbfile=nwbfile)
        assert not nwbfile.acquisition
    else:
        interface.add_to_nwbfile(nwbfile=nwbfile, always_write_timestamps=True)
        series = nwbfile.acquisition["FiberPhotometryResponseSeries"]
        assert_array_equal(series.timestamps, timestamps)
        assert_array_equal(series.data, [[0, 10], [1, 11], [2, 12]])

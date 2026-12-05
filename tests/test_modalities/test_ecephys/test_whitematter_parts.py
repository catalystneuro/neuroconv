"""Verify consecutive WhiteMatter binary parts with synthetic recordings."""

from datetime import datetime, timezone

import numpy as np
import pytest
from pynwb import NWBHDF5IO

from neuroconv import NWBConverter
from neuroconv.datainterfaces.ecephys.whitematter.whitematterdatainterface import WhiteMatterRecordingInterface


def test_whitematter_binary_parts_keep_supplied_order(tmp_path):
    pytest.importorskip("spikeinterface")
    expected = np.arange(14, dtype=np.int16).reshape(7, 2)
    files = [tmp_path / "later-name.bin", tmp_path / "earlier-name.bin"]
    for file, frames in zip(files, (expected[:3], expected[3:])):
        file.write_bytes(b"header00" + frames.tobytes())

    options = dict(sampling_frequency=1000, num_channels=2, channel_ids=["a", "b"])
    interface = WhiteMatterRecordingInterface(file_path=files, **options)
    recording = interface.recording_extractor
    assert recording.get_num_segments() == 1
    np.testing.assert_array_equal(recording.get_traces(), expected)
    np.testing.assert_allclose(recording.get_times(), np.arange(7) / 1000)
    np.testing.assert_array_equal(recording.get_channel_ids(), ["a", "b"])

    metadata = interface.get_metadata()
    metadata["NWBFile"]["session_start_time"] = datetime(2020, 1, 1, tzinfo=timezone.utc)
    output = tmp_path / "parts.nwb"
    interface.run_conversion(nwbfile_path=output, metadata=metadata)
    with NWBHDF5IO(output, "r") as reader:
        series = reader.read().acquisition["ElectricalSeries"]
        assert series.starting_time == 0 and series.rate == 1000
        np.testing.assert_array_equal(series.data[:], expected)

    single = WhiteMatterRecordingInterface(file_path=files[0], **options).recording_extractor
    np.testing.assert_array_equal(single.get_traces(), expected[:3])


def test_whitematter_requires_at_least_one_part():
    pytest.importorskip("spikeinterface")
    with pytest.raises(ValueError, match="at least one WhiteMatter recording file"):
        WhiteMatterRecordingInterface(file_path=[], sampling_frequency=1000, num_channels=2)


def test_whitematter_converter_accepts_list_source_and_channel_exclusion(tmp_path):
    pytest.importorskip("spikeinterface")
    files = [tmp_path / "first.bin", tmp_path / "second.bin"]
    for i, path in enumerate(files):
        path.write_bytes(b"header00" + np.array([[i, 10 + i]], dtype=np.int16).tobytes())

    class Converter(NWBConverter):
        data_interface_classes = {"WhiteMatter": WhiteMatterRecordingInterface}

    converter = Converter(
        source_data={
            "WhiteMatter": dict(
                file_path=files,
                sampling_frequency=1000,
                num_channels=2,
                channel_ids=["a", "b"],
                channels_to_exclude=["b"],
            )
        }
    )
    recording = converter.data_interface_objects["WhiteMatter"].recording_extractor
    np.testing.assert_array_equal(recording.get_channel_ids(), ["a"])
    np.testing.assert_array_equal(recording.get_traces(), [[0], [1]])

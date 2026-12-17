import re
from datetime import datetime

import numpy as np
import pytest
from pynwb import read_nwb
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.datainterfaces import SpikeGLXNIDQAnalogInterface
from neuroconv.tools.testing.data_interface_mixins import DataInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH

# Eight analog channels, XA0 to XA7, and one digital word.
ANALOG_FOLDER = ECEPHY_DATA_PATH / "spikeglx" / "Noise4Sam_g0"
# One digital word and no analog channels at all.
DIGITAL_ONLY_FOLDER = ECEPHY_DATA_PATH / "spikeglx" / "DigitalChannelTest_g0"


class TestAllAnalogChannelsInOneSeries(DataInterfaceTestMixin):
    """With no groups, all the analog channels of the board are written as one series."""

    data_interface_cls = SpikeGLXNIDQAnalogInterface
    interface_kwargs = dict(folder_path=ANALOG_FOLDER, metadata_key="my_nidq")
    expected_session_start_time = datetime(2020, 11, 3, 10, 35, 10)
    expected_temporal_alignment_keys = ("my_nidq_analog_0",)

    def check_extracted_metadata(self, metadata: dict):
        expected_devices = {
            "spikeglx_nidq_device": {
                "name": "NidqBoard",
                "description": "A NIDQ board used in conjunction with SpikeGLX.",
            }
        }
        devices = metadata["Devices"]
        assert devices == expected_devices

        expected_time_series = {
            "my_nidq": {
                "analog": {
                    "name": "TimeSeriesNidqAnalog",
                    "description": (
                        "Analog data from the NIDQ board. Channels are "
                        "['XA0', 'XA1', 'XA2', 'XA3', 'XA4', 'XA5', 'XA6', 'XA7'] in that order."
                    ),
                }
            }
        }
        time_series = metadata["TimeSeries"]
        assert time_series == expected_time_series

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)

        # A custom metadata key preserves the default written series name.
        expected_series_names = ["TimeSeriesNidqAnalog"]
        series_names = list(nwbfile.acquisition)
        assert series_names == expected_series_names

        expected_device_names = ["NidqBoard"]
        device_names = list(nwbfile.devices)
        assert device_names == expected_device_names

        time_series = nwbfile.acquisition["TimeSeriesNidqAnalog"]

        # The binary file contains 60,864 samples and the metadata declares eight analog channels.
        expected_data_shape = (60_864, 8)
        data_shape = time_series.data.shape
        assert data_shape == expected_data_shape

        # The sampling rate comes from niSampRate in the .meta file.
        expected_rate = 11574.074074
        rate = time_series.rate
        assert rate == expected_rate

        # The .meta file gives firstSample as 68528, at 11574.074074 Hz.
        expected_starting_time = 68528 / 11574.074074
        starting_time = time_series.starting_time
        np.testing.assert_allclose(starting_time, expected_starting_time)


class TestAnalogChannelGroups(DataInterfaceTestMixin):
    """Groups with metadata are written as separate series with channels in the declared order."""

    data_interface_cls = SpikeGLXNIDQAnalogInterface
    interface_kwargs = dict(
        folder_path=ANALOG_FOLDER,
        analog_channel_groups={
            "audio": {"channels": ["XA3", "XA0"]},
            "nidq_analog": {"channels": ["XA4", "XA5", "XA6"]},
            "lever": {"channels": ["XA1"]},
        },
    )
    expected_session_start_time = datetime(2020, 11, 3, 10, 35, 10)
    expected_temporal_alignment_keys = ("spikeglx_nidq_audio_0", "spikeglx_nidq_nidq_analog_0", "spikeglx_nidq_lever_0")

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_keys = ["spikeglx_nidq"]
        metadata_keys = list(metadata["TimeSeries"])
        assert metadata_keys == expected_metadata_keys

        expected_audio_description = (
            "Analog data from the NIDQ board, group 'audio'. Channels are ['XA3', 'XA0'] in that order."
        )
        audio_description = metadata["TimeSeries"]["spikeglx_nidq"]["audio"]["description"]
        assert audio_description == expected_audio_description

    def edit_metadata(self, metadata: dict):
        del metadata["TimeSeries"]["spikeglx_nidq"]["lever"]
        return metadata

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)

        expected_series_names = {"Audio", "NidqAnalog"}
        series_names = set(nwbfile.acquisition)
        assert series_names == expected_series_names

        # The binary file contains 60,864 samples and this group selects three channels.
        expected_nidq_analog_shape = (60_864, 3)
        nidq_analog_shape = nwbfile.acquisition["NidqAnalog"].data.shape
        assert nidq_analog_shape == expected_nidq_analog_shape

        # Read the two source channels in the order selected by the audio group.
        expected_audio_traces = self.interface.recording_extractor.get_traces(channel_ids=["nidq#XA3", "nidq#XA0"])
        audio_traces = nwbfile.acquisition["Audio"].data[:]
        np.testing.assert_array_equal(audio_traces, expected_audio_traces)
        assert not np.array_equal(expected_audio_traces[:, 0], expected_audio_traces[:, 1])


def test_get_channel_names_are_the_analog_channels_of_the_board():
    interface = SpikeGLXNIDQAnalogInterface(folder_path=ANALOG_FOLDER)

    assert interface.get_channel_names() == ["XA0", "XA1", "XA2", "XA3", "XA4", "XA5", "XA6", "XA7"]


def test_recording_without_analog_channels_raises():
    expected_error = (
        f"The NIDQ stream in '{DIGITAL_ONLY_FOLDER}' has no analog channels (XA or MA). Its channels are ['XD0']."
    )
    with pytest.raises(ValueError, match=re.escape(expected_error)):
        SpikeGLXNIDQAnalogInterface(folder_path=DIGITAL_ONLY_FOLDER)


def test_group_naming_a_channel_that_is_not_analog_raises():
    expected_error = (
        "Analog group 'audio' names channels that the board did not record as analog: ['XD0']. "
        "Available analog channels: ['XA0', 'XA1', 'XA2', 'XA3', 'XA4', 'XA5', 'XA6', 'XA7']."
    )
    with pytest.raises(ValueError, match=re.escape(expected_error)):
        SpikeGLXNIDQAnalogInterface(
            folder_path=ANALOG_FOLDER, analog_channel_groups={"audio": {"channels": ["XA0", "XD0"]}}
        )


def test_group_without_channels_raises():
    expected_error = "Analog group 'audio' is missing the required 'channels' field."
    with pytest.raises(ValueError, match=re.escape(expected_error)):
        SpikeGLXNIDQAnalogInterface(folder_path=ANALOG_FOLDER, analog_channel_groups={"audio": {}})


def test_metadata_of_the_group_of_the_old_interface_raises():
    """`SpikeGLXNIDQInterface` keyed its group `nidq_analog`, and metadata written for it would write no series."""
    interface = SpikeGLXNIDQAnalogInterface(folder_path=ANALOG_FOLDER)
    metadata = interface.get_metadata()
    metadata["TimeSeries"]["spikeglx_nidq"] = {"nidq_analog": {"name": "TimeSeriesNIDQ"}}

    expected_error = (
        "metadata['TimeSeries']['spikeglx_nidq'] has the entry 'nidq_analog', the key that SpikeGLXNIDQInterface "
        "gave to the group with all the analog channels. SpikeGLXNIDQAnalogInterface names that group 'analog', "
        "so move the entry to metadata['TimeSeries']['spikeglx_nidq']['analog']."
    )
    with pytest.raises(ValueError, match=re.escape(expected_error)):
        interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=metadata, stub_test=True)

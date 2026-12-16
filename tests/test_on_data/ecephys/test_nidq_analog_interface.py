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
    interface_kwargs = dict(folder_path=ANALOG_FOLDER)
    expected_temporal_alignment_keys = ("spikeglx_nidq_analog_0",)

    def check_extracted_metadata(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2020, 11, 3, 10, 35, 10)
        assert metadata["Devices"] == {
            "spikeglx_nidq_device": {
                "name": "NidqBoard",
                "description": "A NIDQ board used in conjunction with SpikeGLX.",
            }
        }
        assert metadata["TimeSeries"] == {
            "spikeglx_nidq": {
                "analog": {
                    "name": "TimeSeriesNidqAnalog",
                    "description": (
                        "Analog data from the NIDQ board. Channels are "
                        "['XA0', 'XA1', 'XA2', 'XA3', 'XA4', 'XA5', 'XA6', 'XA7'] in that order."
                    ),
                }
            }
        }

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)

        assert list(nwbfile.acquisition) == ["TimeSeriesNidqAnalog"]
        assert list(nwbfile.devices) == ["NidqBoard"]

        time_series = nwbfile.acquisition["TimeSeriesNidqAnalog"]
        assert time_series.data.shape == (60_864, 8)
        # The file starts at sample 68528 of the run (firstSample in the .meta), at 11574.074074 Hz
        assert time_series.rate == 11574.074074
        np.testing.assert_allclose(time_series.starting_time, 68528 / 11574.074074)


class TestAnalogChannelGroups(DataInterfaceTestMixin):
    """Each group is written as its own series, named after the group, with its channels in the order listed."""

    data_interface_cls = SpikeGLXNIDQAnalogInterface
    interface_kwargs = dict(
        folder_path=ANALOG_FOLDER,
        analog_channel_groups={
            "audio": {"channels": ["XA3", "XA0"]},
            "accelerometer": {"channels": ["XA4", "XA5", "XA6"]},
        },
    )
    expected_temporal_alignment_keys = ("spikeglx_nidq_audio_0", "spikeglx_nidq_accelerometer_0")

    def check_extracted_metadata(self, metadata: dict):
        assert metadata["TimeSeries"] == {
            "spikeglx_nidq": {
                "audio": {
                    "name": "Audio",
                    "description": (
                        "Analog data from the NIDQ board, group 'audio'. Channels are ['XA3', 'XA0'] in that order."
                    ),
                },
                "accelerometer": {
                    "name": "Accelerometer",
                    "description": (
                        "Analog data from the NIDQ board, group 'accelerometer'. "
                        "Channels are ['XA4', 'XA5', 'XA6'] in that order."
                    ),
                },
            }
        }

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)

        assert set(nwbfile.acquisition) == {"Audio", "Accelerometer"}
        assert nwbfile.acquisition["Accelerometer"].data.shape == (60_864, 3)

        # The columns follow the list of the group and not the order of the file
        expected_traces = self.interface.recording_extractor.get_traces(channel_ids=["nidq#XA3", "nidq#XA0"])
        assert not np.array_equal(expected_traces[:, 0], expected_traces[:, 1])
        np.testing.assert_array_equal(nwbfile.acquisition["Audio"].data[:], expected_traces)


def test_get_channel_names_are_the_analog_channels_of_the_board():
    interface = SpikeGLXNIDQAnalogInterface(folder_path=ANALOG_FOLDER)

    assert interface.get_channel_names() == ["XA0", "XA1", "XA2", "XA3", "XA4", "XA5", "XA6", "XA7"]


def test_metadata_key_addresses_the_entries_and_does_not_rename_the_series():
    interface = SpikeGLXNIDQAnalogInterface(folder_path=ANALOG_FOLDER, metadata_key="my_nidq")

    time_series_metadata = interface.get_metadata()["TimeSeries"]
    assert set(time_series_metadata) == {"my_nidq"}
    assert time_series_metadata["my_nidq"]["analog"]["name"] == "TimeSeriesNidqAnalog"
    assert list(interface.temporal_alignment.keys()) == ["my_nidq_analog_0"]


def test_group_without_metadata_entry_is_not_written():
    interface = SpikeGLXNIDQAnalogInterface(
        folder_path=ANALOG_FOLDER,
        analog_channel_groups={"audio": {"channels": ["XA0"]}, "lever": {"channels": ["XA3"]}},
    )
    metadata = interface.get_metadata()
    del metadata["TimeSeries"]["spikeglx_nidq"]["lever"]

    nwbfile = mock_NWBFile()
    interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata, stub_test=True)

    assert list(nwbfile.acquisition) == ["Audio"]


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


def test_group_stated_as_nidq_analog_is_written_as_stated():
    interface = SpikeGLXNIDQAnalogInterface(
        folder_path=ANALOG_FOLDER, analog_channel_groups={"nidq_analog": {"channels": ["XA0"]}}
    )

    nwbfile = mock_NWBFile()
    interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata(), stub_test=True)

    assert list(nwbfile.acquisition) == ["NidqAnalog"]

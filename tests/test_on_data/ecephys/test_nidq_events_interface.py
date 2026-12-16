import re
from datetime import datetime

import numpy as np
import pytest
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.datainterfaces import SpikeGLXNIDQEventsInterface, SpikeGLXNIDQInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH

# Eight analog channels plus one digital word, so it exercises both kinds. The word never toggles here,
# which is why the derivation tests below use the analog channels.
BOTH_KINDS_FOLDER = ECEPHY_DATA_PATH / "spikeglx" / "Noise4Sam_g0"
# One digital word carrying a real TTL train on bit 0, and no analog channels at all.
DIGITAL_ONLY_FOLDER = ECEPHY_DATA_PATH / "spikeglx" / "DigitalChannelTest_g0"


class TestLineChangesOfDigitalWord(EventsInterfaceTestMixin):
    """With no configuration, a line of the word with events is written with one row per change.

    ``DigitalChannelTest_g0`` declares eight lines (``niXDChans1=0:7``) of which only line 0 changes, so the
    default writes one table, named after the stream, the word and the line, and none for the seven quiet lines.
    """

    data_interface_cls = SpikeGLXNIDQEventsInterface
    interface_kwargs = dict(folder_path=DIGITAL_ONLY_FOLDER)
    expected_temporal_alignment_keys = ("XD0_bit0",)
    expected_event_sources = ("XD0",)
    # The file starts at sample 29752 of the run (firstSample in the .meta) and line 0 changes every 1250 samples
    # from sample 234 of the file, at 2500 Hz.
    expected_tables = {
        "NidqXD0Bit0": {
            "row_count": 326,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: ((29752 + 234) / 2500, 0, "rising"),
                1: ((29752 + 1484) / 2500, 0, "falling"),
                2: ((29752 + 2734) / 2500, 0, "rising"),
                3: ((29752 + 3984) / 2500, 0, "falling"),
                4: ((29752 + 5234) / 2500, 0, "rising"),
            },
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        # fileCreateTime in the .meta of the stream.
        expected_session_start_time = datetime(2024, 4, 11, 14, 40, 32)
        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time

        expected_devices = {
            "spikeglx_nidq_device": {
                "name": "NidqBoard",
                "description": "A NIDQ board used in conjunction with SpikeGLX.",
            },
        }
        assert metadata["Devices"] == expected_devices

        expected_event_types = {
            "XD0_bit0": {
                "event_name": "NidqXD0Bit0",
                "columns": {
                    "line_index": {
                        "column_name": "line_index",
                        "description": "The position of the line that changed, counted from 0.",
                    },
                    "line_change": {
                        "column_name": "line_change",
                        "description": "The direction of the change of the line at the event's timestamp.",
                        "column_categories": {"labels": {"rising": "rising", "falling": "falling"}},
                    },
                },
            },
        }
        event_types = metadata["Events"]["spikeglx_nidq"]["event_types"]
        assert event_types == expected_event_types


class TestPeriodsAboveCutOfAnalogChannel(EventsInterfaceTestMixin):
    """An analog channel is cut into a line with ``binarize``, in the stored values of the channel.

    ``XA3`` of ``Noise4Sam_g0`` is noise spanning 167 to 561 with exactly one sample at or above 550, so that cut
    isolates a single excursion, one sample wide.
    """

    data_interface_cls = SpikeGLXNIDQEventsInterface
    interface_kwargs = dict(
        folder_path=BOTH_KINDS_FOLDER,
        event_extraction_configuration={
            "lever_press": {
                "event_source": "XA3",
                "signal_conditioning": {"binarize": {"stored_value": 550.0}},
                "event_detection": {"on_change": {"onset": "rising", "end": "falling"}},
            }
        },
    )
    expected_temporal_alignment_keys = ("lever_press",)
    expected_event_sources = ("XA0", "XA1", "XA2", "XA3", "XA4", "XA5", "XA6", "XA7", "XD0")
    # The file starts at sample 68528 of the run (firstSample in the .meta) and the sample above the cut is sample
    # 60205 of the file. The sampling rate is niSampRate in the .meta.
    _sampling_rate = 11574.074074
    _start_time = 68528 / _sampling_rate
    _onset_time = 60205 / _sampling_rate + _start_time
    _end_time = 60206 / _sampling_rate + _start_time
    expected_tables = {
        "LeverPress": {
            "row_count": 1,
            "columns": ("timestamp", "line_change", "duration"),
            "rows": {0: (_onset_time, "rising", _end_time - _onset_time)},
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        # A configured event type is named after its identifier, and a conditioned signal has no line index.
        expected_event_types = {
            "lever_press": {
                "event_name": "lever_press",
                "columns": {
                    "line_change": {
                        "column_name": "line_change",
                        "description": "The direction of the change of the line at the event's timestamp.",
                        "column_categories": {"labels": {"rising": "rising", "falling": "falling"}},
                    },
                },
            },
        }
        event_types = metadata["Events"]["spikeglx_nidq"]["event_types"]
        assert event_types == expected_event_types


class TestSignalInventory:
    """The inventory is what the validator gates on, and it is settled from the header alone."""

    def test_words_and_analog_channels_are_classified_from_their_names(self):
        """``XD`` is a packed word and ``XA``/``MA`` are analog, which decides which cut each admits.

        SpikeGLX saves its digital lines packed into one integer channel, so ``~snsChanMap`` lists a
        single ``XD0`` entry rather than one per line. The handle is therefore the word, and the bit
        positions it carries come from ``niXDChans1``.
        """
        interface = SpikeGLXNIDQEventsInterface(folder_path=BOTH_KINDS_FOLDER)
        available_signals = interface._available_signals

        expected_available_signals = {
            "XD0": {"kind": "word", "channel_id": "nidq#XD0", "bits": [0, 1, 2, 3, 4, 5, 6, 7]},
            "XA0": {"kind": "analog", "channel_id": "nidq#XA0"},
            "XA1": {"kind": "analog", "channel_id": "nidq#XA1"},
            "XA2": {"kind": "analog", "channel_id": "nidq#XA2"},
            "XA3": {"kind": "analog", "channel_id": "nidq#XA3"},
            "XA4": {"kind": "analog", "channel_id": "nidq#XA4"},
            "XA5": {"kind": "analog", "channel_id": "nidq#XA5"},
            "XA6": {"kind": "analog", "channel_id": "nidq#XA6"},
            "XA7": {"kind": "analog", "channel_id": "nidq#XA7"},
        }
        assert available_signals == expected_available_signals

    def test_a_board_with_no_analog_channels_inventories_only_its_word(self):
        """The handle is the board's own name, not the reader's stream-qualified channel id."""
        interface = SpikeGLXNIDQEventsInterface(folder_path=DIGITAL_ONLY_FOLDER)
        available_signals = interface._available_signals

        expected_available_signals = {
            "XD0": {"kind": "word", "channel_id": "nidq#XD0", "bits": [0, 1, 2, 3, 4, 5, 6, 7]},
        }
        assert available_signals == expected_available_signals


class TestAnalogDerivation:
    """An analog channel is derivable through the same grammar, cut with ``binarize``."""

    def test_a_cut_is_in_stored_values_not_the_physical_unit(self):
        """The cut is compared against the samples as stored, so it is in ADC counts, not volts.

        Worth pinning because the `TimeSeries` that `SpikeGLXNIDQInterface` writes for the same channel
        declares `unit="V"` with a conversion factor, so the two numbers differ by ~10^4 and a reader
        could reasonably assume otherwise. `signal_conditioning` is a raw-signal vocabulary throughout:
        `lines` indexes stored bit positions and `binarize` derives its cut from stored values, so
        `binarize` cutting at stored values is the consistent choice rather than an oversight.

        `XA3` here is noise spanning 167 to 561 with exactly one sample above 550, so that cut isolates a
        single excursion. An arbitrary cut (its mean, say) would derive 12636 events from noise, which
        says nothing about the path and takes a quarter of a minute to write.
        """
        counts_threshold = 550.0
        interface = SpikeGLXNIDQEventsInterface(
            folder_path=BOTH_KINDS_FOLDER,
            event_extraction_configuration={
                "XA3": {
                    "event_source": "XA3",
                    "signal_conditioning": {"binarize": {"stored_value": counts_threshold}},
                    "event_detection": {"on_change": {"onset": "rising", "end": "falling"}},
                }
            },
        )
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        assert set(nwbfile.events.keys()) == {"XA3"}
        crossings = nwbfile.events["XA3"]
        assert crossings.colnames == ("timestamp", "line_change", "duration")
        assert len(crossings) == 1

        # On the recording's clock (t_start 5.92), not on a zero-based one, and one sample wide at
        # 11574 Hz. Both come from reading the clock at the two edges rather than assuming a period.
        assert crossings["timestamp"][0] == pytest.approx(11.1225312)
        sampling_rate = 11574.074074  # niSampRate in the .meta
        assert crossings["duration"][0] == pytest.approx(1 / sampling_rate)

        # The same cut in the physical unit is four orders of magnitude away, so the two readings are not
        # merely offset: passing volts here would find nothing at all rather than something slightly off.
        board_interface = SpikeGLXNIDQInterface(folder_path=BOTH_KINDS_FOLDER)
        board_nwbfile = mock_NWBFile()
        board_interface.add_to_nwbfile(nwbfile=board_nwbfile, metadata=board_interface.get_metadata())
        analog_series = board_nwbfile.acquisition["TimeSeriesNIDQ"]
        assert analog_series.unit == "V"
        assert counts_threshold * analog_series.conversion == pytest.approx(0.0336, abs=1e-4)

    def test_analog_and_digital_can_be_derived_together(self):
        """One configuration addresses both kinds of signal, since they are one signal inventory."""
        interface = SpikeGLXNIDQEventsInterface(
            folder_path=BOTH_KINDS_FOLDER,
            event_extraction_configuration={
                "XA3": {
                    "event_source": "XA3",
                    "signal_conditioning": {"binarize": {"stored_value": 550.0}},
                    "event_detection": {"on_change": {"onset": "rising"}},
                },
                "XD0": {
                    "event_source": "XD0",
                    "event_detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
                },
            },
        )
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        assert set(nwbfile.events.keys()) == {"XA3", "XD0"}
        assert len(nwbfile.events["XA3"]) == 1
        # XD0 is held at zero throughout this recording: the line existed, nothing fired.
        assert len(nwbfile.events["XD0"]) == 0


def test_event_extraction_configuration_selects_one_line():
    """A caller-supplied configuration reads only the lines it names, with the reading it names."""
    interface = SpikeGLXNIDQEventsInterface(
        folder_path=DIGITAL_ONLY_FOLDER,
        event_extraction_configuration={
            "camera_frame": {"event_source": "XD0", "event_detection": {"lines": [0], "on_change": {"onset": "rising"}}}
        },
    )

    nwbfile = mock_NWBFile()
    interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

    assert set(nwbfile.events.keys()) == {"CameraFrame"}
    camera = nwbfile.events["CameraFrame"]
    assert camera.colnames == ("timestamp", "line_index", "line_change")  # a point reading carries no duration
    assert len(camera) == 163


def test_timestamp_estimate_moves_events_to_the_sample_before():
    """``timestamp_estimate`` reaches the NIDQ events."""
    detection = {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}}
    default_interface = SpikeGLXNIDQEventsInterface(
        folder_path=DIGITAL_ONLY_FOLDER,
        event_extraction_configuration={"XD0": {"event_source": "XD0", "event_detection": detection}},
    )
    sample_before_interface = SpikeGLXNIDQEventsInterface(
        folder_path=DIGITAL_ONLY_FOLDER,
        event_extraction_configuration={
            "XD0": {
                "event_source": "XD0",
                "event_detection": {**detection, "timestamp_estimate": "last_sample_before_change"},
            }
        },
    )

    default_times = default_interface.get_event_times("XD0")
    sample_before_times = sample_before_interface.get_event_times("XD0")
    sampling_period = 1 / 2500  # niSampRate in the .meta
    assert len(default_times) > 0
    np.testing.assert_allclose(sample_before_times, default_times - sampling_period)


def test_unrecorded_line_raises():
    """A line is a bit position of the word, and the header declares which ones were recorded."""
    configuration = {
        "ttl": {"event_source": "XD0", "event_detection": {"lines": [8], "on_change": {"onset": "rising"}}}
    }
    expected_error = (
        "Event extraction entry 'ttl' reads line 8 of 'XD0', which the file did not record. "
        "Recorded lines: [0, 1, 2, 3, 4, 5, 6, 7]."
    )
    with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
        SpikeGLXNIDQEventsInterface(folder_path=DIGITAL_ONLY_FOLDER, event_extraction_configuration=configuration)


def test_board_is_written_as_a_device_from_its_metadata_entry():
    """The board is written as a device when its entry is in the metadata, and not written without the entry."""
    interface = SpikeGLXNIDQEventsInterface(folder_path=DIGITAL_ONLY_FOLDER)

    nwbfile = mock_NWBFile()
    interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())
    assert set(nwbfile.devices) == {"NidqBoard"}

    metadata_without_device = interface.get_metadata()
    del metadata_without_device["Devices"]["spikeglx_nidq_device"]
    nwbfile = mock_NWBFile()
    interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata_without_device)
    assert set(nwbfile.devices) == set()
    assert set(nwbfile.events.keys()) == {"NidqXD0Bit0"}


def test_empty_configuration_writes_no_events():
    """``{}`` names no event type, so nothing is seeded in the metadata and no table is written."""
    interface = SpikeGLXNIDQEventsInterface(folder_path=DIGITAL_ONLY_FOLDER, event_extraction_configuration={})

    metadata = interface.get_metadata()
    assert "Events" not in metadata

    nwbfile = mock_NWBFile()
    interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
    assert not nwbfile.events

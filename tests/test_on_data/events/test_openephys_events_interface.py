import json
import shutil
from datetime import datetime, timezone

import numpy as np
import pytest
from pynwb import read_nwb

from neuroconv.datainterfaces import OpenEphysBinaryEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH


class TestDigitalLines(EventsInterfaceTestMixin):
    """The digital input lines of a NI-DAQmx board, four of which fired, written as one table of every edge
    and one table of the pulses of line 0."""

    data_interface_cls = OpenEphysBinaryEventsInterface
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_with_sync",
        event_extraction_configuration={
            "ni_daq": {"event_source": "PXIe-6341/TTL"},
            "pulses": {
                "event_source": "PXIe-6341/TTL",
                "event_detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
            },
        },
    )
    expected_temporal_alignment_keys = ("ni_daq", "pulses")
    expected_event_sources = ("MessageCenter", "PXIe-6341/TTL", "ProbeA-AP/TTL", "ProbeA-LFP/TTL")
    expected_rows_per_table = {"NiDaq": 160841, "Pulses": 1571}
    expected_columns_per_table = {
        "NiDaq": ("timestamp", "sample_number", "open_ephys_state", "line_index", "line_change", "full_word"),
        "Pulses": ("timestamp", "line_index", "line_change", "duration"),
    }

    def check_extracted_metadata(self, metadata: dict):
        event_types = metadata["Events"]["open_ephys_events"]["event_types"]
        assert tuple(event_types) == self.expected_temporal_alignment_keys

        columns = event_types["ni_daq"]["columns"]

        expected_columns = {"sample_number", "open_ephys_state", "line_index", "line_change", "full_word"}
        assert set(columns) == expected_columns

        expected_line_change_labels = {"rising": "rising", "falling": "falling"}
        line_change_labels = columns["line_change"]["column_categories"]["labels"]
        assert line_change_labels == expected_line_change_labels

        # The computer clock of sync_messages.txt at the recording's start (06:41:36.435 UTC) minus the
        # 727.8492 s the probe's count had reached, so the start is time zero of the event times.
        expected_session_start_time = datetime(2023, 8, 31, 6, 29, 28, 585800, tzinfo=timezone.utc)
        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        expected_number_of_tables = 2
        number_of_tables = len(nwbfile.events)
        assert number_of_tables == expected_number_of_tables

        table = nwbfile.events["NiDaq"]

        # The rows of the board's states.npy, one per edge: 3143 on line 0, 1121 on line 1, 62630 on line 5
        # and 93947 on line 6.
        expected_number_of_edges = 160841
        number_of_edges = len(table)
        assert number_of_edges == expected_number_of_edges

        # The first four rows of line 0 (state 1 or -1) in sample_numbers.npy, states.npy and full_words.npy.
        first_edges_on_line_zero = np.flatnonzero(np.asarray(table["line_index"][:]) == 0)[:4]

        expected_first_sample_numbers_on_line_zero = [21846226, 21861227, 21876229, 21891230]
        first_sample_numbers_on_line_zero = list(np.asarray(table["sample_number"][:])[first_edges_on_line_zero])
        assert first_sample_numbers_on_line_zero == expected_first_sample_numbers_on_line_zero

        # Each time is the sample number over the 30 kHz of the board, the board's own clock.
        expected_first_timestamps_on_line_zero = [728.207533, 728.707567, 729.207633, 729.707667]
        first_timestamps_on_line_zero = np.asarray(table["timestamp"][:])[first_edges_on_line_zero]
        assert np.allclose(first_timestamps_on_line_zero, expected_first_timestamps_on_line_zero)

        expected_first_states_on_line_zero = [-1, 1, -1, 1]
        first_states_on_line_zero = list(np.asarray(table["open_ephys_state"][:])[first_edges_on_line_zero])
        assert first_states_on_line_zero == expected_first_states_on_line_zero

        expected_first_line_changes_on_line_zero = ["falling", "rising", "falling", "rising"]
        first_line_changes_on_line_zero = list(np.asarray(table["line_change"][:])[first_edges_on_line_zero])
        assert first_line_changes_on_line_zero == expected_first_line_changes_on_line_zero

        expected_first_full_words_on_line_zero = [66, 67, 66, 67]
        first_full_words_on_line_zero = list(np.asarray(table["full_word"][:])[first_edges_on_line_zero])
        assert first_full_words_on_line_zero == expected_first_full_words_on_line_zero

        # The first four rows of line 5 (state 6 or -6) in full_words.npy.
        # The latched word is what a coded port is read from: line 5 fires while lines 6, 1 and 0 are
        # also high (99 = 64 + 32 + 2 + 1), which is the payload the neo path drops.
        expected_first_full_words_on_line_five = [35, 67, 99, 3]
        line_five = np.asarray(table["line_index"][:]) == 5
        first_full_words_on_line_five = list(np.asarray(table["full_word"][:])[line_five][:4])
        assert first_full_words_on_line_five == expected_first_full_words_on_line_five

        # The pulses of line 0: a rise paired with the fall that follows it.
        pulses = nwbfile.events["Pulses"]

        # Line 0 has 3143 edges in states.npy and the first is a fall, so 1571 are rises and 1572 are falls.
        # One pulse per rise, each closed by the fall that follows it.
        expected_number_of_pulses = 1571
        number_of_pulses = len(pulses)
        assert number_of_pulses == expected_number_of_pulses

        # The sample numbers of the first two rises over 30 kHz.
        expected_first_pulse_timestamps = [728.707567, 729.707667]
        first_pulse_timestamps = pulses["timestamp"][:2]
        np.testing.assert_allclose(first_pulse_timestamps, expected_first_pulse_timestamps)

        # The fall after the first rise comes 15002 samples later, half a second at 30 kHz.
        expected_first_pulse_durations = [0.500067, 0.500067]
        first_pulse_durations = pulses["duration"][:2]
        np.testing.assert_allclose(first_pulse_durations, expected_first_pulse_durations, atol=1e-6)


class TestUnclosedInterval(EventsInterfaceTestMixin):
    """An experiment whose recording stopped with a line still high, so its rising edges outnumber its
    falling ones. Taking the edges as they are keeps the line whole; pairing them into intervals is
    where such a line is lost."""

    data_interface_cls = OpenEphysBinaryEventsInterface
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH
        / "openephysbinary"
        / "v0.6.x_neuropixels_multiexp_multistream"
        / "Record Node 101"
        / "experiment6",
        event_extraction_configuration={
            "ni_daq": {"event_source": "PXIe-6341/TTL"},
            "pulses": {
                "event_source": "PXIe-6341/TTL",
                "event_detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
            },
        },
    )
    expected_temporal_alignment_keys = ("ni_daq", "pulses")
    expected_event_sources = ("MessageCenter", "PXIe-6341/TTL", "ProbeB/TTL", "ProbeC/TTL")
    expected_rows_per_table = {"NiDaq": 2173, "Pulses": 727}
    expected_columns_per_table = {
        "NiDaq": ("timestamp", "sample_number", "open_ephys_state", "line_index", "line_change", "full_word"),
        "Pulses": ("timestamp", "line_index", "line_change", "duration"),
    }

    def check_extracted_metadata(self, metadata: dict):
        # Each recording writes its own sync_messages.txt, so the start time is experiment6's own, not
        # experiment1's: its computer clock (18:25:28.909 UTC) minus the 8.5095 s the probe's count had reached.
        expected_session_start_time = datetime(2022, 5, 3, 18, 25, 20, 399500, tzinfo=timezone.utc)
        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # Counted in the board's states.npy: line 0 (state 1 or -1) has 727 rises and 726 falls, and its last
        # edge is a rise.
        table = nwbfile.events["NiDaq"]
        line_zero = np.asarray(table["line_index"][:]) == 0
        edges = list(np.asarray(table["line_change"][:])[line_zero])

        expected_number_of_edges_on_line_zero = 1453
        number_of_edges_on_line_zero = len(edges)
        assert number_of_edges_on_line_zero == expected_number_of_edges_on_line_zero

        expected_number_of_rising_edges = 727
        number_of_rising_edges = edges.count("rising")
        assert number_of_rising_edges == expected_number_of_rising_edges

        expected_number_of_falling_edges = 726
        number_of_falling_edges = edges.count("falling")
        assert number_of_falling_edges == expected_number_of_falling_edges

        # One pulse per rise of line 0. The last rise has no fall after it, so that pulse has no duration.
        pulses = nwbfile.events["Pulses"]

        expected_number_of_pulses = 727
        number_of_pulses = len(pulses)
        assert number_of_pulses == expected_number_of_pulses

        last_duration = pulses["duration"][-1]
        assert np.isnan(last_duration)


class TestDefaultEdgesFromTwoRecordings(EventsInterfaceTestMixin):
    """The default table includes every edge from both recordings of the probe stream."""

    data_interface_cls = OpenEphysBinaryEventsInterface
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_without_sample_numbers",
    )
    expected_temporal_alignment_keys = ("neuropix_pxi_100_probe_a_ap_ttl",)
    expected_event_sources = ("MessageCenter", "Neuropix-PXI-100_ProbeA-AP/TTL")
    # Each recording has 320 edges in states.npy and no messages.
    expected_rows_per_table = {"NeuropixPXI100ProbeAAPTTL": 640}
    expected_columns_per_table = {
        "NeuropixPXI100ProbeAAPTTL": ("timestamp", "sample_number", "open_ephys_state", "line_index", "line_change"),
    }


class TestLowIntervalsWithinEachRecording(EventsInterfaceTestMixin):
    """The last low interval of each recording stays open when recording stops before the next rise."""

    data_interface_cls = OpenEphysBinaryEventsInterface
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_without_sample_numbers",
        event_extraction_configuration={
            "low_intervals": {
                "event_source": "Neuropix-PXI-100_ProbeA-AP/TTL",
                "event_detection": {"lines": [0], "on_change": {"onset": "falling", "end": "rising"}},
            },
        },
    )
    expected_temporal_alignment_keys = ("low_intervals",)
    expected_event_sources = ("MessageCenter", "Neuropix-PXI-100_ProbeA-AP/TTL")
    # Each recording has 160 falling edges on line 0 in states.npy.
    expected_rows_per_table = {"LowIntervals": 320}
    expected_columns_per_table = {"LowIntervals": ("timestamp", "line_index", "line_change", "duration")}

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        intervals = nwbfile.events["LowIntervals"]

        # Both recordings start with a rise and end with a fall, leaving only the last fall of each unpaired.
        expected_unclosed_rows = [159, 319]
        unclosed_rows = np.flatnonzero(np.isnan(intervals["duration"][:])).tolist()
        assert unclosed_rows == expected_unclosed_rows

        nwbfile.read_io.close()


class TestMessages(EventsInterfaceTestMixin):
    """The Message Center stream: free text annotations, written as one table of messages."""

    data_interface_cls = OpenEphysBinaryEventsInterface
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_with_sync",
        event_extraction_configuration={"messages": {"event_source": "MessageCenter"}},
    )
    expected_temporal_alignment_keys = ("messages",)
    expected_event_sources = ("MessageCenter", "PXIe-6341/TTL", "ProbeA-AP/TTL", "ProbeA-LFP/TTL")
    expected_rows_per_table = {"Messages": 1124}
    expected_columns_per_table = {"Messages": ("timestamp", "sample_number", "text")}

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata = {
            "open_ephys_events": {
                "event_types": {
                    "messages": {
                        "event_name": "messages",
                        "columns": {
                            "sample_number": {
                                "column_name": "sample_number",
                                "description": "The position of this event in the sample count of its stream.",
                            },
                            "text": {"column_name": "text", "description": "The text of this message."},
                        },
                    },
                },
            },
        }
        events_metadata = metadata["Events"]
        assert events_metadata == expected_metadata

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        messages = nwbfile.events["Messages"]

        # The rows of text.npy and sample_numbers.npy in the MessageCenter folder.
        expected_number_of_messages = 1124
        number_of_messages = len(messages)
        assert number_of_messages == expected_number_of_messages

        expected_first_texts = ["NP OPTO 5 2 1 blue 14", "NP OPTO 5 2 1 blue 14"]
        first_texts = list(messages["text"][:2])
        assert first_texts == expected_first_texts

        expected_first_sample_numbers = [40195001, 40195001]
        first_sample_numbers = list(messages["sample_number"][:2])
        assert first_sample_numbers == expected_first_sample_numbers

        # Each time is the sample number over the 30 kHz that structure.oebin declares for the Message Center.
        expected_first_timestamps = [1339.833367, 1339.833367]
        first_timestamps = messages["timestamp"][:2]
        assert np.allclose(first_timestamps, expected_first_timestamps)


class TestPreV06Layout(EventsInterfaceTestMixin):
    """A recording written before v0.6, which names the states array ``channel_states``, counts its
    timestamps in samples rather than seconds, and declares eight lines of which only line 7 fired."""

    data_interface_cls = OpenEphysBinaryEventsInterface
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.4.4.1_with_video_tracking",
        event_extraction_configuration={"rhythm_fpga": {"event_source": "Rhythm_FPGA-100.0/TTL_1"}},
    )
    expected_temporal_alignment_keys = ("rhythm_fpga",)
    # The recording also holds `Sync_Port-129.0/TTL_1`, written by a plugin and so not a source.
    expected_event_sources = ("Message_Center-904.0/TEXT_group_1", "Rhythm_FPGA-100.0/TTL_1")
    expected_rows_per_table = {"RhythmFpga": 14}
    expected_columns_per_table = {
        "RhythmFpga": (
            "timestamp",
            "sample_number",
            "open_ephys_state",
            "line_index",
            "line_change",
            "full_word",
            "lines_pattern",
        ),
    }

    def check_extracted_metadata(self, metadata: dict):
        # Before v0.6, sync_messages.txt counts the computer clock in ticks without a date, so the start time
        # is the date the GUI wrote in settings.xml, to the second and in local time.
        expected_session_start_time = datetime(2021, 2, 15, 17, 20, 4)
        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        expected_number_of_tables = 1
        number_of_tables = len(nwbfile.events)
        assert number_of_tables == expected_number_of_tables

        line7 = nwbfile.events["RhythmFpga"]

        # The rows of channel_states.npy in the board's folder, all of them on line 7 (state 8 or -8).
        expected_number_of_edges = 14
        number_of_edges = len(line7)
        assert number_of_edges == expected_number_of_edges

        # The first rows of timestamps.npy, which holds samples: 1046013 samples at 30 kHz, the sampling rate
        # the stream declares in structure.oebin.
        expected_first_timestamps = [34.8671, 34.867133, 35.100367, 35.1004]
        first_timestamps = line7["timestamp"][:4]
        assert np.allclose(first_timestamps, expected_first_timestamps)

        expected_first_line_changes = ["rising", "falling", "rising", "falling"]
        first_line_changes = list(line7["line_change"][:4])
        assert first_line_changes == expected_first_line_changes

        # The first rows of full_words.npy, and each word again as the eight lines the stream declares.
        expected_first_full_words = [128, 0, 128, 0]
        first_full_words = list(line7["full_word"][:4])
        assert first_full_words == expected_first_full_words

        expected_first_lines_patterns = ["10000000", "00000000", "10000000", "00000000"]
        first_lines_patterns = list(line7["lines_pattern"][:4])
        assert first_lines_patterns == expected_first_lines_patterns

    def test_detected_changes_show_only_the_watched_line_in_the_pattern(self):
        # Line 7 is the highest of the eight declared lines, so it is the first character, and the other seven
        # are x. The first four changes of line 7 are the ones in check_read_nwb.
        interface = OpenEphysBinaryEventsInterface(
            folder_path=self.interface_kwargs["folder_path"],
            event_extraction_configuration={
                "line7": {
                    "event_source": "Rhythm_FPGA-100.0/TTL_1",
                    "event_detection": {"lines": [7], "on_change": {"onset": "either"}},
                }
            },
        )
        line7 = interface.create_nwbfile().events["Line7"]

        expected_first_lines_patterns = ["1xxxxxxx", "0xxxxxxx", "1xxxxxxx", "0xxxxxxx"]
        first_lines_patterns = list(line7["lines_pattern"][:4])
        assert first_lines_patterns == expected_first_lines_patterns

        expected_first_line_indices = [7, 7, 7, 7]
        first_line_indices = list(line7["line_index"][:4])
        assert first_line_indices == expected_first_line_indices


class TestUnsynchronizedStream(EventsInterfaceTestMixin):
    """A probe stream the GUI had not synchronized, so the seconds stored for its events are -1 or
    meaningless and only the sample numbers place them."""

    data_interface_cls = OpenEphysBinaryEventsInterface
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH
        / "openephysbinary"
        / "v0.6.x_nidaq_pxi_6133_40_khz"
        / "2024-08-07_11-33-59"
        / "Record Node 101"
        / "experiment1",
        event_extraction_configuration={"probe_b": {"event_source": "ProbeB-AP/TTL"}},
    )
    expected_temporal_alignment_keys = ("probe_b",)
    expected_event_sources = (
        "MessageCenter",
        "PXI-6133/TTL",
        "ProbeA-AP/TTL",
        "ProbeA-LFP/TTL",
        "ProbeB-AP/TTL",
        "ProbeB-LFP/TTL",
        "ProbeD-AP/TTL",
        "ProbeD-LFP/TTL",
        "ProbeF-AP/TTL",
        "ProbeF-LFP/TTL",
    )
    expected_rows_per_table = {"ProbeB": 20}
    expected_columns_per_table = {
        "ProbeB": ("timestamp", "sample_number", "open_ephys_state", "line_index", "line_change", "full_word"),
    }

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        table = nwbfile.events["ProbeB"]

        # The rows of sample_numbers.npy in the probe's TTL folder.
        expected_number_of_events = 20
        number_of_events = len(table)
        assert number_of_events == expected_number_of_events

        expected_first_sample_numbers = [1552512, 1553113, 1553713, 1554583]
        first_sample_numbers = table["sample_number"][:4]
        np.testing.assert_array_equal(first_sample_numbers, expected_first_sample_numbers)

        # Each time is the sample number over the 30 kHz of the probe.
        expected_first_timestamps = [51.7504, 51.770433, 51.790433, 51.819433]
        first_timestamps = table["timestamp"][:4]
        np.testing.assert_allclose(first_timestamps, expected_first_timestamps, atol=1e-6)


class TestDefaultSkipsAStreamWithNoEvents(EventsInterfaceTestMixin):
    """The default conversion of a recording whose Message Center folder holds no messages, written as the one
    table of the board's edges and no table for the Message Center."""

    data_interface_cls = OpenEphysBinaryEventsInterface
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH
        / "openephysbinary"
        / "v1.0.x_nidaq_usb_6341_16_channels_1_v_range"
        / "2026-11-12_14-23-04"
        / "Record Node 101"
        / "experiment1",
    )
    expected_temporal_alignment_keys = ("usb_6341_ttl",)
    expected_event_sources = ("MessageCenter", "USB-6341/TTL")
    # The board's folder holds five edges.
    expected_rows_per_table = {"USB6341TTL": 5}
    expected_columns_per_table = {
        "USB6341TTL": ("timestamp", "sample_number", "open_ephys_state", "line_index", "line_change", "full_word"),
    }


class TestOpenEphysBinaryEventsInterfaceEdgeCases:
    """Stream discovery and argument errors, each read from a published recording without running a conversion."""

    with_sync_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_with_sync"
    multiexp_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_multiexp_multistream"
    missing_folders_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_missing_folders"
    two_nodes_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.5.x_two_nodes"

    def test_get_available_event_sources_skips_folders_never_written(self):
        # This recording's structure.oebin lists four event streams but only two were written to disk
        # (ProbeC and MessageCenter are absent); the streams that exist are still read.
        expected_sources = ["PXIe-6341/TTL", "ProbeB/TTL"]
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(
            folder_path=self.missing_folders_folder_path
        )
        assert sources == expected_sources

    def test_default_writes_every_stream(self, tmp_path):
        interface = OpenEphysBinaryEventsInterface(folder_path=self.with_sync_folder_path)
        metadata = interface.get_metadata()
        nwbfile_path = tmp_path / "default_writes_every_stream.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)
        nwbfile = read_nwb(nwbfile_path)

        # One event type per source, under a snake case key and a table name that keeps the source's capitals.
        expected_event_names = {
            "message_center": "MessageCenter",
            "pxie_6341_ttl": "PXIe6341TTL",
            "probe_a_ap_ttl": "ProbeAAPTTL",
            "probe_a_lfp_ttl": "ProbeALFPTTL",
        }
        event_types = metadata["Events"]["open_ephys_events"]["event_types"]
        event_names = {key: event_type["event_name"] for key, event_type in event_types.items()}
        assert event_names == expected_event_names

        # The number of rows in each source's folder.
        expected_table_lengths = {
            "MessageCenter": 1124,
            "PXIe6341TTL": 160841,
            "ProbeAAPTTL": 3143,
            "ProbeALFPTTL": 3143,
        }
        table_lengths = {name: len(table) for name, table in nwbfile.events.items()}
        assert table_lengths == expected_table_lengths

    def test_default_writes_nothing_when_no_stream_has_events(self):
        # Neither the board's folder nor the Message Center folder of this recording holds a record.
        folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.4.4.1_with_spikes"
        interface = OpenEphysBinaryEventsInterface(folder_path=folder_path)
        assert interface.get_event_type_ids() == []

        nwbfile = interface.create_nwbfile()
        assert len(nwbfile.events) == 0

    def test_events_written_by_a_plugin_are_not_sources(self):
        # A Phase Detector filed 416 detections on the board's stream, beside the board's own events.
        folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v1.0.x_spikes_and_processor_ttl_events"
        expected_sources = ["MessageCenter", "acquisition_board/TTL"]
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(folder_path=folder_path)
        assert sources == expected_sources

    def test_get_available_experiments(self):
        record_node_folder = self.multiexp_folder_path / "Record Node 101"
        expected_experiments = [
            record_node_folder / "experiment1",
            record_node_folder / "experiment3",
            record_node_folder / "experiment6",
        ]
        experiments = OpenEphysBinaryEventsInterface.get_available_experiments(folder_path=self.multiexp_folder_path)
        assert experiments == expected_experiments

    def test_several_experiments_raise_listing_them(self):
        expected_listed_experiment = str(self.multiexp_folder_path / "Record Node 101" / "experiment6")
        with pytest.raises(ValueError, match="holds more than one experiment") as error:
            OpenEphysBinaryEventsInterface(folder_path=self.multiexp_folder_path)
        message = str(error.value)
        assert expected_listed_experiment in message

    def test_full_words_wider_than_the_declared_lines_raise(self, tmp_path):
        # The board fired only line 7, so its full words are 128 and do not fit in the four lines declared here.
        folder_path = tmp_path / "v0.4.4.1_with_video_tracking"
        shutil.copytree(ECEPHY_DATA_PATH / "openephysbinary" / "v0.4.4.1_with_video_tracking", folder_path)
        structure_path = folder_path / "experiment1" / "recording1" / "structure.oebin"
        structure = json.loads(structure_path.read_text(encoding="utf-8"))
        for entry in structure["events"]:
            if entry["folder_name"] == "Rhythm_FPGA-100.0/TTL_1/":
                entry["num_channels"] = 4
        structure_path.write_text(json.dumps(structure), encoding="utf-8")

        expected_message = "declares 4 lines in structure.oebin, but its full words hold the value 128"
        with pytest.raises(ValueError, match=expected_message):
            OpenEphysBinaryEventsInterface(
                folder_path=folder_path,
                event_extraction_configuration={"rhythm_fpga": {"event_source": "Rhythm_FPGA-100.0/TTL_1"}},
            )

    def test_session_start_time_absent(self):
        # This Record Node wrote a sync_messages.txt older than v0.6, which has no computer clock, and no
        # settings.xml, so no start time is reported and nothing raises over it.
        experiment_folder = self.two_nodes_folder_path / "RecordNode103" / "experiment1"
        expected_sources = ["Message_Center-904.0/TEXT_group_1"]
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(folder_path=experiment_folder)
        assert sources == expected_sources

        interface = OpenEphysBinaryEventsInterface(folder_path=experiment_folder)
        nwbfile_metadata = interface.get_metadata()["NWBFile"]
        assert "session_start_time" not in nwbfile_metadata

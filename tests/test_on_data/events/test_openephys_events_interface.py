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
    # The first four changes on lines 0 and 5 come from states.npy, with port values in full_words.npy.
    # The sample numbers use the 30 kHz board clock. Line 0 starts high, so the first fall has no paired rise.
    expected_tables = {
        "NiDaq": {
            "row_count": 160841,
            "columns": ("timestamp", "sample_number", "open_ephys_state", "line_index", "line_change", "full_word"),
            "rows": {
                0: (21840460 / 30_000, 21840460, -7, 6, "falling", 3),
                1: (21840671 / 30_000, 21840671, 6, 5, "rising", 35),
                2: (21840960 / 30_000, 21840960, 7, 6, "rising", 99),
                3: (21841421 / 30_000, 21841421, -6, 5, "falling", 67),
                4: (21841460 / 30_000, 21841460, -7, 6, "falling", 3),
                6: (21842171 / 30_000, 21842171, 6, 5, "rising", 99),
                8: (21842921 / 30_000, 21842921, -6, 5, "falling", 3),
                20: (21846226 / 30_000, 21846226, -1, 0, "falling", 66),
                71: (21861227 / 30_000, 21861227, 1, 0, "rising", 67),
                122: (21876229 / 30_000, 21876229, -1, 0, "falling", 66),
                173: (21891230 / 30_000, 21891230, 1, 0, "rising", 67),
            },
        },
        "Pulses": {
            "row_count": 1571,
            "columns": ("timestamp", "line_index", "line_change", "duration"),
            "rows": {
                0: (21861227 / 30_000, 0, "rising", 21876229 / 30_000 - 21861227 / 30_000),
                1: (21891230 / 30_000, 0, "rising", 21906232 / 30_000 - 21891230 / 30_000),
                2: (21921233 / 30_000, 0, "rising", 21936235 / 30_000 - 21921233 / 30_000),
                3: (21951236 / 30_000, 0, "rising", 21966237 / 30_000 - 21951236 / 30_000),
                4: (21981239 / 30_000, 0, "rising", 21996240 / 30_000 - 21981239 / 30_000),
            },
        },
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
        line_indices = nwbfile.events["NiDaq"]["line_index"][:]

        # Check that no earlier row was assigned to either line.
        expected_first_edges_on_line_zero = [20, 71, 122, 173]
        first_edges_on_line_zero = np.flatnonzero(line_indices == 0)[:4].tolist()
        assert first_edges_on_line_zero == expected_first_edges_on_line_zero

        expected_first_edges_on_line_five = [1, 3, 6, 8]
        first_edges_on_line_five = np.flatnonzero(line_indices == 5)[:4].tolist()
        assert first_edges_on_line_five == expected_first_edges_on_line_five

        nwbfile.read_io.close()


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
    # The final rise on line 0 has no matching fall before the recording stops.
    expected_tables = {
        "NiDaq": {
            "row_count": 2173,
            "columns": ("timestamp", "sample_number", "open_ephys_state", "line_index", "line_change", "full_word"),
            "rows": {
                0: (274311 / 30_000, 274311, 1, 0, "rising", 1),
                1: (289312 / 30_000, 289312, -1, 0, "falling", 0),
                2: (304314 / 30_000, 304314, 1, 0, "rising", 1),
                3: (319315 / 30_000, 319315, -1, 0, "falling", 0),
                4: (334317 / 30_000, 334317, 1, 0, "rising", 1),
                2172: (22056434 / 30_000, 22056434, 1, 0, "rising", 1),
            },
        },
        "Pulses": {
            "row_count": 727,
            "columns": ("timestamp", "line_index", "line_change", "duration"),
            "rows": {
                0: (274311 / 30_000, 0, "rising", 289312 / 30_000 - 274311 / 30_000),
                1: (304314 / 30_000, 0, "rising", 319315 / 30_000 - 304314 / 30_000),
                2: (334317 / 30_000, 0, "rising", 349318 / 30_000 - 334317 / 30_000),
                3: (364320 / 30_000, 0, "rising", 379321 / 30_000 - 364320 / 30_000),
                4: (394323 / 30_000, 0, "rising", 409324 / 30_000 - 394323 / 30_000),
                726: (22056434 / 30_000, 0, "rising", np.nan),
            },
        },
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

        nwbfile.read_io.close()


class TestDefaultEdgesFromTwoRecordings(EventsInterfaceTestMixin):
    """The default table includes every edge from both recordings of the probe stream."""

    data_interface_cls = OpenEphysBinaryEventsInterface
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_without_sample_numbers",
    )
    expected_temporal_alignment_keys = ("neuropix_pxi_100_probe_a_ap_ttl",)
    expected_event_sources = ("MessageCenter", "Neuropix-PXI-100_ProbeA-AP/TTL")
    # Each recording has 320 edges in states.npy. Rows 319 and 320 straddle the recording break.
    expected_tables = {
        "NeuropixPXI100ProbeAAPTTL": {
            "row_count": 640,
            "columns": ("timestamp", "sample_number", "open_ephys_state", "line_index", "line_change"),
            "rows": {
                0: (97099202 / 30_000, 97099202, 1, 0, "rising"),
                1: (97116923 / 30_000, 97116923, -1, 0, "falling"),
                2: (97170632 / 30_000, 97170632, 1, 0, "rising"),
                3: (97188348 / 30_000, 97188348, -1, 0, "falling"),
                4: (97244160 / 30_000, 97244160, 1, 0, "rising"),
                319: (107192361 / 30_000, 107192361, -1, 0, "falling"),
                320: (218484789 / 30_000, 218484789, 1, 0, "rising"),
            },
        },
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
    expected_tables = {
        "LowIntervals": {
            "row_count": 320,
            "columns": ("timestamp", "line_index", "line_change", "duration"),
            "rows": {
                0: (97116923 / 30_000, 0, "falling", 97170632 / 30_000 - 97116923 / 30_000),
                1: (97188348 / 30_000, 0, "falling", 97244160 / 30_000 - 97188348 / 30_000),
                2: (97261878 / 30_000, 0, "falling", 97303877 / 30_000 - 97261878 / 30_000),
                3: (97321592 / 30_000, 0, "falling", 97373802 / 30_000 - 97321592 / 30_000),
                4: (97391520 / 30_000, 0, "falling", 97450941 / 30_000 - 97391520 / 30_000),
                159: (107192361 / 30_000, 0, "falling", np.nan),
                319: (228388025 / 30_000, 0, "falling", np.nan),
            },
        },
    }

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
    # The first two messages share a sample number on the 30 kHz clock.
    expected_tables = {
        "Messages": {
            "row_count": 1124,
            "columns": ("timestamp", "sample_number", "text"),
            "rows": {
                0: (40195001 / 30_000, 40195001, "NP OPTO 5 2 1 blue 14"),
                1: (40195001 / 30_000, 40195001, "NP OPTO 5 2 1 blue 14"),
                2: (40235001 / 30_000, 40235001, "NP OPTO 5 2 1 blue 1"),
                3: (40235001 / 30_000, 40235001, "NP OPTO 5 2 1 blue 1"),
                4: (40274001 / 30_000, 40274001, "NP OPTO 5 2 1 blue 2"),
            },
        },
    }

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
    # The words in full_words.npy alternate between bit 7 set and all lines low.
    expected_tables = {
        "RhythmFpga": {
            "row_count": 14,
            "columns": (
                "timestamp",
                "sample_number",
                "open_ephys_state",
                "line_index",
                "line_change",
                "full_word",
                "lines_pattern",
            ),
            "rows": {
                0: (1046013 / 30_000, 1046013, 8, 7, "rising", 128, "10000000"),
                1: (1046014 / 30_000, 1046014, -8, 7, "falling", 0, "00000000"),
                2: (1053011 / 30_000, 1053011, 8, 7, "rising", 128, "10000000"),
                3: (1053012 / 30_000, 1053012, -8, 7, "falling", 0, "00000000"),
                4: (1060009 / 30_000, 1060009, 8, 7, "rising", 128, "10000000"),
            },
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        # Before v0.6, sync_messages.txt counts the computer clock in ticks without a date, so the start time
        # is the date the GUI wrote in settings.xml, to the second and in local time.
        expected_session_start_time = datetime(2021, 2, 15, 17, 20, 4)
        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time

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
    # The probe uses its own 30 kHz sample clock because the stream has no synchronized timestamps.
    expected_tables = {
        "ProbeB": {
            "row_count": 20,
            "columns": ("timestamp", "sample_number", "open_ephys_state", "line_index", "line_change", "full_word"),
            "rows": {
                0: (1552512 / 30_000, 1552512, 1, 0, "rising", 1),
                1: (1553113 / 30_000, 1553113, -1, 0, "falling", 0),
                2: (1553713 / 30_000, 1553713, 1, 0, "rising", 1),
                3: (1554583 / 30_000, 1554583, -1, 0, "falling", 0),
                4: (1556324 / 30_000, 1556324, 1, 0, "rising", 1),
            },
        },
    }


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
    # Changes at the same sample number share the same full word.
    expected_tables = {
        "USB6341TTL": {
            "row_count": 5,
            "columns": ("timestamp", "sample_number", "open_ephys_state", "line_index", "line_change", "full_word"),
            "rows": {
                0: (30001 / 20_000, 30001, 1, 0, "rising", 7),
                1: (30001 / 20_000, 30001, 3, 2, "rising", 7),
                2: (40001 / 20_000, 40001, -1, 0, "falling", 12),
                3: (40001 / 20_000, 40001, -2, 1, "falling", 12),
                4: (40001 / 20_000, 40001, 4, 3, "rising", 12),
            },
        },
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

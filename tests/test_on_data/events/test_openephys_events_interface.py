import json
import re
from datetime import datetime, timezone

import numpy as np
import pytest
from pynwb import NWBHDF5IO, read_nwb
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.datainterfaces import OpenEphysBinaryEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH


class TestDigitalLines(EventsInterfaceTestMixin):
    """The digital input lines of a NI-DAQmx board: four lines that fired, each written as its own table
    of every edge it produced."""

    data_interface_cls = OpenEphysBinaryEventsInterface
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_with_sync",
        event_extraction_configuration={"ni_daq": {"source": "PXIe-6341/TTL"}},
    )
    expected_temporal_alignment_keys = ("ni_daq",)
    expected_event_sources = ("MessageCenter", "PXIe-6341/TTL", "ProbeA-AP/TTL", "ProbeA-LFP/TTL")

    def check_extracted_metadata(self, metadata: dict):
        expected_columns = {"sample_number", "open_ephys_state", "line", "onset", "full_word"}
        expected_onset_labels = {"rising": "rising", "falling": "falling"}
        event_types = metadata["Events"]["open_ephys_events"]["event_types"]
        assert tuple(event_types) == self.expected_temporal_alignment_keys
        columns = event_types[self.expected_temporal_alignment_keys[0]]["columns"]
        assert set(columns) == expected_columns
        assert columns["onset"]["column_categories"]["labels"] == expected_onset_labels

        # The computer clock of sync_messages.txt at the recording's start (06:41:36.435 UTC) minus the
        # 727.8492 s the probe's count had reached, so the start is time zero of the event times.
        expected_session_start_time = datetime(2023, 8, 31, 6, 29, 28, 585800, tzinfo=timezone.utc)
        assert metadata["NWBFile"]["session_start_time"] == expected_session_start_time

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        expected_number_of_tables = 1
        expected_columns = ("timestamp", "sample_number", "open_ephys_state", "line", "onset", "full_word")
        # The rows of the board's states.npy, one per edge: 3143 on line 0, 1121 on line 1, 62630 on line 5
        # and 93947 on line 6.
        expected_number_of_edges = 160841
        # The first four rows of line 0 (state 1 or -1) in sample_numbers.npy, states.npy and full_words.npy.
        # Each time is the sample number over the 30 kHz of the board, the board's own clock.
        expected_first_sample_numbers_on_line_zero = [21846226, 21861227, 21876229, 21891230]
        expected_first_timestamps_on_line_zero = [728.207533, 728.707567, 729.207633, 729.707667]
        expected_first_states_on_line_zero = [-1, 1, -1, 1]
        expected_first_onsets_on_line_zero = ["falling", "rising", "falling", "rising"]
        expected_first_full_words_on_line_zero = [66, 67, 66, 67]
        # The first four rows of line 5 (state 6 or -6) in full_words.npy.
        # The latched word is what a coded port is read from: line 5 fires while lines 6, 1 and 0 are
        # also high (99 = 64 + 32 + 2 + 1), which is the payload the neo path drops.
        expected_first_full_words_on_line_five = [35, 67, 99, 3]

        assert len(nwbfile.events) == expected_number_of_tables
        table = next(iter(nwbfile.events.values()))
        assert table.colnames == expected_columns
        assert len(table) == expected_number_of_edges

        first_edges_on_line_zero = np.flatnonzero(np.asarray(table["line"][:]) == 0)[:4]
        first_sample_numbers_on_line_zero = list(np.asarray(table["sample_number"][:])[first_edges_on_line_zero])
        first_timestamps_on_line_zero = np.asarray(table["timestamp"][:])[first_edges_on_line_zero]
        first_states_on_line_zero = list(np.asarray(table["open_ephys_state"][:])[first_edges_on_line_zero])
        first_onsets_on_line_zero = list(np.asarray(table["onset"][:])[first_edges_on_line_zero])
        first_full_words_on_line_zero = list(np.asarray(table["full_word"][:])[first_edges_on_line_zero])
        assert first_sample_numbers_on_line_zero == expected_first_sample_numbers_on_line_zero
        assert np.allclose(first_timestamps_on_line_zero, expected_first_timestamps_on_line_zero)
        assert first_states_on_line_zero == expected_first_states_on_line_zero
        assert first_onsets_on_line_zero == expected_first_onsets_on_line_zero
        assert first_full_words_on_line_zero == expected_first_full_words_on_line_zero

        line_five = np.asarray(table["line"][:]) == 5
        first_full_words_on_line_five = list(np.asarray(table["full_word"][:])[line_five][:4])
        assert first_full_words_on_line_five == expected_first_full_words_on_line_five

    def test_rising_edges_of_one_line(self):
        configuration = {
            "rises": {
                "source": "PXIe-6341/TTL",
                "detection": {"lines": [0], "on_change": {"onset": "rising"}},
            }
        }
        interface = self.data_interface_cls(
            folder_path=self.interface_kwargs["folder_path"], event_extraction_configuration=configuration
        )

        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())
        expected_columns = ("timestamp", "full_word")
        # Line 0 has 3143 edges in states.npy and the first is a fall, so 1571 are rises and 1572 are falls.
        expected_number_of_rising_edges = 1571
        # The sample numbers of the first three rises over 30 kHz, and the words in full_words.npy at those rows.
        expected_first_timestamps = [728.707567, 729.707667, 730.707767]
        expected_first_full_words = [67, 67, 67]
        table = nwbfile.events["Rises"]
        assert table.colnames == expected_columns
        assert len(table) == expected_number_of_rising_edges
        first_timestamps = table["timestamp"][:3]
        first_full_words = table["full_word"][:3]
        np.testing.assert_allclose(first_timestamps, expected_first_timestamps)
        np.testing.assert_array_equal(first_full_words, expected_first_full_words)

    def test_pulses_of_one_line(self, tmp_path):
        configuration = {
            "pulses": {
                "source": "PXIe-6341/TTL",
                "detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
            }
        }
        interface = self.data_interface_cls(
            folder_path=self.interface_kwargs["folder_path"], event_extraction_configuration=configuration
        )

        nwbfile_path = tmp_path / "pulses.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=interface.get_metadata())
        expected_columns = ("timestamp", "full_word_at_onset", "full_word_at_end", "duration")
        # One pulse per rise of line 0, each closed by the fall that follows it.
        expected_number_of_pulses = 1571
        expected_first_timestamps = [728.707567, 729.707667]
        # The fall after the first rise comes 15002 samples later, half a second at 30 kHz.
        expected_first_durations = [0.500067, 0.500067]
        # The words in full_words.npy at the rows of each rise and of the fall that closes it.
        expected_first_full_words = [67, 67]
        expected_first_full_words_at_end = [66, 66]
        # Both words are int64, so the lines that changed over a pulse can be read with a bitwise operation.
        expected_full_word_dtype = np.dtype("int64")
        with NWBHDF5IO(nwbfile_path, mode="r") as io:
            table = io.read().events["Pulses"]
            assert table.colnames == expected_columns
            assert len(table) == expected_number_of_pulses
            first_timestamps = table["timestamp"][:2]
            first_durations = table["duration"][:2]
            full_words_at_onset = table["full_word_at_onset"][:]
            full_words_at_end = table["full_word_at_end"][:]
            np.testing.assert_allclose(first_timestamps, expected_first_timestamps)
            np.testing.assert_allclose(first_durations, expected_first_durations, atol=1e-6)
            np.testing.assert_array_equal(full_words_at_onset[:2], expected_first_full_words)
            np.testing.assert_array_equal(full_words_at_end[:2], expected_first_full_words_at_end)
            assert full_words_at_onset.dtype == expected_full_word_dtype
            assert full_words_at_end.dtype == expected_full_word_dtype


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
        event_extraction_configuration={"ni_daq": {"source": "PXIe-6341/TTL"}},
    )
    expected_temporal_alignment_keys = ("ni_daq",)
    expected_event_sources = ("MessageCenter", "PXIe-6341/TTL", "ProbeB/TTL", "ProbeC/TTL")

    def check_extracted_metadata(self, metadata: dict):
        # Each recording writes its own sync_messages.txt, so the start time is experiment6's own, not
        # experiment1's: its computer clock (18:25:28.909 UTC) minus the 8.5095 s the probe's count had reached.
        expected_session_start_time = datetime(2022, 5, 3, 18, 25, 20, 399500, tzinfo=timezone.utc)
        assert metadata["NWBFile"]["session_start_time"] == expected_session_start_time

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # Counted in the board's states.npy: line 0 (state 1 or -1) has 727 rises and 726 falls, and its last
        # edge is a rise.
        expected_number_of_edges_on_line_zero = 1453
        expected_number_of_rising_edges = 727
        expected_number_of_falling_edges = 726
        table = next(iter(nwbfile.events.values()))
        line_zero = np.asarray(table["line"][:]) == 0
        edges = list(np.asarray(table["onset"][:])[line_zero])
        number_of_edges_on_line_zero = len(edges)
        number_of_rising_edges = edges.count("rising")
        number_of_falling_edges = edges.count("falling")
        assert number_of_edges_on_line_zero == expected_number_of_edges_on_line_zero
        assert number_of_rising_edges == expected_number_of_rising_edges
        assert number_of_falling_edges == expected_number_of_falling_edges

    def test_pulse_left_open_has_missing_duration(self):
        configuration = {
            "pulses": {
                "source": "PXIe-6341/TTL",
                "detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
            }
        }
        interface = self.data_interface_cls(
            folder_path=self.interface_kwargs["folder_path"], event_extraction_configuration=configuration
        )

        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())
        # One pulse per rise of line 0. The last rise has no fall after it, so that pulse has no duration and
        # its word at the end is the missing value.
        expected_number_of_pulses = 727
        expected_last_full_word_at_end = -1
        table = nwbfile.events["Pulses"]
        last_duration = table["duration"][-1]
        last_full_word_at_end = table["full_word_at_end"][-1]
        assert len(table) == expected_number_of_pulses
        assert np.isnan(last_duration)
        assert last_full_word_at_end == expected_last_full_word_at_end


class TestMessages(EventsInterfaceTestMixin):
    """The Message Center stream: free text annotations, written as one table of messages."""

    data_interface_cls = OpenEphysBinaryEventsInterface
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_with_sync",
        event_extraction_configuration={"messages": {"source": "MessageCenter"}},
    )
    expected_temporal_alignment_keys = ("messages",)
    expected_event_sources = ("MessageCenter", "PXIe-6341/TTL", "ProbeA-AP/TTL", "ProbeA-LFP/TTL")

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
        assert metadata["Events"] == expected_metadata

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        expected_columns = ("timestamp", "sample_number", "text")
        # The rows of text.npy and sample_numbers.npy in the MessageCenter folder. Each time is the sample number
        # over the 30 kHz that structure.oebin declares for the Message Center.
        expected_number_of_messages = 1124
        expected_first_texts = ["NP OPTO 5 2 1 blue 14", "NP OPTO 5 2 1 blue 14"]
        expected_first_sample_numbers = [40195001, 40195001]
        expected_first_timestamps = [1339.833367, 1339.833367]
        messages = nwbfile.events["Messages"]
        assert messages.colnames == expected_columns
        assert len(messages) == expected_number_of_messages
        first_texts = list(messages["text"][:2])
        first_sample_numbers = list(messages["sample_number"][:2])
        first_timestamps = messages["timestamp"][:2]
        assert first_texts == expected_first_texts
        assert first_sample_numbers == expected_first_sample_numbers
        assert np.allclose(first_timestamps, expected_first_timestamps)


class TestPreV06Layout(EventsInterfaceTestMixin):
    """A recording written before v0.6, which names the states array ``channel_states``, counts its
    timestamps in samples rather than seconds, and declares eight lines of which only line 7 fired."""

    data_interface_cls = OpenEphysBinaryEventsInterface
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.4.4.1_with_video_tracking",
        event_extraction_configuration={"rhythm_fpga": {"source": "Rhythm_FPGA-100.0/TTL_1"}},
    )
    expected_temporal_alignment_keys = ("rhythm_fpga",)
    # The recording also holds `Sync_Port-129.0/TTL_1`, written by a plugin and so not a source.
    expected_event_sources = ("Message_Center-904.0/TEXT_group_1", "Rhythm_FPGA-100.0/TTL_1")

    def check_extracted_metadata(self, metadata: dict):
        # Before v0.6, sync_messages.txt counts the computer clock in ticks without a date, so the start time
        # is the date the GUI wrote in settings.xml, to the second and in local time.
        expected_session_start_time = datetime(2021, 2, 15, 17, 20, 4)
        assert metadata["NWBFile"]["session_start_time"] == expected_session_start_time

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        expected_number_of_tables = 1
        expected_columns = (
            "timestamp",
            "sample_number",
            "open_ephys_state",
            "line",
            "onset",
            "full_word",
            "full_word_pattern",
        )
        # The rows of channel_states.npy in the board's folder, all of them on line 7 (state 8 or -8).
        expected_number_of_edges = 14
        # The first rows of timestamps.npy, which holds samples: 1046013 samples at 30 kHz, the sampling rate
        # the stream declares in structure.oebin.
        expected_first_timestamps = [34.8671, 34.867133, 35.100367, 35.1004]
        expected_first_onsets = ["rising", "falling", "rising", "falling"]
        # The first rows of full_words.npy, and each word again as the eight lines the stream declares.
        expected_first_full_words = [128, 0, 128, 0]
        expected_first_full_word_patterns = ["10000000", "00000000", "10000000", "00000000"]

        assert len(nwbfile.events) == expected_number_of_tables
        line7 = next(iter(nwbfile.events.values()))
        assert line7.colnames == expected_columns
        assert len(line7) == expected_number_of_edges
        first_timestamps = line7["timestamp"][:4]
        first_onsets = list(line7["onset"][:4])
        first_full_words = list(line7["full_word"][:4])
        first_full_word_patterns = list(line7["full_word_pattern"][:4])
        assert np.allclose(first_timestamps, expected_first_timestamps)
        assert first_onsets == expected_first_onsets
        assert first_full_words == expected_first_full_words
        assert first_full_word_patterns == expected_first_full_word_patterns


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
        event_extraction_configuration={"probe_b": {"source": "ProbeB-AP/TTL"}},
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

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # The rows of sample_numbers.npy in the probe's TTL folder. Each time is the sample number over the
        # 30 kHz of the probe.
        expected_number_of_events = 20
        expected_first_sample_numbers = [1552512, 1553113, 1553713, 1554583]
        expected_first_timestamps = [51.7504, 51.770433, 51.790433, 51.819433]
        table = nwbfile.events["ProbeB"]
        assert len(table) == expected_number_of_events
        first_sample_numbers = table["sample_number"][:4]
        first_timestamps = table["timestamp"][:4]
        np.testing.assert_array_equal(first_sample_numbers, expected_first_sample_numbers)
        np.testing.assert_allclose(first_timestamps, expected_first_timestamps, atol=1e-6)


class TestOpenEphysBinaryEventsInterfaceEdgeCases:
    """Stream discovery, argument errors and streams with nothing to write, each read from a published
    recording without running a conversion."""

    with_sync_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_with_sync"
    multiexp_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_multiexp_multistream"
    missing_folders_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_missing_folders"
    two_nodes_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.5.x_two_nodes"
    no_events_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_onebox_neuropixels_nontrivial_wiring"

    def test_get_available_event_sources_skips_folders_never_written(self):
        # This recording's structure.oebin lists four event streams but only two were written to disk
        # (ProbeC and MessageCenter are absent); the streams that exist are still read.
        expected_sources = ["PXIe-6341/TTL", "ProbeB/TTL"]
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(
            folder_path=self.missing_folders_folder_path
        )
        assert sources == expected_sources

    def test_default_writes_every_stream(self):
        interface = OpenEphysBinaryEventsInterface(folder_path=self.with_sync_folder_path)
        metadata = interface.get_metadata()
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        # One event type per source, under a snake case key and a table name that keeps the source's capitals.
        expected_event_names = {
            "message_center": "MessageCenter",
            "pxie_6341_ttl": "PXIe6341TTL",
            "probe_a_ap_ttl": "ProbeAAPTTL",
            "probe_a_lfp_ttl": "ProbeALFPTTL",
        }
        # The number of rows in each source's folder.
        expected_table_lengths = {
            "MessageCenter": 1124,
            "PXIe6341TTL": 160841,
            "ProbeAAPTTL": 3143,
            "ProbeALFPTTL": 3143,
        }
        event_types = metadata["Events"]["open_ephys_events"]["event_types"]
        event_names = {key: event_type["event_name"] for key, event_type in event_types.items()}
        table_lengths = {name: len(table) for name, table in nwbfile.events.items()}
        assert event_names == expected_event_names
        assert table_lengths == expected_table_lengths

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

    def test_get_available_experiments_counts_each_record_node(self):
        # Each Record Node writes its own copy of an experiment, so one experiment under two nodes is two.
        expected_experiments = [
            self.two_nodes_folder_path / "RecordNode103" / "experiment1",
            self.two_nodes_folder_path / "RecordNode105" / "experiment1",
        ]
        experiments = OpenEphysBinaryEventsInterface.get_available_experiments(folder_path=self.two_nodes_folder_path)
        assert experiments == expected_experiments

    def test_several_experiments_raise_listing_them(self):
        expected_listed_experiment = str(self.multiexp_folder_path / "Record Node 101" / "experiment6")
        with pytest.raises(ValueError, match="holds more than one experiment") as error:
            OpenEphysBinaryEventsInterface(folder_path=self.multiexp_folder_path)
        message = str(error.value)
        assert expected_listed_experiment in message

    def test_folder_inside_an_experiment_raises(self):
        recording_folder = self.with_sync_folder_path / "Record Node 104" / "experiment1" / "recording1"
        with pytest.raises(ValueError, match="is inside the experiment folder"):
            OpenEphysBinaryEventsInterface(folder_path=recording_folder)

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

    def test_no_recording_found(self, tmp_path):
        with pytest.raises(ValueError, match="No Open Ephys binary recording was found"):
            OpenEphysBinaryEventsInterface(folder_path=tmp_path)

    def test_message_center_without_messages_writes_an_empty_table(self):
        interface = OpenEphysBinaryEventsInterface(
            folder_path=self.no_events_folder_path,
            event_extraction_configuration={"messages": {"source": "MessageCenter"}},
        )
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        expected_table_lengths = {"Messages": 0}
        table_lengths = {name: len(table) for name, table in nwbfile.events.items()}
        assert table_lengths == expected_table_lengths

    def test_stream_without_events_or_declared_lines_writes_an_empty_table(self):
        interface = OpenEphysBinaryEventsInterface(
            folder_path=self.no_events_folder_path,
            event_extraction_configuration={"probe_a": {"source": "ProbeA/TTL"}},
        )
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        expected_table_lengths = [0]
        table_lengths = [len(table) for table in nwbfile.events.values()]
        assert table_lengths == expected_table_lengths


def write_experiment(folder_path, *, event_folders, sync_messages=None, continuous_streams=()):
    """Write a minimal v1.0 experiment folder with one recording, for the layouts no published recording covers.

    ``event_folders`` maps an event folder (``NI-DAQmx-103.PXIe-6341``) to its ``full_words``, and each gets one
    rising edge of line 0 per word. ``continuous_streams`` are (processor id, stream name) pairs.
    """
    recording_folder = folder_path / "experiment1" / "recording1"
    events = []
    for folder_name, full_words in event_folders.items():
        ttl_folder = recording_folder / "events" / folder_name / "TTL"
        ttl_folder.mkdir(parents=True)
        number_of_events = len(full_words)
        np.save(ttl_folder / "states.npy", np.ones(number_of_events, dtype="int16"))
        np.save(ttl_folder / "sample_numbers.npy", 30000 * np.arange(1, number_of_events + 1, dtype="int64"))
        np.save(ttl_folder / "timestamps.npy", np.full(number_of_events, -1.0))
        np.save(ttl_folder / "full_words.npy", np.asarray(full_words, dtype="uint64"))
        processor, _, stream_name = folder_name.partition(".")
        events.append(
            dict(
                folder_name=f"{folder_name}/TTL/",
                sample_rate=30000.0,
                source_processor=processor.rsplit("-", maxsplit=1)[0].replace("_", " "),
                stream_name=stream_name,
                type="int16",
            )
        )
    continuous = [
        dict(source_processor_id=processor_id, stream_name=stream_name, sample_rate=30000.0)
        for processor_id, stream_name in continuous_streams
    ]
    structure = {"GUI version": "1.0.0", "continuous": continuous, "events": events}
    (recording_folder / "structure.oebin").write_text(json.dumps(structure), encoding="utf-8")
    if sync_messages is not None:
        (recording_folder / "sync_messages.txt").write_text(sync_messages, encoding="utf-8")
    return folder_path / "experiment1"


class TestConstructedRecordings:
    """Layouts that no published recording covers, written to a temporary folder."""

    def test_devices_sharing_a_stream_name_take_their_folder_names(self, tmp_path):
        # Two cards of the same model give two streams with one name, and only they are renamed.
        experiment_folder = write_experiment(
            tmp_path,
            event_folders={
                "NI-DAQmx-103.PXIe-6341": [1],
                "NI-DAQmx-105.PXIe-6341": [1],
                "Neuropix-PXI-100.ProbeA": [1],
            },
            sync_messages=(
                "Software Time (milliseconds since midnight Jan 1st 1970 UTC): 1693464096435\n"
                "Start Time for Neuropix-PXI (100) - ProbeA @ 30000 Hz: 0\n"
                "Start Time for NI-DAQmx (103) - PXIe-6341 @ 30000 Hz: 0\n"
                "Start Time for NI-DAQmx (105) - PXIe-6341 @ 30000 Hz: 0\n"
            ),
        )
        expected_sources = ["NI-DAQmx-103.PXIe-6341/TTL", "NI-DAQmx-105.PXIe-6341/TTL", "ProbeA/TTL"]
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(folder_path=experiment_folder)
        assert sources == expected_sources

    def test_devices_are_read_from_the_continuous_entries_without_sync_messages(self, tmp_path):
        # Without sync_messages.txt, the streams that hold continuous data tell a device from a plugin.
        experiment_folder = write_experiment(
            tmp_path,
            event_folders={"NI-DAQmx-103.PXIe-6341": [1], "Network_Events-109.PXIe-6341": [1]},
            continuous_streams=[(103, "PXIe-6341")],
        )
        expected_sources = ["PXIe-6341/TTL"]
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(folder_path=experiment_folder)
        assert sources == expected_sources

    def test_sources_with_the_same_default_table_name_raise(self, tmp_path):
        experiment_folder = write_experiment(
            tmp_path,
            event_folders={"Neuropix-PXI-100.ProbeA-AP": [1], "Neuropix-PXI-100.Probe-AAP": [1]},
            sync_messages=(
                "Start Time for Neuropix-PXI (100) - ProbeA-AP @ 30000 Hz: 0\n"
                "Start Time for Neuropix-PXI (100) - Probe-AAP @ 30000 Hz: 0\n"
            ),
        )
        expected_message = (
            "The event sources ['Probe-AAP/TTL', 'ProbeA-AP/TTL'] give the same default table name 'ProbeAAPTTL'. "
            "Please pass an `event_extraction_configuration` that names the event type of each source."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            OpenEphysBinaryEventsInterface(folder_path=experiment_folder)

import json
from datetime import datetime, timezone

import numpy as np
import pytest
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.datainterfaces import OpenEphysBinaryEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH


class TestOpenEphysBinaryEventsInterfaceEdgeCases:
    """Stream discovery, argument errors and streams with nothing to write, each read from a published
    recording without running a conversion."""

    with_sync_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_with_sync"
    multiexp_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_multiexp_multistream"
    missing_folders_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_missing_folders"
    two_nodes_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.5.x_two_nodes"
    no_events_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_onebox_neuropixels_nontrivial_wiring"

    def test_get_available_event_sources(self):
        # The Message Center and the events of each device, named by its stream and the event folder.
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(folder_path=self.with_sync_folder_path)
        assert sources == ["MessageCenter", "PXIe-6341/TTL", "ProbeA-AP/TTL", "ProbeA-LFP/TTL"]

    def test_get_available_event_sources_skips_folders_never_written(self):
        # This recording's structure.oebin lists four event streams but only two were written to disk
        # (ProbeC and MessageCenter are absent); the streams that exist are still read.
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(
            folder_path=self.missing_folders_folder_path
        )
        assert sources == ["PXIe-6341/TTL", "ProbeB/TTL"]

    def test_default_writes_every_stream(self):
        interface = OpenEphysBinaryEventsInterface(folder_path=self.with_sync_folder_path)
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        expected_table_lengths = {
            "MessageCenter": 1124,
            "PXIe6341TTL": 3143 + 1121 + 62630 + 93947,
            "ProbeAAPTTL": 3143,
            "ProbeALFPTTL": 3143,
        }
        assert {name: len(table) for name, table in nwbfile.events.items()} == expected_table_lengths

    def test_default_metadata_keys_are_snake_case(self):
        interface = OpenEphysBinaryEventsInterface(folder_path=self.with_sync_folder_path)
        event_types = interface.get_metadata()["Events"]["open_ephys_events"]["event_types"]
        expected_event_names = {
            "message_center": "MessageCenter",
            "pxie_6341_ttl": "PXIe6341TTL",
            "probe_a_ap_ttl": "ProbeAAPTTL",
            "probe_a_lfp_ttl": "ProbeALFPTTL",
        }
        assert {key: event_type["event_name"] for key, event_type in event_types.items()} == expected_event_names

    def test_events_written_by_a_plugin_are_not_sources(self):
        # A Phase Detector filed 416 detections on the board's stream, beside the board's own events.
        folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v1.0.x_spikes_and_processor_ttl_events"
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(folder_path=folder_path)
        assert sources == ["MessageCenter", "acquisition_board/TTL"]

    def test_times_are_sample_numbers_over_the_rate(self):
        # The seconds this recording stores for ProbeB-AP are -1 or meaningless, since the GUI had not
        # synchronized the stream, so only the sample numbers place its events.
        folder_path = (
            ECEPHY_DATA_PATH
            / "openephysbinary"
            / "v0.6.x_nidaq_pxi_6133_40_khz"
            / "2024-08-07_11-33-59"
            / "Record Node 101"
            / "experiment1"
        )
        stored_seconds = np.load(
            folder_path / "recording1" / "events" / "Neuropix-PXI-100.ProbeB-AP" / "TTL" / "timestamps.npy"
        )
        assert np.any(stored_seconds == -1)

        interface = OpenEphysBinaryEventsInterface(
            folder_path=folder_path, event_extraction_configuration={"probe_b": {"source": "ProbeB-AP/TTL"}}
        )
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        table = nwbfile.events["ProbeB"]
        timestamps = np.asarray(table["timestamp"][:])
        assert len(table) == 20
        assert np.all(np.diff(timestamps) >= 0)
        np.testing.assert_allclose(timestamps, np.asarray(table["sample_number"][:]) / 30000.0)

    def test_get_available_experiments(self):
        experiments = OpenEphysBinaryEventsInterface.get_available_experiments(folder_path=self.multiexp_folder_path)
        record_node_folder = self.multiexp_folder_path / "Record Node 101"
        assert experiments == [
            record_node_folder / "experiment1",
            record_node_folder / "experiment3",
            record_node_folder / "experiment6",
        ]

    def test_get_available_experiments_counts_each_record_node(self):
        # Each Record Node writes its own copy of an experiment, so one experiment under two nodes is two.
        experiments = OpenEphysBinaryEventsInterface.get_available_experiments(folder_path=self.two_nodes_folder_path)
        assert experiments == [
            self.two_nodes_folder_path / "RecordNode103" / "experiment1",
            self.two_nodes_folder_path / "RecordNode105" / "experiment1",
        ]

    def test_several_experiments_raise_listing_them(self):
        with pytest.raises(ValueError, match="holds more than one experiment") as error:
            OpenEphysBinaryEventsInterface(folder_path=self.multiexp_folder_path)
        assert str(self.multiexp_folder_path / "Record Node 101" / "experiment6") in str(error.value)

    def test_folder_inside_an_experiment_raises(self):
        recording_folder = self.with_sync_folder_path / "Record Node 104" / "experiment1" / "recording1"
        with pytest.raises(ValueError, match="is inside the experiment folder"):
            OpenEphysBinaryEventsInterface(folder_path=recording_folder)

    def test_session_start_time_absent(self):
        # This Record Node wrote a sync_messages.txt older than v0.6, which has no computer clock, and no
        # settings.xml, so no start time is reported and nothing raises over it.
        experiment_folder = self.two_nodes_folder_path / "RecordNode103" / "experiment1"
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(folder_path=experiment_folder)
        assert sources == ["Message_Center-904.0/TEXT_group_1"]

        interface = OpenEphysBinaryEventsInterface(folder_path=experiment_folder)
        assert "session_start_time" not in interface.get_metadata()["NWBFile"]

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
        assert {name: len(table) for name, table in nwbfile.events.items()} == expected_table_lengths

    def test_stream_without_events_or_declared_lines_writes_an_empty_table(self):
        interface = OpenEphysBinaryEventsInterface(
            folder_path=self.no_events_folder_path,
            event_extraction_configuration={"probe_a": {"source": "ProbeA/TTL"}},
        )
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        assert [len(table) for table in nwbfile.events.values()] == [0]


class OpenEphysBinaryEventsInterfaceMixin:
    """Builds ``self.interface`` from ``data_interface_cls`` and ``interface_kwargs`` set on the subclass."""

    data_interface_cls = OpenEphysBinaryEventsInterface

    @pytest.fixture
    def interface(self):
        return self.data_interface_cls(**self.interface_kwargs)


class TestDigitalLines(OpenEphysBinaryEventsInterfaceMixin, EventsInterfaceTestMixin):
    """The digital input lines of a NI-DAQmx board: four lines that fired, each written as its own table
    of every edge it produced."""

    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_with_sync",
        event_extraction_configuration={"ni_daq": {"source": "PXIe-6341/TTL"}},
    )
    expected_temporal_alignment_keys = ("ni_daq",)
    expected_event_sources = ("MessageCenter", "PXIe-6341/TTL", "ProbeA-AP/TTL", "ProbeA-LFP/TTL")

    def test_get_metadata(self, interface):
        event_types = interface.get_metadata()["Events"]["open_ephys_events"]["event_types"]
        assert tuple(event_types) == self.expected_temporal_alignment_keys
        columns = event_types[self.expected_temporal_alignment_keys[0]]["columns"]
        assert set(columns) == {"sample_number", "open_ephys_state", "line", "onset", "full_word"}
        assert columns["onset"]["column_categories"]["labels"] == {"rising": "rising", "falling": "falling"}

    def test_add_to_nwbfile(self, interface):
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        assert len(nwbfile.events) == 1
        table = next(iter(nwbfile.events.values()))
        assert table.colnames == ("timestamp", "sample_number", "open_ephys_state", "line", "onset", "full_word")
        assert len(table) == 3143 + 1121 + 62630 + 93947
        first_edges_on_line_zero = np.flatnonzero(np.asarray(table["line"][:]) == 0)[:4]
        # Each time is the sample number over the 30 kHz of the board, the board's own clock.
        assert list(np.asarray(table["sample_number"][:])[first_edges_on_line_zero]) == [
            21846226,
            21861227,
            21876229,
            21891230,
        ]
        assert np.allclose(
            np.asarray(table["timestamp"][:])[first_edges_on_line_zero],
            [728.207533, 728.707567, 729.207633, 729.707667],
        )
        assert list(np.asarray(table["open_ephys_state"][:])[first_edges_on_line_zero]) == [-1, 1, -1, 1]
        assert list(np.asarray(table["onset"][:])[first_edges_on_line_zero]) == [
            "falling",
            "rising",
            "falling",
            "rising",
        ]
        assert list(np.asarray(table["full_word"][:])[first_edges_on_line_zero]) == [66, 67, 66, 67]

    def test_session_start_time(self, interface):
        # The computer clock of sync_messages.txt at the recording's start (06:41:36.435 UTC) minus the
        # 727.8492 s the probe's count had reached, so the start is time zero of the event times.
        expected_session_start_time = datetime(2023, 8, 31, 6, 29, 28, 585800, tzinfo=timezone.utc)
        assert interface.get_metadata()["NWBFile"]["session_start_time"] == expected_session_start_time

    def test_coded_word_is_kept(self, interface):
        # The latched word is what a coded port is read from: line 5 fires while lines 6, 1 and 0 are
        # also high (99 = 64 + 32 + 2 + 1), which is the payload the neo path drops.
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        table = next(iter(nwbfile.events.values()))
        line_five = np.asarray(table["line"][:]) == 5
        assert list(np.asarray(table["full_word"][:])[line_five][:4]) == [35, 67, 99, 3]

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
        expected_first_timestamps = [728.707567, 729.707667, 730.707767]
        expected_first_full_words = [67, 67, 67]
        table = nwbfile.events["Rises"]
        assert table.colnames == ("timestamp", "full_word")
        assert len(table) == 1571
        np.testing.assert_allclose(table["timestamp"][:3], expected_first_timestamps)
        np.testing.assert_array_equal(table["full_word"][:3], expected_first_full_words)

    def test_pulses_of_one_line(self):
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
        expected_first_timestamps = [728.707567, 729.707667]
        expected_first_durations = [0.500067, 0.500067]
        expected_first_full_words = [67, 67]
        expected_first_full_words_at_end = [66, 66]
        table = nwbfile.events["Pulses"]
        assert table.colnames == ("timestamp", "full_word_at_onset", "full_word_at_end", "duration")
        assert len(table) == 1571
        np.testing.assert_allclose(table["timestamp"][:2], expected_first_timestamps)
        np.testing.assert_allclose(table["duration"][:2], expected_first_durations, atol=1e-6)
        np.testing.assert_array_equal(table["full_word_at_onset"][:2], expected_first_full_words)
        np.testing.assert_array_equal(table["full_word_at_end"][:2], expected_first_full_words_at_end)
        # Both words are int64, so the lines that changed over a pulse can be read with a bitwise operation.
        assert np.asarray(table["full_word_at_onset"][:]).dtype == np.dtype("int64")
        assert np.asarray(table["full_word_at_end"][:]).dtype == np.dtype("int64")


class TestUnclosedInterval(OpenEphysBinaryEventsInterfaceMixin):
    """An experiment whose recording stopped with a line still high, so its rising edges outnumber its
    falling ones. Taking the edges as they are keeps the line whole; pairing them into intervals is
    where such a line is lost."""

    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH
        / "openephysbinary"
        / "v0.6.x_neuropixels_multiexp_multistream"
        / "Record Node 101"
        / "experiment6",
        event_extraction_configuration={"ni_daq": {"source": "PXIe-6341/TTL"}},
    )

    def test_add_to_nwbfile(self, interface):
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        table = next(iter(nwbfile.events.values()))
        line_zero = np.asarray(table["line"][:]) == 0
        edges = list(np.asarray(table["onset"][:])[line_zero])
        assert len(edges) == 1453
        assert edges.count("rising") == 727
        assert edges.count("falling") == 726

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
        table = nwbfile.events["Pulses"]
        assert len(table) == 727
        assert np.isnan(table["duration"][-1])
        assert table["full_word_at_end"][-1] == -1


class TestOneExperimentOfSeveral(OpenEphysBinaryEventsInterfaceMixin):
    """The experiments of a session restart the clock, so each is read on its own from its folder."""

    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH
        / "openephysbinary"
        / "v0.6.x_neuropixels_multiexp_multistream"
        / "Record Node 101"
        / "experiment3",
        event_extraction_configuration={"ni_daq": {"source": "PXIe-6341/TTL"}},
    )

    def test_add_to_nwbfile(self, interface):
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        # experiment3 opens with a falling edge (the line was already high when recording started) and
        # holds 1493 transitions on line 0, against experiment6's 1453.
        table = next(iter(nwbfile.events.values()))
        line_zero = np.asarray(table["line"][:]) == 0
        edges = np.asarray(table["onset"][:])[line_zero]
        assert len(edges) == 1493
        assert edges[0] == "falling"

    def test_session_start_time(self, interface):
        # Each recording writes its own sync_messages.txt, so the start time is experiment3's own, not
        # experiment1's: its computer clock (18:09:55.234 UTC) minus the 5.829633 s the probe's count had reached.
        expected_session_start_time = datetime(2022, 5, 3, 18, 9, 49, 404367, tzinfo=timezone.utc)
        assert interface.get_metadata()["NWBFile"]["session_start_time"] == expected_session_start_time


class TestMessages(OpenEphysBinaryEventsInterfaceMixin, EventsInterfaceTestMixin):
    """The Message Center stream: free text annotations, written as one table of messages."""

    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_with_sync",
        event_extraction_configuration={"messages": {"source": "MessageCenter"}},
    )
    expected_temporal_alignment_keys = ("messages",)
    expected_event_sources = ("MessageCenter", "PXIe-6341/TTL", "ProbeA-AP/TTL", "ProbeA-LFP/TTL")

    def test_get_metadata(self, interface):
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
        assert interface.get_metadata()["Events"] == expected_metadata

    def test_add_to_nwbfile(self, interface):
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        messages = nwbfile.events["Messages"]
        assert messages.colnames == ("timestamp", "sample_number", "text")
        assert len(messages) == 1124
        assert list(messages["text"][:2]) == ["NP OPTO 5 2 1 blue 14"] * 2
        assert list(messages["sample_number"][:2]) == [40195001, 40195001]
        assert np.allclose(messages["timestamp"][:2], [1339.833367, 1339.833367])


class TestPreV06Layout(OpenEphysBinaryEventsInterfaceMixin, EventsInterfaceTestMixin):
    """A recording written before v0.6, which names the states array ``channel_states``, counts its
    timestamps in samples rather than seconds, and declares eight lines of which only line 7 fired."""

    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.4.4.1_with_video_tracking",
        event_extraction_configuration={"rhythm_fpga": {"source": "Rhythm_FPGA-100.0/TTL_1"}},
    )
    expected_temporal_alignment_keys = ("rhythm_fpga",)
    # The recording also holds `Sync_Port-129.0/TTL_1`, written by a plugin and so not a source.
    expected_event_sources = ("Message_Center-904.0/TEXT_group_1", "Rhythm_FPGA-100.0/TTL_1")

    def test_add_to_nwbfile(self, interface):
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        assert len(nwbfile.events) == 1
        line7 = next(iter(nwbfile.events.values()))
        assert line7.colnames == (
            "timestamp",
            "sample_number",
            "open_ephys_state",
            "line",
            "onset",
            "full_word",
            "full_word_pattern",
        )
        assert len(line7) == 14
        # 1046013 samples at 30 kHz, the sampling rate the stream declares in structure.oebin.
        assert np.allclose(line7["timestamp"][:4], [34.8671, 34.867133, 35.100367, 35.1004])
        assert list(line7["onset"][:4]) == ["rising", "falling", "rising", "falling"]
        assert list(line7["full_word"][:4]) == [128, 0, 128, 0]
        assert list(line7["full_word_pattern"][:4]) == ["10000000", "00000000"] * 2

    def test_session_start_time(self, interface):
        # Before v0.6, sync_messages.txt counts the computer clock in ticks without a date, so the start time
        # is the date the GUI wrote in settings.xml, to the second and in local time.
        assert interface.get_metadata()["NWBFile"]["session_start_time"] == datetime(2021, 2, 15, 17, 20, 4)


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
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(folder_path=experiment_folder)
        assert sources == ["NI-DAQmx-103.PXIe-6341/TTL", "NI-DAQmx-105.PXIe-6341/TTL", "ProbeA/TTL"]

    def test_devices_are_read_from_the_continuous_entries_without_sync_messages(self, tmp_path):
        # Without sync_messages.txt, the streams that hold continuous data tell a device from a plugin.
        experiment_folder = write_experiment(
            tmp_path,
            event_folders={"NI-DAQmx-103.PXIe-6341": [1], "Network_Events-109.PXIe-6341": [1]},
            continuous_streams=[(103, "PXIe-6341")],
        )
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(folder_path=experiment_folder)
        assert sources == ["PXIe-6341/TTL"]

    def test_sources_with_the_same_default_table_name_raise(self, tmp_path):
        experiment_folder = write_experiment(
            tmp_path,
            event_folders={"Neuropix-PXI-100.ProbeA-AP": [1], "Neuropix-PXI-100.Probe-AAP": [1]},
            sync_messages=(
                "Start Time for Neuropix-PXI (100) - ProbeA-AP @ 30000 Hz: 0\n"
                "Start Time for Neuropix-PXI (100) - Probe-AAP @ 30000 Hz: 0\n"
            ),
        )
        with pytest.raises(ValueError, match="give the same default table name 'ProbeAAPTTL'"):
            OpenEphysBinaryEventsInterface(folder_path=experiment_folder)

    def test_pulses_of_a_word_that_uses_line_64_raise(self, tmp_path):
        experiment_folder = write_experiment(
            tmp_path,
            event_folders={"NI-DAQmx-103.PXIe-6341": [2**63]},
            sync_messages="Start Time for NI-DAQmx (103) - PXIe-6341 @ 30000 Hz: 0\n",
        )
        configuration = {
            "pulses": {
                "source": "PXIe-6341/TTL",
                "detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
            }
        }
        with pytest.raises(ValueError, match="uses line 64"):
            OpenEphysBinaryEventsInterface(folder_path=experiment_folder, event_extraction_configuration=configuration)

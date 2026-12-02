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
        # Every event stream the experiment wrote, named by its folder.
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(folder_path=self.with_sync_folder_path)
        assert sources == [
            "MessageCenter",
            "NI-DAQmx-103.PXIe-6341",
            "Neuropix-PXI-100.ProbeA-AP",
            "Neuropix-PXI-100.ProbeA-LFP",
        ]

    def test_get_available_event_sources_skips_folders_never_written(self):
        # This recording's structure.oebin lists four event streams but only two were written to disk
        # (ProbeC and MessageCenter are absent); the streams that exist are still read.
        sources = OpenEphysBinaryEventsInterface.get_available_event_sources(
            folder_path=self.missing_folders_folder_path
        )
        assert sources == [
            "NI-DAQmx-103.PXIe-6341",
            "Neuropix-PXI-100.ProbeB",
        ]

    def test_default_writes_every_stream(self):
        interface = OpenEphysBinaryEventsInterface(folder_path=self.with_sync_folder_path)
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        expected_table_lengths = {
            "MessageCenter": 1124,
            "NIDaqmx103Pxie6341": 3143 + 1121 + 62630 + 93947,
            "NeuropixPXI100ProbeaAP": 3143,
            "NeuropixPXI100ProbeaLFP": 3143,
        }
        assert {name: len(table) for name, table in nwbfile.events.items()} == expected_table_lengths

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
            event_extraction_configuration={"probe_a": {"source": "OneBox-111.ProbeA"}},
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
        event_extraction_configuration={"ni_daq": {"source": "NI-DAQmx-103.PXIe-6341"}},
    )
    expected_temporal_alignment_keys = ("ni_daq",)
    expected_event_sources = (
        "MessageCenter",
        "NI-DAQmx-103.PXIe-6341",
        "Neuropix-PXI-100.ProbeA-AP",
        "Neuropix-PXI-100.ProbeA-LFP",
    )

    def test_get_metadata(self, interface):
        event_types = interface.get_metadata()["Events"]["open_ephys_events"]["event_types"]
        assert tuple(event_types) == self.expected_temporal_alignment_keys
        columns = event_types[self.expected_temporal_alignment_keys[0]]["columns"]
        assert set(columns) == {"open_ephys_state", "line", "onset", "full_word"}
        assert columns["onset"]["column_categories"]["labels"] == {"rising": "rising", "falling": "falling"}

    def test_add_to_nwbfile(self, interface):
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        assert len(nwbfile.events) == 1
        table = next(iter(nwbfile.events.values()))
        assert table.colnames == ("timestamp", "open_ephys_state", "line", "onset", "full_word")
        assert len(table) == 3143 + 1121 + 62630 + 93947
        first_edges_on_line_zero = np.flatnonzero(np.asarray(table["line"][:]) == 0)[:4]
        assert np.allclose(
            np.asarray(table["timestamp"][:])[first_edges_on_line_zero],
            [728.069181, 728.569167, 729.069233, 729.569267],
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
                "source": "NI-DAQmx-103.PXIe-6341",
                "detection": {"lines": [0], "on_change": {"onset": "rising"}},
            }
        }
        interface = self.data_interface_cls(
            folder_path=self.interface_kwargs["folder_path"], event_extraction_configuration=configuration
        )

        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())
        expected_first_timestamps = [728.569167, 729.569267, 730.569367]
        expected_first_full_words = [67, 67, 67]
        table = nwbfile.events["Rises"]
        assert table.colnames == ("timestamp", "full_word")
        assert len(table) == 1571
        np.testing.assert_allclose(table["timestamp"][:3], expected_first_timestamps)
        np.testing.assert_array_equal(table["full_word"][:3], expected_first_full_words)

    def test_pulses_of_one_line(self):
        configuration = {
            "pulses": {
                "source": "NI-DAQmx-103.PXIe-6341",
                "detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
            }
        }
        interface = self.data_interface_cls(
            folder_path=self.interface_kwargs["folder_path"], event_extraction_configuration=configuration
        )

        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())
        expected_first_timestamps = [728.569167, 729.569267]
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
        event_extraction_configuration={"ni_daq": {"source": "NI-DAQmx-103.PXIe-6341"}},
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
                "source": "NI-DAQmx-103.PXIe-6341",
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
        assert np.isnan(table["full_word_at_end"][-1])


class TestOneExperimentOfSeveral(OpenEphysBinaryEventsInterfaceMixin):
    """The experiments of a session restart the clock, so each is read on its own from its folder."""

    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH
        / "openephysbinary"
        / "v0.6.x_neuropixels_multiexp_multistream"
        / "Record Node 101"
        / "experiment3",
        event_extraction_configuration={"ni_daq": {"source": "NI-DAQmx-103.PXIe-6341"}},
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
    expected_event_sources = (
        "MessageCenter",
        "NI-DAQmx-103.PXIe-6341",
        "Neuropix-PXI-100.ProbeA-AP",
        "Neuropix-PXI-100.ProbeA-LFP",
    )

    def test_get_metadata(self, interface):
        expected_metadata = {
            "open_ephys_events": {
                "event_types": {
                    "messages": {
                        "event_name": "messages",
                        "columns": {"text": {"column_name": "text", "description": "The text of this message."}},
                    },
                },
            },
        }
        assert interface.get_metadata()["Events"] == expected_metadata

    def test_add_to_nwbfile(self, interface):
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        messages = nwbfile.events["Messages"]
        assert messages.colnames == ("timestamp", "text")
        assert len(messages) == 1124
        assert list(messages["text"][:2]) == ["NP OPTO 5 2 1 blue 14"] * 2
        assert np.allclose(messages["timestamp"][:2], [1339.694967, 1339.694967])


class TestPreV06Layout(OpenEphysBinaryEventsInterfaceMixin, EventsInterfaceTestMixin):
    """A recording written before v0.6, which names the states array ``channel_states``, counts its
    timestamps in samples rather than seconds, and declares eight lines of which only line 7 fired."""

    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.4.4.1_with_video_tracking",
        event_extraction_configuration={"rhythm_fpga": {"source": "Rhythm_FPGA-100.0/TTL_1"}},
    )
    expected_temporal_alignment_keys = ("rhythm_fpga",)
    expected_event_sources = ("Message_Center-904.0/TEXT_group_1", "Rhythm_FPGA-100.0/TTL_1", "Sync_Port-129.0/TTL_1")

    def test_add_to_nwbfile(self, interface):
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        assert len(nwbfile.events) == 1
        line7 = next(iter(nwbfile.events.values()))
        assert line7.colnames == ("timestamp", "open_ephys_state", "line", "onset", "full_word", "full_word_pattern")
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


class TestStreamWithoutEvents(OpenEphysBinaryEventsInterfaceMixin):
    """A recorded stream with no edges still has one table."""

    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "openephysbinary" / "v0.4.4.1_with_video_tracking",
        event_extraction_configuration={"sync_port": {"source": "Sync_Port-129.0/TTL_1"}},
    )

    def test_add_to_nwbfile(self, interface):
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        assert [len(table) for table in nwbfile.events.values()] == [0]

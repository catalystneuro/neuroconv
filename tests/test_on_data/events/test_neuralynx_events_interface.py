import re

import numpy as np
import pytest
from pynwb import read_nwb

from neuroconv.datainterfaces import NeuralynxEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH


class TestCheetah64HardwareEvents(EventsInterfaceTestMixin):
    """Cheetah 5.4 on Cheetah64 hardware, where every TTL word has the highest line of the port set."""

    data_interface_cls = NeuralynxEventsInterface

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "neuralynx"
        / "cheetah"
        / "version_5_4_0"
        / "continuous_signals"
        / "cheetah64_hardware"
        / "Events.nev"
    )
    expected_temporal_alignment_keys = ("event_records",)
    expected_event_sources = ("Cheetah 32 DIO board 0 input TTL",)

    def check_extracted_metadata(self, metadata: dict):
        # The text states a board and a direction but no port. The descriptions are checked in TestNamedTTLValues.
        expected_column_names = ["event_id", "ttl_value", "event_string", "board", "port_direction"]
        expected_session_start_time = "2012-05-29T14:23:19.380000"
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        assert list(event_types["event_records"]["columns"]) == expected_column_names
        assert metadata["NWBFile"]["session_start_time"] == expected_session_start_time

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        event_records = nwbfile.events["EventRecords"]
        expected_timestamps = np.array([701704988, 701705978, 702004628, 702404588, 702429602]) / 1e6
        # The words are unsigned: each has the highest line of the port set, so it is 0x8000 or more.
        expected_ttl_values = [0xFFE1, 0xFFE0, 0xFFE4, 0xFFE2, 0xFFE0]
        expected_colnames = ("timestamp", "event_id", "ttl_value", "event_string", "board", "port_direction")
        expected_boards = [0, 0, 0, 0, 0]
        expected_port_directions = ["input", "input", "input", "input", "input"]
        expected_event_strings = [
            "Cheetah 32 DIO board 0 input TTL (0xFFE1)",
            "Cheetah 32 DIO board 0 input TTL (0xFFE0)",
            "Cheetah 32 DIO board 0 input TTL (0xFFE4)",
            "Cheetah 32 DIO board 0 input TTL (0xFFE2)",
            "Cheetah 32 DIO board 0 input TTL (0xFFE0)",
        ]
        assert event_records.colnames == expected_colnames
        assert np.allclose(event_records["timestamp"][:], expected_timestamps)
        assert list(event_records["ttl_value"][:]) == expected_ttl_values
        assert event_records["ttl_value"][:].dtype == np.uint16
        assert list(event_records["board"][:]) == expected_boards
        assert list(event_records["port_direction"][:]) == expected_port_directions
        assert list(event_records["event_string"][:]) == expected_event_strings


class TestNamedTTLValues(EventsInterfaceTestMixin):
    """Cheetah 6.4, where the user named two TTL values, so their records carry the name in place of the TTL text."""

    data_interface_cls = NeuralynxEventsInterface

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "neuralynx"
        / "cheetah"
        / "version_6_4_1_development"
        / "events"
        / "named_ttl_values"
        / "Events.nev"
    )
    # The start of the recording and the typed comment have no source; the named inputs are sources.
    expected_temporal_alignment_keys = ("event_records",)
    expected_event_sources = (
        "detection",
        "stimulation",
        "TTL Input on AcqSystem1_0 board 0 port 0",
    )

    def check_extracted_metadata(self, metadata: dict):
        # The descriptions come from one place in the interface, so they are checked once, here, where all six
        # columns appear. The port records state a port, so this file has the port column the Cheetah64 file lacks.
        expected_columns = {
            "event_id": {
                "column_name": "event_id",
                "description": "The event id Cheetah or Pegasus wrote for the record, naming the kind of event.",
            },
            "ttl_value": {
                "column_name": "ttl_value",
                "description": "The value of the 16-bit TTL port written with the record, one bit per line.",
            },
            "event_string": {"column_name": "event_string", "description": "The event string of the record."},
            "board": {"column_name": "board", "description": "The board number stated in the event string."},
            "port": {"column_name": "port", "description": "The port number stated in the event string."},
            "port_direction": {
                "column_name": "port_direction",
                "description": "The direction, input or output, of the port as stated in the event string.",
            },
        }
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        assert event_types["event_records"]["columns"] == expected_columns

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        event_records = nwbfile.events["EventRecords"]
        expected_event_strings = [
            "Starting Recording",
            "start ontime",
            "detection",
            "stimulation",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0000).",
            "stimulation",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0000).",
            "detection",
            "stimulation",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0000).",
            "stimulation",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0000).",
        ]
        expected_timestamps = (
            np.array(
                [
                    1678794171607997,
                    1678794176217315,
                    1678794176239567,
                    1678794176239661,
                    1678794176239786,
                    1678794176239848,
                    1678794176239942,
                    1678794177121254,
                    1678794177121379,
                    1678794177121504,
                    1678794177121567,
                    1678794177121661,
                ]
            )
            / 1e6
        )
        # Only the port 0 records state a board and a port; the named records and the messages leave them empty.
        expected_boards = [np.nan, np.nan, np.nan, np.nan, 0, np.nan, 0, np.nan, np.nan, 0, np.nan, 0]
        expected_ports = [np.nan, np.nan, np.nan, np.nan, 0, np.nan, 0, np.nan, np.nan, 0, np.nan, 0]
        expected_port_directions = ["", "", "", "", "input", "", "input", "", "", "input", "", "input"]
        # The named records keep their TTL value: "detection" is 0x1 and "stimulation" is 0x2.
        expected_ttl_values = [0, 0, 1, 2, 0, 2, 0, 1, 2, 0, 2, 0]
        expected_event_ids = [19, 4, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11]
        assert list(event_records["event_string"][:]) == expected_event_strings
        np.testing.assert_allclose(event_records["timestamp"][:], expected_timestamps)
        np.testing.assert_array_equal(event_records["board"][:], expected_boards)
        np.testing.assert_array_equal(event_records["port"][:], expected_ports)
        assert list(event_records["port_direction"][:]) == expected_port_directions
        assert list(event_records["ttl_value"][:]) == expected_ttl_values
        assert list(event_records["event_id"][:]) == expected_event_ids


class TestStimulationMessages(EventsInterfaceTestMixin):
    """Pegasus 2.2.1, with the messages a stimulation writes between the start and the stop of the recording."""

    data_interface_cls = NeuralynxEventsInterface

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "neuralynx"
        / "pegasus"
        / "version_2_2_1"
        / "events"
        / "stimulation_messages"
        / "Events.nev"
    )
    # Every record is a message with no TTL value, so the file lists no source.
    expected_temporal_alignment_keys = ("event_records",)
    expected_event_sources = ()

    def check_extracted_metadata(self, metadata: dict):
        # No record states a board, port or port direction, so the table has none of those columns.
        expected_column_names = ["event_id", "ttl_value", "event_string"]
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        assert list(event_types["event_records"]["columns"]) == expected_column_names

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        event_records = nwbfile.events["EventRecords"]
        expected_texts = [
            "Starting Recording",
            "Stimulation triggered",
            "Stimulation delivery begins",
            "Stimulation delivery ends",
            "Stopping Recording",
        ]
        expected_event_ids = [19, 23, 23, 23, 19]
        expected_colnames = ("timestamp", "event_id", "ttl_value", "event_string")
        assert list(event_records["event_string"][:]) == expected_texts
        assert list(event_records["event_id"][:]) == expected_event_ids
        assert event_records.colnames == expected_colnames


class TestNamedInputAsSource(EventsInterfaceTestMixin):
    """Cheetah 6.4, reading the input the user named "stimulation" as an event type of its own."""

    data_interface_cls = NeuralynxEventsInterface

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "neuralynx"
        / "cheetah"
        / "version_6_4_1_development"
        / "events"
        / "named_ttl_values"
        / "Events.nev",
        event_extraction_configuration={"stimulation": {"source": "stimulation"}},
    )
    expected_temporal_alignment_keys = ("stimulation",)
    expected_event_sources = (
        "detection",
        "stimulation",
        "TTL Input on AcqSystem1_0 board 0 port 0",
    )

    def check_extracted_metadata(self, metadata: dict):
        # The text of a named input states no board, port or port direction, so the type has none of those columns.
        expected_column_names = ["event_id", "ttl_value", "event_string"]
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        assert list(event_types["stimulation"]["columns"]) == expected_column_names

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        stimulation = nwbfile.events["Stimulation"]
        # The text of a named input states no board, port or port direction, so the table has none of those columns.
        expected_colnames = ("timestamp", "event_id", "ttl_value", "event_string")
        expected_event_strings = ["stimulation", "stimulation", "stimulation", "stimulation"]
        expected_ttl_values = [2, 2, 2, 2]
        assert stimulation.colnames == expected_colnames
        assert list(stimulation["event_string"][:]) == expected_event_strings
        assert list(stimulation["ttl_value"][:]) == expected_ttl_values


class TestPortSource(EventsInterfaceTestMixin):
    """Cheetah 5.5.1, with records from two ports, reading the source of port 0 as an event type of its own."""

    data_interface_cls = NeuralynxEventsInterface

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "neuralynx"
        / "files_with_errors"
        / "cheetah"
        / "version_5_5_1"
        / "file_not_closed_properly"
        / "Events.nev",
        event_extraction_configuration={"port_0": {"source": "TTL Input on AcqSystem1_0 board 0 port 0"}},
    )
    expected_temporal_alignment_keys = ("port_0",)
    expected_event_sources = (
        "TTL Input on AcqSystem1_0 board 0 port 1",
        "TTL Input on AcqSystem1_0 board 0 port 0",
    )

    def check_extracted_metadata(self, metadata: dict):
        # Cheetah did not close this file properly, but the opening time is still in the header.
        expected_session_start_time = "2019-12-13T15:13:26.211000"
        expected_column_names = ["event_id", "ttl_value", "event_string", "board", "port", "port_direction"]
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        assert metadata["NWBFile"]["session_start_time"] == expected_session_start_time
        assert list(event_types["port_0"]["columns"]) == expected_column_names

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        port_0 = nwbfile.events["Port0"]
        # The 50 records of port 0, in file order; the two records of port 1 and the data loss messages are left out.
        expected_event_strings = [
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C7).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0087).",
        ]
        expected_ttl_values = [
            0xC7,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0xC6,
            0x86,
            0x87,
        ]
        expected_ports = [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        assert list(port_0["event_string"][:]) == expected_event_strings
        assert list(port_0["ttl_value"][:]) == expected_ttl_values
        assert list(port_0["port"][:]) == expected_ports


class TestHeaderWithoutDateLines(EventsInterfaceTestMixin):
    """Pegasus 2.1.1 with the first header line and the date lines stripped by hand, so there is no session start."""

    data_interface_cls = NeuralynxEventsInterface

    interface_kwargs = dict(file_path=ECEPHY_DATA_PATH / "neuralynx" / "NoDateHeader" / "NoDateHeader.nev")
    expected_temporal_alignment_keys = ("event_records",)
    expected_event_sources = ("TTL Input on AcqSystem1_0 board 0 port 2",)

    def check_extracted_metadata(self, metadata: dict):
        expected_column_names = ["event_id", "ttl_value", "event_string", "board", "port", "port_direction"]
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        assert "session_start_time" not in metadata["NWBFile"]
        assert list(event_types["event_records"]["columns"]) == expected_column_names

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        event_records = nwbfile.events["EventRecords"]
        # Line 0 of port 2 rises and falls six times between the start and the stop of the recording.
        expected_event_strings = [
            "Starting Recording",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0000).",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0001).",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0000).",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0001).",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0000).",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0001).",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0000).",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0001).",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0000).",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0001).",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0000).",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0001).",
            "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0000).",
            "Stopping Recording",
        ]
        expected_ttl_values = [0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0]
        expected_event_ids = [19, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 19]
        assert list(event_records["event_string"][:]) == expected_event_strings
        assert list(event_records["ttl_value"][:]) == expected_ttl_values
        assert list(event_records["event_id"][:]) == expected_event_ids


class TestNeuralynxEventsInterfaceEdgeCases:
    """Files the interface refuses, each built in a temporary folder."""

    def test_file_with_no_records_raises(self, tmp_path):
        file_path = tmp_path / "Events.nev"
        file_path.write_bytes(b"######## Neuralynx Data File Header\r\n".ljust(2**14, b"\x00"))

        expected_message = "'Events.nev' holds no event records."
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            NeuralynxEventsInterface(file_path=file_path)

    def test_file_shorter_than_header_raises(self, tmp_path):
        file_path = tmp_path / "Events.nev"
        file_path.write_bytes(b"######## Neuralynx Data File Header\r\n")

        expected_message = "'Events.nev' is 37 bytes long, shorter than the 16384-byte Neuralynx header."
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            NeuralynxEventsInterface(file_path=file_path)

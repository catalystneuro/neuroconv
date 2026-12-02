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


class NeuralynxEventsInterfaceMixin(EventsInterfaceTestMixin):
    """The interface class and the default event type shared by the Neuralynx test classes."""

    data_interface_cls = NeuralynxEventsInterface
    expected_temporal_alignment_keys = ("event_records",)


class TestCheetah64HardwareEvents(NeuralynxEventsInterfaceMixin):
    """Cheetah 5.4 on Cheetah64 hardware, where every TTL word has the highest line of the port set."""

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "neuralynx"
        / "cheetah"
        / "version_5_4_0"
        / "continuous_signals"
        / "cheetah64_hardware"
        / "Events.nev"
    )
    expected_event_sources = ("Cheetah 32 DIO board 0 input TTL",)

    def check_extracted_metadata(self, metadata: dict):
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
            "port_direction": {
                "column_name": "port_direction",
                "description": "The direction, input or output, of the port as stated in the event string.",
            },
        }
        expected_metadata = {
            "neuralynx_events": {
                "event_types": {"event_records": {"event_name": "event_records", "columns": expected_columns}},
            },
        }
        expected_session_start_time = "2012-05-29T14:23:19.380000"
        assert metadata["Events"] == expected_metadata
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
        expected_first_event_string = "Cheetah 32 DIO board 0 input TTL (0xFFE1)"
        assert event_records.colnames == expected_colnames
        assert np.allclose(event_records["timestamp"][:], expected_timestamps)
        assert list(event_records["ttl_value"][:]) == expected_ttl_values
        assert event_records["ttl_value"][:].dtype == np.uint16
        assert list(event_records["board"][:]) == expected_boards
        assert list(event_records["port_direction"][:]) == expected_port_directions
        assert event_records["event_string"][0] == expected_first_event_string


class TestNamedTTLValues(NeuralynxEventsInterfaceMixin):
    """Cheetah 6.4, where the user named two TTL values, so their records carry the name in place of the TTL text."""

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
    expected_event_sources = (
        "detection",
        "stimulation",
        "TTL Input on AcqSystem1_0 board 0 port 0",
    )

    def check_extracted_metadata(self, metadata: dict):
        # The port records state a port, so this file has the port column that the Cheetah64 file lacks.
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
        expected_texts = [
            "Starting Recording",
            "start ontime",
            "detection",
            "stimulation",
            "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0000).",
        ]
        expected_number_of_records = 12
        # The first four records state no board or port, so those cells are empty; the fifth is port 0 of board 0.
        expected_boards = [np.nan, np.nan, np.nan, np.nan, 0]
        expected_ports = [np.nan, np.nan, np.nan, np.nan, 0]
        expected_port_directions = ["", "", "", "", "input"]
        # The named records keep their TTL value: "detection" is 0x1 and "stimulation" is 0x2.
        expected_ttl_values = [0, 0, 1, 2, 0]
        expected_event_ids = [19, 4, 11, 11, 11]
        expected_first_timestamp = 1678794171607997 / 1e6
        assert len(event_records) == expected_number_of_records
        assert list(event_records["event_string"][:5]) == expected_texts
        np.testing.assert_array_equal(event_records["board"][:5], expected_boards)
        np.testing.assert_array_equal(event_records["port"][:5], expected_ports)
        assert list(event_records["port_direction"][:5]) == expected_port_directions
        assert list(event_records["ttl_value"][:5]) == expected_ttl_values
        assert list(event_records["event_id"][:5]) == expected_event_ids
        assert np.isclose(event_records["timestamp"][0], expected_first_timestamp)


class TestStimulationMessages(NeuralynxEventsInterfaceMixin):
    """Pegasus 2.2.1, with the messages a stimulation writes between the start and the stop of the recording."""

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
    expected_event_sources = ()

    def check_extracted_metadata(self, metadata: dict):
        # No record states a board, port or port direction, so the table has none of those columns.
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
        }
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        assert event_types["event_records"]["columns"] == expected_columns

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


class TestNamedInputAsSource(NeuralynxEventsInterfaceMixin):
    """Cheetah 6.4, reading the input the user named "stimulation" as an event type of its own."""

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
    expected_event_sources = TestNamedTTLValues.expected_event_sources

    def check_extracted_metadata(self, metadata: dict):
        # The text of a named input states no board, port or port direction, so the type has none of those columns.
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
        }
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        assert event_types["stimulation"]["columns"] == expected_columns

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        stimulation = nwbfile.events["Stimulation"]
        # The text of a named input states no board, port or port direction, so the table has none of those columns.
        expected_colnames = ("timestamp", "event_id", "ttl_value", "event_string")
        expected_event_strings = {"stimulation"}
        expected_ttl_values = {2}
        assert stimulation.colnames == expected_colnames
        assert set(stimulation["event_string"][:]) == expected_event_strings
        assert set(stimulation["ttl_value"][:]) == expected_ttl_values


class TestPortWordsSeparated(NeuralynxEventsInterfaceMixin):
    """Cheetah 5.5.1, reading two words of port 0 as event types of their own, from a file not closed properly."""

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "neuralynx"
        / "files_with_errors"
        / "cheetah"
        / "version_5_5_1"
        / "file_not_closed_properly"
        / "Events.nev",
        event_extraction_configuration={
            "port_0": {
                "source": "TTL Input on AcqSystem1_0 board 0 port 0",
                "separation": {"by_payload_fields": ["ttl_value"], "select": [0xC6, 0x86]},
            },
        },
    )
    expected_temporal_alignment_keys = ("port_0_198", "port_0_134")
    expected_event_sources = (
        "TTL Input on AcqSystem1_0 board 0 port 1",
        "TTL Input on AcqSystem1_0 board 0 port 0",
    )

    def check_extracted_metadata(self, metadata: dict):
        # Cheetah did not close this file properly, but the opening time is still in the header.
        expected_session_start_time = "2019-12-13T15:13:26.211000"
        # Each word of port 0 keeps the columns its records state.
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
        assert metadata["NWBFile"]["session_start_time"] == expected_session_start_time
        assert event_types["port_0_198"]["columns"] == expected_columns
        assert event_types["port_0_134"]["columns"] == expected_columns

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        word_198 = nwbfile.events["Port0198"]
        word_134 = nwbfile.events["Port0134"]
        expected_number_of_word_198 = 24
        expected_number_of_word_134 = 24
        expected_ttl_values = {0xC6}
        expected_ports = {0}
        expected_first_event_string = "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6)."
        assert len(word_198) == expected_number_of_word_198
        assert len(word_134) == expected_number_of_word_134
        assert set(word_198["ttl_value"][:]) == expected_ttl_values
        assert set(word_198["port"][:]) == expected_ports
        assert word_198["event_string"][0] == expected_first_event_string


class TestHeaderWithoutDateLines(NeuralynxEventsInterfaceMixin):
    """Pegasus 2.1.1, which wrote this header without its opened and closed lines, so there is no session start."""

    interface_kwargs = dict(file_path=ECEPHY_DATA_PATH / "neuralynx" / "NoDateHeader" / "NoDateHeader.nev")
    expected_event_sources = ("TTL Input on AcqSystem1_0 board 0 port 2",)

    def check_extracted_metadata(self, metadata: dict):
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
        assert "session_start_time" not in metadata["NWBFile"]
        assert event_types["event_records"]["columns"] == expected_columns

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        event_records = nwbfile.events["EventRecords"]
        expected_number_of_records = 15
        assert len(event_records) == expected_number_of_records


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

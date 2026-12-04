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
    expected_rows_per_table = {"EventRecords": 5}

    def check_extracted_metadata(self, metadata: dict):
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]

        # Every event type has the same six columns. The descriptions are checked in TestNamedTTLValues.
        expected_column_names = ["event_id", "ttl_value", "event_string", "board", "port", "port_direction"]
        column_names = list(event_types["event_records"]["columns"])
        assert column_names == expected_column_names

        # The header line "## Time Opened: (m/d/y): 5/29/2012  At Time: 14:23:19.38".
        expected_session_start_time = "2012-05-29T14:23:19.380000"
        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        event_records = nwbfile.events["EventRecords"]

        expected_colnames = ("timestamp", "event_id", "ttl_value", "event_string", "board", "port", "port_direction")
        colnames = event_records.colnames
        assert colnames == expected_colnames

        # The timestamps of the records, which count microseconds, in seconds.
        expected_timestamps = np.array([701704988, 701705978, 702004628, 702404588, 702429602]) / 1e6
        timestamps = event_records["timestamp"][:]
        assert np.allclose(timestamps, expected_timestamps)

        # The words are unsigned: each has the highest line of the port set, so it is 0x8000 or more.
        expected_ttl_values = [0xFFE1, 0xFFE0, 0xFFE4, 0xFFE2, 0xFFE0]
        ttl_values = list(event_records["ttl_value"][:])
        assert ttl_values == expected_ttl_values

        expected_ttl_value_dtype = np.uint16
        ttl_value_dtype = event_records["ttl_value"][:].dtype
        assert ttl_value_dtype == expected_ttl_value_dtype

        expected_boards = [0, 0, 0, 0, 0]
        boards = list(event_records["board"][:])
        assert boards == expected_boards

        # The text states a board and a direction but no port.
        expected_ports = [-1, -1, -1, -1, -1]
        ports = list(event_records["port"][:])
        assert ports == expected_ports

        expected_port_directions = ["input", "input", "input", "input", "input"]
        port_directions = list(event_records["port_direction"][:])
        assert port_directions == expected_port_directions

        expected_event_strings = [
            "Cheetah 32 DIO board 0 input TTL (0xFFE1)",
            "Cheetah 32 DIO board 0 input TTL (0xFFE0)",
            "Cheetah 32 DIO board 0 input TTL (0xFFE4)",
            "Cheetah 32 DIO board 0 input TTL (0xFFE2)",
            "Cheetah 32 DIO board 0 input TTL (0xFFE0)",
        ]
        event_strings = list(event_records["event_string"][:])
        assert event_strings == expected_event_strings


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
    expected_rows_per_table = {"EventRecords": 12}

    def check_extracted_metadata(self, metadata: dict):
        # The descriptions come from one place in the interface, so they are checked once, here.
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
            "board": {
                "column_name": "board",
                "description": "The board number stated in the event string, -1 when the string states none.",
            },
            "port": {
                "column_name": "port",
                "description": "The port number stated in the event string, -1 when the string states none.",
            },
            "port_direction": {
                "column_name": "port_direction",
                "description": (
                    "The direction, input or output, of the port as stated in the event string, empty when the "
                    "string states none."
                ),
            },
        }

        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        columns = event_types["event_records"]["columns"]
        assert columns == expected_columns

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
        event_strings = list(event_records["event_string"][:])
        assert event_strings == expected_event_strings

        # The timestamps of the records, which count microseconds, in seconds.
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
        timestamps = event_records["timestamp"][:]
        np.testing.assert_allclose(timestamps, expected_timestamps)

        # Only the port 0 records state a board and a port; the named records and the messages have -1, so the
        # columns stay integers.
        expected_boards = [-1, -1, -1, -1, 0, -1, 0, -1, -1, 0, -1, 0]
        boards = list(event_records["board"][:])
        assert boards == expected_boards

        expected_ports = [-1, -1, -1, -1, 0, -1, 0, -1, -1, 0, -1, 0]
        ports = list(event_records["port"][:])
        assert ports == expected_ports

        expected_port_directions = ["", "", "", "", "input", "", "input", "", "", "input", "", "input"]
        port_directions = list(event_records["port_direction"][:])
        assert port_directions == expected_port_directions

        # The named records keep their TTL value: "detection" is 0x1 and "stimulation" is 0x2.
        expected_ttl_values = [0, 0, 1, 2, 0, 2, 0, 1, 2, 0, 2, 0]
        ttl_values = list(event_records["ttl_value"][:])
        assert ttl_values == expected_ttl_values

        # The ids in Neuralynx's EventRecID list: 19 is the acquisition software (the start of the recording),
        # 4 is text typed by the user and 11 is the Digital Lynx SX (the named inputs and the port records).
        expected_event_ids = [19, 4, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11]
        event_ids = list(event_records["event_id"][:])
        assert event_ids == expected_event_ids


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
    expected_rows_per_table = {"EventRecords": 5}

    def check_extracted_metadata(self, metadata: dict):
        # No record states a board, port or port direction, but every event type has the same six columns.
        expected_column_names = ["event_id", "ttl_value", "event_string", "board", "port", "port_direction"]

        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        column_names = list(event_types["event_records"]["columns"])
        assert column_names == expected_column_names

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        event_records = nwbfile.events["EventRecords"]

        expected_event_strings = [
            "Starting Recording",
            "Stimulation triggered",
            "Stimulation delivery begins",
            "Stimulation delivery ends",
            "Stopping Recording",
        ]
        event_strings = list(event_records["event_string"][:])
        assert event_strings == expected_event_strings

        # 19 is the acquisition software in Neuralynx's EventRecID list. 23 is not in the list; it is the id
        # Pegasus writes with its stimulation messages.
        expected_event_ids = [19, 23, 23, 23, 19]
        event_ids = list(event_records["event_id"][:])
        assert event_ids == expected_event_ids

        expected_colnames = ("timestamp", "event_id", "ttl_value", "event_string", "board", "port", "port_direction")
        colnames = event_records.colnames
        assert colnames == expected_colnames

        expected_port_directions = ["", "", "", "", ""]
        port_directions = list(event_records["port_direction"][:])
        assert port_directions == expected_port_directions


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
        event_extraction_configuration={"stimulation": {"event_source": "stimulation"}},
    )
    expected_temporal_alignment_keys = ("stimulation",)
    expected_event_sources = (
        "detection",
        "stimulation",
        "TTL Input on AcqSystem1_0 board 0 port 0",
    )
    expected_rows_per_table = {"Stimulation": 4}

    def check_extracted_metadata(self, metadata: dict):
        # The text of a named input states no board, port or port direction, but the type has the same six columns.
        expected_column_names = ["event_id", "ttl_value", "event_string", "board", "port", "port_direction"]

        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        column_names = list(event_types["stimulation"]["columns"])
        assert column_names == expected_column_names

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        stimulation = nwbfile.events["Stimulation"]

        expected_colnames = ("timestamp", "event_id", "ttl_value", "event_string", "board", "port", "port_direction")
        colnames = stimulation.colnames
        assert colnames == expected_colnames

        expected_event_strings = ["stimulation", "stimulation", "stimulation", "stimulation"]
        event_strings = list(stimulation["event_string"][:])
        assert event_strings == expected_event_strings

        # "stimulation" is line 1 of port 0, so its records carry the word 0x2.
        expected_ttl_values = [2, 2, 2, 2]
        ttl_values = list(stimulation["ttl_value"][:])
        assert ttl_values == expected_ttl_values

    def test_separation_by_a_port_the_text_does_not_state_names_the_type_missing(self):
        # The -1 the records hold where the text states no port is a missing value, so the split names its type
        # "_missing" and "select": [None] requests it.
        interface = NeuralynxEventsInterface(
            file_path=self.interface_kwargs["file_path"],
            event_extraction_configuration={
                "stimulation": {
                    "event_source": "stimulation",
                    "separation": {"by_payload_fields": ["port"], "select": [None]},
                }
            },
        )

        expected_event_type_source_ids = ["stimulation_missing"]
        event_type_source_ids = list(interface._get_events_data_dict())
        assert event_type_source_ids == expected_event_type_source_ids

        expected_number_of_rows = 4
        number_of_rows = len(interface._get_events_data_dict()["stimulation_missing"].timestamps)
        assert number_of_rows == expected_number_of_rows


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
        event_extraction_configuration={"port_0": {"event_source": "TTL Input on AcqSystem1_0 board 0 port 0"}},
    )
    expected_temporal_alignment_keys = ("port_0",)
    expected_event_sources = (
        "TTL Input on AcqSystem1_0 board 0 port 1",
        "TTL Input on AcqSystem1_0 board 0 port 0",
    )
    expected_rows_per_table = {"Port0": 50}

    def check_extracted_metadata(self, metadata: dict):
        # Cheetah did not close this file properly, but the opening time is still in the header, in the line
        # "## Time Opened (m/d/y): 12/13/2019  (h:m:s.ms) 15:13:26.211".
        expected_session_start_time = "2019-12-13T15:13:26.211000"
        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time

        expected_column_names = ["event_id", "ttl_value", "event_string", "board", "port", "port_direction"]
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        column_names = list(event_types["port_0"]["columns"])
        assert column_names == expected_column_names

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
        event_strings = list(port_0["event_string"][:])
        assert event_strings == expected_event_strings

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
        ttl_values = list(port_0["ttl_value"][:])
        assert ttl_values == expected_ttl_values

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
        ports = list(port_0["port"][:])
        assert ports == expected_ports


class TestHeaderWithoutDateLines(EventsInterfaceTestMixin):
    """Pegasus 2.1.1 with the first header line and the date lines stripped by hand, so there is no session start."""

    data_interface_cls = NeuralynxEventsInterface

    interface_kwargs = dict(file_path=ECEPHY_DATA_PATH / "neuralynx" / "NoDateHeader" / "NoDateHeader.nev")
    expected_temporal_alignment_keys = ("event_records",)
    expected_event_sources = ("TTL Input on AcqSystem1_0 board 0 port 2",)
    expected_rows_per_table = {"EventRecords": 15}

    def check_extracted_metadata(self, metadata: dict):
        assert "session_start_time" not in metadata["NWBFile"]

        expected_column_names = ["event_id", "ttl_value", "event_string", "board", "port", "port_direction"]
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        column_names = list(event_types["event_records"]["columns"])
        assert column_names == expected_column_names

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
        event_strings = list(event_records["event_string"][:])
        assert event_strings == expected_event_strings

        expected_ttl_values = [0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0]
        ttl_values = list(event_records["ttl_value"][:])
        assert ttl_values == expected_ttl_values

        # 19 is the acquisition software and 20 is Atlas, the acquisition system, in Neuralynx's EventRecID list.
        expected_event_ids = [19, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 19]
        event_ids = list(event_records["event_id"][:])
        assert event_ids == expected_event_ids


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

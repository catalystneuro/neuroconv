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
    expected_temporal_alignment_keys = ("events",)
    expected_event_sources = ("Cheetah 32 DIO board 0 input TTL",)
    # All five unsigned words have the highest bit set. The text gives the board and direction but no port.
    expected_tables = {
        "Events": {
            "row_count": 5,
            "columns": ("timestamp", "event_id", "ttl_value", "event_string", "board", "port", "port_direction"),
            "rows": {
                0: (701.704988, 1, 0xFFE1, "Cheetah 32 DIO board 0 input TTL (0xFFE1)", 0, -1, "input"),
                1: (701.705978, 1, 0xFFE0, "Cheetah 32 DIO board 0 input TTL (0xFFE0)", 0, -1, "input"),
                2: (702.004628, 1, 0xFFE4, "Cheetah 32 DIO board 0 input TTL (0xFFE4)", 0, -1, "input"),
                3: (702.404588, 1, 0xFFE2, "Cheetah 32 DIO board 0 input TTL (0xFFE2)", 0, -1, "input"),
                4: (702.429602, 1, 0xFFE0, "Cheetah 32 DIO board 0 input TTL (0xFFE0)", 0, -1, "input"),
            },
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]

        # Every event type has the same six columns. The descriptions are checked in TestNamedTTLValues.
        expected_column_names = ["event_id", "ttl_value", "event_string", "board", "port", "port_direction"]
        column_names = list(event_types["events"]["columns"])
        assert column_names == expected_column_names

        # The header line "## Time Opened: (m/d/y): 5/29/2012  At Time: 14:23:19.38".
        expected_session_start_time = "2012-05-29T14:23:19.380000"
        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        expected_ttl_value_dtype = np.uint16
        ttl_value_dtype = nwbfile.events["Events"]["ttl_value"][:].dtype
        assert ttl_value_dtype == expected_ttl_value_dtype

        nwbfile.read_io.close()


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
    expected_temporal_alignment_keys = ("events",)
    expected_event_sources = (
        "detection",
        "stimulation",
        "TTL Input on AcqSystem1_0 board 0 port 0",
    )
    # In the event records, 19 marks acquisition, 4 a typed comment and 11 a digital input.
    # The two named inputs keep their words (1 and 2) but specify neither a board nor a port.
    expected_tables = {
        "Events": {
            "row_count": 12,
            "columns": ("timestamp", "event_id", "ttl_value", "event_string", "board", "port", "port_direction"),
            "rows": {
                0: (1678794171.607997, 19, 0, "Starting Recording", -1, -1, ""),
                1: (1678794176.217315, 4, 0, "start ontime", -1, -1, ""),
                2: (1678794176.239567, 11, 1, "detection", -1, -1, ""),
                3: (1678794176.239661, 11, 2, "stimulation", -1, -1, ""),
                4: (
                    1678794176.239786,
                    11,
                    0,
                    "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0000).",
                    0,
                    0,
                    "input",
                ),
            },
        },
    }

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
        columns = event_types["events"]["columns"]
        assert columns == expected_columns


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
    expected_temporal_alignment_keys = ("events",)
    expected_event_sources = ()
    # Pegasus uses event ID 23 for stimulation messages and 19 for the recording boundaries.
    expected_tables = {
        "Events": {
            "row_count": 5,
            "columns": ("timestamp", "event_id", "ttl_value", "event_string", "board", "port", "port_direction"),
            "rows": {
                0: (1784381780.991568, 19, 0, "Starting Recording", -1, -1, ""),
                1: (1784381792.916946, 23, 0, "Stimulation triggered", -1, -1, ""),
                2: (1784381792.929991, 23, 0, "Stimulation delivery begins", -1, -1, ""),
                3: (1784381988.40356, 23, 0, "Stimulation delivery ends", -1, -1, ""),
                4: (1784382024.204731, 19, 0, "Stopping Recording", -1, -1, ""),
            },
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        # No record states a board, port or port direction, but every event type has the same six columns.
        expected_column_names = ["event_id", "ttl_value", "event_string", "board", "port", "port_direction"]

        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        column_names = list(event_types["events"]["columns"])
        assert column_names == expected_column_names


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
    # The input named stimulation is line 1 of port 0, so the selected records carry the word 2.
    expected_tables = {
        "Stimulation": {
            "row_count": 4,
            "columns": ("timestamp", "event_id", "ttl_value", "event_string", "board", "port", "port_direction"),
            "rows": {
                0: (1678794176.239661, 11, 2, "stimulation", -1, -1, ""),
                1: (1678794176.239848, 11, 2, "stimulation", -1, -1, ""),
                2: (1678794177.121379, 11, 2, "stimulation", -1, -1, ""),
                3: (1678794177.121567, 11, 2, "stimulation", -1, -1, ""),
            },
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        # The text of a named input states no board, port or port direction, but the type has the same six columns.
        expected_column_names = ["event_id", "ttl_value", "event_string", "board", "port", "port_direction"]

        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        column_names = list(event_types["stimulation"]["columns"])
        assert column_names == expected_column_names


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
    # The 50 port 0 records in file order exclude the two port 1 records and the data loss messages.
    expected_tables = {
        "Port0": {
            "row_count": 50,
            "columns": ("timestamp", "event_id", "ttl_value", "event_string", "board", "port", "port_direction"),
            "rows": {
                0: (1527.201254, 11, 199, "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C7).", 0, 0, "input"),
                1: (1527.77791, 11, 198, "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).", 0, 0, "input"),
                2: (1528.012098, 11, 134, "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).", 0, 0, "input"),
                3: (1528.039535, 11, 198, "TTL Input on AcqSystem1_0 board 0 port 0 value (0x00C6).", 0, 0, "input"),
                4: (1528.069035, 11, 134, "TTL Input on AcqSystem1_0 board 0 port 0 value (0x0086).", 0, 0, "input"),
            },
        },
    }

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


class TestHeaderWithoutDateLines(EventsInterfaceTestMixin):
    """Pegasus 2.1.1 with the first header line and the date lines stripped by hand, so there is no session start."""

    data_interface_cls = NeuralynxEventsInterface

    interface_kwargs = dict(file_path=ECEPHY_DATA_PATH / "neuralynx" / "NoDateHeader" / "NoDateHeader.nev")
    expected_temporal_alignment_keys = ("events",)
    expected_event_sources = ("TTL Input on AcqSystem1_0 board 0 port 2",)
    # Event ID 19 marks recording boundaries. The Atlas records (20) show six pulses on port 2.
    expected_tables = {
        "Events": {
            "row_count": 15,
            "columns": ("timestamp", "event_id", "ttl_value", "event_string", "board", "port", "port_direction"),
            "rows": {
                0: (1561743775.931866, 19, 0, "Starting Recording", -1, -1, ""),
                1: (
                    1561743819.079411,
                    20,
                    0,
                    "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0000).",
                    0,
                    2,
                    "input",
                ),
                2: (
                    1561743820.279973,
                    20,
                    1,
                    "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0001).",
                    0,
                    2,
                    "input",
                ),
                3: (
                    1561743821.389379,
                    20,
                    0,
                    "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0000).",
                    0,
                    2,
                    "input",
                ),
                4: (
                    1561743828.517813,
                    20,
                    1,
                    "TTL Input on AcqSystem1_0 board 0 port 2 value (0x0001).",
                    0,
                    2,
                    "input",
                ),
                14: (1561743947.962765, 19, 0, "Stopping Recording", -1, -1, ""),
            },
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        assert "session_start_time" not in metadata["NWBFile"]

        expected_column_names = ["event_id", "ttl_value", "event_string", "board", "port", "port_direction"]
        event_types = metadata["Events"]["neuralynx_events"]["event_types"]
        column_names = list(event_types["events"]["columns"])
        assert column_names == expected_column_names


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

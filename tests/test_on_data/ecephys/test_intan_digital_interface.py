import re
from datetime import datetime, timezone

import numpy as np
import pytest
from pynwb import read_nwb
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.datainterfaces import IntanDigitalInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH


class TestIntanDigitalInterface(EventsInterfaceTestMixin):
    """
    This test a simple Intan digital file with a single enabled line
    """

    # A file whose digital-input word has a single toggling line, named "DIGITAL-IN-01" in the header
    # (line 0 of the port: this Intan software version names its lines from one while the positions
    # count from zero, which is why the position is the address and the name is not).
    FILE_PATH = ECEPHY_DATA_PATH / "intan" / "intan_fps_test_231117_052500" / "info.rhd"
    data_interface_cls = IntanDigitalInterface
    expected_event_sources = ("digital_inputs",)
    expected_rows_per_table = {"DIGITAL-IN-01": 1}
    expected_columns_per_table = {"DIGITAL-IN-01": ("timestamp", "line_index", "line_change", "duration")}
    expected_temporal_alignment_keys = ("DIGITAL-IN-01",)
    interface_kwargs = dict(file_path=FILE_PATH)

    def test_get_metadata(self):
        """get_metadata (default configuration) seeds one event_type per derived line, under the given
        metadata_key, named after the header's channel name, with the columns of the line and its change."""
        interface = IntanDigitalInterface(file_path=self.FILE_PATH, metadata_key="my_ttl")
        metadata = interface.get_metadata()

        # The Events block is namespaced under the given metadata_key ("my_ttl"); the fixture's one
        # line is the single event_type, named after its header channel name "DIGITAL-IN-01".
        event_types = metadata["Events"]["my_ttl"]["event_types"]

        expected_event_names = {"DIGITAL-IN-01": "DIGITAL-IN-01"}
        event_names = {source_id: event_type["event_name"] for source_id, event_type in event_types.items()}
        assert event_names == expected_event_names

        # The descriptions of the line columns come from `_on_change_columns`, which has its own tests.
        expected_column_names = {"DIGITAL-IN-01": ["line_index", "line_change"]}
        column_names = {source_id: list(event_type["columns"]) for source_id, event_type in event_types.items()}
        assert column_names == expected_column_names

    def test_port_lines(self):
        """The port the line sits on and its position there, read from the header: ``DIGITAL-IN-01`` is
        line 0 of the digital inputs."""
        port_lines = IntanDigitalInterface(file_path=self.FILE_PATH)._port_lines

        assert port_lines == {"digital_inputs": {0: "DIGITAL-IN-01"}}

    def test_run_conversion(self, tmp_path):
        """Generic end-to-end default: a conversion writes the line to nwbfile.events as an EventsTable
        named from the header channel, surviving a disk roundtrip. With no configuration the default
        detection is ``high_period`` (onset at the 0->1 rise, duration to the 1->0 fall, assuming an
        active-high line), so the table is durative; the fixture's single high pulse gives the exact onset
        and span asserted below."""
        interface = IntanDigitalInterface(file_path=self.FILE_PATH)
        metadata = interface.get_metadata()
        metadata["NWBFile"]["session_start_time"] = datetime.now(timezone.utc)  # Intan carries none

        path = tmp_path / "digital.nwb"
        interface.run_conversion(nwbfile_path=path, metadata=metadata, overwrite=True)

        nwbfile = read_nwb(path)
        tables = list(nwbfile.events.values())
        assert len(tables) == 1  # the word exposes one line -> one table
        table = tables[0]
        assert table.name == "DIGITAL-IN-01"  # named from the header channel
        assert set(table.colnames) == {
            "timestamp",
            "line_index",
            "line_change",
            "duration",
        }  # the default high_period is durative
        assert len(table) == 1  # one high pulse -> one event
        expected_timestamps = [0.1652]
        expected_durations = [0.5000333333333333]
        np.testing.assert_allclose(table["timestamp"][:], expected_timestamps)
        np.testing.assert_allclose(table["duration"][:], expected_durations)


class TestIntanDigitalBothWords(EventsInterfaceTestMixin):
    """This is a test for an Intan file carrying both digital words.

    One interface covers both, each word as a port of its own. With no configuration a recorded but idle
    line gets no table.
    """

    # RHS carrying a digital-input word with 9 lines and a digital-output word with 16, of which only
    # DIGITAL-IN-13/14/15 and DIGITAL-OUT-13/14/15 toggle. This is the shape the single-line fixture
    # cannot exercise.
    FILE_PATH = ECEPHY_DATA_PATH / "intan" / "rhs_stim_data_single_file_format" / "intanTestFile.rhs"
    data_interface_cls = IntanDigitalInterface
    expected_event_sources = ("digital_inputs", "digital_outputs")
    expected_rows_per_table = {
        "DIGITAL-IN-13": 3,
        "DIGITAL-IN-14": 10,
        "DIGITAL-IN-15": 10,
        "DIGITAL-OUT-13": 3,
        "DIGITAL-OUT-14": 10,
        "DIGITAL-OUT-15": 10,
    }
    expected_columns_per_table = {
        "DIGITAL-IN-13": ("timestamp", "line_index", "line_change", "duration"),
        "DIGITAL-IN-14": ("timestamp", "line_index", "line_change", "duration"),
        "DIGITAL-IN-15": ("timestamp", "line_index", "line_change", "duration"),
        "DIGITAL-OUT-13": ("timestamp", "line_index", "line_change", "duration"),
        "DIGITAL-OUT-14": ("timestamp", "line_index", "line_change", "duration"),
        "DIGITAL-OUT-15": ("timestamp", "line_index", "line_change", "duration"),
    }
    expected_temporal_alignment_keys = (
        "DIGITAL-IN-13",
        "DIGITAL-IN-14",
        "DIGITAL-IN-15",
        "DIGITAL-OUT-13",
        "DIGITAL-OUT-14",
        "DIGITAL-OUT-15",
    )
    interface_kwargs = dict(file_path=FILE_PATH)
    DIGITAL_IN = "USB board digital input channel"
    DIGITAL_OUT = "USB board digital output channel"

    def test_both_words_are_covered_without_naming_a_stream(self):
        """The interface is not told which digital word to read: it reads whichever the file carries, each
        as a port.

        Asserted as the whole inventory rather than by count, because the exact set is what carries the
        information. The input word's enabled lines are 01-06 and 13-15, skipping 07-12: the header names
        only the lines that were enabled at acquisition, so the inventory is that list rather than a
        contiguous range, and each line keeps its position on the port (``DIGITAL-IN-13`` is line 12).
        """
        port_lines = IntanDigitalInterface(file_path=self.FILE_PATH)._port_lines

        expected_port_lines = {
            "digital_inputs": {
                0: "DIGITAL-IN-01",
                1: "DIGITAL-IN-02",
                2: "DIGITAL-IN-03",
                3: "DIGITAL-IN-04",
                4: "DIGITAL-IN-05",
                5: "DIGITAL-IN-06",
                12: "DIGITAL-IN-13",
                13: "DIGITAL-IN-14",
                14: "DIGITAL-IN-15",
            },
            "digital_outputs": {line: f"DIGITAL-OUT-{line + 1:02d}" for line in range(16)},
        }
        assert port_lines == expected_port_lines

    def test_get_metadata(self):
        """With no configuration get_metadata lists the lines that fired, each named after its header channel
        name. A custom metadata_key namespaces the Events block."""
        interface = IntanDigitalInterface(file_path=self.FILE_PATH, metadata_key="digital")
        metadata = interface.get_metadata()

        event_types = metadata["Events"]["digital"]["event_types"]

        expected_event_names = {
            "DIGITAL-IN-13": "DIGITAL-IN-13",
            "DIGITAL-IN-14": "DIGITAL-IN-14",
            "DIGITAL-IN-15": "DIGITAL-IN-15",
            "DIGITAL-OUT-13": "DIGITAL-OUT-13",
            "DIGITAL-OUT-14": "DIGITAL-OUT-14",
            "DIGITAL-OUT-15": "DIGITAL-OUT-15",
        }
        event_names = {source_id: event_type["event_name"] for source_id, event_type in event_types.items()}
        assert event_names == expected_event_names

        # The descriptions of the line columns come from `_on_change_columns`, which has its own tests.
        expected_column_names = {
            "DIGITAL-IN-13": ["line_index", "line_change"],
            "DIGITAL-IN-14": ["line_index", "line_change"],
            "DIGITAL-IN-15": ["line_index", "line_change"],
            "DIGITAL-OUT-13": ["line_index", "line_change"],
            "DIGITAL-OUT-14": ["line_index", "line_change"],
            "DIGITAL-OUT-15": ["line_index", "line_change"],
        }
        column_names = {source_id: list(event_type["columns"]) for source_id, event_type in event_types.items()}
        assert column_names == expected_column_names

    def test_detection_configuration_is_deprecated_and_keeps_its_identifiers(self):
        """The released shape still works: it warns, and its event type keeps the identifier it had."""
        detection_configuration = {
            "DIGITAL-IN-14": [{"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising"}]
        }
        expected_warning = (
            "'detection_configuration' is deprecated and will be removed in v0.13.0. "
            "Use 'event_extraction_configuration' instead."
        )
        with pytest.warns(FutureWarning, match=re.escape(expected_warning)):
            interface = IntanDigitalInterface(file_path=self.FILE_PATH, detection_configuration=detection_configuration)
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        assert set(nwbfile.events) == {"DIGITAL-IN-14"}
        table = nwbfile.events["DIGITAL-IN-14"]
        assert table.colnames == ("timestamp", "line_index", "line_change")
        assert len(table) == 10

    def test_the_lines_of_a_port_are_read_in_one_call(self, monkeypatch):
        configuration = {
            name: {"event_source": "digital_inputs", "detection": {"lines": [line], "on_change": {"onset": "rising"}}}
            for name, line in (("line_12", 12), ("line_13", 13), ("line_14", 14))
        }
        interface = IntanDigitalInterface(file_path=self.FILE_PATH, event_extraction_configuration=configuration)
        recording = interface._recording_extractors["USB board digital input channel"]
        calls = []
        get_traces = recording.get_traces
        monkeypatch.setattr(recording, "get_traces", lambda **kwargs: calls.append(kwargs) or get_traces(**kwargs))

        interface.get_event_times("line_13")

        assert len(calls) == 1

    def test_unrecorded_line_raises(self):
        configuration = {
            "camera": {"event_source": "digital_inputs", "detection": {"lines": [7], "on_change": {"onset": "rising"}}}
        }
        expected_error = (
            "Event extraction entry 'camera' reads line 7 of 'digital_inputs', which the file did not record. "
            "Recorded lines: [0, 1, 2, 3, 4, 5, 12, 13, 14]."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            IntanDigitalInterface(file_path=self.FILE_PATH, event_extraction_configuration=configuration)


class TestIntanDigitalConfiguredIdleLine(EventsInterfaceTestMixin):
    """A line named in the configuration that never toggles is written as an empty table, beside a line that does."""

    # DIGITAL-IN-01 is line 0 of the digital inputs of this file and stays low for the whole recording.
    # DIGITAL-IN-14 is line 13 and carries 10 high pulses.
    FILE_PATH = ECEPHY_DATA_PATH / "intan" / "rhs_stim_data_single_file_format" / "intanTestFile.rhs"
    data_interface_cls = IntanDigitalInterface
    expected_event_sources = ("digital_inputs", "digital_outputs")
    expected_rows_per_table = {"DIGITAL-IN-01": 0, "DIGITAL-IN-14": 10}
    expected_columns_per_table = {
        # A table with no rows is read back with its columns in alphabetical order.
        "DIGITAL-IN-01": ("line_change", "line_index", "timestamp"),
        "DIGITAL-IN-14": ("timestamp", "line_index", "line_change", "duration"),
    }
    expected_temporal_alignment_keys = ("DIGITAL-IN-01", "DIGITAL-IN-14")
    interface_kwargs = dict(
        file_path=FILE_PATH,
        event_extraction_configuration={
            "DIGITAL-IN-01": {
                "event_source": "digital_inputs",
                "detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
            },
            "DIGITAL-IN-14": {
                "event_source": "digital_inputs",
                "detection": {"lines": [13], "on_change": {"onset": "rising", "end": "falling"}},
            },
        },
    )


class TestIntanDigitalFileWithoutDigitalChannels:
    """An Intan session recorded with its digital inputs and outputs switched off."""

    # Amplifier-only RHD: the header declares neither digital word, so neo reports no digital stream.
    # Ordinary data rather than a defect, since Intan's header names only the lines that were enabled
    # at acquisition.
    FILE_PATH = ECEPHY_DATA_PATH / "intan" / "test_tetrode_240502_162925" / "test_tetrode_240502_162925.rhd"

    def test_a_file_with_no_digital_channels_is_refused_at_construction(self):
        """The interface says what is wrong with the file rather than what is wrong with the arguments.

        Without this, the default configuration derived from an empty inventory comes out empty and is
        refused by the shared validator's empty-configuration guard, whose message tells the caller to
        pass the ``None`` they just passed.
        """
        assert IntanDigitalInterface.get_available_event_sources(self.FILE_PATH) == []
        with pytest.warns(UserWarning, match="saved_files_are_split=True"):
            with pytest.raises(ValueError, match="carries no digital channels"):
                IntanDigitalInterface(file_path=self.FILE_PATH)

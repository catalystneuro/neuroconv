import re

import pytest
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
    expected_session_start_time = None
    expected_event_sources = ("digital_inputs",)
    # A single high pulse on the first recorded line, sampled at 30 kHz.
    expected_tables = {
        "DIGITAL-IN-01": {
            "row_count": 2,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (4956 / 30_000, 0, "rising"),
                1: (19957 / 30_000, 0, "falling"),
            },
        },
    }
    expected_temporal_alignment_keys = ("DIGITAL-IN-01",)
    interface_kwargs = dict(file_path=FILE_PATH)

    def test_port_lines(self):
        """The port the line sits on and its position there, read from the header: ``DIGITAL-IN-01`` is
        line 0 of the digital inputs."""
        port_lines = IntanDigitalInterface(file_path=self.FILE_PATH)._port_lines

        assert port_lines == {"digital_inputs": {0: "DIGITAL-IN-01"}}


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
    expected_session_start_time = None
    expected_event_sources = ("digital_inputs", "digital_outputs")
    # The two 25 kHz words have matching transitions on lines 12, 13 and 14.
    expected_tables = {
        "DIGITAL-IN-13": {
            "row_count": 6,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (18 / 25_000, 12, "rising"),
                1: (19 / 25_000, 12, "falling"),
                2: (8203 / 25_000, 12, "rising"),
                3: (8204 / 25_000, 12, "falling"),
                4: (8435 / 25_000, 12, "rising"),
            },
        },
        "DIGITAL-IN-14": {
            "row_count": 20,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (5 / 25_000, 13, "rising"),
                1: (18 / 25_000, 13, "falling"),
                2: (214 / 25_000, 13, "rising"),
                3: (215 / 25_000, 13, "falling"),
                4: (4352 / 25_000, 13, "rising"),
            },
        },
        "DIGITAL-IN-15": {
            "row_count": 20,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (5 / 25_000, 14, "falling"),
                1: (19 / 25_000, 14, "rising"),
                2: (214 / 25_000, 14, "falling"),
                3: (215 / 25_000, 14, "rising"),
                4: (4352 / 25_000, 14, "falling"),
            },
        },
        "DIGITAL-OUT-13": {
            "row_count": 6,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (18 / 25_000, 12, "rising"),
                1: (19 / 25_000, 12, "falling"),
                2: (8203 / 25_000, 12, "rising"),
                3: (8204 / 25_000, 12, "falling"),
                4: (8435 / 25_000, 12, "rising"),
            },
        },
        "DIGITAL-OUT-14": {
            "row_count": 20,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (5 / 25_000, 13, "rising"),
                1: (18 / 25_000, 13, "falling"),
                2: (214 / 25_000, 13, "rising"),
                3: (215 / 25_000, 13, "falling"),
                4: (4352 / 25_000, 13, "rising"),
            },
        },
        "DIGITAL-OUT-15": {
            "row_count": 20,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (5 / 25_000, 14, "falling"),
                1: (19 / 25_000, 14, "rising"),
                2: (214 / 25_000, 14, "falling"),
                3: (215 / 25_000, 14, "rising"),
                4: (4352 / 25_000, 14, "falling"),
            },
        },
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
            name: {
                "event_source": "digital_inputs",
                "event_detection": {"lines": [line], "on_change": {"onset": "rising"}},
            }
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
            "camera": {
                "event_source": "digital_inputs",
                "event_detection": {"lines": [7], "on_change": {"onset": "rising"}},
            }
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
    expected_session_start_time = None
    expected_event_sources = ("digital_inputs", "digital_outputs")
    expected_tables = {
        # Empty tables are read back with their columns in alphabetical order.
        "DIGITAL-IN-01": {"row_count": 0, "columns": ("line_change", "line_index", "timestamp"), "rows": {}},
        "DIGITAL-IN-14": {
            "row_count": 10,
            "columns": ("timestamp", "line_index", "line_change", "duration"),
            "rows": {
                0: (5 / 25_000, 13, "rising", 18 / 25_000 - 5 / 25_000),
                1: (214 / 25_000, 13, "rising", 215 / 25_000 - 214 / 25_000),
                2: (4352 / 25_000, 13, "rising", 4353 / 25_000 - 4352 / 25_000),
                3: (8190 / 25_000, 13, "rising", 8203 / 25_000 - 8190 / 25_000),
                4: (8422 / 25_000, 13, "rising", 8435 / 25_000 - 8422 / 25_000),
            },
        },
    }
    expected_temporal_alignment_keys = ("DIGITAL-IN-01", "DIGITAL-IN-14")
    interface_kwargs = dict(
        file_path=FILE_PATH,
        event_extraction_configuration={
            "DIGITAL-IN-01": {
                "event_source": "digital_inputs",
                "event_detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
            },
            "DIGITAL-IN-14": {
                "event_source": "digital_inputs",
                "event_detection": {"lines": [13], "on_change": {"onset": "rising", "end": "falling"}},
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

import re
from datetime import datetime

import numpy as np
import pytest
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.datainterfaces import DoricEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import OPHYS_DATA_PATH
except ImportError:
    from setup_paths import OPHYS_DATA_PATH


class TestDoricEventsSingleLine(EventsInterfaceTestMixin):
    """DoricEventsInterface edge-detects each DigitalIO line of a modern ``.doric`` file.

    ``single_line.doric`` (modern DataAcquisition layout, ~1000 Hz) has one toggling line ``Camera1``
    (six single-sample pulses) and a held-constant line ``DigitalCh1``, which gets no table by default,
    plus a ``Created`` session timestamp.
    """

    FILE_PATH = OPHYS_DATA_PATH / "events_datasets" / "doric" / "root_is_data_acquisition" / "single_line.doric"
    data_interface_cls = DoricEventsInterface
    expected_event_sources = ("Camera1", "DigitalIO")
    # The six pulses on Camera1 each give a rise and a fall.
    expected_tables = {
        "Camera1": {
            "row_count": 12,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (0.002, 0, "rising"),
                1: (0.003, 0, "falling"),
                2: (0.018, 0, "rising"),
                3: (0.019, 0, "falling"),
                4: (0.035, 0, "rising"),
            },
        },
    }
    expected_temporal_alignment_keys = ("Camera1",)
    interface_kwargs = dict(file_path=FILE_PATH)

    @pytest.fixture
    def interface(self):
        return DoricEventsInterface(file_path=self.FILE_PATH)

    def test_get_metadata(self, interface):
        metadata = interface.get_metadata()

        # session_start_time is read from the file's "Created" HDF5 attribute.
        assert metadata["NWBFile"]["session_start_time"] == datetime(2024, 6, 24, 13, 58, 38)

    def test_rising_detection_is_onset_only(self):
        """An onset with no end reads point events (onset timestamps only, no duration column)."""
        interface = DoricEventsInterface(
            file_path=self.FILE_PATH,
            event_extraction_configuration={
                "Camera1": {
                    "event_source": "Camera1",
                    "event_detection": {"lines": [0], "on_change": {"onset": "rising"}},
                }
            },
        )
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        camera_events = nwbfile.get_events_table("Camera1")
        assert camera_events.colnames == ("timestamp", "line_index", "line_change")
        assert np.allclose(camera_events["timestamp"][:], [0.002, 0.018, 0.035, 0.051, 0.068, 0.085])

    def test_detection_configuration_is_deprecated_and_keeps_its_identifiers(self):
        """The released shape still works: it warns, and each event type keeps the identifier it derived."""
        detection_configuration = {
            "Camera1": [
                {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising"},
                {"signal_conditioning": {"binarize": "midpoint"}, "detection": "falling"},
            ]
        }
        expected_warning = (
            "'detection_configuration' is deprecated and will be removed in v0.13.0. "
            "Use 'event_extraction_configuration' instead."
        )
        with pytest.warns(FutureWarning, match=re.escape(expected_warning)):
            interface = DoricEventsInterface(file_path=self.FILE_PATH, detection_configuration=detection_configuration)
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        # The derived identifiers are the addressing keys; each CamelCases into its table's object name.
        assert interface.get_event_type_ids() == ["Camera1_rising", "Camera1_falling"]
        rising_events = nwbfile.get_events_table("Camera1Rising")
        falling_events = nwbfile.get_events_table("Camera1Falling")
        assert np.allclose(rising_events["timestamp"][:], [0.002, 0.018, 0.035, 0.051, 0.068, 0.085])
        # Each pulse is one sample wide, so every falling edge trails its rising edge by one frame.
        assert np.allclose(falling_events["timestamp"][:], [0.003, 0.019, 0.036, 0.052, 0.069, 0.086])


class TestDoricEventsConfiguredIdleLine(EventsInterfaceTestMixin):
    """A line named in the configuration that never toggles is written as an empty table, beside a line that does."""

    # In single_line.doric, DigitalCh1 is line 0 of DigitalIO and is held constant for the whole recording.
    # Camera1 is line 0 of its own source and carries six single-sample pulses.
    FILE_PATH = OPHYS_DATA_PATH / "events_datasets" / "doric" / "root_is_data_acquisition" / "single_line.doric"
    data_interface_cls = DoricEventsInterface
    expected_event_sources = ("Camera1", "DigitalIO")
    expected_tables = {
        "Camera1": {
            "row_count": 6,
            "columns": ("timestamp", "line_index", "line_change", "duration"),
            "rows": {
                0: (0.002, 0, "rising", 0.003 - 0.002),
                1: (0.018, 0, "rising", 0.019 - 0.018),
                2: (0.035, 0, "rising", 0.036 - 0.035),
                3: (0.051, 0, "rising", 0.052 - 0.051),
                4: (0.068, 0, "rising", 0.069 - 0.068),
            },
        },
        # Empty tables are read back with their columns in alphabetical order.
        "DigitalCh1": {"row_count": 0, "columns": ("line_change", "line_index", "timestamp"), "rows": {}},
    }
    expected_temporal_alignment_keys = ("Camera1", "DigitalCh1")
    interface_kwargs = dict(
        file_path=FILE_PATH,
        event_extraction_configuration={
            "Camera1": {
                "event_source": "Camera1",
                "event_detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
            },
            "DigitalCh1": {
                "event_source": "DigitalIO",
                "event_detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
            },
        },
    )


class TestDoricEventsMultiLine(EventsInterfaceTestMixin):
    """``multi_line.doric`` carries three toggling lines and no embedded session timestamp.

    Lines: ``CAM1`` (high at the start, then three short pulses), ``EXC1`` (high at the start, then one
    ~23 ms pulse), and ``EXC2`` (two pulses, the last still high at the file's end).
    The root carries no ``Created`` attribute, so ``session_start_time`` is not populated.
    """

    FILE_PATH = OPHYS_DATA_PATH / "events_datasets" / "doric" / "root_is_data_acquisition" / "multi_line.doric"
    data_interface_cls = DoricEventsInterface
    expected_event_sources = ("CAM1", "EXC1", "EXC2")
    # CAM1 and EXC1 start high. The first recorded transition on EXC2 is a rise.
    expected_tables = {
        "CAM1": {
            "row_count": 7,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (0.002, 0, "falling"),
                1: (0.026, 0, "rising"),
                2: (0.027, 0, "falling"),
                3: (0.051, 0, "rising"),
                4: (0.052, 0, "falling"),
            },
        },
        "EXC1": {
            "row_count": 3,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (0.023, 0, "falling"),
                1: (0.05, 0, "rising"),
                2: (0.073, 0, "falling"),
            },
        },
        "EXC2": {
            "row_count": 3,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (0.025, 0, "rising"),
                1: (0.048, 0, "falling"),
                2: (0.075, 0, "rising"),
            },
        },
    }
    expected_temporal_alignment_keys = ("CAM1", "EXC1", "EXC2")
    interface_kwargs = dict(file_path=FILE_PATH)

    def test_metadata_propagation(self):
        """The editable events metadata reaches each event type by ``metadata_key`` -> its
        ``event_type_id`` (the line name, the join key) and sets a friendly ``event_name``, which
        the writer CamelCases into the table's NWB object name, and an ``event_description``, which becomes
        that table's description. Names and descriptions are the whole annotation surface here: these
        events are timestamps (+durations) only, no value column."""
        metadata_key = "doric_metadata_key"

        # Per line, defined once and reused both when setting the metadata and when asserting the result:
        # the source id (the line name) that addresses it, the event_name we set (which CamelCases into
        # the table object name given beside it), and the event_description we set.
        cam_id, cam_name, cam_table = "CAM1", "camera_trigger", "CameraTrigger"
        exc1_id, exc1_name, exc1_table = "EXC1", "excitation_one", "ExcitationOne"
        exc2_id, exc2_name, exc2_table = "EXC2", "excitation_two", "ExcitationTwo"
        cam_description = "Camera trigger pulses."
        exc1_description = "First excitation channel gate."
        exc2_description = "Second excitation channel gate."

        interface = DoricEventsInterface(file_path=self.FILE_PATH, metadata_key=metadata_key)
        metadata = interface.get_metadata()
        metadata["NWBFile"]["session_start_time"] = datetime(2024, 1, 1)  # not in the file; supply for the write

        # Reach the event types by metadata_key -> event_type_id (the addressing/join keys).
        event_types = metadata["Events"][metadata_key]["event_types"]
        assert set(event_types) == {cam_id, exc1_id, exc2_id}

        event_types[cam_id]["event_name"] = cam_name
        event_types[cam_id]["event_description"] = cam_description
        event_types[exc1_id]["event_name"] = exc1_name
        event_types[exc1_id]["event_description"] = exc1_description
        event_types[exc2_id]["event_name"] = exc2_name
        event_types[exc2_id]["event_description"] = exc2_description

        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        events = nwbfile.events

        # Each event_name CamelCases into its table's NWB object name; the line names are the addressing
        # keys, not the table names.
        assert set(events.keys()) == {cam_table, exc1_table, exc2_table}
        assert events[cam_table].description == cam_description
        assert events[exc1_table].description == exc1_description
        assert events[exc2_table].description == exc2_description

    def test_selection_by_inclusion(self):
        """Naming one line derives only that line; the others are not written."""
        interface = DoricEventsInterface(
            file_path=self.FILE_PATH,
            event_extraction_configuration={
                "CAM1": {
                    "event_source": "CAM1",
                    "event_detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
                }
            },
        )
        nwbfile = mock_NWBFile()
        metadata = interface.get_metadata()
        metadata["NWBFile"]["session_start_time"] = datetime(2024, 1, 1)
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        assert set(nwbfile.events.keys()) == {"CAM1"}


class TestDoricEventsLegacyTraces(EventsInterfaceTestMixin):
    """The legacy "EPConsole" ``.doric`` layout (root group ``Traces``) is read by the same interface.

    Here digital lines are the ``DI--O-*`` streams nested as ``Traces/<console>/<stream>/<stream>`` on a
    shared per-console ``Time(s)`` base, not ``DigitalIO`` datasets. ``varied_intervals.doric`` carries one
    line ``DI--O-1`` with five real behavioral pulses of varied duration (0.82-3.56 s) at the native
    ~12 kHz float64 clock, and no ``Created`` attribute.
    """

    FILE_PATH = OPHYS_DATA_PATH / "events_datasets" / "doric" / "root_is_traces" / "varied_intervals.doric"
    data_interface_cls = DoricEventsInterface
    expected_event_sources = ("DigitalIO",)
    # Five pulses on DI--O-1, using the shared Time(s) dataset.
    expected_tables = {
        "DI--O-1": {
            "row_count": 10,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (0.30004500000000434, 0, "rising"),
                1: (2.040140000000001, 0, "falling"),
                2: (2.640063999999999, 0, "rising"),
                3: (4.570146000000005, 0, "falling"),
                4: (5.170070000000003, 0, "rising"),
            },
        },
    }
    expected_temporal_alignment_keys = ("DI--O-1",)
    interface_kwargs = dict(file_path=FILE_PATH)

    @pytest.fixture
    def interface(self):
        return DoricEventsInterface(file_path=self.FILE_PATH)

    def test_get_metadata(self, interface):
        metadata = interface.get_metadata()

        # Legacy files carry no root "Created" attribute, so session_start_time is not populated.
        assert "session_start_time" not in metadata["NWBFile"]

    def test_unrecorded_line_raises(self):
        """``DI--O-1`` is line 0 of ``DigitalIO``, and the file records no other numbered line."""
        configuration = {
            "ttl": {"event_source": "DigitalIO", "event_detection": {"lines": [1], "on_change": {"onset": "rising"}}}
        }
        expected_error = (
            "Event extraction entry 'ttl' reads line 1 of 'DigitalIO', which the file did not record. "
            "Recorded lines: [0]."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            DoricEventsInterface(file_path=self.FILE_PATH, event_extraction_configuration=configuration)

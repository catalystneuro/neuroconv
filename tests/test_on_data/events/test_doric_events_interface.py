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
    (six single-sample pulses) and a held-constant line ``DigitalCh1`` (an event type that never fired,
    written as a zero-row table), plus a ``Created`` session timestamp.
    """

    FILE_PATH = OPHYS_DATA_PATH / "events_datasets" / "doric" / "root_is_data_acquisition" / "single_line.doric"
    data_interface_cls = DoricEventsInterface
    expected_event_sources = ("Camera1", "DigitalIO")
    expected_rows_per_table = {"Camera1": 6, "DigitalCh1": 0}
    expected_columns_per_table = {
        "Camera1": ("timestamp", "line_index", "line_change", "duration"),
        # A table with no rows is read back with its columns in alphabetical order.
        "DigitalCh1": ("line_change", "line_index", "timestamp"),
    }
    expected_temporal_alignment_keys = ("Camera1", "DigitalCh1")
    interface_kwargs = dict(file_path=FILE_PATH)

    @pytest.fixture
    def interface(self):
        return DoricEventsInterface(file_path=self.FILE_PATH)

    def test_get_metadata(self, interface):
        metadata = interface.get_metadata()

        # Every discovered line is seeded, named after the line (identity-in-header, no source prose).
        # DigitalCh1 is constant in this file and appears anyway: whether a line fired is a property of
        # the recording, not of the configuration, so metadata is seeded from the resolved plan and
        # costs no data read.
        event_types = metadata["Events"]["doric_events"]["event_types"]

        expected_event_names = {"Camera1": "Camera1", "DigitalCh1": "DigitalCh1"}
        event_names = {source_id: event_type["event_name"] for source_id, event_type in event_types.items()}
        assert event_names == expected_event_names

        # The descriptions of the line columns come from `_on_change_columns`, which has its own tests.
        expected_column_names = {"Camera1": ["line_index", "line_change"], "DigitalCh1": ["line_index", "line_change"]}
        column_names = {source_id: list(event_type["columns"]) for source_id, event_type in event_types.items()}
        assert column_names == expected_column_names

        # session_start_time is read from the file's "Created" HDF5 attribute.
        assert metadata["NWBFile"]["session_start_time"] == datetime(2024, 6, 24, 13, 58, 38)

    def test_add_to_nwbfile(self, interface):
        """The default detection is high_period: onset at each rising edge, duration to the falling edge."""
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        camera_events = nwbfile.get_events_table("Camera1")  # kept verbatim (no slash to drop)
        assert camera_events.colnames == ("timestamp", "line_index", "line_change", "duration")

        expected_timestamps = [0.002, 0.018, 0.035, 0.051, 0.068, 0.085]  # six rising edges
        assert np.allclose(camera_events["timestamp"][:], expected_timestamps)

        # Single-sample pulses at ~1000 Hz: each high period is one frame (~0.001 s).
        expected_durations = [0.001, 0.001, 0.001, 0.001, 0.001, 0.001]
        assert np.allclose(camera_events["duration"][:], expected_durations, atol=1e-6)

    def test_unfired_line_writes_a_zero_row_table(self, interface):
        """A constant line is still an event type: the type existed in the recording, nothing fired."""
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        constant_line_events = nwbfile.get_events_table("DigitalCh1")
        assert len(constant_line_events) == 0

    def test_rising_detection_is_onset_only(self):
        """An onset with no end reads point events (onset timestamps only, no duration column)."""
        interface = DoricEventsInterface(
            file_path=self.FILE_PATH,
            event_extraction_configuration={
                "Camera1": {"event_source": "Camera1", "detection": {"lines": [0], "on_change": {"onset": "rising"}}}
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
        assert interface.get_event_type_source_ids() == ["Camera1_rising", "Camera1_falling"]
        rising_events = nwbfile.get_events_table("Camera1Rising")
        falling_events = nwbfile.get_events_table("Camera1Falling")
        assert np.allclose(rising_events["timestamp"][:], [0.002, 0.018, 0.035, 0.051, 0.068, 0.085])
        # Each pulse is one sample wide, so every falling edge trails its rising edge by one frame.
        assert np.allclose(falling_events["timestamp"][:], [0.003, 0.019, 0.036, 0.052, 0.069, 0.086])


class TestDoricEventsMultiLine(EventsInterfaceTestMixin):
    """``multi_line.doric`` carries three toggling lines and no embedded session timestamp.

    Lines: ``CAM1`` (three short pulses), ``EXC1`` (one ~23 ms pulse), and ``EXC2`` (two pulses, the
    last still high at the file's end so its high_period duration is ``NaN``, a truncated interval).
    The root carries no ``Created`` attribute, so ``session_start_time`` is not populated.
    """

    FILE_PATH = OPHYS_DATA_PATH / "events_datasets" / "doric" / "root_is_data_acquisition" / "multi_line.doric"
    data_interface_cls = DoricEventsInterface
    expected_event_sources = ("CAM1", "EXC1", "EXC2")
    expected_rows_per_table = {"CAM1": 3, "EXC1": 1, "EXC2": 2}
    expected_columns_per_table = {
        "CAM1": ("timestamp", "line_index", "line_change", "duration"),
        "EXC1": ("timestamp", "line_index", "line_change", "duration"),
        "EXC2": ("timestamp", "line_index", "line_change", "duration"),
    }
    expected_temporal_alignment_keys = ("CAM1", "EXC1", "EXC2")
    interface_kwargs = dict(file_path=FILE_PATH)

    @pytest.fixture
    def interface(self):
        return DoricEventsInterface(file_path=self.FILE_PATH)

    def test_get_metadata(self):
        # metadata_key is set on the interface (__init__) and namespaces its events metadata.
        metadata_key = "doric_metadata_key"
        interface = DoricEventsInterface(file_path=self.FILE_PATH, metadata_key=metadata_key)
        metadata = interface.get_metadata()

        # Three toggling lines, so three event types are seeded (one EventsTable each), named after the
        # line (identity-in-header, no source prose).
        event_types = metadata["Events"][metadata_key]["event_types"]

        expected_event_names = {"CAM1": "CAM1", "EXC1": "EXC1", "EXC2": "EXC2"}
        event_names = {source_id: event_type["event_name"] for source_id, event_type in event_types.items()}
        assert event_names == expected_event_names

        # The descriptions of the line columns come from `_on_change_columns`, which has its own tests.
        expected_column_names = {
            "CAM1": ["line_index", "line_change"],
            "EXC1": ["line_index", "line_change"],
            "EXC2": ["line_index", "line_change"],
        }
        column_names = {source_id: list(event_type["columns"]) for source_id, event_type in event_types.items()}
        assert column_names == expected_column_names

    def test_add_to_nwbfile(self, interface):
        """Each toggling line becomes its own EventsTable (one table per line), durative by default."""
        nwbfile = mock_NWBFile()
        metadata = interface.get_metadata()
        metadata["NWBFile"]["session_start_time"] = datetime(2024, 1, 1)  # not in the file; supply for the write
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        events = nwbfile.events

        # One EventsTable per digital line, each named after the line.
        assert set(events.keys()) == {"CAM1", "EXC1", "EXC2"}

        # CAM1: three single-sample pulses.
        cam1 = events["CAM1"]
        assert cam1.colnames == ("timestamp", "line_index", "line_change", "duration")
        np.testing.assert_allclose(cam1["timestamp"][:], [0.026, 0.051, 0.076], atol=1e-6)
        np.testing.assert_allclose(cam1["duration"][:], [0.001, 0.001, 0.001], atol=1e-6)

        # EXC1: one ~23 ms pulse.
        exc1 = events["EXC1"]
        assert exc1.colnames == ("timestamp", "line_index", "line_change", "duration")
        np.testing.assert_allclose(exc1["timestamp"][:], [0.05], atol=1e-6)
        np.testing.assert_allclose(exc1["duration"][:], [0.023], atol=1e-6)

        # EXC2: two pulses; the last is still high at the file's end, so it has no closing edge and its
        # duration is NaN (a truncated interval).
        exc2 = events["EXC2"]
        assert exc2.colnames == ("timestamp", "line_index", "line_change", "duration")
        np.testing.assert_allclose(exc2["timestamp"][:], [0.025, 0.075], atol=1e-6)
        np.testing.assert_allclose(exc2["duration"][:], [0.023, np.nan], atol=1e-6)  # equal_nan by default

    def test_metadata_propagation(self):
        """The editable events metadata reaches each event type by ``metadata_key`` -> its
        ``event_type_source_id`` (the line name, the join key) and sets a friendly ``event_name``, which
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

        # Reach the event types by metadata_key -> event_type_source_id (the addressing/join keys).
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
                    "detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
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
    expected_rows_per_table = {"DI--O-1": 5}
    expected_columns_per_table = {"DI--O-1": ("timestamp", "line_index", "line_change", "duration")}
    expected_temporal_alignment_keys = ("DI--O-1",)
    interface_kwargs = dict(file_path=FILE_PATH)

    @pytest.fixture
    def interface(self):
        return DoricEventsInterface(file_path=self.FILE_PATH)

    def test_get_metadata(self, interface):
        metadata = interface.get_metadata()

        # The lone DI--O-1 line is discovered from the Traces layout and seeded, named after the line.
        event_types = metadata["Events"]["doric_events"]["event_types"]

        expected_event_names = {"DI--O-1": "DI--O-1"}
        event_names = {source_id: event_type["event_name"] for source_id, event_type in event_types.items()}
        assert event_names == expected_event_names

        # The descriptions of the line columns come from `_on_change_columns`, which has its own tests.
        expected_column_names = {"DI--O-1": ["line_index", "line_change"]}
        column_names = {source_id: list(event_type["columns"]) for source_id, event_type in event_types.items()}
        assert column_names == expected_column_names

        # Legacy files carry no root "Created" attribute, so session_start_time is not populated.
        assert "session_start_time" not in metadata["NWBFile"]

    def test_add_to_nwbfile(self, interface):
        """The default high_period reading recovers the five varied-duration pulses from the DI--O-1 line."""
        nwbfile = mock_NWBFile()
        metadata = interface.get_metadata()
        metadata["NWBFile"]["session_start_time"] = datetime(2024, 1, 1)  # not in the file; supply for the write
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("DI--O-1")
        assert events.colnames == ("timestamp", "line_index", "line_change", "duration")

        # Five pulses; onsets read from the shared Time(s) base, durations exact from the native clock.
        expected_timestamps = [0.300, 2.640, 5.170, 9.330, 10.800]
        expected_durations = [1.740, 1.930, 3.560, 0.870, 0.820]
        np.testing.assert_allclose(events["timestamp"][:], expected_timestamps, atol=1e-3)
        np.testing.assert_allclose(events["duration"][:], expected_durations, atol=1e-3)

    def test_unrecorded_line_raises(self):
        """``DI--O-1`` is line 0 of ``DigitalIO``, and the file records no other numbered line."""
        configuration = {
            "ttl": {"event_source": "DigitalIO", "detection": {"lines": [1], "on_change": {"onset": "rising"}}}
        }
        expected_error = (
            "Event extraction entry 'ttl' reads line 1 of 'DigitalIO', which the file did not record. "
            "Recorded lines: [0]."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            DoricEventsInterface(file_path=self.FILE_PATH, event_extraction_configuration=configuration)

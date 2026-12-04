import re

import numpy as np
import pytest
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.datainterfaces import DoricCSVEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import OPHYS_DATA_PATH
except ImportError:
    from setup_paths import OPHYS_DATA_PATH

# The columns every event type detected on one line carries: the line's position and the direction of its change.
EXPECTED_LINE_COLUMNS = {
    "line_index": {
        "column_name": "line_index",
        "description": "The position of the line that changed, counted from 0.",
    },
    "line_change": {
        "column_name": "line_change",
        "description": "The direction of the change of the line at the event's timestamp.",
        "column_categories": {"labels": {"rising": "rising", "falling": "falling"}},
    },
}

FILE_PATH = OPHYS_DATA_PATH / "events_datasets" / "doric" / "csv_export" / "interval_events.csv"


class TestDoricCSVEvents(EventsInterfaceTestMixin):
    """DoricCSVEventsInterface edge-detects each Digital I/O column of a DoricStudio CSV export.

    The fixture (``interval_events.csv``) has a grouped two-row header and a single digital column
    ``DI/O-1`` on a ``Time(s)`` clock, carrying three pulses (durations 0.96, 2.0, 2.0 s).
    """

    data_interface_cls = DoricCSVEventsInterface
    expected_event_sources = ("DigitalIO",)
    expected_rows_per_table = {"DIO-1": 3}
    expected_temporal_alignment_keys = ("DI/O-1",)
    interface_kwargs = dict(file_path=FILE_PATH)

    @pytest.fixture
    def interface(self):
        return DoricCSVEventsInterface(file_path=FILE_PATH)

    def test_get_metadata(self):
        # metadata_key is set on the interface (__init__) and namespaces its events metadata.
        metadata_key = "doric_metadata_key"
        interface = DoricCSVEventsInterface(file_path=FILE_PATH, metadata_key=metadata_key)
        metadata = interface.get_metadata()

        # DI/O-1 keyed by the raw column name (identity-in-header); the human-facing event_name drops
        # the slash (an NWB object name cannot hold "/").
        expected_events_metadata = {
            metadata_key: {
                "event_types": {
                    "DI/O-1": {"event_name": "DIO-1", "columns": EXPECTED_LINE_COLUMNS},
                },
            },
        }
        assert metadata["Events"] == expected_events_metadata

    def test_add_to_nwbfile_default_high_period(self, interface):
        """The default detect is high_period: onset at each rising edge, duration to the falling edge."""
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        events_table = nwbfile.get_events_table("DIO-1")  # "DI/O-1" with the slash dropped
        assert events_table.colnames == ("timestamp", "line_index", "line_change", "duration")

        expected_timestamps = [15.9069085, 30.8718085, 45.8699085]  # three pulses (rising edges)
        assert np.allclose(events_table["timestamp"][:], expected_timestamps)

        expected_durations = [0.9628, 2.0003, 2.0003]  # rise-to-fall span of each pulse, in seconds
        assert np.allclose(events_table["duration"][:], expected_durations, atol=1e-4)

    def test_rising_detection_is_onset_only(self):
        """An onset with no end reads point events (onset timestamps only, no duration column)."""
        interface = DoricCSVEventsInterface(
            file_path=FILE_PATH,
            event_extraction_configuration={
                "DI/O-1": {"event_source": "DigitalIO", "detection": {"lines": [0], "on_change": {"onset": "rising"}}}
            },
        )
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        events_table = nwbfile.get_events_table("DIO-1")
        assert events_table.colnames == ("timestamp", "line_index", "line_change")
        assert np.allclose(events_table["timestamp"][:], [15.9069085, 30.8718085, 45.8699085])

    def test_detection_configuration_is_deprecated_and_keeps_its_identifiers(self):
        """The released shape still works: it warns, and its event type keeps the identifier it had."""
        detection_configuration = {"DI/O-1": [{"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising"}]}
        expected_warning = (
            "'detection_configuration' is deprecated and will be removed in v0.13.0. "
            "Use 'event_extraction_configuration' instead."
        )
        with pytest.warns(FutureWarning, match=re.escape(expected_warning)):
            interface = DoricCSVEventsInterface(file_path=FILE_PATH, detection_configuration=detection_configuration)
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        events_table = nwbfile.get_events_table("DIO-1")
        assert set(nwbfile.events.keys()) == {"DIO-1"}
        assert events_table.colnames == ("timestamp", "line_index", "line_change")
        assert np.allclose(events_table["timestamp"][:], [15.9069085, 30.8718085, 45.8699085])

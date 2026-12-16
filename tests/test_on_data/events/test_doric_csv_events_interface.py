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


FILE_PATH = OPHYS_DATA_PATH / "events_datasets" / "doric" / "csv_export" / "interval_events.csv"


class TestDoricCSVEvents(EventsInterfaceTestMixin):
    """DoricCSVEventsInterface edge-detects each Digital I/O column of a DoricStudio CSV export.

    The fixture (``interval_events.csv``) has a grouped two-row header and a single digital column
    ``DI/O-1`` on a ``Time(s)`` clock, carrying three pulses (durations 0.96, 2.0, 2.0 s).
    """

    data_interface_cls = DoricCSVEventsInterface
    expected_session_start_time = None
    expected_event_sources = ("DigitalIO",)
    # The three pulses in the DI/O-1 column use Time(s) in the export.
    expected_tables = {
        "DIO-1": {
            "row_count": 6,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (15.9069085, 0, "rising"),
                1: (16.8697085, 0, "falling"),
                2: (30.8718085, 0, "rising"),
                3: (32.8721085, 0, "falling"),
                4: (45.8699085, 0, "rising"),
            },
        },
    }
    expected_temporal_alignment_keys = ("DI/O-1",)
    interface_kwargs = dict(file_path=FILE_PATH)

    def test_rising_detection_is_onset_only(self):
        """An onset with no end reads point events (onset timestamps only, no duration column)."""
        interface = DoricCSVEventsInterface(
            file_path=FILE_PATH,
            event_extraction_configuration={
                "DI/O-1": {
                    "event_source": "DigitalIO",
                    "event_detection": {"lines": [0], "on_change": {"onset": "rising"}},
                }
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

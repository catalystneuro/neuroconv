import re
from datetime import datetime

import numpy as np
import pytest

from neuroconv.datainterfaces import EDFEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH


_EVENTS_PATH = ECEPHY_DATA_PATH / "edf" / "events"


class TestDefaultAnnotations(EventsInterfaceTestMixin):
    """With no configuration the four annotations of the file are one table."""

    data_interface_cls = EDFEventsInterface
    interface_kwargs = {"file_path": _EVENTS_PATH / "test_subsecond.edf"}
    expected_event_sources = ("annotations",)
    expected_temporal_alignment_keys = ("EDFAnnotations",)
    # The header starts at 04:05:56 and the first data record is offset by 0.3945312 seconds.
    expected_session_start_time = datetime(2020, 1, 24, 4, 5, 56, 394531)
    # All four texts in the annotation signal, with onsets relative to the first data record.
    expected_tables = {
        "EDFAnnotations": {
            "row_count": 4,
            "columns": ("timestamp", "annotation"),
            "rows": {
                0: (1.9511719, "XLSpike"),
                1: (3.4921875, "Clip Note"),
                2: (290.5019531, "XLEvent"),
                3: (583.5722656, "XLSpike"),
            },
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        columns = metadata["Events"]["test_subsecond"]["event_types"]["EDFAnnotations"]["columns"]
        expected_description = "The text of the annotation, as written in the annotation signal of the file."
        description = columns["annotation"]["description"]
        assert description == expected_description


class TestAnnotationsWithAndWithoutDurations(EventsInterfaceTestMixin):
    """One table preserves explicit zero durations and represents missing durations as NaN."""

    data_interface_cls = EDFEventsInterface
    interface_kwargs = {"file_path": _EVENTS_PATH / "event_edge_cases.edf"}
    expected_event_sources = ("annotations",)
    expected_temporal_alignment_keys = ("EDFAnnotations",)
    # The header start time has no offset in the first data record.
    expected_session_start_time = datetime(2024, 5, 2, 11)
    # The first five texts in the annotation signal include a zero duration and omitted durations.
    expected_tables = {
        "EDFAnnotations": {
            "row_count": 11,
            "columns": ("timestamp", "annotation", "duration"),
            "rows": {
                0: (1.0, "unicode_cjk 大 (U+5927)", np.nan),
                1: (2.0, "instantaneous_zero_duration", 0.0),
                2: (3.0, "instantaneous_no_duration_field", np.nan),
                3: (4.0, "unicode_math exp(jπ)+1=0", np.nan),
                4: (5.0, "same_onset_first", np.nan),
            },
        },
    }


class TestSelectedTablesWithAndWithoutDurationColumn(EventsInterfaceTestMixin):
    """Text selection writes a ``duration`` column only for the table with a recorded duration."""

    data_interface_cls = EDFEventsInterface
    interface_kwargs = {
        "file_path": _EVENTS_PATH / "event_edge_cases.edf",
        "event_extraction_configuration": {
            "no_duration": {
                "event_source": "annotations",
                "event_selection": {"annotation": ["instantaneous_no_duration_field"]},
            },
            "overlapping_epoch": {
                "event_source": "annotations",
                "event_selection": {"annotation": ["overlapping_epoch_first"]},
            },
        },
    }
    expected_event_sources = ("annotations",)
    expected_temporal_alignment_keys = ("no_duration", "overlapping_epoch")
    expected_session_start_time = datetime(2024, 5, 2, 11)
    # The selected annotations start at 3 and 6 seconds. Only the second has a duration in the file.
    expected_tables = {
        "NoDuration": {
            "row_count": 1,
            "columns": ("timestamp", "annotation"),
            "rows": {0: (3.0, "instantaneous_no_duration_field")},
        },
        "OverlappingEpoch": {
            "row_count": 1,
            "columns": ("timestamp", "annotation", "duration"),
            "rows": {0: (6.0, "overlapping_epoch_first", 4.0)},
        },
    }


class TestNumericAnnotationsWrittenAsText(EventsInterfaceTestMixin):
    """One table holds all 541 annotations and preserves numeric labels as text."""

    data_interface_cls = EDFEventsInterface
    interface_kwargs = {"file_path": _EVENTS_PATH / "event_markers.bdf"}
    expected_event_sources = ("annotations",)
    expected_temporal_alignment_keys = ("EDFAnnotations",)
    # The header start time has no offset in the first data record.
    expected_session_start_time = datetime(2024, 5, 2, 14, 15)
    # The first five annotations in time order have numeric text and an explicit zero duration.
    expected_tables = {
        "EDFAnnotations": {
            "row_count": 541,
            "columns": ("timestamp", "annotation", "duration"),
            "rows": {
                0: (0.5, "200", 0.0),
                1: (1.0, "222", 0.0),
                2: (1.65, "1", 0.0),
                3: (2.15, "202", 0.0),
                4: (2.55, "203", 0.0),
            },
        },
    }


class TestFileWithoutAnnotations:
    # edf+C.edf has an annotation signal that holds only the time of each data record, and no annotation text.
    file_path = ECEPHY_DATA_PATH / "edf" / "edf+C.edf"

    def test_discovery_lists_no_sources(self):
        expected_sources = []
        sources = EDFEventsInterface.get_available_event_sources(file_path=self.file_path)
        assert sources == expected_sources

    def test_initialization_raises(self):
        expected_error = "'edf+C.edf' holds no annotations."
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            EDFEventsInterface(file_path=self.file_path)

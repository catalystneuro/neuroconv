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


class TestSelectedAnnotations(EventsInterfaceTestMixin):
    """Selecting the text XLSpike with ``event_selection`` writes one table with its two annotations."""

    data_interface_cls = EDFEventsInterface
    interface_kwargs = {
        "file_path": _EVENTS_PATH / "test_subsecond.edf",
        "event_extraction_configuration": {
            "xl_spike": {"event_source": "annotations", "event_selection": {"annotation": ["XLSpike"]}},
        },
    }
    expected_event_sources = ("annotations",)
    expected_temporal_alignment_keys = ("xl_spike",)
    expected_session_start_time = datetime(2020, 1, 24, 4, 5, 56, 394531)
    # Only the first and last texts in the annotation signal match XLSpike.
    expected_tables = {
        "XlSpike": {
            "row_count": 2,
            "columns": ("timestamp", "annotation"),
            "rows": {0: (1.9511719, "XLSpike"), 1: (583.5722656, "XLSpike")},
        },
    }


class TestEdgeCaseAnnotations(EventsInterfaceTestMixin):
    """The eleven annotations of a file where some give a duration and some don't are one table."""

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


class TestSelectedDurations(EventsInterfaceTestMixin):
    """A type whose annotations give no duration has no ``duration`` column, and a type with one keeps it."""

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


class TestBDFAnnotations(EventsInterfaceTestMixin):
    """The 541 annotations of a BDF+ file are one table."""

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


def test_edf_without_annotations_lists_no_sources():
    # edf+C.edf has an annotation signal that holds only the time of each data record, and no annotation text.
    expected_sources = []
    sources = EDFEventsInterface.get_available_event_sources(file_path=ECEPHY_DATA_PATH / "edf" / "edf+C.edf")
    assert sources == expected_sources


def test_edf_without_annotations_raises():
    with pytest.raises(ValueError, match="'edf\\+C.edf' holds no annotations."):
        EDFEventsInterface(file_path=ECEPHY_DATA_PATH / "edf" / "edf+C.edf")

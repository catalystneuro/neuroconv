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
    expected_rows_per_table = {"EDFAnnotations": 4}
    expected_columns_per_table = {"EDFAnnotations": ("timestamp", "annotation")}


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
    expected_rows_per_table = {"XlSpike": 2}
    expected_columns_per_table = {"XlSpike": ("timestamp", "annotation")}


class TestEdgeCaseAnnotations(EventsInterfaceTestMixin):
    """The eleven annotations of a file where some give a duration and some don't are one table."""

    data_interface_cls = EDFEventsInterface
    interface_kwargs = {"file_path": _EVENTS_PATH / "event_edge_cases.edf"}
    expected_event_sources = ("annotations",)
    expected_temporal_alignment_keys = ("EDFAnnotations",)
    expected_rows_per_table = {"EDFAnnotations": 11}
    expected_columns_per_table = {"EDFAnnotations": ("timestamp", "annotation", "duration")}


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
    expected_rows_per_table = {"NoDuration": 1, "OverlappingEpoch": 1}
    expected_columns_per_table = {
        "NoDuration": ("timestamp", "annotation"),
        "OverlappingEpoch": ("timestamp", "annotation", "duration"),
    }


class TestBDFAnnotations(EventsInterfaceTestMixin):
    """The 541 annotations of a BDF+ file are one table."""

    data_interface_cls = EDFEventsInterface
    interface_kwargs = {"file_path": _EVENTS_PATH / "event_markers.bdf"}
    expected_event_sources = ("annotations",)
    expected_temporal_alignment_keys = ("EDFAnnotations",)
    expected_rows_per_table = {"EDFAnnotations": 541}
    expected_columns_per_table = {"EDFAnnotations": ("timestamp", "annotation", "duration")}


def test_edf_without_annotations_lists_no_sources():
    # edf+C.edf has an annotation signal that holds only the time of each data record, and no annotation text.
    expected_sources = []
    sources = EDFEventsInterface.get_available_event_sources(file_path=ECEPHY_DATA_PATH / "edf" / "edf+C.edf")
    assert sources == expected_sources


def test_edf_without_annotations_raises():
    with pytest.raises(ValueError, match="'edf\\+C.edf' holds no annotations."):
        EDFEventsInterface(file_path=ECEPHY_DATA_PATH / "edf" / "edf+C.edf")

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
    expected_rows_per_table = {"EDFAnnotations": 4}
    expected_columns_per_table = {"EDFAnnotations": ("timestamp", "annotation")}


class TestSeparatedAnnotations(EventsInterfaceTestMixin):
    """Separating by text with ``"all"`` gives one table per distinct text, XLSpike holding two rows."""

    data_interface_cls = EDFEventsInterface
    interface_kwargs = {
        "file_path": _EVENTS_PATH / "test_subsecond.edf",
        "event_extraction_configuration": {
            "markers": {"separation": {"by_payload_fields": ["annotation"], "select": "all"}}
        },
    }
    expected_event_sources = ("annotations",)
    expected_temporal_alignment_keys = ("markers_XLSpike", "markers_Clip Note", "markers_XLEvent")
    expected_rows_per_table = {"MarkersXLSpike": 2, "MarkersClip Note": 1, "MarkersXLEvent": 1}
    expected_columns_per_table = {
        "MarkersClip Note": ("timestamp", "annotation"),
        "MarkersXLEvent": ("timestamp", "annotation"),
        "MarkersXLSpike": ("timestamp", "annotation"),
    }


def test_edf_separated_type_without_durations_writes_no_duration_column():
    # In event_edge_cases.edf, "instantaneous_no_duration_field" writes no duration and
    # "overlapping_epoch_first" writes 4, so only the second type has a duration column.
    interface = EDFEventsInterface(
        file_path=_EVENTS_PATH / "event_edge_cases.edf",
        event_extraction_configuration={
            "edge": {
                "separation": {
                    "by_payload_fields": ["annotation"],
                    "select": ["instantaneous_no_duration_field", "overlapping_epoch_first"],
                }
            }
        },
    )
    events = interface._get_events_data_dict()
    assert events["edge_instantaneous_no_duration_field"].durations is None
    np.testing.assert_array_equal(events["edge_overlapping_epoch_first"].durations, [4])


def test_edf_without_annotations_lists_no_sources():
    # edf+C.edf has an annotation signal that holds only the time of each data record, and no annotation text.
    expected_sources = []
    sources = EDFEventsInterface.get_available_event_sources(file_path=ECEPHY_DATA_PATH / "edf" / "edf+C.edf")
    assert sources == expected_sources


def test_edf_without_annotations_raises():
    with pytest.raises(ValueError, match="'edf\\+C.edf' holds no annotations."):
        EDFEventsInterface(file_path=ECEPHY_DATA_PATH / "edf" / "edf+C.edf")

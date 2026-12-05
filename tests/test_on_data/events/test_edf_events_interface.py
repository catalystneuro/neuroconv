from datetime import datetime

import numpy as np
import pytest
from pynwb import NWBHDF5IO

from neuroconv import NWBConverter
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


def test_edf_subsecond_annotations_roundtrip(tmp_path):
    # The start date and time of the EDF header, 24.01.20 04.05.56, plus the 0.394531 s of the +0.3945312 onset
    # that the first data record of the file begins with.
    expected_session_start_time = datetime(2020, 1, 24, 4, 5, 56, 394531)
    expected_table_names = ["EDFAnnotations"]
    expected_columns = ("timestamp", "annotation")
    # The four annotations of test_subsecond.edf as pyedflib reads them: the onset in seconds from the start of the
    # recording, and the text.
    expected_timestamps = [1.9511719, 3.4921875, 290.5019531, 583.5722656]
    expected_annotations = ["XLSpike", "Clip Note", "XLEvent", "XLSpike"]
    expected_annotation_description = "The text of the annotation, as written in the annotation signal of the file."
    interface = EDFEventsInterface(file_path=_EVENTS_PATH / "test_subsecond.edf")
    session_start_time = interface.get_metadata()["NWBFile"]["session_start_time"]
    assert session_start_time == expected_session_start_time

    output_path = tmp_path / "subsecond.nwb"
    interface.run_conversion(nwbfile_path=output_path)
    with NWBHDF5IO(path=output_path) as io:
        nwbfile = io.read()
        table_names = list(nwbfile.events)
        table = nwbfile.events["EDFAnnotations"]
        timestamps = table["timestamp"][:]
        annotations = list(table["annotation"][:])
        annotation_description = table["annotation"].description
        assert table_names == expected_table_names
        assert table.colnames == expected_columns
        np.testing.assert_allclose(timestamps, expected_timestamps)
        assert annotations == expected_annotations
        assert annotation_description == expected_annotation_description


def test_edf_mixed_durations_and_shared_timestamps_roundtrip(tmp_path):
    # The 11 annotations of event_edge_cases.edf as pyedflib reads them, listed by onset in seconds. The duration is
    # the field after the onset of the annotation: 0 where the file writes 0, 4 and 20 where it writes those, and
    # NaN where it writes none.
    expected_timestamps = [1, 2, 3, 4, 5, 5, 5, 6, 7.5, 8.25, 9.5]
    expected_durations = [np.nan, 0, np.nan, np.nan, np.nan, np.nan, np.nan, 4, 4, np.nan, 20]
    expected_annotations = [
        "unicode_cjk 大 (U+5927)",
        "instantaneous_zero_duration",
        "instantaneous_no_duration_field",
        "unicode_math exp(jπ)+1=0",
        "same_onset_first",
        "same_onset_second",
        "same_onset_third",
        "overlapping_epoch_first",
        "overlapping_epoch_second",
        "subsecond_onset",
        "epoch_extends_past_end_of_file",
    ]
    interface = EDFEventsInterface(file_path=_EVENTS_PATH / "event_edge_cases.edf")
    output_path = tmp_path / "edge_cases.nwb"
    interface.run_conversion(nwbfile_path=output_path)
    with NWBHDF5IO(path=output_path) as io:
        table = io.read().events["EDFAnnotations"]
        timestamps = table["timestamp"][:]
        durations = table["duration"][:]
        annotations = list(table["annotation"][:])
        np.testing.assert_array_equal(timestamps, expected_timestamps)
        np.testing.assert_array_equal(durations, expected_durations)
        assert annotations == expected_annotations


def test_bdf_annotation_signals_are_one_text_stream(tmp_path):
    expected_table_names = ["EDFAnnotations"]
    # The annotations of event_markers.bdf as pyedflib reads them: 541 in all. For the first four, the text, the
    # onset in seconds from the start of the recording, and the duration, which the file writes as 0 each time.
    expected_number_of_annotations = 541
    expected_first_annotations = ["200", "222", "1", "202"]
    expected_first_timestamps = [0.5, 1, 1.65, 2.15]
    expected_first_durations = [0, 0, 0, 0]
    interface = EDFEventsInterface(file_path=_EVENTS_PATH / "event_markers.bdf")
    output_path = tmp_path / "markers.nwb"
    interface.run_conversion(nwbfile_path=output_path)
    with NWBHDF5IO(path=output_path) as io:
        nwbfile = io.read()
        table_names = list(nwbfile.events)
        table = nwbfile.events["EDFAnnotations"]
        first_annotations = list(table["annotation"][:4])
        first_timestamps = table["timestamp"][:4]
        first_durations = table["duration"][:4]
        assert table_names == expected_table_names
        assert len(table) == expected_number_of_annotations
        assert first_annotations == expected_first_annotations
        np.testing.assert_array_equal(first_timestamps, expected_first_timestamps)
        np.testing.assert_array_equal(first_durations, expected_first_durations)


def test_edf_annotation_groups_discover_original_text():
    # The distinct texts of the annotations of test_subsecond.edf, in the order they first appear, after the
    # configuration key. The XLSpike times are the onsets of its two annotations.
    expected_source_ids = ["markers_XLSpike", "markers_Clip Note", "markers_XLEvent"]
    expected_xlspike_times = [1.9511719, 583.5722656]
    interface = EDFEventsInterface(
        file_path=_EVENTS_PATH / "test_subsecond.edf",
        event_extraction_configuration={
            "markers": {"separation": {"by_payload_fields": ["annotation"], "select": "all"}}
        },
    )
    source_ids = interface.get_event_type_source_ids()
    xlspike_times = interface.get_event_times("markers_XLSpike")
    assert source_ids == expected_source_ids
    np.testing.assert_allclose(xlspike_times, expected_xlspike_times)


def test_edf_annotation_selection_roundtrip_through_converter(tmp_path):
    class Converter(NWBConverter):
        data_interface_classes = {"annotations": EDFEventsInterface}

    converter = Converter(
        source_data={
            "annotations": {
                "file_path": _EVENTS_PATH / "test_subsecond.edf",
                "event_extraction_configuration": {
                    "markers": {
                        "event_source": "annotations",
                        "separation": {"by_payload_fields": ["annotation"], "select": ["XLSpike", "absent"]},
                    }
                },
            }
        },
    )
    # The configuration key and each selected text, XLSpike and absent, give the table names. The file holds two
    # XLSpike annotations, with the onsets in seconds that pyedflib reads, and none with the text absent.
    expected_table_names = {"MarkersXLSpike", "MarkersAbsent"}
    expected_xlspike_timestamps = [1.9511719, 583.5722656]
    expected_xlspike_annotations = ["XLSpike", "XLSpike"]
    expected_number_of_absent_events = 0
    expected_absent_annotation_dtype_kind = "O"
    output_path = tmp_path / "selection.nwb"
    converter.run_conversion(nwbfile_path=output_path)
    with NWBHDF5IO(path=output_path) as io:
        events = io.read().events
        table_names = set(events)
        xlspike_timestamps = events["MarkersXLSpike"]["timestamp"][:]
        xlspike_annotations = list(events["MarkersXLSpike"]["annotation"][:])
        absent_annotation_dtype_kind = events["MarkersAbsent"]["annotation"].data.dtype.kind
        assert table_names == expected_table_names
        np.testing.assert_allclose(xlspike_timestamps, expected_xlspike_timestamps)
        assert xlspike_annotations == expected_xlspike_annotations
        assert len(events["MarkersAbsent"]) == expected_number_of_absent_events
        assert absent_annotation_dtype_kind == expected_absent_annotation_dtype_kind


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


def test_edf_annotation_separation_requires_select():
    with pytest.raises(ValueError, match="select"):
        EDFEventsInterface(
            file_path=_EVENTS_PATH / "event_markers.bdf",
            event_extraction_configuration={"markers": {"separation": {"by_payload_fields": ["annotation"]}}},
        )


def test_edf_discontinuous_annotations_preserve_full_text(tmp_path):
    source = (_EVENTS_PATH / "event_edge_cases.edf").read_bytes()
    fixed_header = bytearray(source[:256])
    fixed_header[184:192] = b"512     "
    fixed_header[192:197] = b"EDF+D"
    fixed_header[236:244] = b"2       "
    fixed_header[244:252] = b"0       "
    fixed_header[252:256] = b"1   "
    signal_header = bytearray(b" " * 256)
    signal_header[:16] = b"EDF Annotations "
    signal_header[216:224] = b"360     "

    long_text = "  " + "é" * 300 + "  "
    first_record = b"+0.25\x14\x14" + long_text.encode("utf-8") + b"\x14003\x14\x00"
    first_record += b"-0.25\x14before start\x14\x00"
    second_record = b"+12.25\x14\x14\x00+12.375\x150\x14after gap\x14\x00"
    path = tmp_path / "discontinuous.edf"
    path.write_bytes(
        fixed_header + signal_header + first_record.ljust(720, b"\x00") + second_record.ljust(720, b"\x00")
    )

    # The test writes the annotations at the onsets -0.25, 0.25, 0.25 and 12.375 s, and the first data record
    # starts at 0.25 s, so the times counted from it are -0.5, 0, 0 and 12.125. Only "after gap" is written with a
    # duration, 0. The texts are listed by onset.
    expected_annotations = ["before start", long_text, "003", "after gap"]
    expected_timestamps = [-0.5, 0, 0, 12.125]
    expected_durations = [np.nan, np.nan, np.nan, 0]
    interface = EDFEventsInterface(file_path=path)
    output_path = tmp_path / "discontinuous.nwb"
    interface.run_conversion(nwbfile_path=output_path)
    with NWBHDF5IO(path=output_path) as io:
        table = io.read().events["EDFAnnotations"]
        annotations = list(table["annotation"][:])
        timestamps = table["timestamp"][:]
        durations = table["duration"][:]
        assert annotations == expected_annotations
        np.testing.assert_array_equal(timestamps, expected_timestamps)
        np.testing.assert_array_equal(durations, expected_durations)


def test_edf_without_annotations_lists_no_sources():
    # edf+C.edf has an annotation signal that holds only the time of each data record, and no annotation text.
    expected_sources = []
    sources = EDFEventsInterface.get_available_event_sources(file_path=ECEPHY_DATA_PATH / "edf" / "edf+C.edf")
    assert sources == expected_sources


def test_edf_without_annotations_raises():
    with pytest.raises(ValueError, match="'edf\\+C.edf' holds no annotations."):
        EDFEventsInterface(file_path=ECEPHY_DATA_PATH / "edf" / "edf+C.edf")

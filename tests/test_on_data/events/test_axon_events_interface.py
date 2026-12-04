import numpy as np
import pytest
from pynwb import NWBHDF5IO, read_nwb
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.datainterfaces import AxonEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH

TAG_PATH = ECEPHY_DATA_PATH / "axon" / "intracellular_data" / "tags"


class TestAxonEventsInterface(EventsInterfaceTestMixin):
    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "time_and_comment.abf"}
    expected_temporal_alignment_keys = ("tags_time", "tags_comment")
    expected_event_sources = ("tags",)
    # time_and_comment.abf holds one time tag and one comment tag.
    expected_rows_per_table = {"TimeAndCommentAxonEventsTagsTime": 1, "TimeAndCommentAxonEventsTagsComment": 1}

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        expected_table_names = {"TimeAndCommentAxonEventsTagsTime", "TimeAndCommentAxonEventsTagsComment"}
        # The Tag section of time_and_comment.abf holds a time tag (type 0) at 3.357 s and a comment tag (type 1)
        # at 5.557 s, which the README of the tags folder gives in seconds.
        expected_time_timestamps = [3.357]
        expected_time_tag_types = ["time"]
        expected_comment_timestamps = [5.557]
        expected_comment_tag_types = ["comment"]

        table_names = set(nwbfile.events)
        time_tags = nwbfile.events["TimeAndCommentAxonEventsTagsTime"]
        time_timestamps = time_tags["timestamp"][:]
        time_tag_types = list(time_tags["tag_type"][:])
        comment_tags = nwbfile.events["TimeAndCommentAxonEventsTagsComment"]
        comment_timestamps = comment_tags["timestamp"][:]
        comment_tag_types = list(comment_tags["tag_type"][:])
        assert table_names == expected_table_names
        np.testing.assert_allclose(time_timestamps, expected_time_timestamps)
        assert time_tag_types == expected_time_tag_types
        assert "tag_time" not in time_tags.colnames
        np.testing.assert_allclose(comment_timestamps, expected_comment_timestamps)
        assert comment_tag_types == expected_comment_tag_types
        assert "tag_time" not in comment_tags.colnames


def test_between_sweeps():
    # The two comment tags of abf1.abf and of abf2.abf, which carry the same tags. The README of the tags folder
    # gives their times as 173.978 s and 294.861 s, both between sweeps, and the interface writes -1 for a tag
    # outside the recorded sweeps.
    expected_timestamps = [173.9776, 294.8608]
    expected_comments = ["+TGOT", "-TGOT"]
    expected_sweep_indices = [-1, -1]
    for name in ("abf1.abf", "abf2.abf"):
        interface = AxonEventsInterface(file_path=TAG_PATH / name)
        (table,) = interface.create_nwbfile().events.values()
        timestamps = table["timestamp"][:]
        comments = list(table["comment"][:])
        sweep_indices = list(table["sweep_index"][:])
        np.testing.assert_allclose(timestamps, expected_timestamps)
        assert comments == expected_comments
        assert sweep_indices == expected_sweep_indices


def test_combined_table_after_alignment():
    # The test sets the times of the two tags of time_and_comment.abf, the time tag first and the comment tag
    # second, to 7.0 and 6.0, so by time the comment tag comes first.
    expected_timestamps = [6.0, 7.0]
    expected_tag_types = ["comment", "time"]
    interface = AxonEventsInterface(
        file_path=TAG_PATH / "time_and_comment.abf", event_extraction_configuration={"tags": {}}
    )
    interface.temporal_alignment["tags"].set_times([7.0, 6.0])
    (table,) = interface.create_nwbfile().events.values()
    timestamps = list(table["timestamp"][:])
    tag_types = list(table["tag_type"][:])
    assert timestamps == expected_timestamps
    assert tag_types == expected_tag_types


def test_separation_and_empty_selection():
    configuration = {"markers": {"separation": {"by_payload_fields": ["tag_type"], "select": ["comment", "external"]}}}
    # The configuration key and the two selected tag types give the source ids. The file has no external tag, only
    # a time tag and a comment tag.
    expected_source_ids = ["markers_comment", "markers_external"]
    expected_number_of_external_events = 0
    expected_comment_tag_types = ["comment"]
    interface = AxonEventsInterface(
        file_path=TAG_PATH / "time_and_comment.abf", event_extraction_configuration=configuration
    )
    source_ids = interface.get_event_type_source_ids()
    number_of_external_events = len(interface.get_event_times("markers_external"))
    table = interface.create_nwbfile().events["TimeAndCommentAxonEventsMarkersComment"]
    comment_tag_types = list(table["tag_type"][:])
    assert source_ids == expected_source_ids
    assert number_of_external_events == expected_number_of_external_events
    assert comment_tag_types == expected_comment_tag_types


def test_two_field_selection():
    configuration = {
        "markers": {
            "event_source": "tags",
            "separation": {
                "by_payload_fields": ["tag_type", "comment"],
                "select": [{"tag_type": "time", "comment": None}],
            },
        }
    }
    # time_and_comment.abf holds one time tag, and its comment is empty.
    expected_number_of_events = 1
    interface = AxonEventsInterface(
        file_path=TAG_PATH / "time_and_comment.abf", event_extraction_configuration=configuration
    )
    number_of_events = len(interface.get_event_times("markers_time_missing"))
    assert number_of_events == expected_number_of_events


def test_missing_source_and_wrong_value_type():
    with pytest.raises(ValueError, match="requests missing source 'other'"):
        AxonEventsInterface(
            file_path=TAG_PATH / "time_and_comment.abf", event_extraction_configuration={"x": {"event_source": "other"}}
        )
    configuration = {"x": {"event_source": "tags", "separation": {"by_payload_fields": ["tag_type"], "select": [1]}}}
    with pytest.raises(ValueError, match="recorded values have type"):
        AxonEventsInterface(file_path=TAG_PATH / "time_and_comment.abf", event_extraction_configuration=configuration)


def test_untagged_file_and_empty_selection_round_trip(tmp_path):
    untagged = TAG_PATH.parent / "abf2_zero_current_clamp.abf"
    # abf2_zero_current_clamp.abf holds no tags, and time_and_comment.abf holds no external tag.
    expected_untagged_source_ids = []
    expected_number_of_empty_events = 0
    expected_empty_tag_types = []
    interface = AxonEventsInterface(file_path=untagged)
    untagged_source_ids = interface.get_event_type_source_ids()
    assert untagged_source_ids == expected_untagged_source_ids
    interface.run_conversion(nwbfile_path=tmp_path / "untagged.nwb")
    with NWBHDF5IO(tmp_path / "untagged.nwb", "r") as io:
        assert not io.read().events
    configuration = {"markers": {"separation": {"by_payload_fields": ["tag_type"], "select": ["external"]}}}
    interface = AxonEventsInterface(
        file_path=TAG_PATH / "time_and_comment.abf", event_extraction_configuration=configuration
    )
    interface.run_conversion(nwbfile_path=tmp_path / "empty.nwb")
    with NWBHDF5IO(tmp_path / "empty.nwb", "r") as io:
        (table,) = io.read().events.values()
        empty_tag_types = table["tag_type"].data.asstr()[:].tolist()
        assert len(table) == expected_number_of_empty_events
        assert empty_tag_types == expected_empty_tag_types


def test_distinct_metadata_keys_name_distinct_tables():
    first = AxonEventsInterface(file_path=TAG_PATH / "time_and_comment.abf", metadata_key="first")
    second = AxonEventsInterface(file_path=TAG_PATH / "time_and_comment.abf", metadata_key="second")
    nwbfile = mock_NWBFile()
    first.add_to_nwbfile(nwbfile)
    second.add_to_nwbfile(nwbfile)
    # The metadata key of each interface, then the tags source and the tag type. The file holds a time tag and a
    # comment tag.
    expected_table_names = {"FirstTagsTime", "FirstTagsComment", "SecondTagsTime", "SecondTagsComment"}
    table_names = set(nwbfile.events)
    assert table_names == expected_table_names


def test_voice_and_annotation_round_trip(tmp_path):
    file_path = TAG_PATH / "annotation_and_voice_uncompressed.abf"
    # The comment tag and the annotation tag of annotation_and_voice_uncompressed.abf, whose annotation text is in
    # the Annotation section of the file.
    expected_comment = "annotation tag"
    expected_annotation = "Generated with abffio.dll: annotation text for tag 3"
    # The voice tag is at 1.5 s in the README of the tags folder, and the test shifts the times by 2.0 s.
    expected_voice_timestamp = 3.5
    interface = AxonEventsInterface(file_path=file_path)
    interface.temporal_alignment.shift_times(2.0)
    output_path = tmp_path / "voice.nwb"
    interface.run_conversion(nwbfile_path=output_path)
    with NWBHDF5IO(output_path, "r") as io:
        nwbfile = io.read()
        annotation_table = nwbfile.events["AnnotationAndVoiceUncompressedAxonEventsTagsAnnotation"]
        comment = annotation_table["comment"][0]
        annotation = annotation_table["annotation"][0]
        voice_table = nwbfile.events["AnnotationAndVoiceUncompressedAxonEventsTagsVoice"]
        voice_timestamp = voice_table["timestamp"][0]
        assert comment == expected_comment
        assert annotation == expected_annotation
        assert voice_timestamp == expected_voice_timestamp


def test_discovery_and_missing_fields():
    file_path = TAG_PATH / "annotation_and_voice_uncompressed.abf"
    # The file has one Tag section. Of its four tags, only the time tag has neither a comment nor an annotation.
    expected_sources = ["tags"]
    expected_tag_types = ["time"]
    sources = AxonEventsInterface.get_available_event_sources(file_path)
    assert sources == expected_sources
    configuration = {
        "missing": {
            "separation": {
                "by_payload_fields": ["comment", "annotation"],
                "select": [{"comment": None, "annotation": None}],
            }
        }
    }
    interface = AxonEventsInterface(file_path=file_path, event_extraction_configuration=configuration)
    (table,) = interface.create_nwbfile().events.values()
    tag_types = list(table["tag_type"][:])
    assert tag_types == expected_tag_types


def test_missing_identifier_fallback_is_per_field(monkeypatch):
    from neuroconv.datainterfaces.icephys.axon import axoneventsinterface

    reader = axoneventsinterface.read_abf_tags(TAG_PATH / "annotation_and_voice_uncompressed.abf")
    reader.tags["comment"][1] = "missing"
    monkeypatch.setattr(axoneventsinterface, "read_abf_tags", lambda file_path: reader)
    configuration = {"x": {"separation": {"by_payload_fields": ["comment", "annotation"], "select": "all"}}}
    # The test sets the comment of the second tag to the text missing, so the time tag, whose comment is empty,
    # takes the label not_recorded in the comment position. A tag that is not an annotation tag has no annotation,
    # which takes the label missing, according to the source code.
    expected_first_identifier = "x_not_recorded_missing"
    expected_second_identifier = "x_missing_missing"
    with pytest.warns(UserWarning, match="not_recorded"):
        interface = AxonEventsInterface(
            file_path=TAG_PATH / "annotation_and_voice_uncompressed.abf", event_extraction_configuration=configuration
        )
    identifiers = interface.get_event_type_source_ids()
    assert expected_first_identifier in identifiers
    assert expected_second_identifier in identifiers

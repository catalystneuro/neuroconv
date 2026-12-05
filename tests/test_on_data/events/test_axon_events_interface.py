from pynwb import NWBHDF5IO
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
    expected_columns_per_table = {
        "TimeAndCommentAxonEventsTagsComment": (
            "timestamp",
            "tag_type",
            "comment",
            "voice_tag_or_annotation_index",
            "annotation",
            "sweep_index",
        ),
        "TimeAndCommentAxonEventsTagsTime": (
            "timestamp",
            "tag_type",
            "comment",
            "voice_tag_or_annotation_index",
            "annotation",
            "sweep_index",
        ),
    }


def test_untagged_file_round_trip(tmp_path):
    untagged = TAG_PATH.parent / "abf2_zero_current_clamp.abf"
    # abf2_zero_current_clamp.abf holds no tags.
    expected_untagged_source_ids = []
    interface = AxonEventsInterface(file_path=untagged)
    untagged_source_ids = interface.get_event_type_source_ids()
    assert untagged_source_ids == expected_untagged_source_ids
    interface.run_conversion(nwbfile_path=tmp_path / "untagged.nwb")
    with NWBHDF5IO(tmp_path / "untagged.nwb", "r") as io:
        assert not io.read().events


def test_untagged_file_lists_no_sources():
    # abf2_zero_current_clamp.abf holds no tags.
    expected_sources = []
    sources = AxonEventsInterface.get_available_event_sources(file_path=TAG_PATH.parent / "abf2_zero_current_clamp.abf")
    assert sources == expected_sources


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

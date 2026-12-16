import pytest

from neuroconv.datainterfaces import AxonEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH

TAG_PATH = ECEPHY_DATA_PATH / "axon" / "intracellular_data" / "tags"
_TAG_COLUMNS = ("timestamp", "tag_type", "comment", "voice_tag_or_annotation_index", "annotation", "sweep_index")


class TestTimeAndCommentTags(EventsInterfaceTestMixin):
    """A time tag and a comment tag."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "time_and_comment.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_rows_per_table = {"Tags": 2}
    expected_columns_per_table = {"Tags": _TAG_COLUMNS}


class TestABF1Tags(EventsInterfaceTestMixin):
    """The ABF1 tag layout, with two comment tags between sweeps."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "abf1.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_rows_per_table = {"Tags": 2}
    expected_columns_per_table = {"Tags": _TAG_COLUMNS}


class TestABF2Tags(EventsInterfaceTestMixin):
    """The ABF2 tag layout, with the same two comment tags as ``abf1.abf``."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "abf2.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_rows_per_table = {"Tags": 2}
    expected_columns_per_table = {"Tags": _TAG_COLUMNS}


class TestExternalTags(EventsInterfaceTestMixin):
    """Sixteen external tags, triggered by an external signal."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "external.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_rows_per_table = {"Tags": 16}
    expected_columns_per_table = {"Tags": _TAG_COLUMNS}


class TestVoiceCompressedTags(EventsInterfaceTestMixin):
    """A time tag and a voice tag whose audio is compressed."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "voice_compressed.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_rows_per_table = {"Tags": 2}
    expected_columns_per_table = {"Tags": _TAG_COLUMNS}


class TestAnnotationAndVoiceUncompressedTags(EventsInterfaceTestMixin):
    """One time, comment, voice and annotation tag."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "annotation_and_voice_uncompressed.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_rows_per_table = {"Tags": 4}
    expected_columns_per_table = {"Tags": _TAG_COLUMNS}


class TestEpisodicInsideSweepTags(EventsInterfaceTestMixin):
    """Episodic stimulation with a comment tag inside a sweep."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "episodic_inside_sweep.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_rows_per_table = {"Tags": 1}
    expected_columns_per_table = {"Tags": _TAG_COLUMNS}


class TestTimeInSamplesTwoChannelsTags(EventsInterfaceTestMixin):
    """A comment tag whose time counts samples of two interleaved channels."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "time_in_samples_two_channels.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_rows_per_table = {"Tags": 1}
    expected_columns_per_table = {"Tags": _TAG_COLUMNS}


class TestTagsSelectedByType(EventsInterfaceTestMixin):
    """Selecting each ``tag_type`` with ``event_selection`` in its own entry gives one table per type."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {
        "file_path": TAG_PATH / "annotation_and_voice_uncompressed.abf",
        "event_extraction_configuration": {
            "time_tags": {"event_source": "tags", "event_selection": {"tag_type": ["time"]}},
            "comment_tags": {"event_source": "tags", "event_selection": {"tag_type": ["comment"]}},
            "voice_tags": {"event_source": "tags", "event_selection": {"tag_type": ["voice"]}},
            "annotation_tags": {"event_source": "tags", "event_selection": {"tag_type": ["annotation"]}},
        },
    }
    expected_temporal_alignment_keys = ("time_tags", "comment_tags", "voice_tags", "annotation_tags")
    expected_event_sources = ("tags",)
    expected_rows_per_table = {"TimeTags": 1, "CommentTags": 1, "VoiceTags": 1, "AnnotationTags": 1}
    expected_columns_per_table = {
        "TimeTags": _TAG_COLUMNS,
        "CommentTags": _TAG_COLUMNS,
        "VoiceTags": _TAG_COLUMNS,
        "AnnotationTags": _TAG_COLUMNS,
    }


def test_untagged_file_raises():
    # abf2_zero_current_clamp.abf holds no tags.
    with pytest.raises(ValueError, match="'abf2_zero_current_clamp.abf' holds no tags."):
        AxonEventsInterface(file_path=TAG_PATH.parent / "abf2_zero_current_clamp.abf")


def test_untagged_file_lists_no_sources():
    # abf2_zero_current_clamp.abf holds no tags.
    expected_sources = []
    sources = AxonEventsInterface.get_available_event_sources(file_path=TAG_PATH.parent / "abf2_zero_current_clamp.abf")
    assert sources == expected_sources

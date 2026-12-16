from datetime import datetime

import pytest

from neuroconv.datainterfaces import AxonEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH

TAG_PATH = ECEPHY_DATA_PATH / "axon" / "intracellular_data" / "tags"
# The text the writer library stored for the annotation tag of annotation_and_voice_uncompressed.abf.
_ANNOTATION_TEXT = "Generated with abffio.dll: annotation text for tag 3"
_TAG_COLUMNS = ("timestamp", "tag_type", "comment", "voice_tag_or_annotation_index", "annotation", "sweep_index")


class TestTimeAndCommentTags(EventsInterfaceTestMixin):
    """A time tag and a comment tag."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "time_and_comment.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_tables = {
        "Tags": {
            "row_count": 2,
            "columns": _TAG_COLUMNS,
            "rows": {
                0: (3.357, "time", "", 0, "", 0),
                1: (5.557, "comment", "clampex comment tag", 0, "", 0),
            },
        },
    }
    expected_session_start_time = datetime(2026, 11, 7, 12, 45, 19, 384000)


class TestABF1Tags(EventsInterfaceTestMixin):
    """The ABF1 tag layout, with two comment tags between sweeps."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "abf1.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_tables = {
        "Tags": {
            "row_count": 2,
            "columns": _TAG_COLUMNS,
            "rows": {
                0: (173.9776, "comment", "+TGOT", 0, "", -1),
                1: (294.8608, "comment", "-TGOT", 0, "", -1),
            },
        },
    }
    expected_session_start_time = datetime(2016, 12, 5, 12, 40, 20, 701000)


class TestABF2Tags(EventsInterfaceTestMixin):
    """The ABF2 tag layout, with the same two comment tags as ``abf1.abf``."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "abf2.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_tables = {
        "Tags": {
            "row_count": 2,
            "columns": _TAG_COLUMNS,
            "rows": {
                0: (173.9776, "comment", "+TGOT", 0, "", -1),
                1: (294.8608, "comment", "-TGOT", 0, "", -1),
            },
        },
    }
    expected_session_start_time = datetime(2016, 12, 5, 12, 40, 20, 701000)


class TestExternalTags(EventsInterfaceTestMixin):
    """Sixteen external tags, triggered by an external signal."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "external.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    # lTagTime 768694 and 15769166 at an fSynchTimeUnit of 10 µs.
    expected_tables = {
        "Tags": {
            "row_count": 16,
            "columns": _TAG_COLUMNS,
            "rows": {
                0: (7.686940000000001, "external", "<External>", 0, "", -1),
                15: (157.69166, "external", "<External>", 0, "", -1),
            },
        },
    }
    expected_session_start_time = datetime(2019, 12, 12, 15, 13, 0, 720000)


class TestVoiceCompressedTags(EventsInterfaceTestMixin):
    """A time tag and a voice tag whose audio is compressed."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "voice_compressed.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_tables = {
        "Tags": {
            "row_count": 2,
            "columns": _TAG_COLUMNS,
            "rows": {
                0: (3.137, "time", "", 0, "", 0),
                1: (6.383, "voice", "<Voice Tag>", 0, "", 0),
            },
        },
    }
    expected_session_start_time = datetime(2026, 11, 7, 12, 48, 6, 523000)


class TestAnnotationAndVoiceUncompressedTags(EventsInterfaceTestMixin):
    """One time, comment, voice and annotation tag."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "annotation_and_voice_uncompressed.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    expected_tables = {
        "Tags": {
            "row_count": 4,
            "columns": _TAG_COLUMNS,
            "rows": {
                0: (0.5, "time", "", 0, "", 0),
                1: (1.0, "comment", "comment tag", 0, "", 0),
                2: (1.5, "voice", "<Voice Tag>", 0, "", 0),
                3: (2.0, "annotation", "annotation tag", 0, _ANNOTATION_TEXT, 0),
            },
        },
    }
    expected_session_start_time = datetime(2026, 11, 7, 12, 0)


class TestEpisodicInsideSweepTags(EventsInterfaceTestMixin):
    """Episodic stimulation with a comment tag inside a sweep."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "episodic_inside_sweep.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    # lTagTime 144000 at an fSynchTimeUnit of 12.5 µs.
    expected_tables = {
        "Tags": {
            "row_count": 1,
            "columns": _TAG_COLUMNS,
            "rows": {
                0: (1.7999999999999998, "comment", "C9, L3,  RMP -66.8 mv", 0, "", 0),
            },
        },
    }
    expected_session_start_time = datetime(2019, 1, 22, 22, 22, 10, 750000)


class TestTimeInSamplesTwoChannelsTags(EventsInterfaceTestMixin):
    """A comment tag whose time counts samples of two interleaved channels."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "time_in_samples_two_channels.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    # lTagTime 18432 counts samples of both channels at 10 kHz.
    expected_tables = {
        "Tags": {
            "row_count": 1,
            "columns": _TAG_COLUMNS,
            "rows": {
                0: (0.9216000000000001, "comment", "Digital Outputs => 00000001", 0, "", 0),
            },
        },
    }
    expected_session_start_time = datetime(2020, 7, 29, 17, 23, 23, 987000)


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
    expected_tables = {
        "TimeTags": {"row_count": 1, "columns": _TAG_COLUMNS, "rows": {0: (0.5, "time", "", 0, "", 0)}},
        "CommentTags": {
            "row_count": 1,
            "columns": _TAG_COLUMNS,
            "rows": {0: (1.0, "comment", "comment tag", 0, "", 0)},
        },
        "VoiceTags": {"row_count": 1, "columns": _TAG_COLUMNS, "rows": {0: (1.5, "voice", "<Voice Tag>", 0, "", 0)}},
        "AnnotationTags": {
            "row_count": 1,
            "columns": _TAG_COLUMNS,
            "rows": {0: (2.0, "annotation", "annotation tag", 0, _ANNOTATION_TEXT, 0)},
        },
    }
    expected_session_start_time = datetime(2026, 11, 7, 12, 0)


def test_untagged_file_raises():
    # abf2_zero_current_clamp.abf holds no tags.
    with pytest.raises(ValueError, match="'abf2_zero_current_clamp.abf' holds no tags."):
        AxonEventsInterface(file_path=TAG_PATH.parent / "abf2_zero_current_clamp.abf")


def test_untagged_file_lists_no_sources():
    # abf2_zero_current_clamp.abf holds no tags.
    expected_sources = []
    sources = AxonEventsInterface.get_available_event_sources(file_path=TAG_PATH.parent / "abf2_zero_current_clamp.abf")
    assert sources == expected_sources

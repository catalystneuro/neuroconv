import re
from datetime import datetime

import pytest

from neuroconv.datainterfaces import AxonEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH

TAG_PATH = ECEPHY_DATA_PATH / "axon" / "intracellular_data" / "tags"


class TestTimeAndCommentTags(EventsInterfaceTestMixin):
    """A time tag and a comment tag."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "time_and_comment.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    # lTagTime 33570 and 55570, in units of 100 µs (fSynchTimeUnit).
    expected_tables = {
        "Tags": {
            "row_count": 2,
            "columns": (
                "timestamp",
                "tag_type",
                "comment",
                "voice_tag_or_annotation_index",
                "annotation",
                "sweep_index",
            ),
            "rows": {
                0: (3.357, "time", "", 0, "", 0),
                1: (5.557, "comment", "clampex comment tag", 0, "", 0),
            },
        },
    }
    # uFileStartDate and uFileStartTimeMS of the header.
    expected_session_start_time = datetime(2026, 11, 7, 12, 45, 19, 384000)


class TestABF1Tags(EventsInterfaceTestMixin):
    """The ABF1 tag layout, with two comment tags between sweeps."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "abf1.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    # lTagTime 13918208 and 23588864, in units of 12.5 µs (fSynchTimeUnit).
    expected_tables = {
        "Tags": {
            "row_count": 2,
            "columns": (
                "timestamp",
                "tag_type",
                "comment",
                "voice_tag_or_annotation_index",
                "annotation",
                "sweep_index",
            ),
            "rows": {
                0: (173.9776, "comment", "+TGOT", 0, "", -1),
                1: (294.8608, "comment", "-TGOT", 0, "", -1),
            },
        },
    }
    # lFileStartDate, lFileStartTime and nFileStartMillisecs of the header.
    expected_session_start_time = datetime(2016, 12, 5, 12, 40, 20, 701000)


class TestABF2Tags(EventsInterfaceTestMixin):
    """The ABF2 tag layout, with the same two comment tags as ``abf1.abf``."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "abf2.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    # lTagTime 13918208 and 23588864, in units of 12.5 µs (fSynchTimeUnit).
    expected_tables = {
        "Tags": {
            "row_count": 2,
            "columns": (
                "timestamp",
                "tag_type",
                "comment",
                "voice_tag_or_annotation_index",
                "annotation",
                "sweep_index",
            ),
            "rows": {
                0: (173.9776, "comment", "+TGOT", 0, "", -1),
                1: (294.8608, "comment", "-TGOT", 0, "", -1),
            },
        },
    }
    # uFileStartDate and uFileStartTimeMS of the header.
    expected_session_start_time = datetime(2016, 12, 5, 12, 40, 20, 701000)


class TestExternalTags(EventsInterfaceTestMixin):
    """Sixteen external tags, triggered by an external signal."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "external.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    # lTagTime 768694, 1768726, 2768758, 3768790 and 4768820, in units of 10 µs (fSynchTimeUnit). The file keeps
    # 0.02 s of data, so every tag is outside the recorded sweep.
    expected_tables = {
        "Tags": {
            "row_count": 16,
            "columns": (
                "timestamp",
                "tag_type",
                "comment",
                "voice_tag_or_annotation_index",
                "annotation",
                "sweep_index",
            ),
            "rows": {
                0: (7.68694, "external", "<External>", 0, "", -1),
                1: (17.68726, "external", "<External>", 0, "", -1),
                2: (27.68758, "external", "<External>", 0, "", -1),
                3: (37.6879, "external", "<External>", 0, "", -1),
                4: (47.6882, "external", "<External>", 0, "", -1),
            },
        },
    }
    # uFileStartDate and uFileStartTimeMS of the header.
    expected_session_start_time = datetime(2019, 12, 12, 15, 13, 0, 720000)


class TestVoiceCompressedTags(EventsInterfaceTestMixin):
    """A time tag and a voice tag whose audio is compressed."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "voice_compressed.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    # lTagTime 31370 and 63830, in units of 100 µs (fSynchTimeUnit).
    expected_tables = {
        "Tags": {
            "row_count": 2,
            "columns": (
                "timestamp",
                "tag_type",
                "comment",
                "voice_tag_or_annotation_index",
                "annotation",
                "sweep_index",
            ),
            "rows": {
                0: (3.137, "time", "", 0, "", 0),
                1: (6.383, "voice", "<Voice Tag>", 0, "", 0),
            },
        },
    }
    # uFileStartDate and uFileStartTimeMS of the header.
    expected_session_start_time = datetime(2026, 11, 7, 12, 48, 6, 523000)


class TestAnnotationAndVoiceUncompressedTags(EventsInterfaceTestMixin):
    """One time, comment, voice and annotation tag."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "annotation_and_voice_uncompressed.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    # lTagTime 5000, 10000, 15000 and 20000, in units of 100 µs (fSynchTimeUnit). The annotation text is entry 0 of
    # the Annotation section, as the writer library stored it.
    expected_tables = {
        "Tags": {
            "row_count": 4,
            "columns": (
                "timestamp",
                "tag_type",
                "comment",
                "voice_tag_or_annotation_index",
                "annotation",
                "sweep_index",
            ),
            "rows": {
                0: (0.5, "time", "", 0, "", 0),
                1: (1.0, "comment", "comment tag", 0, "", 0),
                2: (1.5, "voice", "<Voice Tag>", 0, "", 0),
                3: (2.0, "annotation", "annotation tag", 0, "Generated with abffio.dll: annotation text for tag 3", 0),
            },
        },
    }
    # uFileStartDate and uFileStartTimeMS of the header.
    expected_session_start_time = datetime(2026, 11, 7, 12, 0)

    def check_extracted_metadata(self, metadata: dict):
        # The column descriptions come from one place in the interface, so they are checked once, here.
        expected_event_types = {
            "tags": {
                "event_name": "tags",
                "columns": {
                    "tag_type": {
                        "column_name": "tag_type",
                        "description": "The Axon tag type: time, comment, external, voice, new_file, or annotation.",
                    },
                    "comment": {"column_name": "comment", "description": "The recorded tag comment."},
                    "voice_tag_or_annotation_index": {
                        "column_name": "voice_tag_or_annotation_index",
                        "description": (
                            "The stored voice tag number or annotation index, interpreted according to tag_type."
                        ),
                    },
                    "annotation": {
                        "column_name": "annotation",
                        "description": "The annotation text, empty for other tag types.",
                    },
                    "sweep_index": {
                        "column_name": "sweep_index",
                        "description": "Index of the sweep containing the tag, or -1 outside recorded sweeps.",
                    },
                },
            },
        }
        event_types = metadata["Events"]["annotation_and_voice_uncompressed_axon_events"]["event_types"]
        assert event_types == expected_event_types


class TestEpisodicInsideSweepTags(EventsInterfaceTestMixin):
    """Episodic stimulation with a comment tag inside a sweep."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "episodic_inside_sweep.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    # lTagTime 144000, in units of 12.5 µs (fSynchTimeUnit). The first sweep starts at 0 and lasts 2 s.
    expected_tables = {
        "Tags": {
            "row_count": 1,
            "columns": (
                "timestamp",
                "tag_type",
                "comment",
                "voice_tag_or_annotation_index",
                "annotation",
                "sweep_index",
            ),
            "rows": {
                0: (1.8, "comment", "C9, L3,  RMP -66.8 mv", 0, "", 0),
            },
        },
    }
    # lFileStartDate, lFileStartTime and nFileStartMillisecs of the header.
    expected_session_start_time = datetime(2019, 1, 22, 22, 22, 10, 750000)


class TestTimeInSamplesTwoChannelsTags(EventsInterfaceTestMixin):
    """A comment tag whose time counts samples of two interleaved channels."""

    data_interface_cls = AxonEventsInterface
    interface_kwargs = {"file_path": TAG_PATH / "time_in_samples_two_channels.abf"}
    expected_temporal_alignment_keys = ("tags",)
    expected_event_sources = ("tags",)
    # fSynchTimeUnit is 0, so lTagTime 18432 counts samples of both channels at 10 kHz each: 18432 / 20000.
    expected_tables = {
        "Tags": {
            "row_count": 1,
            "columns": (
                "timestamp",
                "tag_type",
                "comment",
                "voice_tag_or_annotation_index",
                "annotation",
                "sweep_index",
            ),
            "rows": {
                0: (0.9216, "comment", "Digital Outputs => 00000001", 0, "", 0),
            },
        },
    }
    # uFileStartDate and uFileStartTimeMS of the header.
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
    # The four tags of TestAnnotationAndVoiceUncompressedTags, one per table.
    expected_tables = {
        "TimeTags": {
            "row_count": 1,
            "columns": (
                "timestamp",
                "tag_type",
                "comment",
                "voice_tag_or_annotation_index",
                "annotation",
                "sweep_index",
            ),
            "rows": {0: (0.5, "time", "", 0, "", 0)},
        },
        "CommentTags": {
            "row_count": 1,
            "columns": (
                "timestamp",
                "tag_type",
                "comment",
                "voice_tag_or_annotation_index",
                "annotation",
                "sweep_index",
            ),
            "rows": {0: (1.0, "comment", "comment tag", 0, "", 0)},
        },
        "VoiceTags": {
            "row_count": 1,
            "columns": (
                "timestamp",
                "tag_type",
                "comment",
                "voice_tag_or_annotation_index",
                "annotation",
                "sweep_index",
            ),
            "rows": {0: (1.5, "voice", "<Voice Tag>", 0, "", 0)},
        },
        "AnnotationTags": {
            "row_count": 1,
            "columns": (
                "timestamp",
                "tag_type",
                "comment",
                "voice_tag_or_annotation_index",
                "annotation",
                "sweep_index",
            ),
            "rows": {
                0: (2.0, "annotation", "annotation tag", 0, "Generated with abffio.dll: annotation text for tag 3", 0)
            },
        },
    }
    # uFileStartDate and uFileStartTimeMS of the header.
    expected_session_start_time = datetime(2026, 11, 7, 12, 0)


class TestFileWithoutTags:
    """A file with no tags lists no event sources and is refused by the interface."""

    # abf2_zero_current_clamp.abf holds no tags.
    file_path = TAG_PATH.parent / "abf2_zero_current_clamp.abf"

    def test_lists_no_sources(self):
        expected_sources = []
        sources = AxonEventsInterface.get_available_event_sources(file_path=self.file_path)
        assert sources == expected_sources

    def test_raises(self):
        expected_message = "'abf2_zero_current_clamp.abf' holds no tags."
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            AxonEventsInterface(file_path=self.file_path)

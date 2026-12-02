import hashlib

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
            "source": "tags",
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
    with pytest.raises(ValueError, match="available sources"):
        AxonEventsInterface(
            file_path=TAG_PATH / "time_and_comment.abf", event_extraction_configuration={"x": {"source": "other"}}
        )
    configuration = {"x": {"source": "tags", "separation": {"by_payload_fields": ["tag_type"], "select": [1]}}}
    with pytest.raises(ValueError, match="recorded values have type"):
        AxonEventsInterface(file_path=TAG_PATH / "time_and_comment.abf", event_extraction_configuration=configuration)


def test_compressed_voice():
    # The voice tag of voice_compressed.abf holds 8-bit audio at 11025 Hz, PKWARE compressed. The conversion is 1
    # over 2 to the power of the 7 bits after the sign, and the offset is -1 because the 8-bit samples are
    # unsigned, which is how the source code derives them.
    expected_rate = 11025
    expected_offset = -1
    expected_conversion = 1 / 128
    # The SHA-256 of the 155648 bytes of audio that the voice tag holds once decompressed, the size the file records.
    expected_data_sha256 = "3674223f57c3640f672a64df4d2d2d5bbcedab32cfc362f53ae0e1e9b8b64651"
    interface = AxonEventsInterface(file_path=TAG_PATH / "voice_compressed.abf")
    nwbfile = mock_NWBFile()
    interface.add_to_nwbfile(nwbfile)
    voice = next(iter(nwbfile.acquisition.values()))
    rate = voice.rate
    offset = voice.offset
    conversion = voice.conversion
    data_sha256 = hashlib.sha256(voice.data.tobytes()).hexdigest()
    assert rate == expected_rate
    assert offset == expected_offset
    assert conversion == expected_conversion
    assert data_sha256 == expected_data_sha256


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


def test_overlapping_selections_share_voice_acquisition():
    configuration = {
        "all_tags": {},
        "voice": {"separation": {"by_payload_fields": ["tag_type"], "select": ["voice"]}},
    }
    interface = AxonEventsInterface(
        file_path=TAG_PATH / "annotation_and_voice_uncompressed.abf", event_extraction_configuration=configuration
    )
    nwbfile = mock_NWBFile()
    interface.add_to_nwbfile(nwbfile)
    # annotation_and_voice_uncompressed.abf holds one voice tag, selected by both entries.
    expected_number_of_voice_series = 1
    number_of_voice_series = len(nwbfile.acquisition)
    assert number_of_voice_series == expected_number_of_voice_series
    name = next(iter(nwbfile.acquisition))
    event = interface._get_events_data_dict()["voice_voice"]
    assert event.payload["voice_series_name"][0] == name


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
    expected_voice_start_time = 3.5
    # The voice entry of the file: 8000 Hz, one channel, 16-bit samples, 8000 bytes, so 4000 samples. The
    # conversion is 1 over 2 to the 15th, the range of the 16 bits. The first four samples are read from the audio.
    expected_voice_rate = 8000
    expected_voice_conversion = 1 / 32768
    expected_voice_shape = (4000, 1)
    expected_first_voice_samples = [0, 2709, 5099, 6885]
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
        voice_name = voice_table["voice_series_name"][0]
        voice = nwbfile.acquisition[voice_name]
        voice_start_time = voice.starting_time
        table_voice_start_time = voice_table["timestamp"][0]
        voice_rate = voice.rate
        voice_conversion = voice.conversion
        voice_shape = voice.data.shape
        first_voice_samples = voice.data[:4, 0]
        assert comment == expected_comment
        assert annotation == expected_annotation
        assert voice_start_time == table_voice_start_time == expected_voice_start_time
        assert voice_rate == expected_voice_rate
        assert voice_conversion == expected_voice_conversion
        assert voice_shape == expected_voice_shape
        np.testing.assert_array_equal(first_voice_samples, expected_first_voice_samples)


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


def test_unselected_voice_does_not_write_audio():
    interface = AxonEventsInterface(file_path=TAG_PATH / "annotation_and_voice_uncompressed.abf")
    metadata = interface.get_metadata()
    metadata["Events"][interface.metadata_key]["event_types"].clear()
    # The test clears the event types, so no voice tag is selected and no audio is written.
    expected_number_of_acquisition_objects = 0
    nwbfile = mock_NWBFile()
    interface.add_to_nwbfile(nwbfile, metadata=metadata)
    number_of_acquisition_objects = len(nwbfile.acquisition)
    assert number_of_acquisition_objects == expected_number_of_acquisition_objects


def test_overlapping_voice_with_conflicting_alignment_raises_before_writing():
    configuration = {"all_tags": {}, "voice": {"separation": {"by_payload_fields": ["tag_type"], "select": ["voice"]}}}
    interface = AxonEventsInterface(
        file_path=TAG_PATH / "annotation_and_voice_uncompressed.abf", event_extraction_configuration=configuration
    )
    interface.temporal_alignment["voice_voice"].shift_times(2.0)
    # The call raises, so nothing is written to the file.
    expected_number_of_tables = 0
    expected_number_of_acquisition_objects = 0
    nwbfile = mock_NWBFile()
    with pytest.raises(ValueError, match="conflicting aligned times"):
        interface.add_to_nwbfile(nwbfile)
    number_of_tables = len(nwbfile.events)
    number_of_acquisition_objects = len(nwbfile.acquisition)
    assert number_of_tables == expected_number_of_tables
    assert number_of_acquisition_objects == expected_number_of_acquisition_objects


def test_missing_identifier_fallback_is_per_field(monkeypatch):
    from neuroconv.datainterfaces.icephys.axon import axoneventsinterface

    reader = axoneventsinterface.read_abf_tags(TAG_PATH / "annotation_and_voice_uncompressed.abf")
    reader.tags["comment"][1] = "missing"
    monkeypatch.setattr(axoneventsinterface, "read_abf_tags", lambda file_path: reader)
    configuration = {"x": {"separation": {"by_payload_fields": ["comment", "annotation"]}}}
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

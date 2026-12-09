import re

import numpy as np
import pytest
from pynwb import read_nwb

from neuroconv.datainterfaces import BlackrockEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH


class TestDigitalInputPacketsByDefault(EventsInterfaceTestMixin):
    """With no configuration, the packets of the digital input port become one table, one row per packet.

    A spec 2.2 file whose words use the high lines of the port, so they are only right when written unsigned.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_2_2"
        / "events"
        / "digital_input_16_bit_words"
        / "digital_input_16_bit_words.nev"
    )
    expected_temporal_alignment_keys = ("digital_inputs",)
    expected_event_sources = ("digital_inputs",)
    expected_rows_per_table = {"DigitalInputs": 6}
    expected_columns_per_table = {"DigitalInputs": ("timestamp", "unparsed_data", "insertion_reason")}

    def check_extracted_metadata(self, metadata: dict):
        # The descriptions of the two fields of a packet come from one place in the interface, so they are
        # checked once, here.
        expected_columns = {
            "unparsed_data": {
                "column_name": "unparsed_data",
                "description": "The native digital input value stored in this packet. Its interpretation depends on capture mode.",
            },
            "insertion_reason": {
                "column_name": "insertion_reason",
                "description": (
                    "Why the packet was written: the data lines of the digital input changed, or its strobe pin rose."
                ),
                "column_categories": {
                    "labels": {"data_lines_changed": "data_lines_changed", "strobe_pin_rose": "strobe_pin_rose"},
                    "meanings": {
                        "data_lines_changed": "One or more data lines of the digital input changed.",
                        "strobe_pin_rose": (
                            "The strobe pin of the digital input rose and the data lines were read at that moment."
                        ),
                    },
                },
            },
        }
        expected_metadata = {
            "blackrock_events": {
                "event_types": {"digital_inputs": {"event_name": "digital_inputs", "columns": expected_columns}},
            },
        }
        events_metadata = metadata["Events"]
        assert events_metadata == expected_metadata

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        packets = nwbfile.events["DigitalInputs"]

        # The timestamps of the six digital input packets (identifier 0) of the file, in samples over the 30 kHz
        # that the file header gives.
        expected_timestamps = np.array([4000, 13155, 22297, 31439, 40585, 49741]) / 30_000
        timestamps = packets["timestamp"][:]
        assert np.allclose(timestamps, expected_timestamps)

        # The 16-bit word of the port in each of the six packets.
        expected_unparsed_data = [59136, 35328, 48896, 33280, 48896, 55808]
        unparsed_data = list(packets["unparsed_data"][:])
        assert unparsed_data == expected_unparsed_data

        # The words are above 32767, so they are only right when written unsigned.
        expected_unparsed_data_dtype = np.uint16
        unparsed_data_dtype = packets["unparsed_data"][:].dtype
        assert unparsed_data_dtype == expected_unparsed_data_dtype

        # The insertion reason is the first byte of the packet body, 1 in each of the six packets, which reads
        # data_lines_changed.
        expected_insertion_reasons = [
            "data_lines_changed",
            "data_lines_changed",
            "data_lines_changed",
            "data_lines_changed",
            "data_lines_changed",
            "data_lines_changed",
        ]
        insertion_reasons = list(packets["insertion_reason"][:])
        assert insertion_reasons == expected_insertion_reasons


class TestCommentsByDefault(EventsInterfaceTestMixin):
    """With no configuration, the comments become one table, one row per comment.

    A spec 2.3 file with digital input packets and four comments that count video frames. Each comment is one
    packet that stores a color and no start.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_2_3"
        / "events"
        / "frame_counter_comments"
        / "frame_counter_comments.nev"
    )
    expected_temporal_alignment_keys = ("digital_inputs", "comments")
    expected_event_sources = ("digital_inputs", "comments")
    expected_rows_per_table = {"DigitalInputs": 14, "Comments": 4}
    expected_columns_per_table = {
        "Comments": ("timestamp", "comment", "start_to_entry_duration", "color"),
        "DigitalInputs": ("timestamp", "unparsed_data", "insertion_reason"),
    }

    def check_extracted_metadata(self, metadata: dict):
        expected_event_type = {
            "event_name": "comments",
            "event_description": (
                "Comments made during the recording with a Blackrock acquisition system. A comment is a text that the "
                "experimenter types in Central, Blackrock's recording software, to annotate the session. The system and "
                "other programs can also write comments, for example notices of data loss. The timestamp of a comment "
                "is the start recorded with it, which for a comment typed in Central is the first keystroke. When the "
                "start was not recorded, the timestamp is the moment the comment was completed."
            ),
            "columns": {
                "comment": {"column_name": "comment", "description": "The text of the comment."},
                "start_to_entry_duration": {
                    "column_name": "start_to_entry_duration",
                    "description": (
                        "The time from the start of the comment until its entry into the recording, in seconds. "
                        "For a comment typed in Central this is the time from the first keystroke to the press of "
                        "Enter. Empty when the start of the comment was not recorded."
                    ),
                },
                "color": {
                    "column_name": "color",
                    "description": (
                        "The RGBA color code recorded with the comment, in hexadecimal. Empty when none was recorded."
                    ),
                },
            },
        }
        event_type = metadata["Events"]["blackrock_events"]["event_types"]["comments"]
        assert event_type == expected_event_type

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        comments = nwbfile.events["Comments"]

        # The four comment packets (identifier 0xFFFF) of the file, in samples over the 30 kHz of the header. The
        # file stores no start for them, so each comment is at the timestamp of its packet.
        expected_timestamps = np.array([29099, 59100, 89098, 119099]) / 30_000
        timestamps = comments["timestamp"][:]
        assert np.allclose(timestamps, expected_timestamps)

        # The text of the packets.
        expected_comments = ["Frame:31", "Frame:61", "Frame:91", "Frame:121"]
        comment_texts = list(comments["comment"][:])
        assert comment_texts == expected_comments

        # The flag of each packet is 0, so its data field is a color and not a start.
        expected_start_to_entry_durations = np.array([np.nan, np.nan, np.nan, np.nan])
        start_to_entry_durations = comments["start_to_entry_duration"][:]
        assert np.allclose(start_to_entry_durations, expected_start_to_entry_durations, equal_nan=True)

        # The data field of each packet is 16711935, which is 0x00FF00FF.
        expected_colors = ["0x00FF00FF", "0x00FF00FF", "0x00FF00FF", "0x00FF00FF"]
        colors = list(comments["color"][:])
        assert colors == expected_colors


class TestCommentWithStartToEntryDurationAndNoColor(EventsInterfaceTestMixin):
    """A spec 2.3 comment with a recorded start is written at the start, with its start to entry duration and no color.

    In spec 2.3 the start is stored as a timestamp. A file with one comment typed in Central and no digital input
    packets.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH / "blackrock" / "version_2_3" / "events" / "user_comments" / "user_comments.nev"
    )
    expected_temporal_alignment_keys = ("comments",)
    expected_event_sources = ("comments",)
    expected_rows_per_table = {"Comments": 1}
    expected_columns_per_table = {"Comments": ("timestamp", "comment", "start_to_entry_duration", "color")}

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        comments = nwbfile.events["Comments"]

        # The comment packet has the flag 1 and the data field 708269, the timestamp of the start.
        expected_timestamps = np.array([708269]) / 30_000
        timestamps = comments["timestamp"][:]
        assert np.allclose(timestamps, expected_timestamps)

        # The timestamp of the packet is 776707, which is 68438 samples after the start.
        expected_start_to_entry_durations = np.array([776707 - 708269]) / 30_000
        start_to_entry_durations = comments["start_to_entry_duration"][:]
        assert np.allclose(start_to_entry_durations, expected_start_to_entry_durations)

        # The packet has no color.
        expected_colors = [""]
        colors = list(comments["color"][:])
        assert colors == expected_colors


class TestCommentInPTPTimes(EventsInterfaceTestMixin):
    """A spec 3.0 comment with PTP times is written at its start, with its start to entry duration and color.

    The comment is two packets, one with its color and one with the time since its start, and becomes one row. A file
    with PTP timestamps in nanoseconds, one comment and no digital input packets.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "time_structure"
        / "comment_written_before_earlier_spikes"
        / "comment_written_before_earlier_spikes.nev"
    )
    expected_temporal_alignment_keys = ("comments",)
    expected_event_sources = ("comments",)
    expected_rows_per_table = {"Comments": 1}
    expected_columns_per_table = {"Comments": ("timestamp", "comment", "start_to_entry_duration", "color")}

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        comments = nwbfile.events["Comments"]

        expected_comments = ["late comment"]
        comment_texts = list(comments["comment"][:])
        assert comment_texts == expected_comments

        # The two packets have the timestamp 1793159903893195294, in nanoseconds, and the data field of the one with
        # flag 1 is 3531544, the microseconds from the start to the packet. A time this large is written to about
        # a quarter of a microsecond, so the times are compared to the microsecond.
        expected_timestamps = np.array([1793159903893195294 - 3531544 * 1000]) / 1_000_000_000
        timestamps = comments["timestamp"][:]
        assert np.allclose(timestamps, expected_timestamps, rtol=0, atol=1e-6)

        expected_start_to_entry_durations = np.array([3531544]) / 1_000_000
        start_to_entry_durations = comments["start_to_entry_duration"][:]
        assert np.allclose(start_to_entry_durations, expected_start_to_entry_durations)

        # The data field of the packet with flag 0 is 0.
        expected_colors = ["0x00000000"]
        colors = list(comments["color"][:])
        assert colors == expected_colors


class TestCommentAtFirstKeystrokeFromMeasuredTyping(EventsInterfaceTestMixin):
    """A comment typed in Central is written at its first keystroke, with the typing duration a script measured.

    A spec 3.0 file that counts ticks, where a script typed the comment "Latetriale" into Central and pressed Enter
    2.567 s after the first key. The file also holds the comment of the replayed recording, which is the first row.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "comment_typed_in_central"
        / "comment_typed_in_central.nev"
    )
    expected_temporal_alignment_keys = ("digital_inputs", "comments", "recording_events")
    expected_event_sources = ("digital_inputs", "comments", "recording_events")
    expected_rows_per_table = {"DigitalInputs": 177, "Comments": 2, "RecordingEvents": 2}
    expected_columns_per_table = {
        "Comments": ("timestamp", "comment", "start_to_entry_duration", "color"),
        "DigitalInputs": ("timestamp", "unparsed_data", "insertion_reason"),
        "RecordingEvents": ("timestamp", "reason"),
    }

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        comments = nwbfile.events["Comments"]

        # The comment of the replayed recording and the one the script typed.
        expected_comments = ["Comment", "Latetriale"]
        comment_texts = list(comments["comment"][:])
        assert comment_texts == expected_comments

        # Each comment is two packets with one timestamp, 355816 and 505702 ticks, and the data field of the packet
        # with flag 1 is 326100 and 77602, read as the ticks from the start of the comment to the packet. For the
        # typed comment that is the time from the first key to the press of Enter. The replayed comment was copied
        # unchanged from a spec 2.3 file, where 326100 is the timestamp of its start, so its start and start to
        # entry duration here are not those of the original comment.
        expected_timestamps = np.array([355816 - 326100, 505702 - 77602]) / 30_000
        timestamps = comments["timestamp"][:]
        assert np.allclose(timestamps, expected_timestamps)

        expected_start_to_entry_durations = np.array([326100, 77602]) / 30_000
        start_to_entry_durations = comments["start_to_entry_duration"][:]
        assert np.allclose(start_to_entry_durations, expected_start_to_entry_durations)

        # The start to entry duration of the typed comment agrees with the 2.567 s that the script measured.
        expected_measured_duration = 2.567
        typed_comment_start_to_entry_duration = start_to_entry_durations[1]
        assert np.isclose(typed_comment_start_to_entry_duration, expected_measured_duration, rtol=0, atol=0.05)

        # The data field of the packet with flag 0 of each comment is 0.
        expected_colors = ["0x00000000", "0x00000000"]
        colors = list(comments["color"][:])
        assert colors == expected_colors


class TestStrobeAndDataLinePacketsFromSplitCapture(EventsInterfaceTestMixin):
    """With the port captured in a split mode, the packets of the strobe and of the data lines share one table.

    A spec 3.0 file that Central recorded with the port in "8-bit strobe / 8-bit bit changes", where lines 0 to 7
    are captured when the strobe pin rises and lines 8 to 15 when one of them changes.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "digital_input_8_bit_strobe_8_bit_bit_changes"
        / "digital_input_8_bit_strobe_8_bit_bit_changes.nev"
    )
    expected_temporal_alignment_keys = ("digital_inputs", "comments", "recording_events")
    expected_event_sources = ("digital_inputs", "comments", "recording_events")
    expected_rows_per_table = {"DigitalInputs": 284, "Comments": 2, "RecordingEvents": 2}
    expected_columns_per_table = {
        "Comments": ("timestamp", "comment", "start_to_entry_duration", "color"),
        "DigitalInputs": ("timestamp", "unparsed_data", "insertion_reason"),
        "RecordingEvents": ("timestamp", "reason"),
    }

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        packets = nwbfile.events["DigitalInputs"]

        # The digital input packets (identifier 0) of the file: 190 with insertion reason 3 and 94 with 1.
        expected_number_of_packets = 284
        number_of_packets = len(packets)
        assert number_of_packets == expected_number_of_packets

        # The timestamps of the last four packets, in samples over the 30 kHz of the header. A change on lines 8
        # to 15 and the strobe arrive at the same sample, as two packets.
        expected_last_timestamps = np.array([629495, 629495, 630728, 630728]) / 30_000
        last_timestamps = packets["timestamp"][:][-4:]
        assert np.allclose(last_timestamps, expected_last_timestamps)

        # The values of the last four packets. A packet of the data lines holds lines 8 to 15 and a packet of the
        # strobe holds lines 0 to 7.
        expected_last_unparsed_data = [48896, 255, 65280, 255]
        last_unparsed_data = list(packets["unparsed_data"][:][-4:])
        assert last_unparsed_data == expected_last_unparsed_data

        # The insertion reasons of the last four packets are 1, 3, 1 and 3 in the file, which read
        # data_lines_changed and strobe_pin_rose.
        expected_last_insertion_reasons = [
            "data_lines_changed",
            "strobe_pin_rose",
            "data_lines_changed",
            "strobe_pin_rose",
        ]
        last_insertion_reasons = list(packets["insertion_reason"][:][-4:])
        assert last_insertion_reasons == expected_last_insertion_reasons


class TestTaskEventsFromBitChangesCapture(EventsInterfaceTestMixin):
    """With the port captured on bit changes, the codes of a task and one of its states become event types.

    A spec 2.1 file of the reach-to-grasp task. Lines 8 to 15 stay high and lines 0 to 7 carry the code of the
    task, which marks a trial start by raising only line 4.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH / "blackrock" / "blackrock_2_1" / "l101210-001.nev",
        digital_inputs_capture_mode="16-bit on bit changes",
        event_extraction_configuration={
            "task_codes": {
                "event_source": "digital_inputs",
                "event_detection": {"lines": [0, 1, 2, 3, 4, 5, 6, 7], "on_code_change": {}},
            },
            "trial_start": {
                "event_source": "digital_inputs",
                "event_detection": {
                    "lines": [0, 1, 2, 3, 4, 5, 6, 7],
                    "on_pattern": {"patterns": [[4]], "onset": "entering", "end": "leaving"},
                },
            },
        },
    )
    expected_temporal_alignment_keys = ("task_codes", "trial_start")
    expected_event_sources = ("digital_inputs",)
    expected_rows_per_table = {"TaskCodes": 7, "TrialStart": 1}
    expected_columns_per_table = {
        "TaskCodes": ("timestamp", "lines_code"),
        "TrialStart": ("timestamp", "lines_code", "duration"),
    }

    def check_extracted_metadata(self, metadata: dict):
        event_types = metadata["Events"]["blackrock_events"]["event_types"]

        expected_task_codes_column_names = ["lines_code"]
        task_codes_column_names = list(event_types["task_codes"]["columns"])
        assert task_codes_column_names == expected_task_codes_column_names

        expected_trial_start_column_names = ["lines_code"]
        trial_start_column_names = list(event_types["trial_start"]["columns"])
        assert trial_start_column_names == expected_trial_start_column_names

        # The description of the column a detection adds comes from one place in the interface, so it is checked
        # once, here. Those of the two fields of a packet are checked in TestDigitalInputPacketsByDefault.
        expected_lines_code_column = {
            "column_name": "lines_code",
            "description": "The code the selected lines formed at the event, the line detection.lines[k] supplying bit k.",
        }
        lines_code_column = event_types["trial_start"]["columns"]["lines_code"]
        assert lines_code_column == expected_lines_code_column

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        task_codes = nwbfile.events["TaskCodes"]
        trial_start = nwbfile.events["TrialStart"]

        # The file holds eight digital input packets (identifier 0), at 4047, 4155, 4814, 16264, 28306, 37442,
        # 67524 and 73280 samples over the 30 kHz of the header. The first packet has no earlier state to change
        # from, so each of the other seven is a change of the code.
        expected_task_codes_timestamps = np.array([4155, 4814, 16264, 28306, 37442, 67524, 73280]) / 30_000
        task_codes_timestamps = task_codes["timestamp"][:]
        assert np.allclose(task_codes_timestamps, expected_task_codes_timestamps)

        # The words of the eight packets are 65280, 65296, 65280, 65344, 65349, 65344, 65350 and 65382. The code
        # is the word without lines 8 to 15, the word minus 65280, for each packet after the first.
        expected_task_codes_lines_codes = [16, 0, 64, 69, 64, 70, 102]
        task_codes_lines_codes = list(task_codes["lines_code"][:])
        assert task_codes_lines_codes == expected_task_codes_lines_codes

        # Only line 4 is high among lines 0 to 7 when the code is 16. The port enters that state at the second
        # packet, at 4155 samples.
        expected_trial_start_timestamps = [4155 / 30_000]
        trial_start_timestamps = trial_start["timestamp"][:]
        assert np.allclose(trial_start_timestamps, expected_trial_start_timestamps)

        # The port leaves that state at the third packet, at 4814 samples.
        expected_trial_start_durations = [(4814 - 4155) / 30_000]
        trial_start_durations = trial_start["duration"][:]
        assert np.allclose(trial_start_durations, expected_trial_start_durations)

        expected_trial_start_lines_codes = [16]
        trial_start_lines_codes = list(trial_start["lines_code"][:])
        assert trial_start_lines_codes == expected_trial_start_lines_codes


class TestLineRisesFromRisingEdgeCapture(EventsInterfaceTestMixin):
    """With the port captured on rising edges, the rises of one line become an event type.

    A spec 3.0 file that Central recorded with the port in "16-bit on rising edge", where a packet holds the
    lines that rose and not the state of the port.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "digital_input_16_bit_on_rising_edge"
        / "digital_input_16_bit_on_rising_edge.nev",
        digital_inputs_capture_mode="16-bit on rising edge",
        event_extraction_configuration={
            "line_8": {
                "event_source": "digital_inputs",
                "event_detection": {"lines": [8], "on_change": {"onset": "rising"}},
            },
        },
    )
    expected_temporal_alignment_keys = ("line_8",)
    expected_event_sources = ("digital_inputs", "comments", "recording_events")
    expected_rows_per_table = {"Line8": 3}
    expected_columns_per_table = {"Line8": ("timestamp", "line_index", "line_change")}

    def check_extracted_metadata(self, metadata: dict):
        # The time origin in the basic header of the file, 2026-11-17 18:39:17 and 957 milliseconds, which is in
        # UTC from spec 2.3 on.
        expected_session_start_time = "2026-11-17T18:39:17.957000+00:00"
        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time

        # The rises of one line carry no code, only the line and the direction of its change.
        expected_line_8_metadata = {
            "event_name": "line_8",
            "columns": {
                "line_index": {
                    "column_name": "line_index",
                    "description": "The position of the line that changed, counted from 0.",
                },
                "line_change": {
                    "column_name": "line_change",
                    "description": "The direction of the change of the line at the event's timestamp.",
                    "column_categories": {"labels": {"rising": "rising", "falling": "falling"}},
                },
            },
        }
        line_8_metadata = metadata["Events"]["blackrock_events"]["event_types"]["line_8"]
        assert line_8_metadata == expected_line_8_metadata

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        line_8 = nwbfile.events["Line8"]

        # Each packet holding line 8 is one rise of it. Of the 95 digital input packets (identifier 0) of the
        # file, three have bit 8 of the word set, at 208224, 208281 and 209071 samples over the 30 kHz of the
        # header.
        expected_timestamps = np.array([208224, 208281, 209071]) / 30_000
        timestamps = line_8["timestamp"][:]
        assert np.allclose(timestamps, expected_timestamps)


class TestLinesPatternFromBitChangesCapture(EventsInterfaceTestMixin):
    """With the port captured on bit changes, each packet also carries the state of the 16 lines as text.

    A spec 3.0 file that Central recorded with the port in "16-bit on bit changes", where a packet holds the state
    of the port right after one or more of its lines changed.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "digital_input_16_bit_on_bit_changes"
        / "digital_input_16_bit_on_bit_changes.nev",
        digital_inputs_capture_mode="16-bit on bit changes",
    )
    expected_temporal_alignment_keys = ("digital_inputs", "comments", "recording_events")
    expected_event_sources = ("digital_inputs", "comments", "recording_events")
    expected_rows_per_table = {"DigitalInputs": 190, "Comments": 1, "RecordingEvents": 2}
    expected_columns_per_table = {
        "DigitalInputs": ("timestamp", "unparsed_data", "insertion_reason", "lines_pattern"),
        "Comments": ("timestamp", "comment", "start_to_entry_duration", "color"),
        "RecordingEvents": ("timestamp", "reason"),
    }

    def check_extracted_metadata(self, metadata: dict):
        # The description of lines_pattern comes from one place in the interface, so it is checked once, here.
        expected_lines_pattern_column = {
            "column_name": "lines_pattern",
            "description": (
                "The state of the 16 lines of the digital input port in this packet, in binary, line 15 first, 1 for "
                "high and 0 for low."
            ),
        }
        columns = metadata["Events"]["blackrock_events"]["event_types"]["digital_inputs"]["columns"]
        lines_pattern_column = columns["lines_pattern"]
        assert lines_pattern_column == expected_lines_pattern_column

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        packets = nwbfile.events["DigitalInputs"]

        # The words of the first two packets are 65533 and 65535: line 1 low and every other line high, then
        # every line high.
        expected_first_lines_patterns = ["1111111111111101", "1111111111111111"]
        first_lines_patterns = list(packets["lines_pattern"][:][:2])
        assert first_lines_patterns == expected_first_lines_patterns

        # The word of the second to last packet is 49151, line 14 low and every other line high.
        expected_second_to_last_lines_pattern = "1011111111111111"
        second_to_last_lines_pattern = packets["lines_pattern"][:][-2]
        assert second_to_last_lines_pattern == expected_second_to_last_lines_pattern


class TestNoLinesPatternFromRisingEdgeCapture(EventsInterfaceTestMixin):
    """With the port captured on rising edges, the packets carry no lines_pattern.

    A spec 3.0 file that Central recorded with the port in "16-bit on rising edge", where a packet holds the lines
    that rose and not the state of the port, so its value read as the state of the 16 lines would be wrong.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "digital_input_16_bit_on_rising_edge"
        / "digital_input_16_bit_on_rising_edge.nev",
        digital_inputs_capture_mode="16-bit on rising edge",
    )
    expected_temporal_alignment_keys = ("digital_inputs", "comments", "recording_events")
    expected_event_sources = ("digital_inputs", "comments", "recording_events")
    expected_rows_per_table = {"DigitalInputs": 95, "Comments": 2, "RecordingEvents": 2}
    expected_columns_per_table = {
        "DigitalInputs": ("timestamp", "unparsed_data", "insertion_reason"),
        "Comments": ("timestamp", "comment", "start_to_entry_duration", "color"),
        "RecordingEvents": ("timestamp", "reason"),
    }


class TestSerialInputBytesWithDigitalInputPackets(EventsInterfaceTestMixin):
    """With no configuration, the bytes received at the serial input become their own table, one row per byte.

    A spec 3.0 file where the six bytes of "SERIAL" were injected at the serial input, beside the packets of the
    digital input port. The serial packets (identifier 0 with bit 7 of the insertion reason) are not in the digital
    input table.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "serial_input_ascii_characters"
        / "serial_input_ascii_characters.nev"
    )
    expected_temporal_alignment_keys = ("digital_inputs", "serial_input", "comments", "recording_events")
    expected_event_sources = ("digital_inputs", "serial_input", "comments", "recording_events")
    expected_rows_per_table = {"DigitalInputs": 172, "SerialInput": 6, "Comments": 1, "RecordingEvents": 2}
    expected_columns_per_table = {
        "DigitalInputs": ("timestamp", "unparsed_data", "insertion_reason"),
        "SerialInput": ("timestamp", "received_byte"),
        "Comments": ("timestamp", "comment", "start_to_entry_duration", "color"),
        "RecordingEvents": ("timestamp", "reason"),
    }

    def check_extracted_metadata(self, metadata: dict):
        expected_event_type = {
            "event_name": "serial_input",
            "columns": {
                "received_byte": {
                    "column_name": "received_byte",
                    "description": "The byte received at the serial input, from 0 to 255.",
                },
            },
        }
        event_type = metadata["Events"]["blackrock_events"]["event_types"]["serial_input"]
        assert event_type == expected_event_type

        # The serial packets do not read as an insertion reason of the digital input.
        insertion_reason = metadata["Events"]["blackrock_events"]["event_types"]["digital_inputs"]["columns"][
            "insertion_reason"
        ]
        assert list(insertion_reason["column_categories"]["labels"]) == ["data_lines_changed", "strobe_pin_rose"]

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        serial_input = nwbfile.events["SerialInput"]

        # The six packets with insertion reason 129 of the file, in samples over the 30 kHz of the header.
        expected_timestamps = np.array([172418, 205984, 237722, 269452, 301214, 332984]) / 30_000
        timestamps = serial_input["timestamp"][:]
        assert np.allclose(timestamps, expected_timestamps)

        # The bytes are 83, 69, 82, 73, 65 and 76, the characters of "SERIAL".
        expected_received_byte = [83, 69, 82, 73, 65, 76]
        received_byte = list(serial_input["received_byte"][:])
        assert received_byte == expected_received_byte

        # The file has 178 packets of identifier 0, 172 of them of the digital input port.
        expected_number_of_digital_packets = 172
        number_of_digital_packets = len(nwbfile.events["DigitalInputs"])
        assert number_of_digital_packets == expected_number_of_digital_packets


class TestSerialInputBytesOfZeroHighBitAndRepeats(EventsInterfaceTestMixin):
    """A byte of 0, a byte with the high bit set and a repeated byte are each one row of the serial input table.

    A spec 3.0 file where the bytes 00 01 7f 80 ff 41 41 were injected at the serial input, beside the packets of
    the digital input port.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "serial_input_zero_high_bit_and_repeated_bytes"
        / "serial_input_zero_high_bit_and_repeated_bytes.nev"
    )
    expected_temporal_alignment_keys = ("digital_inputs", "serial_input", "comments", "recording_events")
    expected_event_sources = ("digital_inputs", "serial_input", "comments", "recording_events")
    expected_rows_per_table = {"DigitalInputs": 174, "SerialInput": 7, "Comments": 1, "RecordingEvents": 2}
    expected_columns_per_table = {
        "DigitalInputs": ("timestamp", "unparsed_data", "insertion_reason"),
        "SerialInput": ("timestamp", "received_byte"),
        "Comments": ("timestamp", "comment", "start_to_entry_duration", "color"),
        "RecordingEvents": ("timestamp", "reason"),
    }

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        serial_input = nwbfile.events["SerialInput"]

        # The seven packets with insertion reason 129 of the file, in samples over the 30 kHz of the header.
        expected_timestamps = np.array([160214, 193929, 225641, 257560, 289296, 320957, 352707]) / 30_000
        timestamps = serial_input["timestamp"][:]
        assert np.allclose(timestamps, expected_timestamps)

        # The repeated byte 65 gives two rows and the byte 0 is kept. The byte 255 is not read as signed.
        expected_received_byte = [0, 1, 127, 128, 255, 65, 65]
        received_byte = list(serial_input["received_byte"][:])
        assert received_byte == expected_received_byte

        # The file has 181 packets of identifier 0, 174 of them of the digital input port.
        expected_number_of_digital_packets = 174
        number_of_digital_packets = len(nwbfile.events["DigitalInputs"])
        assert number_of_digital_packets == expected_number_of_digital_packets


class TestSerialInputBytesSeparatedByValue(EventsInterfaceTestMixin):
    """Separating the serial input by `received_byte` makes one event type per byte value."""

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "serial_input_zero_high_bit_and_repeated_bytes"
        / "serial_input_zero_high_bit_and_repeated_bytes.nev",
        event_extraction_configuration={
            "serial_bytes": {
                "event_source": "serial_input",
                "separation": {"by_payload_fields": ["received_byte"], "select": "all"},
            }
        },
    )
    expected_temporal_alignment_keys = (
        "serial_bytes_0",
        "serial_bytes_1",
        "serial_bytes_127",
        "serial_bytes_128",
        "serial_bytes_255",
        "serial_bytes_65",
    )
    expected_event_sources = ("digital_inputs", "serial_input", "comments", "recording_events")
    expected_rows_per_table = {
        "SerialBytes0": 1,
        "SerialBytes1": 1,
        "SerialBytes127": 1,
        "SerialBytes128": 1,
        "SerialBytes255": 1,
        "SerialBytes65": 2,
    }
    expected_columns_per_table = {
        "SerialBytes0": ("timestamp", "received_byte"),
        "SerialBytes1": ("timestamp", "received_byte"),
        "SerialBytes127": ("timestamp", "received_byte"),
        "SerialBytes128": ("timestamp", "received_byte"),
        "SerialBytes255": ("timestamp", "received_byte"),
        "SerialBytes65": ("timestamp", "received_byte"),
    }

    def check_extracted_metadata(self, metadata: dict):
        # The bytes are described as bytes of the serial input, not as digital input values.
        columns = metadata["Events"]["blackrock_events"]["event_types"]["serial_bytes_65"]["columns"]
        expected_description = "The byte received at the serial input, from 0 to 255."
        assert columns["received_byte"]["description"] == expected_description

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        byte_65 = nwbfile.events["SerialBytes65"]

        # The byte 65 is the sixth and seventh byte of the file.
        expected_timestamps = np.array([320957, 352707]) / 30_000
        timestamps = byte_65["timestamp"][:]
        assert np.allclose(timestamps, expected_timestamps)


class TestRecordingEventsByDefault(EventsInterfaceTestMixin):
    """With no configuration, the recording events become one table, one row per packet.

    A spec 3.0 file with PTP timestamps in nanoseconds, where a recording was started, paused, resumed and stopped.
    The file also holds a comment and a button trigger, which is not read, and no digital input packets.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "recording_events_and_button_trigger"
        / "recording_events_and_button_trigger.nev"
    )
    expected_temporal_alignment_keys = ("comments", "recording_events")
    expected_event_sources = ("comments", "recording_events")
    expected_rows_per_table = {"Comments": 1, "RecordingEvents": 4}
    expected_columns_per_table = {
        "Comments": ("timestamp", "comment", "start_to_entry_duration", "color"),
        "RecordingEvents": ("timestamp", "reason"),
    }

    def check_extracted_metadata(self, metadata: dict):
        expected_event_type = {
            "event_name": "recording_events",
            "event_description": (
                "The starts, stops, pauses and resumes of the recording with a Blackrock acquisition system, as the "
                "system wrote them to the event file. The timestamp of an event is the one stored in its packet."
            ),
            "columns": {
                "reason": {
                    "column_name": "reason",
                    "description": "What happened to the recording: it started, stopped, paused or resumed.",
                    "column_categories": {
                        "labels": {"start": "start", "stop": "stop", "pause": "pause", "resume": "resume"},
                        "meanings": {
                            "start": "The recording started.",
                            "stop": "The recording stopped.",
                            "pause": "The recording was paused.",
                            "resume": "The recording resumed after a pause.",
                        },
                    },
                }
            },
        }
        event_type = metadata["Events"]["blackrock_events"]["event_types"]["recording_events"]
        assert event_type == expected_event_type

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        recording_events = nwbfile.events["RecordingEvents"]

        # The four recording event packets (identifier 0xFFF9) of the file, in nanoseconds. A time this large is
        # written to about a quarter of a microsecond, so the times are compared to the microsecond.
        expected_timestamps = (
            np.array([1793159866930678947, 1793159872500679855, 1793159876120680504, 1793159907350685468])
            / 1_000_000_000
        )
        timestamps = recording_events["timestamp"][:]
        assert np.allclose(timestamps, expected_timestamps, rtol=0, atol=1e-6)

        # The event reasons of the packets are 0, 2, 3 and 1.
        expected_reasons = ["start", "pause", "resume", "stop"]
        reasons = list(recording_events["reason"][:])
        assert reasons == expected_reasons


class TestRecordingEventsInTicks(EventsInterfaceTestMixin):
    """The recording events of a file that counts ticks are written at their stored timestamps.

    A spec 3.0 file from Blackrock with a start and a stop, and with the timestamps in ticks at 30 kHz. The file also
    holds spike packets besides them.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH / "blackrock" / "blackrock_3_0" / "file_spec_3_0.nev",
    )
    expected_temporal_alignment_keys = ("recording_events",)
    expected_event_sources = ("recording_events",)
    expected_rows_per_table = {"RecordingEvents": 2}
    expected_columns_per_table = {"RecordingEvents": ("timestamp", "reason")}

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        recording_events = nwbfile.events["RecordingEvents"]

        # The two packets have the timestamps 26810700 and 27111000, in samples over the 30 kHz of the header, and
        # the event reasons 0 and 1.
        expected_timestamps = np.array([26810700, 27111000]) / 30_000
        timestamps = recording_events["timestamp"][:]
        assert np.allclose(timestamps, expected_timestamps)

        expected_reasons = ["start", "stop"]
        reasons = list(recording_events["reason"][:])
        assert reasons == expected_reasons


class TestBlackrockEventsInterfaceEdgeCases:
    """The files and configurations the interface refuses."""

    def test_detection_without_capture_mode_raises(self):
        file_path = ECEPHY_DATA_PATH / "blackrock" / "blackrock_2_1" / "l101210-001.nev"
        configuration = {
            "line_0": {
                "event_source": "digital_inputs",
                "event_detection": {"lines": [0], "on_change": {"onset": "rising"}},
            }
        }

        expected_message = (
            "Event extraction entry 'line_0' detects events on the lines of the digital input port, which needs "
            "'digital_inputs_capture_mode'. The event file does not record how Central captured the port."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path, event_extraction_configuration=configuration)

    def test_file_without_digital_input_serial_input_comment_or_recording_event_packets_raises(self):
        # This file holds spike packets only.
        file_path = (
            ECEPHY_DATA_PATH / "blackrock" / "version_2_0" / "spikes" / "packet_bytes_110" / "packet_bytes_110.nev"
        )

        expected_message = (
            "'packet_bytes_110.nev' holds no digital input, serial input, comment or recording event packets."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path)

    def test_detection_on_serial_input_raises(self):
        file_path = (
            ECEPHY_DATA_PATH
            / "blackrock"
            / "version_3_0"
            / "events"
            / "serial_input_ascii_characters"
            / "serial_input_ascii_characters.nev"
        )
        configuration = {
            "line_0": {
                "event_source": "serial_input",
                "event_detection": {"lines": [0], "on_change": {"onset": "rising"}},
            }
        }

        expected_message = (
            "Event extraction entry 'line_0' requests unsupported operations ['event_detection'] for source "
            "'serial_input'. Supported operations: ['separation']."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path, event_extraction_configuration=configuration)

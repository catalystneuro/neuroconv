import re
from datetime import datetime, timezone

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
    expected_session_start_time = datetime(2000, 1, 1, 0, 0, tzinfo=timezone.utc)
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
    # The six input packets carry unsigned 16-bit words and insertion reason 1 on a 30 kHz clock.
    expected_tables = {
        "DigitalInputs": {
            "row_count": 6,
            "columns": ("timestamp", "unparsed_data", "insertion_reason"),
            "rows": {
                0: (4000 / 30_000, 59136, "data_lines_changed"),
                1: (13155 / 30_000, 35328, "data_lines_changed"),
                2: (22297 / 30_000, 48896, "data_lines_changed"),
                3: (31439 / 30_000, 33280, "data_lines_changed"),
                4: (40585 / 30_000, 48896, "data_lines_changed"),
            },
        },
    }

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

        # The words above 32767 must retain their unsigned 16-bit representation.
        expected_unparsed_data_dtype = np.uint16
        unparsed_data_dtype = nwbfile.events["DigitalInputs"]["unparsed_data"][:].dtype
        assert unparsed_data_dtype == expected_unparsed_data_dtype

        nwbfile.read_io.close()


class TestCommentsByDefault(EventsInterfaceTestMixin):
    """With no configuration, the comments become one table, one row per comment.

    A spec 2.3 file with digital input packets and four comments that count video frames. Each comment is one
    packet that stores a color and no start.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2018, 3, 30, 20, 11, 56, 770000, tzinfo=timezone.utc)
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
    # Video frame comments record a color but no start time. The packet timestamp is the time of entry.
    expected_tables = {
        "DigitalInputs": {
            "row_count": 14,
            "columns": ("timestamp", "unparsed_data", "insertion_reason"),
            "rows": {
                0: (15069 / 30_000, 65533, "data_lines_changed"),
                1: (15219 / 30_000, 65525, "data_lines_changed"),
                2: (30069 / 30_000, 65533, "data_lines_changed"),
                3: (30219 / 30_000, 65525, "data_lines_changed"),
                4: (45069 / 30_000, 65533, "data_lines_changed"),
            },
        },
        "Comments": {
            "row_count": 4,
            "columns": ("timestamp", "comment", "start_to_entry_duration", "color"),
            "rows": {
                0: (29099 / 30_000, "Frame:31", np.nan, "0x00FF00FF"),
                1: (59100 / 30_000, "Frame:61", np.nan, "0x00FF00FF"),
                2: (89098 / 30_000, "Frame:91", np.nan, "0x00FF00FF"),
                3: (119099 / 30_000, "Frame:121", np.nan, "0x00FF00FF"),
            },
        },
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


class TestCommentWithStartToEntryDurationAndNoColor(EventsInterfaceTestMixin):
    """A spec 2.3 comment with a recorded start is written at the start, with its start to entry duration and no color.

    In spec 2.3 the start is stored as a timestamp. A file with one comment typed in Central and no digital input
    packets.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2014, 1, 6, 13, 23, 5, 555000, tzinfo=timezone.utc)
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH / "blackrock" / "version_2_3" / "events" / "user_comments" / "user_comments.nev"
    )
    expected_temporal_alignment_keys = ("comments",)
    expected_event_sources = ("comments",)
    # The flag-1 packet at tick 776707 records the start at tick 708269 and has no color.
    expected_tables = {
        "Comments": {
            "row_count": 1,
            "columns": ("timestamp", "comment", "start_to_entry_duration", "color"),
            "rows": {
                0: (708269 / 30_000, "Comment2\x03\xda\x0b", (776707 - 708269) / 30_000, ""),
            },
        },
    }


class TestCommentInPTPTimes(EventsInterfaceTestMixin):
    """A spec 3.0 comment with PTP times is written at its start, with its start to entry duration and color.

    The comment is two packets, one with its color and one with the time since its start, and becomes one row. A file
    with PTP timestamps in nanoseconds, one comment and no digital input packets.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2026, 10, 28, 3, 58, 30, 917000, tzinfo=timezone.utc)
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
    # The packet timestamp is in nanoseconds. The flag-1 field gives the typing duration in microseconds.
    expected_tables = {
        "Comments": {
            "row_count": 1,
            "columns": ("timestamp", "comment", "start_to_entry_duration", "color"),
            "rows": {
                0: ((1793159903893195294 - 3531544 * 1000) / 1e9, "late comment", 3531544 / 1e6, "0x00000000"),
            },
        },
    }


class TestCommentAtFirstKeystrokeFromMeasuredTyping(EventsInterfaceTestMixin):
    """A comment typed in Central is written at its first keystroke, with the typing duration a script measured.

    A spec 3.0 file that counts ticks, where a script typed the comment "Latetriale" into Central and pressed Enter
    2.567 s after the first key. The file also holds the comment of the replayed recording, which is the first row.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2026, 12, 3, 21, 54, 40, 212000, tzinfo=timezone.utc)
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
    # The flag-1 field gives the typing duration in ticks. The replay copied a spec 2.3 start tick into this field.
    expected_tables = {
        "DigitalInputs": {
            "row_count": 177,
            "columns": ("timestamp", "unparsed_data", "insertion_reason"),
            "rows": {
                0: (63031 / 30_000, 65533, "data_lines_changed"),
                1: (63054 / 30_000, 65535, "data_lines_changed"),
                2: (68110 / 30_000, 65533, "data_lines_changed"),
                3: (68127 / 30_000, 65535, "data_lines_changed"),
                4: (68132 / 30_000, 65533, "data_lines_changed"),
            },
        },
        "Comments": {
            "row_count": 2,
            "columns": ("timestamp", "comment", "start_to_entry_duration", "color"),
            "rows": {
                0: ((355816 - 326100) / 30_000, "Comment", 326100 / 30_000, "0x00000000"),
                1: ((505702 - 77602) / 30_000, "Latetriale", 77602 / 30_000, "0x00000000"),
            },
        },
        "RecordingEvents": {
            "row_count": 2,
            "columns": ("timestamp", "reason"),
            "rows": {
                0: (129600000 / 30_000, "start"),
                1: (135528000 / 30_000, "stop"),
            },
        },
    }

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # The script measured the time from the first key to the press of Enter.
        expected_measured_duration = 2.567
        typed_comment_start_to_entry_duration = nwbfile.events["Comments"]["start_to_entry_duration"][1]
        assert np.isclose(typed_comment_start_to_entry_duration, expected_measured_duration, rtol=0, atol=0.05)

        nwbfile.read_io.close()


class TestEmptyCommentsFromFileWithoutComments(EventsInterfaceTestMixin):
    """An empty comments table is written when a configuration names the comments and the file recorded none.

    A spec 2.1 file of the reach-to-grasp task with eight digital input packets and no comments.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2010, 12, 10, 10, 50, 10, 156000, tzinfo=timezone.utc)
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH / "blackrock" / "blackrock_2_1" / "l101210-001.nev",
        event_extraction_configuration={
            "digital_inputs": {"event_source": "digital_inputs"},
            "comments": {"event_source": "comments"},
        },
    )
    expected_temporal_alignment_keys = ("digital_inputs", "comments")
    expected_event_sources = ("digital_inputs",)
    # The first five of the eight digital input packets, with their ticks on a 30 kHz clock and their words.
    expected_tables = {
        "DigitalInputs": {
            "row_count": 8,
            "columns": ("timestamp", "unparsed_data", "insertion_reason"),
            "rows": {
                0: (4047 / 30_000, 65280, "data_lines_changed"),
                1: (4155 / 30_000, 65296, "data_lines_changed"),
                2: (4814 / 30_000, 65280, "data_lines_changed"),
                3: (16264 / 30_000, 65344, "data_lines_changed"),
                4: (28306 / 30_000, 65349, "data_lines_changed"),
            },
        },
        # Empty tables are read back with their columns in alphabetical order.
        "Comments": {
            "row_count": 0,
            "columns": ("color", "comment", "start_to_entry_duration", "timestamp"),
            "rows": {},
        },
    }


class TestStrobeAndDataLinePacketsFromSplitCapture(EventsInterfaceTestMixin):
    """With the port captured in a split mode, the packets of the strobe and of the data lines share one table.

    A spec 3.0 file that Central recorded with the port in "8-bit strobe / 8-bit bit changes", where lines 0 to 7
    are captured when the strobe pin rises and lines 8 to 15 when one of them changes.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2026, 11, 17, 18, 43, 5, 96000, tzinfo=timezone.utc)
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
    # The last two strobes each share a tick with a data line change. Both packets must survive.
    expected_tables = {
        "DigitalInputs": {
            "row_count": 284,
            "columns": ("timestamp", "unparsed_data", "insertion_reason"),
            "rows": {
                0: (63031 / 30_000, 253, "strobe_pin_rose"),
                1: (63054 / 30_000, 255, "strobe_pin_rose"),
                2: (68110 / 30_000, 253, "strobe_pin_rose"),
                3: (68127 / 30_000, 255, "strobe_pin_rose"),
                4: (68132 / 30_000, 253, "strobe_pin_rose"),
                280: (629495 / 30_000, 48896, "data_lines_changed"),
                281: (629495 / 30_000, 255, "strobe_pin_rose"),
                282: (630728 / 30_000, 65280, "data_lines_changed"),
                283: (630728 / 30_000, 255, "strobe_pin_rose"),
            },
        },
        "Comments": {
            "row_count": 2,
            "columns": ("timestamp", "comment", "start_to_entry_duration", "color"),
            "rows": {
                0: ((355816 - 326100) / 30_000, "Comment", 326100 / 30_000, "0x00000000"),
                1: ((776707 - 708269) / 30_000, "Comment2\x03\xda\x0b", 708269 / 30_000, "0x00000000"),
            },
        },
        "RecordingEvents": {
            "row_count": 2,
            "columns": ("timestamp", "reason"),
            "rows": {
                0: (156078000 / 30_000, "start"),
                1: (163800000 / 30_000, "stop"),
            },
        },
    }


class TestTaskEventsFromBitChangesCapture(EventsInterfaceTestMixin):
    """With the port captured on bit changes, the codes of a task and one of its states become event types.

    A spec 2.1 file of the reach-to-grasp task. Lines 8 to 15 stay high and lines 0 to 7 carry the code of the
    task, which marks a trial start by raising only line 4.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2010, 12, 10, 10, 50, 10, 156000, tzinfo=timezone.utc)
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
    # The first packet at tick 4047 sets the baseline. The code is the low byte of each subsequent word.
    expected_tables = {
        "TaskCodes": {
            "row_count": 7,
            "columns": ("timestamp", "lines_code"),
            "rows": {
                0: (4155 / 30_000, 16),
                1: (4814 / 30_000, 0),
                2: (16264 / 30_000, 64),
                3: (28306 / 30_000, 69),
                4: (37442 / 30_000, 64),
            },
        },
        "TrialStart": {
            "row_count": 1,
            "columns": ("timestamp", "lines_code", "duration"),
            "rows": {
                0: (4155 / 30_000, 16, 4814 / 30_000 - 4155 / 30_000),
            },
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        event_types = metadata["Events"]["blackrock_events"]["event_types"]

        expected_task_codes_column_names = ["lines_code"]
        task_codes_column_names = list(event_types["task_codes"]["columns"])
        assert task_codes_column_names == expected_task_codes_column_names

        expected_trial_start_column_names = ["lines_code"]
        trial_start_column_names = list(event_types["trial_start"]["columns"])
        assert trial_start_column_names == expected_trial_start_column_names

        # The description of the column a detection adds names the bit each configured line supplies. It is checked
        # here and, with the lines out of order, in TestCodeFromLinesOutOfOrder. Those of the two fields of a packet
        # are checked in TestDigitalInputPacketsByDefault.
        expected_lines_code_column = {
            "column_name": "lines_code",
            "description": (
                "The code the selected lines of the digital input port formed at the event. Line 0 supplies bit 0, "
                "line 1 supplies bit 1, line 2 supplies bit 2, line 3 supplies bit 3, line 4 supplies bit 4, "
                "line 5 supplies bit 5, line 6 supplies bit 6, line 7 supplies bit 7."
            ),
        }
        lines_code_column = event_types["trial_start"]["columns"]["lines_code"]
        assert lines_code_column == expected_lines_code_column


class TestCodeFromLinesOutOfOrder(EventsInterfaceTestMixin):
    """With the lines listed out of order, the description of the code says which line supplies each bit.

    The same spec 2.1 file of the reach-to-grasp task. Line 4 rises and falls and then line 6 rises, so with line 6
    listed first the codes are 2, 0 and 1.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2010, 12, 10, 10, 50, 10, 156000, tzinfo=timezone.utc)
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH / "blackrock" / "blackrock_2_1" / "l101210-001.nev",
        digital_inputs_capture_mode="16-bit on bit changes",
        event_extraction_configuration={
            "task_codes": {
                "event_source": "digital_inputs",
                "event_detection": {"lines": [6, 4, 7], "on_code_change": {}},
            },
        },
    )
    expected_temporal_alignment_keys = ("task_codes",)
    expected_event_sources = ("digital_inputs",)
    # The first packet at tick 4047 sets the baseline. Line 4 is bit 1 of the code and line 6 is bit 0.
    expected_tables = {
        "TaskCodes": {
            "row_count": 3,
            "columns": ("timestamp", "lines_code"),
            "rows": {
                0: (4155 / 30_000, 2),
                1: (4814 / 30_000, 0),
                2: (16264 / 30_000, 1),
            },
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        event_types = metadata["Events"]["blackrock_events"]["event_types"]

        expected_lines_code_column = {
            "column_name": "lines_code",
            "description": (
                "The code the selected lines of the digital input port formed at the event. Line 6 supplies bit 0, "
                "line 4 supplies bit 1, line 7 supplies bit 2."
            ),
        }
        lines_code_column = event_types["task_codes"]["columns"]["lines_code"]
        assert lines_code_column == expected_lines_code_column


class TestLineRisesFromRisingEdgeCapture(EventsInterfaceTestMixin):
    """With the port captured on rising edges, the rises of one line become an event type.

    A spec 3.0 file that Central recorded with the port in "16-bit on rising edge", where a packet holds the
    lines that rose and not the state of the port.
    """

    data_interface_cls = BlackrockEventsInterface
    # The time origin in the basic header of the file, 2026-11-17 18:39:17 and 957 milliseconds, which is in
    # UTC from spec 2.3 on.
    expected_session_start_time = datetime(2026, 11, 17, 18, 39, 17, 957000, tzinfo=timezone.utc)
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
    # Only three of the 95 digital input packets have bit 8 set.
    expected_tables = {
        "Line8": {
            "row_count": 3,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {
                0: (208224 / 30_000, 8, "rising"),
                1: (208281 / 30_000, 8, "rising"),
                2: (209071 / 30_000, 8, "rising"),
            },
        },
    }

    def check_extracted_metadata(self, metadata: dict):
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


class TestLinesPatternFromBitChangesCapture(EventsInterfaceTestMixin):
    """With the port captured on bit changes, each packet also carries the state of the 16 lines as text.

    A spec 3.0 file that Central recorded with the port in "16-bit on bit changes", where a packet holds the state
    of the port right after one or more of its lines changed.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2026, 11, 17, 18, 37, 47, 727000, tzinfo=timezone.utc)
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
    # The first word has line 1 low. The penultimate word has line 14 low.
    expected_tables = {
        "DigitalInputs": {
            "row_count": 190,
            "columns": ("timestamp", "unparsed_data", "insertion_reason", "lines_pattern"),
            "rows": {
                0: (63031 / 30_000, 65533, "data_lines_changed", "1111111111111101"),
                1: (63054 / 30_000, 65535, "data_lines_changed", "1111111111111111"),
                2: (68110 / 30_000, 65533, "data_lines_changed", "1111111111111101"),
                3: (68127 / 30_000, 65535, "data_lines_changed", "1111111111111111"),
                4: (68132 / 30_000, 65533, "data_lines_changed", "1111111111111101"),
                188: (629495 / 30_000, 49151, "data_lines_changed", "1011111111111111"),
            },
        },
        "Comments": {
            "row_count": 1,
            "columns": ("timestamp", "comment", "start_to_entry_duration", "color"),
            "rows": {
                0: ((355816 - 326100) / 30_000, "Comment", 326100 / 30_000, "0x00000000"),
            },
        },
        "RecordingEvents": {
            "row_count": 2,
            "columns": ("timestamp", "reason"),
            "rows": {
                0: (87225000 / 30_000, "start"),
                1: (94293000 / 30_000, "stop"),
            },
        },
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


class TestNoLinesPatternFromRisingEdgeCapture(EventsInterfaceTestMixin):
    """With the port captured on rising edges, the packets carry no lines_pattern.

    A spec 3.0 file that Central recorded with the port in "16-bit on rising edge", where a packet holds the lines
    that rose and not the state of the port, so its value read as the state of the 16 lines would be wrong.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2026, 11, 17, 18, 39, 17, 957000, tzinfo=timezone.utc)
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
    # Each packet records the lines that rose, so the full state of the port is unknown.
    expected_tables = {
        "DigitalInputs": {
            "row_count": 95,
            "columns": ("timestamp", "unparsed_data", "insertion_reason"),
            "rows": {
                0: (63054 / 30_000, 2, "data_lines_changed"),
                1: (68127 / 30_000, 2, "data_lines_changed"),
                2: (68135 / 30_000, 2, "data_lines_changed"),
                3: (68165 / 30_000, 2, "data_lines_changed"),
                4: (68214 / 30_000, 2, "data_lines_changed"),
            },
        },
        "Comments": {
            "row_count": 2,
            "columns": ("timestamp", "comment", "start_to_entry_duration", "color"),
            "rows": {
                0: ((355816 - 326100) / 30_000, "Comment", 326100 / 30_000, "0x00000000"),
                1: ((776707 - 708269) / 30_000, "Comment2\x03\xda\x0b", 708269 / 30_000, "0x00000000"),
            },
        },
        "RecordingEvents": {
            "row_count": 2,
            "columns": ("timestamp", "reason"),
            "rows": {
                0: (113655000 / 30_000, "start"),
                1: (121371000 / 30_000, "stop"),
            },
        },
    }


class TestSerialInputBytesWithDigitalInputPackets(EventsInterfaceTestMixin):
    """With no configuration, the bytes received at the serial input become their own table, one row per byte.

    A spec 3.0 file where the six bytes of "SERIAL" were injected at the serial input, beside the packets of the
    digital input port. The serial packets (identifier 0 with bit 7 of the insertion reason) are not in the digital
    input table.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2026, 11, 18, 2, 58, 9, 631000, tzinfo=timezone.utc)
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
    # The file has 178 packets of identifier 0, 172 of them of the digital input port.
    # The six serial packets have insertion reason 129 and spell SERIAL.
    expected_tables = {
        "DigitalInputs": {
            "row_count": 172,
            "columns": ("timestamp", "unparsed_data", "insertion_reason"),
            "rows": {
                0: (63031 / 30_000, 65533, "data_lines_changed"),
                1: (63054 / 30_000, 65535, "data_lines_changed"),
                2: (68110 / 30_000, 65533, "data_lines_changed"),
                3: (68127 / 30_000, 65535, "data_lines_changed"),
                4: (68132 / 30_000, 65533, "data_lines_changed"),
            },
        },
        "SerialInput": {
            "row_count": 6,
            "columns": ("timestamp", "received_byte"),
            "rows": {
                0: (172418 / 30_000, 83),
                1: (205984 / 30_000, 69),
                2: (237722 / 30_000, 82),
                3: (269452 / 30_000, 73),
                4: (301214 / 30_000, 65),
                5: (332984 / 30_000, 76),
            },
        },
        "Comments": {
            "row_count": 1,
            "columns": ("timestamp", "comment", "start_to_entry_duration", "color"),
            "rows": {
                0: ((355816 - 326100) / 30_000, "Comment", 326100 / 30_000, "0x00000000"),
            },
        },
        "RecordingEvents": {
            "row_count": 2,
            "columns": ("timestamp", "reason"),
            "rows": {
                0: (24366000 / 30_000, "start"),
                1: (29514000 / 30_000, "stop"),
            },
        },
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
        expected_labels = ["data_lines_changed", "strobe_pin_rose"]
        labels = list(insertion_reason["column_categories"]["labels"])
        assert labels == expected_labels


class TestSerialInputBytesOfZeroHighBitAndRepeats(EventsInterfaceTestMixin):
    """A byte of 0, a byte with the high bit set and a repeated byte are each one row of the serial input table.

    A spec 3.0 file where the bytes 00 01 7f 80 ff 41 41 were injected at the serial input, beside the packets of
    the digital input port.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2026, 11, 18, 2, 58, 53, 882000, tzinfo=timezone.utc)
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
    # The file has 181 packets of identifier 0, 174 of them of the digital input port.
    # The serial packets include zero, bytes above 127 and two separate copies of byte 65.
    expected_tables = {
        "DigitalInputs": {
            "row_count": 174,
            "columns": ("timestamp", "unparsed_data", "insertion_reason"),
            "rows": {
                0: (63031 / 30_000, 65533, "data_lines_changed"),
                1: (63054 / 30_000, 65535, "data_lines_changed"),
                2: (68110 / 30_000, 65533, "data_lines_changed"),
                3: (68127 / 30_000, 65535, "data_lines_changed"),
                4: (68132 / 30_000, 65533, "data_lines_changed"),
            },
        },
        "SerialInput": {
            "row_count": 7,
            "columns": ("timestamp", "received_byte"),
            "rows": {
                0: (160214 / 30_000, 0),
                1: (193929 / 30_000, 1),
                2: (225641 / 30_000, 127),
                3: (257560 / 30_000, 128),
                4: (289296 / 30_000, 255),
                5: (320957 / 30_000, 65),
                6: (352707 / 30_000, 65),
            },
        },
        "Comments": {
            "row_count": 1,
            "columns": ("timestamp", "comment", "start_to_entry_duration", "color"),
            "rows": {
                0: ((355816 - 326100) / 30_000, "Comment", 326100 / 30_000, "0x00000000"),
            },
        },
        "RecordingEvents": {
            "row_count": 2,
            "columns": ("timestamp", "reason"),
            "rows": {
                0: (33159000 / 30_000, "start"),
                1: (38715000 / 30_000, "stop"),
            },
        },
    }


class TestSerialInputByteSelectedByValue(EventsInterfaceTestMixin):
    """Selecting the byte 65 of the serial input with ``event_selection`` writes one event type with its two events."""

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2026, 11, 18, 2, 58, 53, 882000, tzinfo=timezone.utc)
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "serial_input_zero_high_bit_and_repeated_bytes"
        / "serial_input_zero_high_bit_and_repeated_bytes.nev",
        event_extraction_configuration={
            "byte_65": {
                "event_source": "serial_input",
                "event_selection": {"received_byte": [65]},
            }
        },
    )
    expected_temporal_alignment_keys = ("byte_65",)
    expected_event_sources = ("digital_inputs", "serial_input", "comments", "recording_events")
    # The sixth and seventh serial packets both carry byte 65.
    expected_tables = {
        "Byte65": {
            "row_count": 2,
            "columns": ("timestamp", "received_byte"),
            "rows": {
                0: (320957 / 30_000, 65),
                1: (352707 / 30_000, 65),
            },
        },
    }


class TestRecordingEventsByDefault(EventsInterfaceTestMixin):
    """With no configuration, the recording events become one table, one row per packet.

    A spec 3.0 file with PTP timestamps in nanoseconds, where a recording was started, paused, resumed and stopped.
    The file also holds a comment and a button trigger, which is not read, and no digital input packets.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2026, 10, 28, 3, 58, 30, 927000, tzinfo=timezone.utc)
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
    # The four recording packets use nanosecond timestamps and reason codes 0, 2, 3 and 1.
    expected_tables = {
        "Comments": {
            "row_count": 1,
            "columns": ("timestamp", "comment", "start_to_entry_duration", "color"),
            "rows": {
                0: (1793159900.3616514, "late comment", 3.3322, "0x00000000"),
            },
        },
        "RecordingEvents": {
            "row_count": 4,
            "columns": ("timestamp", "reason"),
            "rows": {
                0: (1793159866930678947 / 1e9, "start"),
                1: (1793159872500679855 / 1e9, "pause"),
                2: (1793159876120680504 / 1e9, "resume"),
                3: (1793159907350685468 / 1e9, "stop"),
            },
        },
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


class TestRecordingEventsInTicks(EventsInterfaceTestMixin):
    """The recording events of a file that counts ticks are written at their stored timestamps.

    A spec 3.0 file from Blackrock with a start and a stop, and with the timestamps in ticks at 30 kHz. The file also
    holds spike packets besides them.
    """

    data_interface_cls = BlackrockEventsInterface
    expected_session_start_time = datetime(2022, 10, 1, 4, 3, 59, 441000, tzinfo=timezone.utc)
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH / "blackrock" / "blackrock_3_0" / "file_spec_3_0.nev",
    )
    expected_temporal_alignment_keys = ("recording_events",)
    expected_event_sources = ("recording_events",)
    # The two recording packets use a 30 kHz clock and reason codes 0 and 1.
    expected_tables = {
        "RecordingEvents": {
            "row_count": 2,
            "columns": ("timestamp", "reason"),
            "rows": {
                0: (26810700 / 30_000, "start"),
                1: (27111000 / 30_000, "stop"),
            },
        },
    }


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

    def test_event_detection_on_serial_input_raises(self):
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

        # The bits of a serial byte are not wired lines, so the serial input supports only `event_selection`.
        expected_message = (
            "Event extraction entry 'line_0' requests unsupported operations ['event_detection'] for source "
            "'serial_input'. Supported operations: ['event_selection']."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path, event_extraction_configuration=configuration)

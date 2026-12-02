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


class BlackrockEventsInterfaceMixin(EventsInterfaceTestMixin):
    """Sets the interface class; each subclass sets ``interface_kwargs``."""

    data_interface_cls = BlackrockEventsInterface


class TestDigitalInput16BitWords(BlackrockEventsInterfaceMixin):
    """A spec 2.2 file whose digital packets use the high bits of the 16-bit port."""

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_2_2"
        / "events"
        / "digital_input_16_bit_words"
        / "digital_input_16_bit_words.nev"
    )
    expected_temporal_alignment_keys = ("digital_input",)
    expected_event_sources = ("digital_input",)

    def check_extracted_metadata(self, metadata: dict):
        expected_columns = {
            "digital_input": {
                "column_name": "digital_input",
                "description": "The native digital input value stored in this packet. Its interpretation depends on capture mode.",
            },
            "packet_insertion_reason": {
                "column_name": "packet_insertion_reason",
                "description": (
                    "Why the packet was written, as the bit flags of the Blackrock file specification. Bit 0 is a "
                    "change on the digital input port; the other bits changed meaning between spec 2.x and spec 3.0."
                ),
            },
        }
        expected_metadata = {
            "blackrock_events": {
                "event_types": {"digital_input": {"event_name": "digital_input", "columns": expected_columns}},
            },
        }
        assert metadata["Events"] == expected_metadata

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        expected_columns = ("timestamp", "digital_input", "packet_insertion_reason")
        # The six digital input packets (identifier 0) of the file. Each timestamp is the packet's timestamp in
        # samples over the 30 kHz that the file header gives. The value is the 16-bit word of the port, and the
        # insertion reason is the first byte of the packet body, 1 each time.
        expected_timestamps = np.array([4000, 13155, 22297, 31439, 40585, 49741]) / 30_000
        expected_values = [59136, 35328, 48896, 33280, 48896, 55808]
        expected_value_dtype = np.uint16
        expected_packet_insertion_reasons = [1, 1, 1, 1, 1, 1]
        digital_input = nwbfile.events["DigitalInput"]
        timestamps = digital_input["timestamp"][:]
        values = list(digital_input["digital_input"][:])
        value_dtype = digital_input["digital_input"][:].dtype
        packet_insertion_reasons = list(digital_input["packet_insertion_reason"][:])
        assert digital_input.colnames == expected_columns
        assert np.allclose(timestamps, expected_timestamps)
        assert values == expected_values
        assert value_dtype == expected_value_dtype
        assert packet_insertion_reasons == expected_packet_insertion_reasons

    def test_separation_by_word(self):
        expected_source_ids = ["word_48896", "word_1"]
        # The digital input packets of the file with the word 48896 are at 22297 and 40585 samples, over 30 kHz.
        # No packet has the word 1.
        expected_times_of_word_48896 = np.array([22297, 40585]) / 30_000
        expected_number_of_events_of_word_1 = 0
        interface = BlackrockEventsInterface(
            **self.interface_kwargs,
            event_extraction_configuration={
                "word": {
                    "source": "digital_input",
                    "separation": {"by_payload_fields": ["digital_input"], "select": [48896, 1]},
                },
            },
        )

        source_ids = interface.get_event_type_source_ids()
        times_of_word_48896 = interface.get_event_times("word_48896")
        number_of_events_of_word_1 = interface.get_event_times("word_1").size
        assert source_ids == expected_source_ids
        assert np.allclose(times_of_word_48896, expected_times_of_word_48896)
        assert number_of_events_of_word_1 == expected_number_of_events_of_word_1

    def test_rising_edge_capture(self):
        # In rising edge capture a packet holds the lines that rose, so each packet holding line 8 is one rise.
        # The packets of the file whose word has bit 8 set are the first, third and fifth, at 4000, 22297 and
        # 40585 samples, over 30 kHz.
        expected_rise_times = np.array([4000, 22297, 40585]) / 30_000
        interface = BlackrockEventsInterface(
            **self.interface_kwargs,
            digital_input_capture_mode="16-bit on rising edge",
            event_extraction_configuration={
                "line_8": {"source": "digital_input", "detection": {"lines": [8], "on_change": {"onset": "rising"}}},
            },
        )

        rise_times = interface.get_event_times("line_8")
        assert np.allclose(rise_times, expected_rise_times)


class TestFrameCounterComments(BlackrockEventsInterfaceMixin):
    """A spec 2.3 file with digital packets and comments that count video frames."""

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_2_3"
        / "events"
        / "frame_counter_comments"
        / "frame_counter_comments.nev"
    )
    expected_temporal_alignment_keys = ("digital_input", "comments")
    expected_event_sources = ("digital_input", "comments")

    def check_extracted_metadata(self, metadata: dict):
        # The time origin in the basic header of the file, 2018-03-30 20:11:56 and 770 milliseconds, in UTC.
        expected_session_start_time = "2018-03-30T20:11:56.770000+00:00"
        assert metadata["NWBFile"]["session_start_time"] == expected_session_start_time

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        expected_table_names = ["Comments", "DigitalInput"]
        # The digital input packets (identifier 0) of the file, 14 in all.
        expected_number_of_digital_input_packets = 14
        # The four comment packets (identifier 0xFFFF) of the file: the timestamp in samples over the 30 kHz of the
        # header, the text, the character set byte, the flag byte and the 32-bit data field.
        expected_timestamps = np.array([29099, 59100, 89098, 119099]) / 30_000
        expected_texts = ["Frame:31", "Frame:61", "Frame:91", "Frame:121"]
        expected_character_sets = [0, 0, 0, 0]
        expected_flags = [0, 0, 0, 0]
        # These comments carry a colour instead of a start time.
        expected_comment_data = [0xFF00FF, 0xFF00FF, 0xFF00FF, 0xFF00FF]
        table_names = sorted(nwbfile.events)
        comments = nwbfile.events["Comments"]
        timestamps = comments["timestamp"][:]
        texts = list(comments["text"][:])
        character_sets = list(comments["character_set"][:])
        flags = list(comments["flag"][:])
        comment_data = list(comments["comment_data"][:])
        assert table_names == expected_table_names
        assert len(nwbfile.events["DigitalInput"]) == expected_number_of_digital_input_packets
        assert np.allclose(timestamps, expected_timestamps)
        assert texts == expected_texts
        assert character_sets == expected_character_sets
        assert flags == expected_flags
        assert comment_data == expected_comment_data


class TestLogEvent(BlackrockEventsInterfaceMixin):
    """A spec 2.3 file with a log packet and a data loss comment that records when it was started."""

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH / "blackrock" / "version_2_3" / "events" / "log_event" / "log_event.nev"
    )
    expected_temporal_alignment_keys = ("comments", "log_events")
    expected_event_sources = ("comments", "log_events")

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # The one log packet (identifier 0xFFFB) of the file: the timestamp in samples over the 30 kHz of the header,
        # the mode, the application name and the text.
        expected_log_timestamps = [15933 / 30_000]
        expected_log_modes = [1]
        expected_log_applications = ["NSP"]
        expected_log_texts = ["-19 interrupts missed."]
        # The one comment packet (identifier 0xFFFF) of the file: the text, the timestamp in samples over 30 kHz,
        # the flag byte and the 32-bit data field.
        expected_comment_texts = ["Data Loss. Information Possibly Lost On The NSP!"]
        expected_comment_timestamps = [17088 / 30_000]
        expected_comment_flags = [1]
        # On the 30 kHz clock the file records the comment's start as a timestamp of its own, 16781.
        expected_comment_data = [16781]

        log_events = nwbfile.events["LogEvents"]
        log_timestamps = log_events["timestamp"][:]
        log_modes = list(log_events["mode"][:])
        log_applications = list(log_events["application"][:])
        log_texts = list(log_events["text"][:])
        comments = nwbfile.events["Comments"]
        comment_texts = list(comments["text"][:])
        comment_timestamps = comments["timestamp"][:]
        comment_flags = list(comments["flag"][:])
        comment_data = list(comments["comment_data"][:])
        assert np.allclose(log_timestamps, expected_log_timestamps)
        assert log_modes == expected_log_modes
        assert log_applications == expected_log_applications
        assert log_texts == expected_log_texts
        assert comment_texts == expected_comment_texts
        assert np.allclose(comment_timestamps, expected_comment_timestamps)
        assert comment_flags == expected_comment_flags
        assert comment_data == expected_comment_data


class TestVideoSync(BlackrockEventsInterfaceMixin):
    """A spec 2.3 file with video sync packets from NeuroMotive."""

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_2_3"
        / "events"
        / "video_sync_and_tracking"
        / "video_sync_and_tracking.nev"
    )
    expected_temporal_alignment_keys = ("video_sync",)
    expected_event_sources = ("video_sync",)

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        expected_columns = ("timestamp", "file_number", "frame_number", "elapsed_milliseconds", "source_id")
        # The video sync packets (identifier 0xFFFE) of the file, 77 in all. For the first three, the timestamp in
        # samples over the 30 kHz of the header, the frame number and the elapsed time field in milliseconds.
        expected_number_of_packets = 77
        expected_first_timestamps = np.array([113, 14900, 15499]) / 30_000
        expected_first_frame_numbers = [61410, 0, 1]
        expected_first_elapsed_milliseconds = [2131417, 481, 501]

        video_sync = nwbfile.events["VideoSync"]
        first_timestamps = video_sync["timestamp"][:3]
        first_frame_numbers = list(video_sync["frame_number"][:3])
        first_elapsed_milliseconds = list(video_sync["elapsed_milliseconds"][:3])
        assert len(video_sync) == expected_number_of_packets
        assert video_sync.colnames == expected_columns
        assert np.allclose(first_timestamps, expected_first_timestamps)
        assert first_frame_numbers == expected_first_frame_numbers
        assert first_elapsed_milliseconds == expected_first_elapsed_milliseconds


class TestRecordingEventsAndButtonTrigger(BlackrockEventsInterfaceMixin):
    """A spec 3.0 file with PTP timestamps, paused and resumed, with a button press and a comment."""

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "recording_events_and_button_trigger"
        / "recording_events_and_button_trigger.nev"
    )
    expected_temporal_alignment_keys = ("comments", "recording_events", "button_triggers")
    expected_event_sources = ("comments", "recording_events", "button_triggers")

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # PTP timestamps count nanoseconds. The four recording event packets (identifier 0xFFF9) of the file, in
        # file order: the timestamp and the reason field, which is 0, 2, 3 and 1 for start, pause, resume and stop.
        expected_recording_timestamps = (
            np.array([1793159866930678947, 1793159872500679855, 1793159876120680504, 1793159907350685468]) / 1e9
        )
        expected_recording_reasons = ["start", "pause", "resume", "stop"]
        # The one button trigger packet (identifier 0xFFFC) of the file: the timestamp and the trigger type field.
        expected_button_timestamps = [1793159880210114401 / 1e9]
        expected_trigger_types = [1]
        # The two comment packets (identifier 0xFFFF) of the file, with the same timestamp: the text, the flag byte
        # and the 32-bit data field. The comment is written twice. With flag 1 on the PTP clock, the data field is
        # the microseconds from the start of the comment back to the packet, 3332200 here.
        expected_comment_texts = ["late comment", "late comment"]
        expected_comment_flags = [0, 1]
        expected_comment_data = [0, 3332200]

        recording_events = nwbfile.events["RecordingEvents"]
        recording_timestamps = recording_events["timestamp"][:]
        recording_reasons = list(recording_events["reason"][:])
        button_triggers = nwbfile.events["ButtonTriggers"]
        button_timestamps = button_triggers["timestamp"][:]
        trigger_types = list(button_triggers["trigger_type"][:])
        comments = nwbfile.events["Comments"]
        comment_texts = list(comments["text"][:])
        comment_flags = list(comments["flag"][:])
        comment_data = list(comments["comment_data"][:])
        assert np.allclose(recording_timestamps, expected_recording_timestamps)
        assert recording_reasons == expected_recording_reasons
        assert np.allclose(button_timestamps, expected_button_timestamps)
        assert trigger_types == expected_trigger_types
        assert comment_texts == expected_comment_texts
        assert comment_flags == expected_comment_flags
        assert comment_data == expected_comment_data


class TestDigitalInputDetectedOnBitChanges(BlackrockEventsInterfaceMixin):
    """A spec 2.1 file of the reach-to-grasp task, whose port was captured on bit changes.

    Lines 8 to 15 stay high. Among lines 0 to 7, the task marks a trial start by raising only line 4.
    """

    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH / "blackrock" / "blackrock_2_1" / "l101210-001.nev",
        digital_input_capture_mode="16-bit on bit changes",
        event_extraction_configuration={
            "trial_start": {
                "source": "digital_input",
                "detection": {
                    "lines": list(range(8)),
                    "on_pattern": {"patterns": [[4]], "onset": "entering", "end": "leaving"},
                },
            },
            "code": {
                "source": "digital_input",
                "detection": {"lines": list(range(8)), "on_code_change": {}},
                "separation": {"by_payload_fields": ["event_code"], "select": [64, 99]},
            },
        },
    )
    expected_temporal_alignment_keys = ("trial_start", "code_64", "code_99")
    expected_event_sources = ("digital_input",)

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # The port goes 65280, 65296, 65280: line 4 rises on the second packet and falls on the third. Those are
        # the second and third digital input packets (identifier 0) of the file, at 4155 and 4814 samples over 30 kHz.
        # Lines 0 to 7 hold 16 in the word 65296, which is the event code.
        expected_trial_start_timestamps = [4155 / 30_000]
        expected_trial_start_durations = [(4814 - 4155) / 30_000]
        expected_trial_start_event_codes = [16]
        expected_trial_start_digital_input_at_onset = [65296]
        expected_trial_start_digital_input_at_end = [65280]
        # Lines 0 to 7 form 64 at the fourth and sixth packets, and never 99. Those packets are at 16264 and 37442
        # samples over 30 kHz, and both hold the word 65344.
        expected_code_64_timestamps = np.array([16264, 37442]) / 30_000
        expected_code_64_digital_input = [65344, 65344]
        expected_number_of_code_99_events = 0

        trial_start = nwbfile.events["TrialStart"]
        trial_start_timestamps = trial_start["timestamp"][:]
        trial_start_durations = trial_start["duration"][:]
        trial_start_event_codes = list(trial_start["event_code"][:])
        trial_start_digital_input_at_onset = list(trial_start["digital_input_at_onset"][:])
        trial_start_digital_input_at_end = list(trial_start["digital_input_at_end"][:])
        code_64_timestamps = nwbfile.events["Code64"]["timestamp"][:]
        code_64_digital_input = list(nwbfile.events["Code64"]["digital_input"][:])
        assert np.allclose(trial_start_timestamps, expected_trial_start_timestamps)
        assert np.allclose(trial_start_durations, expected_trial_start_durations)
        assert trial_start_event_codes == expected_trial_start_event_codes
        assert trial_start_digital_input_at_onset == expected_trial_start_digital_input_at_onset
        assert trial_start_digital_input_at_end == expected_trial_start_digital_input_at_end
        assert np.allclose(code_64_timestamps, expected_code_64_timestamps)
        assert code_64_digital_input == expected_code_64_digital_input
        assert len(nwbfile.events["Code99"]) == expected_number_of_code_99_events


class TestBlackrockEventsInterfaceEdgeCases:
    """Files the interface refuses, each read without running a conversion."""

    def test_detection_without_capture_mode_raises(self):
        file_path = ECEPHY_DATA_PATH / "blackrock" / "blackrock_2_1" / "l101210-001.nev"
        configuration = {"line_0": {"source": "digital_input", "detection": {"on_change": {"onset": "rising"}}}}

        expected_message = (
            "Event extraction entry 'line_0' detects events on the lines of the digital input port, which needs "
            "'digital_input_capture_mode'. The event file does not record how Central captured the port."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path, event_extraction_configuration=configuration)

    def test_file_with_no_event_packets_raises(self):
        file_path = (
            ECEPHY_DATA_PATH / "blackrock" / "version_2_3" / "events" / "header_only_nev" / "header_only_nev.nev"
        )

        expected_message = "'header_only_nev.nev' holds no event packets."
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path)

    def test_spec_20_file_with_only_spikes_raises(self):
        # Spec 2.0 has the spec 2.1 layout. This file holds spike packets only.
        file_path = (
            ECEPHY_DATA_PATH / "blackrock" / "version_2_0" / "spikes" / "packet_bytes_110" / "packet_bytes_110.nev"
        )

        expected_message = "'packet_bytes_110.nev' holds no event packets."
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path)

    def test_file_shorter_than_basic_header_raises(self, tmp_path):
        file_path = tmp_path / "short.nev"
        file_path.write_bytes(b"NEURALEV" + b"\x00" * 20)

        expected_message = (
            "'short.nev' is 28 bytes long, shorter than the 336-byte basic header of a Blackrock event file."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path)

    def test_unknown_file_identifier_raises(self, tmp_path):
        file_path = tmp_path / "not_blackrock.nev"
        file_path.write_bytes(b"NOTANEV!" + b"\x00" * 400)

        expected_message = "'not_blackrock.nev' does not start with a Blackrock event file identifier."
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path)

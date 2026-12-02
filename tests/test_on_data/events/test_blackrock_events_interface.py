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


class TestDigitalInput16BitWords(EventsInterfaceTestMixin):
    """A spec 2.2 file whose digital packets use the high bits of the 16-bit port."""

    data_interface_cls = BlackrockEventsInterface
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


class TestSeparationByWord(EventsInterfaceTestMixin):
    """The spec 2.2 file of ``TestDigitalInput16BitWords``, with one event type per requested word."""

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_2_2"
        / "events"
        / "digital_input_16_bit_words"
        / "digital_input_16_bit_words.nev",
        event_extraction_configuration={
            "word": {
                "source": "digital_input",
                "separation": {"by_payload_fields": ["digital_input"], "select": [48896, 1]},
            },
        },
    )
    expected_temporal_alignment_keys = ("word_48896", "word_1")
    expected_event_sources = ("digital_input",)

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # The digital input packets of the file with the word 48896 are at 22297 and 40585 samples, over 30 kHz.
        # No packet has the word 1.
        expected_times_of_word_48896 = np.array([22297, 40585]) / 30_000
        expected_number_of_events_of_word_1 = 0

        times_of_word_48896 = nwbfile.events["Word48896"]["timestamp"][:]
        number_of_events_of_word_1 = len(nwbfile.events["Word1"])
        assert np.allclose(times_of_word_48896, expected_times_of_word_48896)
        assert number_of_events_of_word_1 == expected_number_of_events_of_word_1


class TestRisingEdgeCapture(EventsInterfaceTestMixin):
    """A spec 3.0 file that Central recorded with the port in "16-bit on rising edge"."""

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "digital_input_16_bit_on_rising_edge"
        / "digital_input_16_bit_on_rising_edge.nev",
        digital_input_capture_mode="16-bit on rising edge",
        event_extraction_configuration={
            "line_8": {"source": "digital_input", "detection": {"lines": [8], "on_change": {"onset": "rising"}}},
        },
    )
    expected_temporal_alignment_keys = ("line_8",)
    expected_event_sources = ("digital_input",)

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # In rising edge capture a packet holds the lines that rose, so each packet holding line 8 is one rise.
        # The digital input packets (identifier 0) of the file whose word has bit 8 set are three, at 208224,
        # 208281 and 209071 samples over the 30 kHz of the header. Each holds the word 256, which is line 8 alone.
        expected_rise_times = np.array([208224, 208281, 209071]) / 30_000
        expected_digital_input = [256, 256, 256]

        line_8 = nwbfile.events["Line8"]
        rise_times = line_8["timestamp"][:]
        digital_input = list(line_8["digital_input"][:])
        assert np.allclose(rise_times, expected_rise_times)
        assert digital_input == expected_digital_input


class TestDigitalInputBesideComments(EventsInterfaceTestMixin):
    """A spec 2.3 file with digital packets and comments. Only the digital input port is read."""

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_2_3"
        / "events"
        / "frame_counter_comments"
        / "frame_counter_comments.nev"
    )
    expected_temporal_alignment_keys = ("digital_input",)
    expected_event_sources = ("digital_input",)

    def check_extracted_metadata(self, metadata: dict):
        # The time origin in the basic header of the file, 2018-03-30 20:11:56 and 770 milliseconds, in UTC.
        expected_session_start_time = "2018-03-30T20:11:56.770000+00:00"
        assert metadata["NWBFile"]["session_start_time"] == expected_session_start_time

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # The file also holds four comment packets (identifier 0xFFFF), which get no table.
        expected_table_names = ["DigitalInput"]
        # The digital input packets (identifier 0) of the file, 14 in all.
        expected_number_of_digital_input_packets = 14

        table_names = sorted(nwbfile.events)
        number_of_digital_input_packets = len(nwbfile.events["DigitalInput"])
        assert table_names == expected_table_names
        assert number_of_digital_input_packets == expected_number_of_digital_input_packets


class TestDigitalInputDetectedOnBitChanges(EventsInterfaceTestMixin):
    """A spec 2.1 file of the reach-to-grasp task, whose port was captured on bit changes.

    Lines 8 to 15 stay high. Among lines 0 to 7, the task marks a trial start by raising only line 4.
    """

    data_interface_cls = BlackrockEventsInterface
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
        # Lines 0 to 7 hold 16 in the word 65296, which is the event code. The word at the onset and the word at
        # the end are int64, so that -1 can mark an event that no packet ends.
        expected_trial_start_timestamps = [4155 / 30_000]
        expected_trial_start_durations = [(4814 - 4155) / 30_000]
        expected_trial_start_event_codes = [16]
        expected_trial_start_digital_input = [65296]
        expected_trial_start_digital_input_at_end = [65280]
        expected_trial_start_word_dtype = np.int64
        # Lines 0 to 7 form 64 at the fourth and sixth packets, and never 99. Those packets are at 16264 and 37442
        # samples over 30 kHz, and both hold the word 65344.
        expected_code_64_timestamps = np.array([16264, 37442]) / 30_000
        expected_code_64_digital_input = [65344, 65344]
        expected_number_of_code_99_events = 0

        trial_start = nwbfile.events["TrialStart"]
        trial_start_timestamps = trial_start["timestamp"][:]
        trial_start_durations = trial_start["duration"][:]
        trial_start_event_codes = list(trial_start["event_code"][:])
        trial_start_digital_input = list(trial_start["digital_input"][:])
        trial_start_digital_input_at_end = list(trial_start["digital_input_at_end"][:])
        trial_start_digital_input_dtype = trial_start["digital_input"][:].dtype
        trial_start_digital_input_at_end_dtype = trial_start["digital_input_at_end"][:].dtype
        code_64_timestamps = nwbfile.events["Code64"]["timestamp"][:]
        code_64_digital_input = list(nwbfile.events["Code64"]["digital_input"][:])
        assert np.allclose(trial_start_timestamps, expected_trial_start_timestamps)
        assert np.allclose(trial_start_durations, expected_trial_start_durations)
        assert trial_start_event_codes == expected_trial_start_event_codes
        assert trial_start_digital_input == expected_trial_start_digital_input
        assert trial_start_digital_input_at_end == expected_trial_start_digital_input_at_end
        assert trial_start_digital_input_dtype == expected_trial_start_word_dtype
        assert trial_start_digital_input_at_end_dtype == expected_trial_start_word_dtype
        assert np.allclose(code_64_timestamps, expected_code_64_timestamps)
        assert code_64_digital_input == expected_code_64_digital_input
        assert len(nwbfile.events["Code99"]) == expected_number_of_code_99_events


class TestBlackrockEventsInterfaceEdgeCases:
    """Files the interface refuses, each read without running a conversion."""

    def test_detection_without_capture_mode_raises(self):
        file_path = ECEPHY_DATA_PATH / "blackrock" / "blackrock_2_1" / "l101210-001.nev"
        configuration = {
            "line_0": {"source": "digital_input", "detection": {"lines": [0], "on_change": {"onset": "rising"}}}
        }

        expected_message = (
            "Event extraction entry 'line_0' detects events on the lines of the digital input port, which needs "
            "'digital_input_capture_mode'. The event file does not record how Central captured the port."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path, event_extraction_configuration=configuration)

    def test_file_with_no_packets_raises(self):
        file_path = (
            ECEPHY_DATA_PATH / "blackrock" / "version_2_3" / "events" / "header_only_nev" / "header_only_nev.nev"
        )

        expected_message = "'header_only_nev.nev' holds no digital input packets."
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path)

    def test_spec_20_file_with_only_spikes_raises(self):
        # Spec 2.0 has the spec 2.1 layout. This file holds spike packets only.
        file_path = (
            ECEPHY_DATA_PATH / "blackrock" / "version_2_0" / "spikes" / "packet_bytes_110" / "packet_bytes_110.nev"
        )

        expected_message = "'packet_bytes_110.nev' holds no digital input packets."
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

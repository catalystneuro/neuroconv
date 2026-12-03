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

        expected_colnames = ("timestamp", "unparsed_data", "insertion_reason")
        # The six digital input packets (identifier 0) of the file. Each timestamp is the packet's timestamp in
        # samples over the 30 kHz that the file header gives. The value is the 16-bit word of the port, and the
        # insertion reason is the first byte of the packet body, 1 each time, which reads data_lines_changed.
        expected_timestamps = np.array([4000, 13155, 22297, 31439, 40585, 49741]) / 30_000
        expected_unparsed_data = [59136, 35328, 48896, 33280, 48896, 55808]
        expected_unparsed_data_dtype = np.uint16
        expected_insertion_reasons = ["data_lines_changed"] * 6

        packets = nwbfile.events["DigitalInputs"]
        colnames = packets.colnames
        timestamps = packets["timestamp"][:]
        unparsed_data = list(packets["unparsed_data"][:])
        unparsed_data_dtype = packets["unparsed_data"][:].dtype
        insertion_reasons = list(packets["insertion_reason"][:])
        assert colnames == expected_colnames
        assert np.allclose(timestamps, expected_timestamps)
        assert unparsed_data == expected_unparsed_data
        assert unparsed_data_dtype == expected_unparsed_data_dtype
        assert insertion_reasons == expected_insertion_reasons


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
                "source": "digital_inputs",
                "detection": {"lines": [0, 1, 2, 3, 4, 5, 6, 7], "on_code_change": {}},
            },
            "trial_start": {
                "source": "digital_inputs",
                "detection": {
                    "lines": [0, 1, 2, 3, 4, 5, 6, 7],
                    "on_pattern": {"patterns": [[4]], "onset": "entering", "end": "leaving"},
                },
            },
        },
    )
    expected_temporal_alignment_keys = ("task_codes", "trial_start")
    expected_event_sources = ("digital_inputs",)

    def check_extracted_metadata(self, metadata: dict):
        expected_task_codes_column_names = ["event_code"]
        expected_trial_start_column_names = ["event_code"]
        # The description of the column a detection adds comes from one place in the interface, so it is checked
        # once, here. Those of the two fields of a packet are checked in TestDigitalInputPacketsByDefault.
        expected_event_code_column = {
            "column_name": "event_code",
            "description": "The code the selected lines formed at the event, the line detection.lines[k] supplying bit k.",
        }

        event_types = metadata["Events"]["blackrock_events"]["event_types"]
        task_codes_column_names = list(event_types["task_codes"]["columns"])
        trial_start_columns = event_types["trial_start"]["columns"]
        trial_start_column_names = list(trial_start_columns)
        event_code_column = trial_start_columns["event_code"]
        assert task_codes_column_names == expected_task_codes_column_names
        assert trial_start_column_names == expected_trial_start_column_names
        assert event_code_column == expected_event_code_column

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # The file holds eight digital input packets (identifier 0), at 4047, 4155, 4814, 16264, 28306, 37442,
        # 67524 and 73280 samples over the 30 kHz of the header, with the words 65280, 65296, 65280, 65344,
        # 65349, 65344, 65350 and 65382. The first packet has no earlier state to change from, so each of the
        # other seven is a change of the code. The code is the word without lines 8 to 15, the word minus 65280.
        expected_task_codes_colnames = ("timestamp", "event_code")
        expected_task_codes_timestamps = np.array([4155, 4814, 16264, 28306, 37442, 67524, 73280]) / 30_000
        expected_task_codes_event_codes = [16, 0, 64, 69, 64, 70, 102]

        task_codes = nwbfile.events["TaskCodes"]
        task_codes_colnames = task_codes.colnames
        task_codes_timestamps = task_codes["timestamp"][:]
        task_codes_event_codes = list(task_codes["event_code"][:])
        assert task_codes_colnames == expected_task_codes_colnames
        assert np.allclose(task_codes_timestamps, expected_task_codes_timestamps)
        assert task_codes_event_codes == expected_task_codes_event_codes

        # Only line 4 is high among lines 0 to 7 when the code is 16. The port enters that state at the second
        # packet and leaves it at the third, so the trial start lasts from 4155 to 4814 samples.
        expected_trial_start_colnames = ("timestamp", "event_code", "duration")
        expected_trial_start_timestamps = [4155 / 30_000]
        expected_trial_start_durations = [(4814 - 4155) / 30_000]
        expected_trial_start_event_codes = [16]

        trial_start = nwbfile.events["TrialStart"]
        trial_start_colnames = trial_start.colnames
        trial_start_timestamps = trial_start["timestamp"][:]
        trial_start_durations = trial_start["duration"][:]
        trial_start_event_codes = list(trial_start["event_code"][:])
        assert trial_start_colnames == expected_trial_start_colnames
        assert np.allclose(trial_start_timestamps, expected_trial_start_timestamps)
        assert np.allclose(trial_start_durations, expected_trial_start_durations)
        assert trial_start_event_codes == expected_trial_start_event_codes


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
            "line_8": {"source": "digital_inputs", "detection": {"lines": [8], "on_change": {"onset": "rising"}}},
        },
    )
    expected_temporal_alignment_keys = ("line_8",)
    expected_event_sources = ("digital_inputs",)

    def check_extracted_metadata(self, metadata: dict):
        # The time origin in the basic header of the file, 2026-11-17 18:39:17 and 957 milliseconds, which is in
        # UTC from spec 2.3 on.
        expected_session_start_time = "2026-11-17T18:39:17.957000+00:00"
        # The rises of one line carry no code, so the event type has no columns to describe.
        expected_line_8_metadata = {"event_name": "line_8"}

        session_start_time = metadata["NWBFile"]["session_start_time"]
        event_types = metadata["Events"]["blackrock_events"]["event_types"]
        line_8_metadata = event_types["line_8"]
        assert session_start_time == expected_session_start_time
        assert line_8_metadata == expected_line_8_metadata

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # Each packet holding line 8 is one rise of it. Of the 95 digital input packets (identifier 0) of the
        # file, three have bit 8 of the word set, at 208224, 208281 and 209071 samples over the 30 kHz of the
        # header.
        expected_colnames = ("timestamp",)
        expected_timestamps = np.array([208224, 208281, 209071]) / 30_000

        line_8 = nwbfile.events["Line8"]
        colnames = line_8.colnames
        timestamps = line_8["timestamp"][:]
        assert colnames == expected_colnames
        assert np.allclose(timestamps, expected_timestamps)


class TestStrobedWordsFromWordStrobeCapture(EventsInterfaceTestMixin):
    """With the port captured on a word strobe, the packets of each word become an event type.

    A spec 3.0 file that Central recorded with the port in "16-bit on word strobe", where a packet holds the
    levels of the 16 lines at the moment the strobe pin rose.
    """

    data_interface_cls = BlackrockEventsInterface
    interface_kwargs = dict(
        file_path=ECEPHY_DATA_PATH
        / "blackrock"
        / "version_3_0"
        / "events"
        / "digital_input_16_bit_on_word_strobe"
        / "digital_input_16_bit_on_word_strobe.nev",
        event_extraction_configuration={
            "words": {
                "source": "digital_inputs",
                "separation": {"by_payload_fields": ["unparsed_data"], "select": [32767, 65279]},
            },
        },
    )
    expected_temporal_alignment_keys = ("words_32767", "words_65279")
    expected_event_sources = ("digital_inputs",)

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # Of the 190 digital input packets (identifier 0) of the file, three hold the word 32767, at 118054,
        # 118101 and 118137 samples over the 30 kHz of the header, and three hold 65279, at 208199, 208250 and
        # 208284. The insertion reason of every packet is 3, which reads strobe_pin_rose.
        expected_colnames = ("timestamp", "unparsed_data", "insertion_reason")
        expected_words_32767_timestamps = np.array([118054, 118101, 118137]) / 30_000
        expected_words_32767_unparsed_data = [32767] * 3
        expected_words_32767_insertion_reasons = ["strobe_pin_rose"] * 3
        expected_words_65279_timestamps = np.array([208199, 208250, 208284]) / 30_000
        expected_words_65279_unparsed_data = [65279] * 3
        expected_words_65279_insertion_reasons = ["strobe_pin_rose"] * 3

        words_32767 = nwbfile.events["Words32767"]
        words_32767_colnames = words_32767.colnames
        words_32767_timestamps = words_32767["timestamp"][:]
        words_32767_unparsed_data = list(words_32767["unparsed_data"][:])
        words_32767_insertion_reasons = list(words_32767["insertion_reason"][:])
        assert words_32767_colnames == expected_colnames
        assert np.allclose(words_32767_timestamps, expected_words_32767_timestamps)
        assert words_32767_unparsed_data == expected_words_32767_unparsed_data
        assert words_32767_insertion_reasons == expected_words_32767_insertion_reasons

        words_65279 = nwbfile.events["Words65279"]
        words_65279_colnames = words_65279.colnames
        words_65279_timestamps = words_65279["timestamp"][:]
        words_65279_unparsed_data = list(words_65279["unparsed_data"][:])
        words_65279_insertion_reasons = list(words_65279["insertion_reason"][:])
        assert words_65279_colnames == expected_colnames
        assert np.allclose(words_65279_timestamps, expected_words_65279_timestamps)
        assert words_65279_unparsed_data == expected_words_65279_unparsed_data
        assert words_65279_insertion_reasons == expected_words_65279_insertion_reasons


class TestBlackrockEventsInterfaceEdgeCases:
    """The files and configurations the interface refuses."""

    def test_detection_without_capture_mode_raises(self):
        file_path = ECEPHY_DATA_PATH / "blackrock" / "blackrock_2_1" / "l101210-001.nev"
        configuration = {
            "line_0": {"source": "digital_inputs", "detection": {"lines": [0], "on_change": {"onset": "rising"}}}
        }

        expected_message = (
            "Event extraction entry 'line_0' detects events on the lines of the digital input port, which needs "
            "'digital_inputs_capture_mode'. The event file does not record how Central captured the port."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path, event_extraction_configuration=configuration)

    def test_file_without_digital_input_packets_raises(self):
        # This file holds spike packets only.
        file_path = (
            ECEPHY_DATA_PATH / "blackrock" / "version_2_0" / "spikes" / "packet_bytes_110" / "packet_bytes_110.nev"
        )

        expected_message = "'packet_bytes_110.nev' holds no digital input packets."
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            BlackrockEventsInterface(file_path=file_path)

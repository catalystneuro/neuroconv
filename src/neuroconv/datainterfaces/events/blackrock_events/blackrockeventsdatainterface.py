"""Interface for the events of a Blackrock event file (``.nev``)."""

from typing import Literal

import numpy as np
from pydantic import FilePath, StrictStr, validate_call

from ..baseeventsinterface import BaseEventsInterface, _EventsData
from ...ecephys.blackrock._blackrock_events_reader import read_event_file
from ....tools.events import _separate_events
from ....tools.signal_processing import (
    _detect_code_changes,
    _detect_occurrences,
    _detect_pattern_changes,
    _detect_strobed_codes,
)
from ....utils import DeepDict

# For each kind of event packet, which is also its source name: the payload fields it carries, each with its
# description. The column is named after the field, except where _COLUMN_NAMES says otherwise.
_EVENT_TYPE_COLUMNS = {
    "digital_input": {
        "digital_input": "The native digital input value stored in this packet. Its interpretation depends on capture mode.",
        "packet_insertion_reason": (
            "Why the packet was written, as the bit flags of the Blackrock file specification. Bit 0 is a change "
            "on the digital input port; the other bits changed meaning between spec 2.x and spec 3.0."
        ),
    },
    "comments": {
        "text": "The text of the comment.",
        "character_set": "The character set identifier stored in the comment packet.",
        "flag": "The flag that identifies how to interpret the comment packet's data field.",
        "data": "The native comment data, such as a color value or the start time in the recording's native units.",
    },
    "recording_events": {
        "reason": "What the recording did: start, stop, pause or resume.",
    },
    "button_triggers": {
        "trigger_type": "The trigger type of the packet, 1 for a button press.",
    },
    "video_sync": {
        "file_number": "The number of the video file.",
        "frame_number": "The number of the video frame.",
        "elapsed_time": "The elapsed time of the video, in milliseconds, on the video's own clock.",
        "source_id": "The identifier of the video source.",
    },
    "log_events": {
        "mode": "The mode of the log entry.",
        "application": "The application that wrote the log entry.",
        "text": "The text of the log entry.",
    },
    "configuration_changes": {
        "change_type": "The type of the configuration change.",
        "text": "The text describing the configuration change.",
    },
}

# The payload fields of the events detected on the digital input port, beside the two fields of its packets.
_DETECTED_COLUMNS = {
    "event_code": "The code the selected lines formed at the event, the line detection.lines[k] supplying bit k.",
    "digital_input_at_onset": "The native digital input value of the packet that starts the event.",
    "digital_input_at_end": "The native digital input value of the packet that ends the event, missing if none does.",
    "packet_insertion_reason_at_onset": "The insertion reason of the packet that starts the event.",
    "packet_insertion_reason_at_end": "The insertion reason of the packet that ends the event, missing if none does.",
}

# A column whose name ends in `_time` is read as a time on the session clock, which the video's elapsed time is not.
_COLUMN_NAMES = {("video_sync", "elapsed_time"): "elapsed_milliseconds", ("comments", "data"): "comment_data"}

# The capture modes of the digital input port, worded as Central's Function list words them.
_CaptureMode = Literal[
    "16-bit on word strobe",
    "16-bit on bit changes",
    "16-bit on rising edge",
    "16-bit on falling edge",
    "8-bit strobe / 8-bit bit changes",
    "8-bit strobe / 8-bit bit rising edge",
    "8-bit strobe / 8-bit bit falling edge",
]
_EDGE_CAPTURE_MODES = {"16-bit on rising edge": "rising", "16-bit on falling edge": "falling"}


class BlackrockEventsInterface(BaseEventsInterface):
    """Data interface for the events of a Blackrock event file (``.nev``).

    Each kind of event packet in the file that holds at least one packet is a source, and by default each is
    written as one ``pynwb.event.EventsTable`` in ``nwbfile.events``, with the fields of the packet as columns:

    - ``digital_input``: the 16-bit digital input port, with its ``digital_input`` and ``packet_insertion_reason``.
    - ``comments``: comments typed in Central or sent to it, with their text, character set, flag and native data.
    - ``recording_events``: the starts, stops, pauses and resumes of the recording, in a ``reason`` column.
    - ``button_triggers``, ``video_sync``, ``log_events`` and ``configuration_changes``.

    The stored digital input value depends on the capture mode. It can contain the states of the port lines
    or identify the lines that changed in one direction. The interface preserves the value as stored, and reads
    events on the lines of the port only when the capture mode is stated.

    The times are the packet timestamps divided by the timestamp resolution of the file, as the recording and
    sorting interfaces time the same file.
    """

    display_name = "Blackrock Events"
    keywords = ("events", "Blackrock", "TTL")
    associated_suffixes = (".nev",)
    info = "Interface for converting the events of Blackrock event files."

    @validate_call
    def __init__(
        self,
        file_path: FilePath,
        *,
        event_extraction_configuration: dict[StrictStr, dict] | None = None,
        digital_input_capture_mode: _CaptureMode | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """Initialize reading of the events of a Blackrock event file.

        Parameters
        ----------
        file_path : FilePath
            Path to the Blackrock event file (``.nev``).
        event_extraction_configuration : dict, optional
            Entries keyed by the event type identifier. Each entry names a kind of packet in ``source``, as
            ``get_available_event_sources`` lists them. ``separation`` makes one event type per value of a
            payload field, for example ``{"by_payload_fields": ["digital_input"]}`` for words captured at a strobe.
            On ``"digital_input"``, ``detection`` reads events on the lines of the port, bit ``k`` being line
            ``k``, and needs ``digital_input_capture_mode``. With ``"16-bit on bit changes"`` every packet holds
            the state of the port, and ``on_change``, ``on_code_change``, ``on_strobe`` and ``on_pattern`` all
            apply. The first packet has no earlier state to change from, so it is never an event. With
            ``"16-bit on rising edge"`` or ``"16-bit on falling edge"`` a packet holds only the lines that changed,
            and ``on_change`` reads one line in the recorded direction.
            If None (default), every kind of packet the file holds is written as its own table.
        digital_input_capture_mode : str, optional
            How Central captured the digital input port, as its Function list words it: ``"16-bit on word
            strobe"``, ``"16-bit on bit changes"``, ``"16-bit on rising edge"``, ``"16-bit on falling edge"``,
            ``"8-bit strobe / 8-bit bit changes"``, ``"8-bit strobe / 8-bit bit rising edge"`` or ``"8-bit
            strobe / 8-bit bit falling edge"``. The event file does not record it. Required only when an entry
            uses ``detection``.
        metadata_key : str, optional
            The key under ``metadata["Events"]`` that namespaces this interface's events metadata.
            If None (default), ``"blackrock_events"`` is used.
        verbose : bool, default: False
            Whether to output verbose text.
        """
        self.metadata_key = metadata_key or "blackrock_events"
        self._events = read_event_file(file_path)
        available_sources = _describe_sources(self._events)
        if not available_sources:
            raise ValueError(f"'{self._events.file_path.name}' holds no event packets.")
        configuration = self._resolve_event_sources(event_extraction_configuration, available_sources)
        for entry_name, entry in (configuration or {}).items():
            if "detection" in entry:
                _check_detection(entry_name, entry["detection"], digital_input_capture_mode)
        self._event_extraction_configuration = configuration
        self._digital_input_capture_mode = digital_input_capture_mode
        self._source_by_event_type = {}
        super().__init__(
            file_path=file_path,
            event_extraction_configuration=event_extraction_configuration,
            digital_input_capture_mode=digital_input_capture_mode,
            metadata_key=metadata_key,
            verbose=verbose,
        )

    @classmethod
    @validate_call
    def get_available_event_sources(cls, file_path: FilePath) -> list[str]:
        """List the kinds of event packet the file holds, in a fixed order.

        Parameters
        ----------
        file_path : FilePath
            Path to the Blackrock event file (``.nev``).

        Returns
        -------
        list of str
            The kinds of packet with at least one packet in the file, out of ``"digital_input"``,
            ``"comments"``, ``"recording_events"``, ``"button_triggers"``, ``"video_sync"``, ``"log_events"``
            and ``"configuration_changes"``.
        """
        return list(_describe_sources(read_event_file(file_path)))

    def get_metadata(self) -> DeepDict:
        """Get the metadata, with the session start time from the file's time origin.

        Returns
        -------
        DeepDict
            The metadata dictionary for this interface.
        """
        metadata = super().get_metadata()
        if self._events.time_origin is not None:
            metadata["NWBFile"]["session_start_time"] = self._events.time_origin.isoformat()
        if self._events.comment:
            metadata["NWBFile"]["session_description"] = self._events.comment

        for event_type_source_id, events in self._get_events_data_dict().items():
            source = self._source_by_event_type[event_type_source_id]
            descriptions = {**_EVENT_TYPE_COLUMNS[source], **_DETECTED_COLUMNS}
            entry = {"event_name": event_type_source_id}
            if events.payload:
                entry["columns"] = {
                    field_source_id: {
                        "column_name": _COLUMN_NAMES.get((source, field_source_id), field_source_id),
                        "description": descriptions[field_source_id],
                    }
                    for field_source_id in events.payload
                }
            metadata["Events"][self.metadata_key]["event_types"][event_type_source_id] = entry
        return metadata

    def _get_events_data_dict(self) -> dict[str, _EventsData]:
        """Read the packets of each source, detect and separate as configured, cached after the first call."""
        if self._events_data_dict is not None:
            return self._events_data_dict

        configuration = self._event_extraction_configuration
        if configuration is None:
            self._events_data_dict = {source: self._read_packets(source) for source in _describe_sources(self._events)}
            self._source_by_event_type = {source: source for source in self._events_data_dict}
            return self._events_data_dict

        events_data_dict = {}
        entry_by_event_type = {}
        for entry_name, entry in configuration.items():
            if "detection" in entry:
                events = self._detect_on_digital_input(entry)
            else:
                events = self._read_packets(entry["source"])
            separated = _separate_events({entry_name: entry}, {entry_name: events})
            for event_type_source_id, event_type_events in separated.items():
                if event_type_source_id in events_data_dict:
                    raise ValueError(
                        f"Event extraction entries {entry_by_event_type[event_type_source_id]!r} and {entry_name!r} "
                        f"both produce event type {event_type_source_id!r}. Rename one of the entries."
                    )
                events_data_dict[event_type_source_id] = event_type_events
                entry_by_event_type[event_type_source_id] = entry_name
                self._source_by_event_type[event_type_source_id] = entry["source"]
        self._events_data_dict = events_data_dict
        return self._events_data_dict

    def _seconds(self, timestamps) -> np.ndarray:
        return np.asarray(timestamps, dtype="float64") / self._events.timestamp_resolution

    def _read_packets(self, source: str) -> _EventsData:
        """The packets of one kind, one occurrence each, with the fields of the packet as payload."""
        events = self._events
        if source == "digital_input":
            timestamps = events.digital_events["timestamp"]
            payload = dict(
                digital_input=events.digital_events["value"],
                packet_insertion_reason=events.digital_events["insertion_reason"],
            )
        elif source == "comments":
            timestamps = [comment["timestamp"] for comment in events.comments]
            payload = dict(
                text=np.array([comment["text"] for comment in events.comments]),
                character_set=np.asarray([comment["char_set"] for comment in events.comments]),
                flag=np.asarray([comment["flag"] for comment in events.comments]),
                data=np.asarray([comment["data"] for comment in events.comments]),
            )
        elif source == "recording_events":
            timestamps = [event["timestamp"] for event in events.recording_events]
            payload = dict(reason=np.array([event["reason"] for event in events.recording_events]))
        elif source == "button_triggers":
            timestamps = events.button_trigger_events["timestamp"]
            payload = dict(trigger_type=np.asarray(events.button_trigger_events["trigger_type"]))
        elif source == "video_sync":
            timestamps = events.video_sync_events["timestamp"]
            payload = {
                field_source_id: np.asarray(events.video_sync_events[field_source_id])
                for field_source_id in _EVENT_TYPE_COLUMNS["video_sync"]
            }
        else:
            packets = events.log_events if source == "log_events" else events.configuration_events
            timestamps = [packet["timestamp"] for packet in packets]
            payload = {
                field_source_id: np.array([packet[field_source_id] for packet in packets])
                for field_source_id in _EVENT_TYPE_COLUMNS[source]
            }
        return _EventsData(event_type_source_id=source, timestamps=self._seconds(timestamps), payload=payload)

    def _detect_on_digital_input(self, entry: dict) -> _EventsData:
        """Read the events of a ``detection`` entry on the lines of the digital input port.

        The detection runs on the packets in their order, so each event is found at the index of the packet that
        starts it, and of the packet that ends it for an event with a duration. Those packets give the event its
        times and its native payload.
        """
        packets = self._events.digital_events
        words = packets["value"]
        reasons = packets["insertion_reason"]
        timestamps = self._seconds(packets["timestamp"])
        detection = entry["detection"]

        event_codes = None
        end_indices = None
        recorded_direction = _EDGE_CAPTURE_MODES.get(self._digital_input_capture_mode)
        if recorded_direction is not None:
            # A packet holds only the lines that changed in the recorded direction, so every packet holding the
            # line is one change of it.
            line = detection.get("lines", [0])[0]
            onset_indices = np.flatnonzero((words >> line) & 1)
        else:
            # A packet holds the state of the port after a change. Counting packets as samples, the detection
            # finds each event at the packet where the lines changed.
            packet_indices = np.arange(len(words), dtype="float64")
            durations = None
            if "on_code_change" in detection:
                onsets, event_codes = _detect_code_changes(entry=entry, trace=words, timestamps=packet_indices)
            elif "on_strobe" in detection:
                onsets, event_codes = _detect_strobed_codes(entry=entry, trace=words, timestamps=packet_indices)
            elif "on_pattern" in detection:
                onsets, durations, event_codes = _detect_pattern_changes(
                    entry=entry, trace=words, timestamps=packet_indices
                )
            else:
                onsets, durations = _detect_occurrences(entry=entry, trace=words, timestamps=packet_indices)
            onset_indices = onsets.astype("int64")
            if durations is not None:
                end_indices = np.where(np.isnan(durations), -1, onsets + np.nan_to_num(durations)).astype("int64")

        payload = {} if event_codes is None else {"event_code": event_codes}
        if end_indices is None:
            payload["digital_input"] = words[onset_indices]
            payload["packet_insertion_reason"] = reasons[onset_indices]
            return _EventsData(
                event_type_source_id="digital_input", timestamps=timestamps[onset_indices], payload=payload
            )

        closed = end_indices >= 0
        durations = np.full(len(onset_indices), np.nan)
        durations[closed] = timestamps[end_indices[closed]] - timestamps[onset_indices[closed]]
        for field_source_id, values in (("digital_input", words), ("packet_insertion_reason", reasons)):
            payload[f"{field_source_id}_at_onset"] = values[onset_indices]
            values_at_end = np.full(len(onset_indices), np.nan)
            values_at_end[closed] = values[end_indices[closed]]
            payload[f"{field_source_id}_at_end"] = values_at_end
        return _EventsData(
            event_type_source_id="digital_input",
            timestamps=timestamps[onset_indices],
            durations=durations,
            payload=payload,
        )


def _describe_sources(events) -> dict[str, dict]:
    """The kinds of packet the file holds, in the order of ``_EVENT_TYPE_COLUMNS``, with the operations each supports."""
    packet_counts = {
        "digital_input": len(events.digital_events),
        "comments": len(events.comments),
        "recording_events": len(events.recording_events),
        "button_triggers": len(events.button_trigger_events),
        "video_sync": len(events.video_sync_events),
        "log_events": len(events.log_events),
        "configuration_changes": len(events.configuration_events),
    }
    return {
        source: {"supported_operations": ["detection", "separation"] if source == "digital_input" else ["separation"]}
        for source, count in packet_counts.items()
        if count > 0
    }


def _check_detection(entry_name: str, detection: dict, capture_mode: str | None) -> None:
    """Refuse a ``detection`` the capture mode of the digital input port cannot support."""
    if capture_mode is None:
        raise ValueError(
            f"Event extraction entry {entry_name!r} detects events on the lines of the digital input port, which "
            "needs 'digital_input_capture_mode'. The event file does not record how Central captured the port."
        )
    if detection.get("timestamp_estimate", "first_sample_after_change") != "first_sample_after_change":
        raise ValueError(
            f"Event extraction entry {entry_name!r} sets 'timestamp_estimate'. A packet is written when the port "
            "changes, so its timestamp is the time of the change and there is nothing to estimate."
        )
    if capture_mode == "16-bit on bit changes":
        return
    recorded_direction = _EDGE_CAPTURE_MODES.get(capture_mode)
    if recorded_direction is not None:
        on_change = detection.get("on_change")
        if on_change is None or on_change != {"onset": recorded_direction}:
            raise ValueError(
                f"Event extraction entry {entry_name!r} cannot be read in capture mode {capture_mode!r}, where a "
                f"packet holds only the lines that changed. Use 'on_change' with onset {recorded_direction!r} and "
                "no 'end' on one line."
            )
        return
    if capture_mode == "16-bit on word strobe":
        raise ValueError(
            f"Event extraction entry {entry_name!r} uses 'detection' in capture mode {capture_mode!r}, where each "
            "packet is already a word captured at a strobe. Use 'separation' with "
            "{'by_payload_fields': ['digital_input']} to make one event type per word."
        )
    raise ValueError(
        f"Event extraction entry {entry_name!r} uses 'detection' in capture mode {capture_mode!r}, which the "
        "interface does not read yet."
    )

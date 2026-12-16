"""Interface for the digital input, serial input, comment and recording events of a Blackrock event file (``.nev``)."""

import warnings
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

# The payload fields of an event, each with its description. The column is named after the field. The first two
# are the fields of a digital input packet, the code is added when events are detected, the next three are
# those of a comment, the next is that of a recording event, and the last is the byte of the serial input.
_COLUMN_DESCRIPTIONS = {
    "unparsed_data": "The native digital input value stored in this packet. Its interpretation depends on capture mode.",
    "insertion_reason": (
        "Why the packet was written: the data lines of the digital input changed, or its strobe pin rose."
    ),
    "lines_pattern": (
        "The state of the 16 lines of the digital input port in this packet, in binary, line 15 first, 1 for high "
        "and 0 for low."
    ),
    "lines_code": "The code the selected lines of the digital input port formed at the event.",
    "line_index": "The position of the line that changed, counted from 0.",
    "line_change": "The direction of the change of the line at the event's timestamp.",
    "comment": "The text of the comment.",
    "start_to_entry_duration": (
        "The time from the start of the comment until its entry into the recording, in seconds. For a comment typed "
        "in Central this is the time from the first keystroke to the press of Enter. Empty when the start of the "
        "comment was not recorded."
    ),
    "color": "The RGBA color code recorded with the comment, in hexadecimal. Empty when none was recorded.",
    "reason": "What happened to the recording: it started, stopped, paused or resumed.",
    "received_byte": "The byte received at the serial input, from 0 to 255.",
}

# The description of the table of comments.
_COMMENTS_DESCRIPTION = (
    "Comments made during the recording with a Blackrock acquisition system. A comment is a text that the "
    "experimenter types in Central, Blackrock's recording software, to annotate the session. The system and other "
    "programs can also write comments, for example notices of data loss. The timestamp of a comment is the start "
    "recorded with it, which for a comment typed in Central is the first keystroke. When the start was not recorded, "
    "the timestamp is the moment the comment was completed."
)

# The description of the table of recording events.
_RECORDING_EVENTS_DESCRIPTION = (
    "The starts, stops, pauses and resumes of the recording with a Blackrock acquisition system, as the system "
    "wrote them to the event file. The timestamp of an event is the one stored in its packet."
)

# The words the reader gives for the reason of a recording event, each with its meaning. A number the file
# specification does not define reads ``unknown_<number>`` and takes the meaning below them.
_RECORDING_EVENT_REASON_MEANINGS = {
    "start": "The recording started.",
    "stop": "The recording stopped.",
    "pause": "The recording was paused.",
    "resume": "The recording resumed after a pause.",
}
_UNKNOWN_RECORDING_EVENT_REASON_MEANING = (
    "The file specification does not define this value. What happened to the recording is not known."
)

# The words the reader gives for the insertion reason of a packet, each with its meaning. A value the file
# specification marks as reserved reads ``reserved_<number>`` and takes the meaning below them.
_INSERTION_REASON_MEANINGS = {
    "data_lines_changed": "One or more data lines of the digital input changed.",
    "strobe_pin_rose": "The strobe pin of the digital input rose and the data lines were read at that moment.",
}
_RESERVED_INSERTION_REASON_MEANING = (
    "The file specification marks this value as reserved. What produced the packet is not known."
)

# The sources of an event file, each with the operations it supports. The file specification fixes them, so a
# configuration can name any of them, and one without packets in the file gives an event type with no occurrences.
_SOURCES = {
    "digital_inputs": {"supported_operations": ["event_detection", "event_selection"]},
    "serial_input": {"supported_operations": ["event_selection"]},
    "comments": {"supported_operations": ["event_selection"]},
    "recording_events": {"supported_operations": ["event_selection"]},
}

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
# The capture modes where a packet holds the state of all 16 lines of the port.
_FULL_WORD_CAPTURE_MODES = ("16-bit on bit changes", "16-bit on word strobe")


class BlackrockEventsInterface(BaseEventsInterface):
    """Data interface for the digital input, serial input, comment and recording events of a Blackrock event file
    (``.nev``).

    The packets of the 16-bit digital input port are the source ``digital_inputs``. By default they are written as
    one ``pynwb.event.EventsTable`` in ``nwbfile.events``, one row per packet, with the digital input value
    (``unparsed_data``) and the ``insertion_reason`` of the packet as columns. The bytes received at the serial
    input are the source ``serial_input``, written by default as their own table, one row per byte, with the byte
    (``received_byte``, from 0 to 255) as the column. Each byte is its own row, so they are not joined into text
    and the end of packet character is not read. The serial settings, such as the baud rate, are not in the event
    file. The comments are the source ``comments``, written by default as their own table, one row per comment at
    the moment it was started, with the text (``comment``), the time from its start to its entry into the
    recording (``start_to_entry_duration``) and its ``color``. The recording events are the source
    ``recording_events``, written by default as their own table, one row per packet, with the ``reason`` of the
    event (``start``, ``stop``, ``pause`` or ``resume``). The other kinds of event packet in the file, such as
    button triggers, are not read.

    The stored digital input value depends on the capture mode. It can contain the states of the port lines
    or identify the lines that changed in one direction. The interface preserves the value as stored, and reads
    events on the lines of the port only when the capture mode is stated. The capture mode does not apply to the
    serial input.

    The times are the packet timestamps divided by the timestamp resolution of the file, as the recording and
    sorting interfaces time the same file.
    """

    display_name = "Blackrock Events"
    keywords = ("events", "Blackrock", "TTL")
    associated_suffixes = (".nev",)
    info = "Interface for converting the digital input, serial input, comment and recording events of Blackrock event files."

    @validate_call
    def __init__(
        self,
        file_path: FilePath,
        *,
        event_extraction_configuration: dict[StrictStr, dict] | None = None,
        digital_inputs_capture_mode: _CaptureMode | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """Initialize reading of the digital input, serial input and comment events of a Blackrock event file.

        Parameters
        ----------
        file_path : FilePath
            Path to the Blackrock event file (``.nev``).
        event_extraction_configuration : dict, optional
            Entries keyed by the event type identifier, each on the source ``"digital_inputs"``, ``"serial_input"``,
            ``"comments"`` or ``"recording_events"``. ``event_selection`` keeps the events with given values of a payload
            field, for example ``{"unparsed_data": [59136]}`` for one word captured at a strobe, or
            ``{"received_byte": [65]}`` for one byte of the serial input. Each entry is one event type, so one
            entry per value gives one event type per value.
            ``event_detection`` reads events on the lines of the digital input port only, not on ``"serial_input"``,
            bit ``k`` being line ``k``, and needs ``digital_inputs_capture_mode``. With ``"16-bit on bit changes"``
            every packet holds the state of the port, and ``on_change``, ``on_code_change``, ``on_strobe`` and
            ``on_pattern`` all apply. The first packet has no earlier state to change from, so it is never an event.
            With ``"16-bit on rising edge"`` or ``"16-bit on falling edge"`` a packet holds only the lines that changed,
            and ``on_change`` reads one line in the recorded direction.
            An entry can name a source without packets in the file, and its event type then has no occurrences.
            If None (default), each source with packets in the file is written as one table.
        digital_inputs_capture_mode : str, optional
            How Central captured the digital input port, as its Function list words it: ``"16-bit on word
            strobe"``, ``"16-bit on bit changes"``, ``"16-bit on rising edge"``, ``"16-bit on falling edge"``,
            ``"8-bit strobe / 8-bit bit changes"``, ``"8-bit strobe / 8-bit bit rising edge"`` or ``"8-bit
            strobe / 8-bit bit falling edge"``. The event file does not record it. Required only when an entry
            uses ``event_detection``. With ``"16-bit on bit changes"`` or ``"16-bit on word strobe"`` the packets of the
            port also carry ``lines_pattern``, their value as the state of the 16 lines.
        metadata_key : str, optional
            The key under ``metadata["Events"]`` that namespaces this interface's events metadata.
            If None (default), ``"blackrock_events"`` is used.
        verbose : bool, default: False
            Whether to output verbose text.
        """
        self.metadata_key = metadata_key or "blackrock_events"
        self._events = read_event_file(file_path)
        packets_by_source = {
            "digital_inputs": self._events.digital_events,
            "serial_input": self._events.serial_events,
            "comments": self._events.comments,
            "recording_events": self._events.recording_events,
        }
        sources_with_packets = [source for source, packets in packets_by_source.items() if len(packets) > 0]
        if not sources_with_packets:
            raise ValueError(
                f"'{self._events.file_path.name}' holds no digital input, serial input, comment or recording event "
                "packets."
            )
        insertion_reasons = self._events.digital_events["insertion_reason"]
        is_reserved = np.char.startswith(insertion_reasons, "reserved_")
        if is_reserved.any():
            warnings.warn(
                f"'{self._events.file_path.name}' has {int(is_reserved.sum())} digital input packets with an "
                "insertion reason that the Blackrock file specification marks as reserved. They are kept in the "
                "source 'digital_inputs' with 'insertion_reason' set to "
                f"{', '.join(sorted(set(insertion_reasons[is_reserved].tolist())))}, and what their 'unparsed_data' "
                "holds is not known. If you know what produced these packets, or can share the file, please open "
                "an issue at https://github.com/catalystneuro/neuroconv/issues",
                stacklevel=2,
            )
        reasons = self._events.recording_events["reason"]
        is_unknown = np.char.startswith(reasons, "unknown_")
        if is_unknown.any():
            warnings.warn(
                f"'{self._events.file_path.name}' has {int(is_unknown.sum())} recording event packets with a "
                "reason that the Blackrock file specification does not define. They are kept in the source "
                f"'recording_events' with 'reason' set to {', '.join(sorted(set(reasons[is_unknown].tolist())))}. "
                "If you know what produced these packets, or can share the file, please open an issue at "
                "https://github.com/catalystneuro/neuroconv/issues",
                stacklevel=2,
            )
        configuration = self._resolve_event_sources(event_extraction_configuration, _SOURCES)
        for entry_name, entry in (configuration or {}).items():
            if "event_detection" in entry:
                _check_detection(entry_name, entry["event_detection"], digital_inputs_capture_mode)
        self._event_extraction_configuration = configuration
        self._digital_inputs_capture_mode = digital_inputs_capture_mode
        self._available_sources = sources_with_packets
        super().__init__(
            file_path=file_path,
            event_extraction_configuration=event_extraction_configuration,
            digital_inputs_capture_mode=digital_inputs_capture_mode,
            metadata_key=metadata_key,
            verbose=verbose,
        )

    @classmethod
    @validate_call
    def get_available_event_sources(cls, file_path: FilePath) -> list[str]:
        """List the event sources of the file.

        Parameters
        ----------
        file_path : FilePath
            Path to the Blackrock event file (``.nev``).

        Returns
        -------
        list of str
            The sources with at least one packet in the file, out of ``"digital_inputs"``, ``"serial_input"``,
            ``"comments"`` and ``"recording_events"``, in that order.
        """
        events = read_event_file(file_path)
        sources = []
        if len(events.digital_events) > 0:
            sources.append("digital_inputs")
        if len(events.serial_events) > 0:
            sources.append("serial_input")
        if len(events.comments) > 0:
            sources.append("comments")
        if len(events.recording_events) > 0:
            sources.append("recording_events")
        return sources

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

        for event_type_id, events in self._get_events_data_dict().items():
            entry = {"event_name": event_type_id}
            if "comment" in events.payload:
                entry["event_description"] = _COMMENTS_DESCRIPTION
            if "reason" in events.payload:
                entry["event_description"] = _RECORDING_EVENTS_DESCRIPTION
            if events.payload:
                entry["columns"] = {
                    field_source_id: {
                        "column_name": field_source_id,
                        "description": _COLUMN_DESCRIPTIONS[field_source_id],
                    }
                    for field_source_id in events.payload
                }
            if "lines_code" in events.payload:
                # The code depends on the order of the lines, so the description says which line supplies each bit.
                lines = self._event_extraction_configuration[event_type_id]["event_detection"]["lines"]
                bit_sources = ", ".join(f"line {line} supplies bit {bit}" for bit, line in enumerate(lines))
                entry["columns"]["lines_code"]["description"] += f" {bit_sources.capitalize()}."
            if "line_change" in events.payload:
                entry["columns"]["line_change"]["column_categories"] = {
                    "labels": {"rising": "rising", "falling": "falling"}
                }
            if "insertion_reason" in events.payload:
                # The two reasons of the digital input are always declared, and any other when the file holds it.
                reasons = ["data_lines_changed", "strobe_pin_rose"]
                reasons += sorted(set(self._events.digital_events["insertion_reason"].tolist()) - set(reasons))
                entry["columns"]["insertion_reason"]["column_categories"] = {
                    "labels": {reason: reason for reason in reasons},
                    "meanings": {
                        reason: _INSERTION_REASON_MEANINGS.get(reason, _RESERVED_INSERTION_REASON_MEANING)
                        for reason in reasons
                    },
                }
            if "reason" in events.payload:
                # The four reasons of the specification are always declared, and any other when the file holds it.
                reasons = ["start", "stop", "pause", "resume"]
                reasons += sorted(set(self._events.recording_events["reason"].tolist()) - set(reasons))
                entry["columns"]["reason"]["column_categories"] = {
                    "labels": {reason: reason for reason in reasons},
                    "meanings": {
                        reason: _RECORDING_EVENT_REASON_MEANINGS.get(reason, _UNKNOWN_RECORDING_EVENT_REASON_MEANING)
                        for reason in reasons
                    },
                }
            metadata["Events"][self.metadata_key]["event_types"][event_type_id] = entry
        return metadata

    def _get_events_data_dict(self) -> dict[str, _EventsData]:
        """Read the packets of each source, detect and separate as configured, cached after the first call."""
        if self._events_data_dict is not None:
            return self._events_data_dict

        configuration = self._event_extraction_configuration
        if configuration is None:
            self._events_data_dict = {source: self._read_packets(source) for source in self._available_sources}
            return self._events_data_dict

        events_data_dict = {}
        entry_by_event_type = {}
        for entry_name, entry in configuration.items():
            if "event_detection" in entry:
                events = self._detect_on_digital_inputs(entry)
            else:
                events = self._read_packets(entry["event_source"])
            separated = _separate_events({entry_name: entry}, {entry_name: events})
            for event_type_id, event_type_events in separated.items():
                if event_type_id in events_data_dict:
                    raise ValueError(
                        f"Event extraction entries {entry_by_event_type[event_type_id]!r} and {entry_name!r} "
                        f"both produce event type {event_type_id!r}. Rename one of the entries."
                    )
                events_data_dict[event_type_id] = event_type_events
                entry_by_event_type[event_type_id] = entry_name
        self._events_data_dict = events_data_dict
        return self._events_data_dict

    def _read_packets(self, source: str) -> _EventsData:
        """The occurrences of a source as stored: the digital input packets, the serial input bytes, the comments or
        the recording events."""
        if source == "digital_inputs":
            packets = self._events.digital_events
            payload = dict(unparsed_data=packets["value"], insertion_reason=packets["insertion_reason"])
            if self._digital_inputs_capture_mode in _FULL_WORD_CAPTURE_MODES:
                payload["lines_pattern"] = np.asarray([format(int(value), "016b") for value in packets["value"]])
        elif source == "serial_input":
            packets = self._events.serial_events
            payload = dict(received_byte=packets["value"])
        elif source == "recording_events":
            packets = self._events.recording_events
            payload = dict(reason=packets["reason"])
        else:
            packets = self._events.comments
            payload = dict(
                comment=packets["comment"],
                start_to_entry_duration=packets["start_to_entry_ticks"] / self._events.timestamp_resolution,
                color=packets["color"],
            )
        timestamps = packets["timestamp"] / self._events.timestamp_resolution
        return _EventsData(event_type_id=source, timestamps=timestamps, payload=payload)

    def _detect_on_digital_inputs(self, entry: dict) -> _EventsData:
        """Read the events of a ``event_detection`` entry on the lines of the digital input port.

        The detection runs on the packets in their order, so each event is found at the index of the packet that
        starts it, and of the packet that ends it for an event with a duration. Those packets give the event its
        times.
        """
        packets = self._events.digital_events
        words = packets["value"]
        timestamps = packets["timestamp"] / self._events.timestamp_resolution
        detection = entry["event_detection"]

        lines_codes = None
        line_payload = {}
        end_indices = None
        recorded_direction = _EDGE_CAPTURE_MODES.get(self._digital_inputs_capture_mode)
        if recorded_direction is not None:
            # A packet holds only the lines that changed in the recorded direction, so every packet holding the
            # line is one change of it.
            line = detection["lines"][0]
            onset_indices = np.flatnonzero((words >> line) & 1)
            line_payload = {
                "line_index": np.full(len(onset_indices), line),
                "line_change": np.full(len(onset_indices), recorded_direction),
            }
        else:
            # A packet holds the state of the port after a change. Counting packets as samples, the detection
            # finds each event at the packet where the lines changed.
            packet_indices = np.arange(len(words), dtype="float64")
            durations = None
            if "on_code_change" in detection:
                onsets, lines_codes = _detect_code_changes(entry=entry, trace=words, timestamps=packet_indices)
            elif "on_strobe" in detection:
                onsets, lines_codes = _detect_strobed_codes(entry=entry, trace=words, timestamps=packet_indices)
            elif "on_pattern" in detection:
                onsets, durations, lines_codes = _detect_pattern_changes(
                    entry=entry, trace=words, timestamps=packet_indices
                )
            else:
                onsets, durations, line_payload = _detect_occurrences(
                    entry=entry, trace=words, timestamps=packet_indices
                )
            onset_indices = onsets.astype("int64")
            if durations is not None:
                end_indices = np.where(np.isnan(durations), -1, onsets + np.nan_to_num(durations)).astype("int64")

        payload = line_payload if lines_codes is None else {"lines_code": lines_codes}
        durations = None
        if end_indices is not None:
            # An event left open has no closing packet, so its duration is not known.
            closed = end_indices >= 0
            durations = np.full(len(onset_indices), np.nan)
            durations[closed] = timestamps[end_indices[closed]] - timestamps[onset_indices[closed]]
        return _EventsData(
            event_type_id="digital_inputs",
            timestamps=timestamps[onset_indices],
            durations=durations,
            payload=payload,
        )


def _check_detection(entry_name: str, detection: dict, capture_mode: str | None) -> None:
    """Refuse a ``event_detection`` the capture mode of the digital input port cannot support."""
    if capture_mode is None:
        raise ValueError(
            f"Event extraction entry {entry_name!r} detects events on the lines of the digital input port, which "
            "needs 'digital_inputs_capture_mode'. The event file does not record how Central captured the port."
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
            f"Event extraction entry {entry_name!r} uses 'event_detection' in capture mode {capture_mode!r}, "
            "where each packet is already a word captured at a strobe. Use 'event_selection' on 'unparsed_data' "
            "instead, with one entry per word."
        )
    raise ValueError(
        f"Event extraction entry {entry_name!r} uses 'event_detection' in capture mode {capture_mode!r}, "
        "which the interface does not read yet."
    )

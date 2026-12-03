"""Interface for the digital input events of a Blackrock event file (``.nev``)."""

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

# The payload fields of an event on the digital input port, each with its description. The column is named after
# the field. The first two are the fields of a packet, and the code is added when events are detected.
_COLUMN_DESCRIPTIONS = {
    "unparsed_data": "The native digital input value stored in this packet. Its interpretation depends on capture mode.",
    "insertion_reason": (
        "Why the packet was written: the data lines of the digital input changed, or its strobe pin rose."
    ),
    "event_code": "The code the selected lines formed at the event, the line detection.lines[k] supplying bit k.",
}

# The words the reader gives for the insertion reason of a packet, each with its meaning. A value the file
# specification marks as reserved reads ``reserved_<number>`` and takes the meaning below them.
_INSERTION_REASON_MEANINGS = {
    "data_lines_changed": "One or more data lines of the digital input changed.",
    "strobe_pin_rose": "The strobe pin of the digital input rose and the data lines were read at that moment.",
    "serial_byte_received": "A byte arrived at the serial input.",
}
_RESERVED_INSERTION_REASON_MEANING = (
    "The file specification marks this value as reserved. What produced the packet is not known."
)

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
    """Data interface for the digital input events of a Blackrock event file (``.nev``).

    The packets of the 16-bit digital input port are the source ``digital_inputs``. By default they are written as
    one ``pynwb.event.EventsTable`` in ``nwbfile.events``, one row per packet, with the digital input value
    (``unparsed_data``) and the ``insertion_reason`` of the packet as columns. The other kinds of event
    packet in the file, such as comments and recording events, are not read.

    The stored digital input value depends on the capture mode. It can contain the states of the port lines
    or identify the lines that changed in one direction. The interface preserves the value as stored, and reads
    events on the lines of the port only when the capture mode is stated.

    The times are the packet timestamps divided by the timestamp resolution of the file, as the recording and
    sorting interfaces time the same file.
    """

    display_name = "Blackrock Events"
    keywords = ("events", "Blackrock", "TTL")
    associated_suffixes = (".nev",)
    info = "Interface for converting the digital input events of Blackrock event files."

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
        """Initialize reading of the digital input events of a Blackrock event file.

        Parameters
        ----------
        file_path : FilePath
            Path to the Blackrock event file (``.nev``).
        event_extraction_configuration : dict, optional
            Entries keyed by the event type identifier, each on the source ``"digital_inputs"``. ``separation``
            makes one event type per value of a payload field, for example
            ``{"by_payload_fields": ["unparsed_data"]}`` for words captured at a strobe. ``detection`` reads events
            on the lines of the port, bit ``k`` being line ``k``, and needs ``digital_inputs_capture_mode``. With
            ``"16-bit on bit changes"`` every packet holds
            the state of the port, and ``on_change``, ``on_code_change``, ``on_strobe`` and ``on_pattern`` all
            apply. The first packet has no earlier state to change from, so it is never an event. With
            ``"16-bit on rising edge"`` or ``"16-bit on falling edge"`` a packet holds only the lines that changed,
            and ``on_change`` reads one line in the recorded direction.
            If None (default), the packets of the port are written as one table.
        digital_inputs_capture_mode : str, optional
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
        if len(self._events.digital_events) == 0:
            raise ValueError(f"'{self._events.file_path.name}' holds no digital input packets.")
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
        available_sources = {"digital_inputs": {"supported_operations": ["detection", "separation"]}}
        configuration = self._resolve_event_sources(event_extraction_configuration, available_sources)
        for entry_name, entry in (configuration or {}).items():
            if "detection" in entry:
                _check_detection(entry_name, entry["detection"], digital_inputs_capture_mode)
        self._event_extraction_configuration = configuration
        self._digital_inputs_capture_mode = digital_inputs_capture_mode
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
            ``["digital_inputs"]`` when the file holds at least one digital input packet, and an empty list
            otherwise.
        """
        events = read_event_file(file_path)
        return ["digital_inputs"] if len(events.digital_events) > 0 else []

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
            entry = {"event_name": event_type_source_id}
            if events.payload:
                entry["columns"] = {
                    field_source_id: {
                        "column_name": field_source_id,
                        "description": _COLUMN_DESCRIPTIONS[field_source_id],
                    }
                    for field_source_id in events.payload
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
            metadata["Events"][self.metadata_key]["event_types"][event_type_source_id] = entry
        return metadata

    def _get_events_data_dict(self) -> dict[str, _EventsData]:
        """Read the packets of the port, detect and separate as configured, cached after the first call."""
        if self._events_data_dict is not None:
            return self._events_data_dict

        configuration = self._event_extraction_configuration
        if configuration is None:
            self._events_data_dict = {"digital_inputs": self._read_packets()}
            return self._events_data_dict

        events_data_dict = {}
        entry_by_event_type = {}
        for entry_name, entry in configuration.items():
            if "detection" in entry:
                events = self._detect_on_digital_inputs(entry)
            else:
                events = self._read_packets()
            separated = _separate_events({entry_name: entry}, {entry_name: events})
            for event_type_source_id, event_type_events in separated.items():
                if event_type_source_id in events_data_dict:
                    raise ValueError(
                        f"Event extraction entries {entry_by_event_type[event_type_source_id]!r} and {entry_name!r} "
                        f"both produce event type {event_type_source_id!r}. Rename one of the entries."
                    )
                events_data_dict[event_type_source_id] = event_type_events
                entry_by_event_type[event_type_source_id] = entry_name
        self._events_data_dict = events_data_dict
        return self._events_data_dict

    def _read_packets(self) -> _EventsData:
        """The packets of the digital input port, one occurrence each, with the fields of the packet as payload."""
        packets = self._events.digital_events
        payload = dict(unparsed_data=packets["value"], insertion_reason=packets["insertion_reason"])
        timestamps = packets["timestamp"] / self._events.timestamp_resolution
        return _EventsData(event_type_source_id="digital_inputs", timestamps=timestamps, payload=payload)

    def _detect_on_digital_inputs(self, entry: dict) -> _EventsData:
        """Read the events of a ``detection`` entry on the lines of the digital input port.

        The detection runs on the packets in their order, so each event is found at the index of the packet that
        starts it, and of the packet that ends it for an event with a duration. Those packets give the event its
        times, and the packet that starts it gives its insertion reason.
        """
        packets = self._events.digital_events
        words = packets["value"]
        reasons = packets["insertion_reason"]
        timestamps = packets["timestamp"] / self._events.timestamp_resolution
        detection = entry["detection"]

        event_codes = None
        end_indices = None
        recorded_direction = _EDGE_CAPTURE_MODES.get(self._digital_inputs_capture_mode)
        if recorded_direction is not None:
            # A packet holds only the lines that changed in the recorded direction, so every packet holding the
            # line is one change of it.
            line = detection["lines"][0]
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
        payload["insertion_reason"] = reasons[onset_indices]
        durations = None
        if end_indices is not None:
            # An event left open has no closing packet, so its duration is not known.
            closed = end_indices >= 0
            durations = np.full(len(onset_indices), np.nan)
            durations[closed] = timestamps[end_indices[closed]] - timestamps[onset_indices[closed]]
        return _EventsData(
            event_type_source_id="digital_inputs",
            timestamps=timestamps[onset_indices],
            durations=durations,
            payload=payload,
        )


def _check_detection(entry_name: str, detection: dict, capture_mode: str | None) -> None:
    """Refuse a ``detection`` the capture mode of the digital input port cannot support."""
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
            f"Event extraction entry {entry_name!r} uses 'detection' in capture mode {capture_mode!r}, where each "
            "packet is already a word captured at a strobe. Use 'separation' with "
            "{'by_payload_fields': ['unparsed_data']} to make one event type per word."
        )
    raise ValueError(
        f"Event extraction entry {entry_name!r} uses 'detection' in capture mode {capture_mode!r}, which the "
        "interface does not read yet."
    )

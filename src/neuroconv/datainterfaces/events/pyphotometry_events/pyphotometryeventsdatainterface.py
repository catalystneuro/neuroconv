"""Interface for discrete events (digital IO) from pyPhotometry ``.ppd`` recordings."""

import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from pydantic import FilePath, validate_call

from ..baseeventsinterface import BaseEventsInterface, _EventsData
from ...fiber_photometry.pyphotometry._file_reader import _digital_input_count, _get_layout, _read_header, _read_ppd
from ....tools.events import _on_change_columns, _translate_detection_configuration
from ....tools.signal_processing import _detect_occurrences
from ....utils import DeepDict


class PyPhotometryEventsInterface(BaseEventsInterface):
    """Convert discrete events (digital IO) from pyPhotometry ``.ppd`` recordings to NWB.

    The lines are the board's digital inputs, named ``digital_1`` and ``digital_2`` the way pyPhotometry's
    own reader names them. They are sampled rather than logged, so an event's time is only as precise as
    the sampling rate, 7.7 ms at 130 Hz, and the two lines are not sampled at the same instant but half a
    sample period apart. A recording carries both lines except in ``3EX_2EM_pulsed``, where the board uses
    the second one to drive its third LED.

    The two lines form one source, ``"digital"``, and a line is addressed by its position on it, counted from
    0, so ``digital_1`` is line 0. Which events come off a line is set by ``event_extraction_configuration``.
    Each event type is written as its own ``pynwb.event.EventsTable`` into ``nwbfile.events``. By default
    every line is read as a high pulse (each rising edge is an event onset, its duration the span to the next
    falling edge). A line that never toggles gets no table, so a default run reads the lines when the interface
    is constructed. ``session_start_time`` and ``subject_id`` are read from the header's ``date_time`` and
    ``subject_ID``.

    The fluorescence in the same recording is a separate interface,
    :class:`.PyPhotometryFiberPhotometryInterface`; put both in a converter of your own to write a
    recording whole.
    """

    keywords = ("events", "pyPhotometry")
    display_name = "pyPhotometry Events"
    info = "Data Interface for converting discrete events (digital IO) from pyPhotometry recordings."
    associated_suffixes = (".ppd",)

    @validate_call
    def __init__(
        self,
        file_path: FilePath,
        *,
        event_extraction_configuration: dict[str, dict] | None = None,
        detection_configuration: dict | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """Initialize the PyPhotometryEventsInterface.

        Parameters
        ----------
        file_path : FilePath
            Path to the ``.ppd`` file.
        event_extraction_configuration : dict, optional
            Entries keyed by the event type identifier. Each entry picks one line of the ``"digital"`` source
            in ``detection={"lines": [line], ...}`` and says which changes are events with ``on_change``, for
            example ``{"camera": {"event_source": "digital", "detection": {"lines": [0], "on_change": {"onset":
            "rising"}}}}``. A line is counted from 0, so ``digital_1`` is line 0.

            If None (default), every line the file carries with events becomes an event type named after the
            line (``digital_1``), read from each rising change to the next falling change, so each event is one
            high pulse with its duration. This assumes an active-high line.
        detection_configuration : dict, optional
            Deprecated and will be removed in v0.13.0. Use ``event_extraction_configuration`` instead.
            The released shape, keyed by the line's name, is translated to an
            ``event_extraction_configuration`` with the same event type identifiers.
        metadata_key : str, optional
            The key under ``metadata["Events"]`` that namespaces this interface's events metadata.
            If None (default), ``"pyphotometry_events"`` is used.
        verbose : bool, optional
            Whether to print status messages, default = False.
        """
        self.metadata_key = metadata_key or "pyphotometry_events"
        # Read once and kept: a photometry session is small enough to hold, and separating the words
        # into signals is what tells us which lines the file carries.
        self._recording = _read_ppd(file_path)
        # line position on the "digital" source -> the line, for every line the file carries.
        self._digital_signals = {
            digital_signal.digital_input: digital_signal for digital_signal in self._recording.digital_signals
        }

        if detection_configuration is not None:
            if event_extraction_configuration is not None:
                raise ValueError(
                    "Pass 'event_extraction_configuration' or the deprecated 'detection_configuration', not both."
                )
            warnings.warn(
                "'detection_configuration' is deprecated and will be removed in v0.13.0. "
                "Use 'event_extraction_configuration' instead.",
                FutureWarning,
                stacklevel=2,
            )
            line_addresses = {
                self._signal_source_id(digital_signal): ("digital", line)
                for line, digital_signal in self._digital_signals.items()
            }
            event_extraction_configuration = _translate_detection_configuration(detection_configuration, line_addresses)
        default_configuration = event_extraction_configuration is None
        if default_configuration:
            event_extraction_configuration = {
                self._signal_source_id(digital_signal): {
                    "event_source": "digital",
                    "detection": {"lines": [line], "on_change": {"onset": "rising", "end": "falling"}},
                }
                for line, digital_signal in self._digital_signals.items()
            }

        available_sources = {"digital": {"supported_operations": ["detection"]}} if self._digital_signals else {}
        configuration = self._resolve_event_sources(event_extraction_configuration, available_sources)
        for entry_name, entry in configuration.items():
            line = entry["detection"]["lines"][0]
            if line not in self._digital_signals:
                raise ValueError(
                    f"Event extraction entry {entry_name!r} reads line {line} of 'digital', which the file did "
                    f"not record. Recorded lines: {sorted(self._digital_signals)}."
                )
        self._event_extraction_configuration = configuration

        events_data_dict = None
        if default_configuration:
            # With no configuration a line gets a table only when it has events, so the lines are read here.
            self._events_data_dict = None
            events_data_dict = {
                event_type_source_id: events
                for event_type_source_id, events in self._get_events_data_dict().items()
                if len(events.timestamps)
            }
            self._event_extraction_configuration = {
                event_type_source_id: configuration[event_type_source_id] for event_type_source_id in events_data_dict
            }

        super().__init__(
            file_path=file_path,
            event_extraction_configuration=event_extraction_configuration,
            verbose=verbose,
        )
        # The base class empties the cache, so the events of a default run are kept instead of read again.
        self._events_data_dict = events_data_dict

    @classmethod
    def get_available_event_sources(cls, file_path: FilePath) -> list[str]:
        """List the digital port when the acquisition mode records any digital inputs."""
        with Path(file_path).open("rb") as stream:
            header = _read_header(stream)
        return ["digital"] if _digital_input_count(header, _get_layout(header)) > 0 else []

    def get_event_type_source_ids(self) -> list[str]:
        """The event types the configuration names, read from nothing."""
        return list(self._event_extraction_configuration)

    @staticmethod
    def _signal_source_id(digital_signal) -> str:
        """Name a line after the digital input it came off, counting from one as the vendor does."""
        return f"digital_{digital_signal.digital_input + 1}"

    def get_metadata(self) -> DeepDict:
        """
        Get metadata for the PyPhotometryEventsInterface.

        ``NWBFile/session_start_time`` is populated from the header's ``date_time`` and
        ``Subject/subject_id`` from its ``subject_ID``, both of which every header generation carries.

        Returns
        -------
        DeepDict
            The metadata dictionary for this interface.
        """
        metadata = super().get_metadata()
        date_time = self._recording.header.get("date_time")
        if date_time is not None:
            metadata["NWBFile"]["session_start_time"] = datetime.fromisoformat(date_time)
        # The identifier typed into the acquisition GUI, and the only thing a .ppd says about the animal.
        # Every header generation carries the field, so an empty one means it was left blank rather than
        # that the format lacks it.
        subject_id = self._recording.header.get("subject_ID")
        if subject_id:
            metadata["Subject"]["subject_id"] = subject_id

        # Each event_type_source_id resolved from the configuration is its own event type, and event_name
        # (the human-facing label) defaults to that identifier. A .ppd carries no meaning for a line, not
        # even a label, so only the name and the columns of the change are seeded here. With a configuration
        # the entries come from it, also for a line that never fired. With no configuration they are the lines
        # with events, read when the interface was constructed.
        for event_type_source_id in self.get_event_type_source_ids():
            metadata["Events"][self.metadata_key]["event_types"][event_type_source_id] = {
                "event_name": event_type_source_id,
                "columns": _on_change_columns(self._event_extraction_configuration[event_type_source_id]),
            }
        return metadata

    def _get_events_data_dict(self) -> dict[str, _EventsData]:
        """Read the line of each entry, detect its events and emit one :class:`_EventsData`, cached.

        Each line is read against its own clock. An event type with no event (a line that never toggles)
        keeps its entry with empty timestamps, which the writer renders as a zero-row table.
        """
        if self._events_data_dict is not None:
            return self._events_data_dict

        events_data_dict = {}
        for event_type_source_id, entry in self._event_extraction_configuration.items():
            line = entry["detection"]["lines"][0]
            digital_signal = self._digital_signals[line]

            # A .ppd stores no clock, only a rate, and each line starts when the analog input it shares a
            # slot with does. The clock is handed over as a function of sample so only the samples the
            # events landed on are read, rather than materialising one timestamp per sample to index a
            # few dozen of them.
            def read_clock(samples, digital_signal=digital_signal):
                return digital_signal.starting_time_in_seconds + np.asarray(samples) / digital_signal.rate_in_hz

            # The reader hands each line over as its own 0/1 signal. Placing it back at its position on the
            # source lets the entry address the line as it would in a word.
            word = np.asarray(digital_signal.data).astype("uint8") << line
            onsets, durations, payload = _detect_occurrences(entry=entry, trace=word, timestamps=read_clock)
            events_data_dict[event_type_source_id] = _EventsData(
                event_type_source_id=event_type_source_id,
                timestamps=onsets,
                durations=durations,
                payload=payload,
            )

        self._events_data_dict = events_data_dict
        return self._events_data_dict

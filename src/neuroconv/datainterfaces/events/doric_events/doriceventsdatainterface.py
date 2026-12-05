"""Interface for discrete events (digital IO) from Doric Neuroscience Studio ``.doric`` files."""

import re
import warnings
from datetime import datetime

import numpy as np
from pydantic import FilePath, validate_call

from neuroconv.utils import DeepDict

from ..baseeventsinterface import BaseEventsInterface, _EventsData
from ....tools.events import _on_change_columns, _translate_detection_configuration
from ....tools.signal_processing import _detect_occurrences


def _doric_line_address(line_name: str) -> tuple[str, int]:
    """Return the source that reads a Doric digital line and the line's position on it.

    The numbered lines form one port, ``DigitalIO``. Doric numbers them from 1 and a position counts from 0,
    so ``DigitalCh1`` is line 0. A line Doric names on its own (``Camera1``) is a source with one line.
    """
    match = re.fullmatch(r"(?:DigitalCh|DIO|DI--O-|DI/O-)(\d+)", line_name, flags=re.IGNORECASE)
    if match:
        return "DigitalIO", int(match.group(1)) - 1
    return line_name, 0


class DoricEventsInterface(BaseEventsInterface):
    """Convert discrete events (digital IO) from Doric Neuroscience Studio ``.doric`` files to NWB.

    A ``.doric`` file records digital IO lines (e.g. a camera-exposure TTL, a behavior trigger) as
    sampled ``0``/``1`` traces. The numbered lines (``DigitalCh1``, ``DIO01``, ``DI--O-1``) form one source,
    ``DigitalIO``, and a line Doric names on its own (``Camera1``) is a source with one line. The events
    derived from a line are set by ``event_extraction_configuration``. Each event type is written as its own
    ``pynwb.event.EventsTable`` into ``nwbfile.events``. By default every line is read as a high pulse
    (each rising edge is an event onset, its duration the span to the next falling edge).
    A line that never toggles gets no table, so a default run reads every line when the interface is
    constructed. ``session_start_time`` is read from the file's ``Created`` attribute when present.

    Both ``.doric`` HDF5 generations are read: the modern layout (root group ``DataAcquisition``, digital
    lines in ``DigitalIO`` groups) and the legacy "EPConsole" layout (root group ``Traces``, digital lines
    the ``DI--O-*`` streams under each console). The DoricStudio CSV export is handled by
    :class:`.DoricCSVEventsInterface`.
    """

    keywords = ("events", "Doric")
    display_name = "DoricEvents"
    info = "Data Interface for converting discrete events (digital IO) from Doric Neuroscience Studio files."
    associated_suffixes = ("doric",)
    # strptime format of the .doric HDF5 "Created" attribute, parsed for session_start_time.
    _session_start_time_format = "%a %b %d %H:%M:%S %Y"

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
        """Initialize the DoricEventsInterface.

        Parameters
        ----------
        file_path : FilePath
            Path to the ``.doric`` HDF5 file.
        event_extraction_configuration : dict, optional
            Entries keyed by the event type identifier. Each entry names a source in ``event_source``, picks one of
            its lines in ``detection={"lines": [line], ...}`` and says which changes are events with
            ``on_change``, for example ``{"camera": {"event_source": "Camera1", "detection": {"lines": [0],
            "on_change": {"onset": "rising"}}}}``. A numbered line is counted from 0 on ``DigitalIO``, so
            ``DigitalCh1`` is line 0, and a line Doric names on its own is line 0 of its source.
            ``get_available_event_sources`` lists the sources in a file.

            If None (default), every line with events becomes an event type named after the line in the file
            (``DigitalCh1``), read from each rising change to the next falling change, so each event is one
            high pulse with its duration. This assumes an active-high line.
        detection_configuration : dict, optional
            Deprecated and will be removed in v0.13.0. Use ``event_extraction_configuration`` instead.
            The released shape, keyed by the line's name, is translated to an
            ``event_extraction_configuration`` with the same event type identifiers.
        metadata_key : str, optional
            The key under ``metadata["Events"]`` that namespaces this interface's events metadata.
            If None (default), ``"doric_events"`` is used.
        verbose : bool, optional
            Whether to print status messages, default = False.
        """
        self.metadata_key = metadata_key or "doric_events"
        # The default reads the lines before the base class stores `source_data`.
        self._file_path = file_path
        # source -> {line position: (line name, its data and time paths)}.
        self._source_lines = self._get_source_lines(file_path)
        line_addresses = {
            line_name: (source, line)
            for source, lines in self._source_lines.items()
            for line, (line_name, _) in lines.items()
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
            event_extraction_configuration = _translate_detection_configuration(detection_configuration, line_addresses)
        default_configuration = event_extraction_configuration is None
        if default_configuration:
            event_extraction_configuration = {
                line_name: {
                    "event_source": source,
                    "detection": {"lines": [line], "on_change": {"onset": "rising", "end": "falling"}},
                }
                for line_name, (source, line) in line_addresses.items()
            }

        available_sources = {source: {"supported_operations": ["detection"]} for source in self._source_lines}
        configuration = self._resolve_event_sources(event_extraction_configuration, available_sources)
        for entry_name, entry in configuration.items():
            source = entry["event_source"]
            line = entry["detection"]["lines"][0]
            if line not in self._source_lines[source]:
                raise ValueError(
                    f"Event extraction entry {entry_name!r} reads line {line} of {source!r}, which the file did "
                    f"not record. Recorded lines: {sorted(self._source_lines[source])}."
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

    def get_event_type_source_ids(self) -> list[str]:
        """The event types the configuration names, read from nothing."""
        return list(self._event_extraction_configuration)

    @classmethod
    def get_available_event_sources(cls, file_path: FilePath) -> list[str]:
        """Group numbered lines into a port and retain the console's individually named signals."""
        return list(cls._get_source_lines(file_path))

    @classmethod
    def _get_source_lines(cls, file_path) -> dict[str, dict[int, tuple[str, dict]]]:
        """Return ``source -> {line position: (line name, paths)}`` for every digital line in the file.

        A file with several recording groups prefixes each source with its group.
        """
        signals = cls._get_signal_paths(file_path)
        groups = {group for group, line_name in signals}
        source_lines = {}
        for (group, line_name), paths in signals.items():
            source, line = _doric_line_address(line_name)
            if len(groups) > 1:
                source = f"{group}/{source}"
            source_lines.setdefault(source, {})[line] = (line_name, paths)
        return source_lines

    @staticmethod
    def _get_signal_paths(file_path) -> dict[tuple[str, str], dict]:
        """Return the paths of each line, keyed by recording group and line name.

        Dispatches on the root group to cover both ``.doric`` generations: ``DataAcquisition`` is the
        modern layout and ``Traces`` is the legacy "EPConsole" one (the two are named after the root
        group, matching the ``root_is_data_acquisition`` / ``root_is_traces`` test fixtures). In both, a
        digital line's name is its ``signal_source_id`` (identity-in-header, e.g. ``Camera1``,
        ``DI--O-1``), and the layout is what makes every discovered signal a digital line, settled
        structurally with no data read.
        """
        import h5py

        with h5py.File(file_path, "r") as f:
            if "DataAcquisition" in f:
                return DoricEventsInterface._discover_signals_in_root_is_data_acquisition_format(f)
            if "Traces" in f:
                return DoricEventsInterface._discover_signals_in_root_is_traces_format(f)
        return {}

    @staticmethod
    def _discover_signals_in_root_is_data_acquisition_format(f) -> dict[tuple[str, str], dict]:
        """Digital lines of the modern ``DataAcquisition`` layout, keyed by recording group and line.

        Walks for ``DigitalIO`` groups (leaf name ``DigitalIO`` holding a ``Time`` dataset); each non-Time
        1-D dataset is a digital line at ``DataAcquisition/<group>/<line>``, keyed by its dataset name
        (e.g. ``Camera1``).
        """
        import h5py

        available_signals = {}

        def _visit(name: str, obj) -> None:
            if not isinstance(obj, h5py.Group):
                return
            if name.rsplit("/", 1)[-1] != "DigitalIO" or "Time" not in obj:
                return
            for key in obj:
                if key == "Time":
                    continue
                item = obj[key]
                if isinstance(item, h5py.Dataset) and item.ndim == 1:
                    # The digital line's name is its signal_source_id (identity-in-header).
                    available_signals[name.removesuffix("/DigitalIO"), key] = {
                        "kind": "line",
                        "data_path": f"DataAcquisition/{name}/{key}",
                        "time_path": f"DataAcquisition/{name}/Time",
                    }

        f["DataAcquisition"].visititems(_visit)
        return available_signals

    @staticmethod
    def _discover_signals_in_root_is_traces_format(f) -> dict[tuple[str, str], dict]:
        """Digital lines of the legacy "EPConsole" ``Traces`` layout, keyed by console and line.

        Each stream nests as ``Traces/<console>/<stream>/<stream>`` and the console's shared time base is
        the single dataset in its sibling ``Time(s)`` group. Digital lines are the streams named
        ``DI--O-*`` (there is no ``DigitalIO`` group here), keyed by the stream name (e.g. ``DI--O-1``).
        """
        import h5py

        available_signals = {}
        for console_name, console in f["Traces"].items():
            if not isinstance(console, h5py.Group):
                continue
            time_group = console.get("Time(s)")
            if not isinstance(time_group, h5py.Group):
                continue
            time_key = next(iter(time_group), None)  # e.g. "Console_time(s)"
            if time_key is None:
                continue
            time_path = f"Traces/{console_name}/Time(s)/{time_key}"
            for stream_name, stream in console.items():
                if not (isinstance(stream, h5py.Group) and stream_name.startswith("DI--O")):
                    continue
                line = stream.get(stream_name)  # the same-named nested dataset holds the trace
                if isinstance(line, h5py.Dataset) and line.ndim == 1:
                    available_signals[console_name, stream_name] = {
                        "kind": "line",
                        "data_path": f"Traces/{console_name}/{stream_name}/{stream_name}",
                        "time_path": time_path,
                    }
        return available_signals

    def _get_session_start_time(self) -> datetime | None:
        """Parse the session start time from the file's ``Created`` attribute, if present."""
        import h5py

        with h5py.File(self.source_data["file_path"], "r") as f:
            session_start_time_string = f.attrs.get("Created", "")
        if not session_start_time_string:
            return None
        try:
            return datetime.strptime(session_start_time_string, self._session_start_time_format)
        except ValueError:
            warnings.warn(
                f"Could not parse 'Created' attribute from .doric file (got {session_start_time_string!r}). "
                f"Expected format: '{self._session_start_time_format}'. Session start time will not be set automatically."
            )
            return None

    def get_metadata(self) -> DeepDict:
        """
        Get metadata for the DoricEventsInterface.

        ``NWBFile/session_start_time`` is populated from the file's ``Created`` attribute when present.

        Returns
        -------
        DeepDict
            The metadata dictionary for this interface.
        """
        metadata = super().get_metadata()
        session_start_time = self._get_session_start_time()
        if session_start_time is not None:
            metadata["NWBFile"]["session_start_time"] = session_start_time

        # Each event_type_source_id resolved from the configuration is its own event type, and event_name
        # (the human-facing label) defaults to that identifier. A .doric file ships no meaning for a line,
        # so only the name and the columns of the change are seeded here. With a configuration the entries
        # come from it and no line is read: the event types are what was asked for, also a line that never
        # fired. With no configuration they are the lines with events, read when the interface was constructed.
        for event_type_source_id in self.get_event_type_source_ids():
            metadata["Events"][self.metadata_key]["event_types"][event_type_source_id] = {
                "event_name": event_type_source_id,
                "columns": _on_change_columns(self._event_extraction_configuration[event_type_source_id]),
            }
        return metadata

    def _get_events_data_dict(self) -> dict[str, _EventsData]:
        """Read the line of each entry, detect its events and emit one :class:`_EventsData`, cached.

        Onset and offset samples are indexed into the line's ``Time`` dataset, so a duration is the elapsed
        clock time between the two changes. An event type with no event (a constant line, or one that never
        opens) keeps its entry with empty timestamps, which the writer renders as a zero-row table.
        """
        if self._events_data_dict is not None:
            return self._events_data_dict

        import h5py

        events_data_dict = {}
        with h5py.File(self._file_path, "r") as f:
            for event_type_source_id, entry in self._event_extraction_configuration.items():
                line = entry["detection"]["lines"][0]
                _, paths = self._source_lines[entry["event_source"]][line]
                # Doric stores each line as its own 0/1 dataset. Placing it back at its position on the
                # source lets the entry address the line as it would in a word.
                word = np.asarray(f[paths["data_path"]][:]).astype("uint64") << line
                onsets, durations, payload = _detect_occurrences(
                    entry=entry,
                    trace=word,
                    timestamps=np.asarray(f[paths["time_path"]][:], dtype="float64"),
                )
                events_data_dict[event_type_source_id] = _EventsData(
                    event_type_source_id=event_type_source_id,
                    timestamps=onsets,
                    durations=durations,
                    payload=payload,
                )

        self._events_data_dict = events_data_dict
        return self._events_data_dict

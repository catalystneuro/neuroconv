"""Interface for discrete events (digital IO) from Doric Neuroscience Studio CSV exports."""

import warnings

from pydantic import FilePath, validate_call

from neuroconv.utils import DeepDict

from .doriceventsdatainterface import _doric_line_address
from ..baseeventsinterface import BaseEventsInterface, _EventsData
from ....tools.events import _on_change_columns, _translate_detection_configuration
from ....tools.signal_processing import _detect_occurrences


class DoricCSVEventsInterface(BaseEventsInterface):
    """Convert discrete events from a Doric Neuroscience Studio CSV export to NWB.

    A DoricStudio CSV export stores its channels under a grouped two-row header: the first row names
    each channel's group (e.g. ``Analog In. | Ch.1``, ``Digital I/O | Ch.1``) and the second row names
    each column (e.g. ``Time(s)``, ``DI/O-1``). The digital IO lines (the columns whose group is
    ``Digital I/O``) are sampled ``0``/``1`` traces on the shared ``Time(s)`` clock. The numbered lines
    (``DI/O-1``) form one source, ``DigitalIO``, as in :class:`.DoricEventsInterface`, and the events
    derived from a line are set by ``event_extraction_configuration``. Each event type is written as its own
    ``pynwb.event.EventsTable`` into ``nwbfile.events``. By default every line is read as a high pulse (each
    rising edge is an event onset, its duration the span to the next falling edge). A line that never toggles gets no
    table, so a default run reads every line when the interface is constructed.

    This reads the DoricStudio CSV export only; the ``.doric`` HDF5 layouts are handled by
    :class:`.DoricEventsInterface`. The CSV export carries no session start time, so the user must
    supply ``NWBFile/session_start_time`` via editable metadata.
    """

    keywords = ("events", "Doric")
    display_name = "DoricCSVEvents"
    info = "Data Interface for converting discrete events (digital IO) from Doric Neuroscience Studio CSV exports."
    associated_suffixes = ("csv",)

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
        """Initialize the DoricCSVEventsInterface.

        Parameters
        ----------
        file_path : FilePath
            Path to the DoricStudio CSV export.
        event_extraction_configuration : dict, optional
            Entries keyed by the event type identifier. Each entry names a source in ``event_source``, picks one of
            its lines in ``detection={"lines": [line], ...}`` and says which changes are events with
            ``on_change``, for example ``{"ttl": {"event_source": "DigitalIO", "detection": {"lines": [0],
            "on_change": {"onset": "rising"}}}}``. A numbered line is counted from 0 on ``DigitalIO``, so
            ``DI/O-1`` is line 0. ``get_available_event_sources`` lists the sources in a file.

            If None (default), every line with events becomes an event type named after its column (``DI/O-1``), read
            from each rising change to the next falling change, so each event is one high pulse with its
            duration. This assumes an active-high line.
        detection_configuration : dict, optional
            Deprecated and will be removed in v0.13.0. Use ``event_extraction_configuration`` instead.
            The released shape, keyed by the column name, is translated to an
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
        self._time_column, digital_columns = self._discover_columns(file_path)
        # source -> {line position: column}.
        self._source_lines = self._get_source_lines(digital_columns)
        line_addresses = {
            str(column[1]): (source, line)
            for source, lines in self._source_lines.items()
            for line, column in lines.items()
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
                column_name: {
                    "event_source": source,
                    "detection": {"lines": [line], "on_change": {"onset": "rising", "end": "falling"}},
                }
                for column_name, (source, line) in line_addresses.items()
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

    @classmethod
    def get_available_event_sources(cls, file_path: FilePath) -> list[str]:
        """List the numbered digital port and any separately named signals in the two-row header."""
        _, digital_columns = cls._discover_columns(file_path)
        return list(cls._get_source_lines(digital_columns))

    @staticmethod
    def _get_source_lines(digital_columns: list) -> dict[str, dict[int, tuple]]:
        """Return ``source -> {line position: column}`` for the digital columns of the header."""
        source_lines = {}
        for column in digital_columns:
            source, line = _doric_line_address(str(column[1]))
            source_lines.setdefault(source, {})[line] = column
        return source_lines

    def get_event_type_source_ids(self) -> list[str]:
        """The event types the configuration names, read from nothing."""
        return list(self._event_extraction_configuration)

    @staticmethod
    def _read_doric_csv(file_path):
        """Read the DoricStudio two-row-header CSV into a DataFrame with ``(group, name)`` MultiIndex columns.

        DoricStudio writes a trailing comma on the header rows, so the header has one more field than the
        data. Reading the two header rows and the data separately (each a consistent width) sidesteps
        pandas' header/data length-mismatch warning; the MultiIndex is then trimmed to the data's column
        count, dropping the phantom trailing column that comma leaves behind.
        """
        import pandas as pd

        header_rows = pd.read_csv(file_path, header=None, nrows=2, dtype=str)  # the (group, name) header rows
        data = pd.read_csv(file_path, header=None, skiprows=2)  # data only -> no header/data length mismatch
        width = data.shape[1]
        data.columns = pd.MultiIndex.from_arrays([header_rows.iloc[0, :width], header_rows.iloc[1, :width]])
        return data

    @staticmethod
    def _discover_columns(file_path):
        """Return ``(time_column, [digital_columns])`` from the CSV's grouped two-row header.

        The columns are ``(group, name)`` pairs. The time column is the one whose name holds ``Time``
        (the shared ``Time(s)`` clock); the digital lines are the columns whose group is ``Digital I/O``.
        Analog columns (``Analog In.``/``Analog Out.``) and the trailing empty column are ignored. Each
        digital column's name (e.g. ``DI/O-1``) is its ``event_type_source_id`` (identity-in-header).
        """
        import pandas as pd

        header_rows = pd.read_csv(file_path, header=None, nrows=2, dtype=str)  # header only -> no length warning
        columns = list(zip(header_rows.iloc[0], header_rows.iloc[1]))
        time_columns = [column for column in columns if "time" in str(column[1]).lower()]
        digital_columns = [column for column in columns if "digital" in str(column[0]).lower()]
        time_column = time_columns[0] if time_columns else None
        return time_column, digital_columns

    def get_metadata(self) -> DeepDict:
        """
        Get metadata for the DoricCSVEventsInterface.

        The DoricStudio CSV export carries no session start time, so ``NWBFile/session_start_time`` is
        not populated here; the user must supply it via editable metadata.

        Returns
        -------
        DeepDict
            The metadata dictionary for this interface.
        """
        metadata = super().get_metadata()

        # Identity-in-header: each digital column name is its own event type. The column name is kept as
        # the event_type_source_id, but the human-facing event_name drops the "/" (an NWB object name
        # cannot contain a slash), so "DI/O-1" seeds a table named "DIO-1". With a configuration the entries
        # come from it and no line is read: the event types are what was asked for, also a line that never
        # fired. With no configuration they are the lines with events, read when the interface was constructed.
        for event_type_source_id in self.get_event_type_source_ids():
            metadata["Events"][self.metadata_key]["event_types"][event_type_source_id] = {
                "event_name": event_type_source_id.replace("/", ""),
                "columns": _on_change_columns(self._event_extraction_configuration[event_type_source_id]),
            }
        return metadata

    def _get_events_data_dict(self) -> dict[str, _EventsData]:
        """Read the line of each entry, detect its events and emit one :class:`_EventsData`, cached.

        Onset and offset samples are indexed into the shared ``Time(s)`` column, so a duration is the elapsed
        clock time between the two changes. A line that never toggles keeps its entry with empty timestamps,
        which the writer renders as a zero-row table.
        """
        if self._events_data_dict is not None:
            return self._events_data_dict

        dataframe = self._read_doric_csv(self._file_path)
        time = dataframe[self._time_column].to_numpy(dtype="float64")

        events_data_dict = {}
        for event_type_source_id, entry in self._event_extraction_configuration.items():
            line = entry["detection"]["lines"][0]
            column = self._source_lines[entry["event_source"]][line]
            # Each column holds one 0/1 line. Placing it back at its position on the source lets the entry
            # address the line as it would in a word.
            word = dataframe[column].to_numpy().astype("uint64") << line
            onsets, durations, payload = _detect_occurrences(entry=entry, trace=word, timestamps=time)
            events_data_dict[event_type_source_id] = _EventsData(
                event_type_source_id=event_type_source_id,
                timestamps=onsets,
                durations=durations,
                payload=payload,
            )

        self._events_data_dict = events_data_dict
        return self._events_data_dict

"""Interface for the Event and Marker variables of NeuroExplorer files (``.nex`` and ``.nex5``)."""

from pathlib import Path

from pydantic import FilePath, validate_call

from ._neuroexplorer_events_reader import _read_neuroexplorer_header, _read_variable
from ..baseeventsinterface import BaseEventsInterface, _EventsData
from ....tools.events import _separate_events
from ....utils import DeepDict


class NeuroExplorerEventsInterface(BaseEventsInterface):
    """Data interface for the Event and Marker variables of a NeuroExplorer ``.nex`` or ``.nex5`` file.

    By default each populated event source gets an ``EventsTable`` named after the variable.
    A Marker variable adds a column per stored field, preserving text (including leading zeros or spaces)
    or unsigned 32-bit integers.

    The times are the stored ticks divided by the file's timestamp frequency.
    """

    display_name = "NeuroExplorer Events"
    keywords = ("events", "NeuroExplorer", "markers")
    associated_suffixes = (".nex", ".nex5")
    info = "Interface for converting the Event and Marker variables of NeuroExplorer files."

    @validate_call
    def __init__(
        self,
        file_path: FilePath,
        *,
        event_extraction_configuration: dict[str, dict] | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """Initialize reading of the events of a NeuroExplorer file.

        Parameters
        ----------
        file_path : FilePath
            Path to the NeuroExplorer file (``.nex`` or ``.nex5``).
        event_extraction_configuration : dict, optional
            Entries keyed by event type identifier. Each entry names a variable in ``event_source``, as
            :meth:`get_available_event_sources` lists them. A Marker entry can select occurrences by stored
            field values, for example ``"event_selection": {"DIO": ["00001"]}``. Text and integer values use
            their original types. An explicitly requested variable with no occurrences gives an empty table.
            If None (default), each populated source gets its own table.
        metadata_key : str, optional
            The key under ``metadata["Events"]`` that namespaces this interface's events metadata.
            Defaults to the file stem.
        verbose : bool, default: False
            Whether to output verbose text.
        """
        self.metadata_key = metadata_key or Path(file_path).stem
        self._neuroexplorer_file = _read_neuroexplorer_header(file_path)
        available_sources = {
            name: {"supported_operations": ["event_selection"] if variable.kind == "marker" else []}
            for name, variable in self._neuroexplorer_file.variables.items()
        }
        configuration = self._resolve_event_sources(event_extraction_configuration, available_sources)
        if configuration is None:
            configuration = {
                name: {"event_source": name} for name in self._neuroexplorer_file.get_default_event_sources()
            }
        self._event_extraction_configuration = configuration
        super().__init__(
            file_path=file_path,
            event_extraction_configuration=event_extraction_configuration,
            metadata_key=metadata_key,
            verbose=verbose,
        )

    @classmethod
    @validate_call
    def get_available_event_sources(cls, file_path: FilePath) -> list[str]:
        """List the Event and Marker names, in the order of the file.

        Variables declared with no occurrences are listed too. ``FrameStart`` and ``FrameEnd`` are omitted
        when all of their timestamps are covered by the corresponding endpoints of the stored ``Frame`` intervals.

        Parameters
        ----------
        file_path : FilePath
            Path to the NeuroExplorer file (``.nex`` or ``.nex5``).

        Returns
        -------
        list of str
            The variable names.
        """
        return list(_read_neuroexplorer_header(file_path).variables)

    def get_event_type_ids(self) -> list[str]:
        return list(self._event_extraction_configuration)

    def get_metadata(self) -> DeepDict:
        metadata = super().get_metadata()
        event_types = metadata["Events"][self.metadata_key]["event_types"]
        for event_type_id, events in self._get_events_data_dict().items():
            entry = {"event_name": event_type_id}
            if events.payload:
                entry["columns"] = {field: {"column_name": field} for field in events.payload}
            event_types[event_type_id] = entry
        return metadata

    def _get_events_data_dict(self) -> dict[str, _EventsData]:
        """Read the variables as event types, cached after the first call."""
        if self._events_data_dict is not None:
            return self._events_data_dict

        configuration = self._event_extraction_configuration
        source_names = dict.fromkeys(entry["event_source"] for entry in configuration.values())
        sources = {name: self._read_source(name) for name in source_names}
        events_by_entry = {}
        for entry_name, entry in configuration.items():
            events = sources[entry["event_source"]]
            unknown_fields = sorted(entry.get("event_selection", {}).keys() - events.payload.keys())
            if unknown_fields:
                raise ValueError(
                    f"Event extraction entry {entry_name!r} selects on {unknown_fields}, which the marker "
                    f"{entry['event_source']!r} does not have. Its fields are {list(events.payload)}."
                )
            events_by_entry[entry_name] = events
        self._events_data_dict = _separate_events(configuration, events_by_entry)
        return self._events_data_dict

    def _read_source(self, source: str) -> _EventsData:
        timestamps, marker_fields = _read_variable(self._neuroexplorer_file, source)
        return _EventsData(event_type_id=source, timestamps=timestamps, payload=marker_fields)

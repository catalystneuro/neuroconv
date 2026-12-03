"""Interface for the events of a Neuralynx event file (``.nev``)."""

import numpy as np
from pydantic import FilePath, validate_call

from ..baseeventsinterface import BaseEventsInterface, _EventsData
from ...ecephys.neuralynx._neuralynx_events_reader import read_event_file
from ....tools.events import _separate_events
from ....utils import DeepDict

_EVENT_TYPE_SOURCE_ID = "event_records"

_COLUMNS = {
    "event_id": {
        "column_name": "event_id",
        "description": "The event id Cheetah or Pegasus wrote for the record, naming the kind of event.",
    },
    "ttl_value": {
        "column_name": "ttl_value",
        "description": "The value of the 16-bit TTL port written with the record, one bit per line.",
    },
    "event_string": {
        "column_name": "event_string",
        "description": "The event string of the record.",
    },
}


_DERIVED_COLUMNS = {
    "board": "The board number stated in the event string.",
    "port": "The port number stated in the event string.",
    "port_direction": "The direction, input or output, of the port as stated in the event string.",
}


class NeuralynxEventsInterface(BaseEventsInterface):
    """Data interface for the events of a Neuralynx event file (``.nev``).

    By default every record of the file is written, in file order, as one row of a single ``pynwb.event.EventsTable``
    in ``nwbfile.events``, with the record's ``event_id``, ``ttl_value`` and ``event_string`` as columns.
    ``event_extraction_configuration`` reads chosen sources as event types of their own instead.

    One table holds every record by default, in file order, as Neuralynx's own reader ``Nlx2MatEV`` returns them.

    The source of a TTL record is its text without the captured word, so the records of one port share it
    (``"TTL Input on AcqSystem1_0 board 0 port 3"``). An input the user named in Cheetah is a source under that name,
    told apart by its TTL value, since Cheetah writes the name when the named line rises. The records with no TTL value
    (recording starts and stops, typed comments, sleep scores) have no source yet, so they are written only in the
    default table. :meth:`get_available_event_sources` lists the sources.

    The times are the record timestamps, which count microseconds, in seconds.
    """

    display_name = "Neuralynx Events"
    keywords = ("events", "Neuralynx", "TTL")
    associated_suffixes = (".nev",)
    info = "Interface for converting the events of Neuralynx event files."

    @validate_call
    def __init__(
        self,
        file_path: FilePath,
        *,
        event_extraction_configuration: dict[str, dict] | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """Initialize reading of the events of a Neuralynx event file.

        Parameters
        ----------
        file_path : FilePath
            Path to the Neuralynx event file (``.nev``).
        event_extraction_configuration : dict, optional
            Entries keyed by the event type identifier. Each entry names the source of its records with
            ``event_source``, as :meth:`get_available_event_sources` lists them, and can split them into one event type
            per value with ``separation``, for example ``{"by_payload_fields": ["ttl_value"], "select": [8, 16]}``
            for two words of a port. If None (default), every record is written to one table.
        metadata_key : str, optional
            The key under ``metadata["Events"]`` that namespaces this interface's events metadata.
            If None (default), ``"neuralynx_events"`` is used.
        verbose : bool, default: False
            Whether to output verbose text.
        """
        self.metadata_key = metadata_key or "neuralynx_events"
        self._event_file = read_event_file(file_path)
        if len(self._event_file.records) == 0:
            raise ValueError(f"'{self._event_file.file_path.name}' holds no event records.")
        # The default table holds every record, so a file whose records have no source, such as a Pegasus file of
        # messages only, is resolved against the sources only when a configuration asks for some.
        self._event_extraction_configuration = None
        if event_extraction_configuration is not None:
            available_sources = {
                source: {"supported_operations": ["separation"]}
                for source in dict.fromkeys(self._event_file.records["source"])
                if source is not None
            }
            self._event_extraction_configuration = self._resolve_event_sources(
                event_extraction_configuration, available_sources
            )
        super().__init__(
            file_path=file_path, event_extraction_configuration=event_extraction_configuration, verbose=verbose
        )

    @classmethod
    @validate_call
    def get_available_event_sources(cls, file_path: FilePath) -> list[str]:
        """List the sources of the records, in the order they first appear in the file.

        Parameters
        ----------
        file_path : FilePath
            Path to the Neuralynx event file (``.nev``).

        Returns
        -------
        list of str
            The text of each port's TTL records without the captured word and the name of each named input.
        """
        return [source for source in dict.fromkeys(read_event_file(file_path).records["source"]) if source is not None]

    def get_event_type_source_ids(self) -> list[str]:
        """The event types of the file: one holding every record by default, else those of the configuration."""
        if self._event_extraction_configuration is None:
            return [_EVENT_TYPE_SOURCE_ID]
        return super().get_event_type_source_ids()

    def get_metadata(self) -> DeepDict:
        """Get the metadata, with the session start time from the time the file was opened.

        Returns
        -------
        DeepDict
            The metadata dictionary for this interface.
        """
        metadata = super().get_metadata()
        if self._event_file.time_opened is not None:
            metadata["NWBFile"]["session_start_time"] = self._event_file.time_opened.isoformat()
        event_types = metadata["Events"][self.metadata_key]["event_types"]
        for event_type_source_id, events in self._get_events_data_dict().items():
            columns = {field: dict(column) for field, column in _COLUMNS.items()}
            for field, description in _DERIVED_COLUMNS.items():
                if field in events.payload:
                    columns[field] = {"column_name": field, "description": description}
            event_types[event_type_source_id] = {"event_name": event_type_source_id, "columns": columns}
        return metadata

    def _get_events_data_dict(self) -> dict[str, _EventsData]:
        """Build the event types from the records, cached after the first call."""
        if self._events_data_dict is not None:
            return self._events_data_dict

        records = self._event_file.records
        configuration = self._event_extraction_configuration
        if configuration is None:
            self._events_data_dict = {_EVENT_TYPE_SOURCE_ID: _read_records(_EVENT_TYPE_SOURCE_ID, records)}
        else:
            events_by_entry = {
                entry_name: _read_records(entry_name, records[records["source"] == entry["event_source"]])
                for entry_name, entry in configuration.items()
            }
            self._events_data_dict = _separate_events(configuration, events_by_entry)
        return self._events_data_dict


def _read_records(event_type_source_id: str, records: np.ndarray) -> _EventsData:
    """The records as one event type, with a board, port or port direction column only when a record's text states it."""
    event_string = np.asarray(records["event_string"].tolist(), dtype=str)
    payload = dict(event_id=records["event_id"], ttl_value=records["ttl_value"], event_string=event_string)
    for field in ("board", "port"):
        values = records[field]
        if (values >= 0).any():
            payload[field] = np.where(values >= 0, values, np.nan)
    if records["port_direction"].any():
        payload["port_direction"] = np.asarray(records["port_direction"].tolist(), dtype=str)

    return _EventsData(
        event_type_source_id=event_type_source_id,
        timestamps=records["timestamp"].astype("float64") / 1e6,
        payload=payload,
    )

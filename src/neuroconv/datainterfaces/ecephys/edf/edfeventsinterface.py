from pathlib import Path

import numpy as np
from pydantic import FilePath, validate_call

from ._edf_annotations_reader import _read_annotations
from ...events.baseeventsinterface import BaseEventsInterface, _EventsData
from ....tools.events import _separate_events
from ....utils import DeepDict

_ANNOTATIONS_SOURCE = "annotations"
_ANNOTATION_DESCRIPTION = "The text of the annotation, as written in the annotation signal of the file."


class EDFEventsInterface(BaseEventsInterface):
    """Convert annotations in an EDF+ or BDF+ file to events.

    By default, the interface writes one ``EDFAnnotations`` table with the original text in
    ``annotation``. Timestamps are in seconds from the start of the first data record. The optional
    ``duration`` column holds supplied durations in seconds, with NaN where the file omitted a duration.
    """

    display_name = "EDF Events"
    keywords = ("events", "edf", "bdf", "annotations")
    associated_suffixes = (".edf", ".bdf")
    info = "Interface for converting pre-extracted annotations in EDF+ and BDF+ files."

    @validate_call
    def __init__(
        self,
        file_path: FilePath,
        *,
        event_extraction_configuration: dict[str, dict] | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """Initialize the EDFEventsInterface.

        Parameters
        ----------
        file_path : FilePath
            Path to the EDF+ or BDF+ file.
        event_extraction_configuration : dict, optional
            Entries keyed by the desired event type identifier. Each entry can name the ``"annotations"``
            source with ``event_source``, which can be omitted because the file has just that one. Add
            ``separation={"by_payload_fields": ["annotation"], "select": "all"}`` to write one event type per
            distinct text, named by the entry name and the text (``"markers_XLSpike"``). A list of texts in
            ``select`` requests particular texts instead, including types with no matches.
            With None, write one ``EDFAnnotations`` table.
        metadata_key : str, optional
            Key under ``metadata["Events"]``. Defaults to the file stem.
        verbose : bool, default: False
            Whether to print status messages.
        """
        self.metadata_key = metadata_key or Path(file_path).stem
        self._session_start_time, self._timestamps, self._durations, self._annotations = _read_annotations(file_path)
        if len(self._timestamps) == 0:
            raise ValueError(f"'{Path(file_path).name}' holds no annotations.")
        configuration = self._resolve_event_sources(
            event_extraction_configuration, {_ANNOTATIONS_SOURCE: {"supported_operations": ["separation"]}}
        )
        if configuration is None:
            configuration = {"EDFAnnotations": {"event_source": _ANNOTATIONS_SOURCE}}
        for entry_name, entry in configuration.items():
            fields = entry.get("separation", {}).get("by_payload_fields", ["annotation"])
            if fields != ["annotation"]:
                raise ValueError(
                    f"Event extraction entry {entry_name!r} separates by {fields}, but an EDF annotation "
                    "carries one field, 'annotation'."
                )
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
        """List the event sources of an EDF+ or BDF+ file: ``["annotations"]`` when it holds annotations, else empty."""
        _, timestamps, _, _ = _read_annotations(file_path)
        return [_ANNOTATIONS_SOURCE] if len(timestamps) > 0 else []

    def _get_events_data_dict(self) -> dict[str, _EventsData]:
        if self._events_data_dict is not None:
            return self._events_data_dict

        configuration = self._event_extraction_configuration
        events_by_entry = {
            entry_name: _EventsData(
                event_type_source_id=entry_name,
                timestamps=self._timestamps,
                durations=self._durations,
                payload={"annotation": self._annotations},
            )
            for entry_name in configuration
        }
        events = _separate_events(configuration, events_by_entry)
        # An annotation without a duration reads as NaN, so a type whose annotations all lack one writes none.
        for event_type in events.values():
            if np.isnan(event_type.durations).all():
                event_type.durations = None
        self._events_data_dict = events
        return events

    def get_metadata(self) -> DeepDict:
        metadata = super().get_metadata()
        metadata["NWBFile"]["session_start_time"] = self._session_start_time
        event_types = metadata["Events"][self.metadata_key]["event_types"]
        for source_id in self.get_event_type_source_ids():
            event_types[source_id] = {
                "event_name": source_id,
                "columns": {"annotation": {"column_name": "annotation", "description": _ANNOTATION_DESCRIPTION}},
            }
        return metadata

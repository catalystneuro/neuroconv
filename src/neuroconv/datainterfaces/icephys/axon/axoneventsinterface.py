from pathlib import Path

from pydantic import FilePath, validate_call

from ._abf_tag_reader import read_abf_tags
from ...events.baseeventsinterface import BaseEventsInterface, _EventsData
from ....tools.events import _separate_events

# An empty comment or annotation is a tag with no text.
_MISSING_VALUES = {"comment": "", "annotation": ""}


class AxonEventsInterface(BaseEventsInterface):
    """Read file-wide Axon tags as discrete events, including tags between sweeps."""

    display_name = "AxonEvents"
    info = "Interface for the tags in an Axon ABF file."
    keywords = ("events", "icephys", "Axon")
    associated_suffixes = (".abf",)

    @validate_call
    def __init__(
        self,
        file_path: FilePath,
        *,
        event_extraction_configuration: dict | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """Read tags from one file, optionally keeping only those with some payload value.

        The default writes every tag of the file to one event table, ``tags``, with its type in ``tag_type``.

        Parameters
        ----------
        file_path : FilePath
            Axon Binary Format file containing the tags.
        event_extraction_configuration : dict, optional
            Named extraction entries. Each reads the file-wide source ``tags``, which may be omitted.
            Use ``event_selection`` to keep only the tags with some payload value, for example
            ``{"tag_type": ["comment"]}``. One entry is one event type.
        metadata_key : str, optional
            Key for this file in the events metadata. Defaults to the file stem followed by ``_axon_events``.
        verbose : bool, default: False
            Display conversion progress.
        """
        self._abf_tags = read_abf_tags(file_path)
        if len(self._abf_tags.tags) == 0:
            raise ValueError(f"'{Path(file_path).name}' holds no tags.")
        available_sources = {"tags": {"supported_operations": ["event_selection"]}}
        self._configuration = self._resolve_event_sources(event_extraction_configuration, available_sources)
        self.metadata_key = metadata_key or f"{Path(file_path).stem}_axon_events"
        super().__init__(
            file_path=file_path,
            event_extraction_configuration=event_extraction_configuration,
            metadata_key=metadata_key,
            verbose=verbose,
        )

    @classmethod
    @validate_call
    def get_available_event_sources(cls, file_path: FilePath) -> list[str]:
        """List the event sources of the file: ``["tags"]`` when it holds tags, else empty."""
        return ["tags"] if len(read_abf_tags(file_path).tags) > 0 else []

    def _get_events_data_dict(self):
        if self._events_data_dict is not None:
            return self._events_data_dict
        tags = self._abf_tags.tags
        payload = {
            "tag_type": tags["type_name"],
            "comment": tags["comment"],
            "voice_tag_or_annotation_index": tags["voice_tag_or_annotation_index"],
            "annotation": tags["annotation"],
            "sweep_index": tags["sweep_index"],
        }
        configuration = self._configuration
        if configuration is None:
            configuration = {"tags": {}}
        events_by_entry = {
            entry_name: _EventsData(
                event_type_source_id=entry_name,
                timestamps=tags["time_in_seconds"],
                payload=payload,
                missing_values=_MISSING_VALUES,
            )
            for entry_name in configuration
        }
        events = _separate_events(configuration, events_by_entry)
        self._events_data_dict = events
        return events

    def get_metadata(self):
        metadata = super().get_metadata()
        if self._abf_tags.session_start_time is not None:
            metadata["NWBFile"]["session_start_time"] = self._abf_tags.session_start_time
        descriptions = {
            "tag_type": "The Axon tag type: time, comment, external, voice, new_file, or annotation.",
            "comment": "The recorded tag comment.",
            "voice_tag_or_annotation_index": "The stored voice tag number or annotation index, interpreted according to tag_type.",
            "annotation": "The annotation text, empty for other tag types.",
            "sweep_index": "Index of the sweep containing the tag, or -1 outside recorded sweeps.",
        }
        event_types = metadata["Events"][self.metadata_key]["event_types"]
        for identifier in self.get_event_type_source_ids():
            columns = {field: {"column_name": field, "description": text} for field, text in descriptions.items()}
            event_types[identifier] = {
                "event_name": identifier,
                "columns": columns,
            }
        return metadata

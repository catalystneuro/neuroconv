from pathlib import Path

import numpy as np
from pydantic import FilePath, validate_call

from ._abf_tag_reader import _ANNOTATION_TAG_TYPE, read_abf_tags
from ...events.baseeventsinterface import BaseEventsInterface, _EventsData
from ....tools.events import _separate_events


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
        """Read tags from one file, optionally separating them by recorded payload fields.

        The default writes one event table for each tag type present in the file.

        Parameters
        ----------
        file_path : FilePath
            Axon Binary Format file containing the tags.
        event_extraction_configuration : dict, optional
            Named extraction entries. Each reads the file-wide source ``tags``, which may be omitted.
            Use ``separation.by_payload_fields`` to group rows by one or two fields and ``select`` to
            request particular values or pairs.
        metadata_key : str, optional
            Key for this file in the events metadata. Defaults to the file stem followed by ``_axon_events``.
        verbose : bool, default: False
            Display conversion progress.
        """
        self._abf_tags = read_abf_tags(file_path)
        available_sources = {"tags": {"supported_operations": ["separation"]}}
        self._configuration = self._resolve_event_sources(event_extraction_configuration, available_sources)
        self.metadata_key = metadata_key or f"{Path(file_path).stem}_axon_events"
        super().__init__(
            file_path=file_path,
            event_extraction_configuration=event_extraction_configuration,
            metadata_key=metadata_key,
            verbose=verbose,
        )

    @staticmethod
    def get_available_event_sources(file_path: str | Path) -> list[str]:
        """Return the file-wide source of Axon tags."""
        with open(file_path, "rb") as file:
            if file.read(4) not in (b"ABF ", b"ABF2"):
                raise ValueError(f"'{file_path}' does not start with an ABF signature.")
        return ["tags"]

    def _get_events_data_dict(self):
        if self._events_data_dict is not None:
            return self._events_data_dict
        tags = self._abf_tags.tags
        # The values to split on are the values written. A comment of a time tag that is empty, and the annotation
        # of a tag that is not an annotation tag, have nothing to say and are None.
        comment_is_missing = (tags["type"] == 0) & (tags["comment"] == "")
        annotation_is_missing = tags["type"] != _ANNOTATION_TAG_TYPE
        payload = {
            "tag_time": tags["time"],
            "tag_type": tags["type_name"],
            "comment": np.where(comment_is_missing, None, tags["comment"]),
            "voice_tag_or_annotation_index": tags["voice_tag_or_annotation_index"],
            "annotation": np.where(annotation_is_missing, None, tags["annotation"]),
            "sweep_index": tags["sweep_index"],
        }
        configuration = self._configuration
        if configuration is None:
            configuration = {"tags": {"separation": {"by_payload_fields": ["tag_type"], "select": "all"}}}
        events_by_entry = {
            entry_name: _EventsData(
                event_type_source_id=entry_name, timestamps=tags["time_in_seconds"], payload=payload
            )
            for entry_name in configuration
        }
        events = _separate_events(configuration, events_by_entry)
        # The columns hold an empty text where the split sees no value.
        for event_type in events.values():
            for field in ("comment", "annotation"):
                values = event_type.payload[field]
                event_type.payload[field] = np.where(values == None, "", values).astype(object)  # noqa: E711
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
                "event_name": f"{self.metadata_key}_{identifier}",
                "columns": columns,
            }
        return metadata

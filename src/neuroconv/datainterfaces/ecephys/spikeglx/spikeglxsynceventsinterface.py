"""Interface for the events of the sync line that SpikeGLX records in its imec and OneBox streams."""

from datetime import datetime
from functools import partial

import numpy as np
from pydantic import DirectoryPath, validate_call

from ...events.baseeventsinterface import BaseEventsInterface, _EventsData
from ....tools.events import _on_change_columns
from ....tools.signal_processing import _detect_occurrences
from ....utils import DeepDict

# The line of the SY word that carries the sync square wave.
_SYNC_LINE = 6


class SpikeGLXSyncEventsInterface(BaseEventsInterface):
    """Data interface for converting the sync line of a SpikeGLX imec or OneBox stream to events.

    Every imec stream and every OneBox stream ends with an SY channel, a 16-bit word per sample. Line 6 of the
    word carries the sync square wave, 1 Hz by default, that is used to align the streams of a run. The other
    lines are hardware status and error flags. This interface reads lines of that word and detects their changes
    into events, written as ``pynwb.event.EventsTable`` objects in ``nwbfile.events``.

    **The source is the word, and a line is its bit position.** The source is named as SpikeGLX names the
    channel, ``"SY0"``, and a line is reached with ``event_detection={"lines": [n], ...}``.

    By default the sync line becomes the event type ``sync`` with **one row per change** of the line: each row's
    timestamp is the change and its ``line_change`` says whether the line rose or fell. A recording where the
    line never changes gets no table, so a default run reads the word when the interface is constructed. The
    table is named after the stream, ``Imec0Sync`` for the probe ``imec0`` and ``Obx0Sync`` for the OneBox
    ``obx0``, so the sync lines of several streams can be written to one file.

    A quad-base probe saves one SY word per shank (``SY0`` to ``SY3``), and each becomes an event type of its
    own, ``sync_shank0`` to ``sync_shank3``.
    """

    display_name = "SpikeGLX Sync Events"
    keywords = ("events", "Neuropixels", "sync", "synchronization", "SpikeGLX")
    associated_suffixes = (".imec", ".ap", ".lf", ".obx", ".meta", ".bin")
    info = "Interface for the events of the sync line in SpikeGLX imec and OneBox streams."

    @validate_call
    def __init__(
        self,
        folder_path: DirectoryPath,
        *,
        stream_id: str,
        event_extraction_configuration: dict[str, dict] | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """Initialize the SpikeGLXSyncEventsInterface.

        Parameters
        ----------
        folder_path : DirectoryPath
            Path to the folder containing the SpikeGLX ``.bin`` and ``.meta`` files of the stream.
        stream_id : str
            The sync stream to read, for example ``"imec0.ap-SYNC"``, ``"imec1.lf-SYNC"`` or ``"obx0-SYNC"``.
            ``SpikeGLXConverterPipe.get_streams`` lists the streams of a folder.
        event_extraction_configuration : dict, optional
            Entries keyed by the event type identifier. Each entry names the word in ``event_source``
            (``"SY0"``), picks one of its lines in ``event_detection={"lines": [n], ...}`` and says which
            changes are events with ``on_change``. ``get_available_event_sources`` lists the words of a stream.

            If None (default), the sync line (line 6) becomes the event type ``sync`` with one row per change,
            when the line changes in the recording. ``{}`` writes no events.
        metadata_key : str, optional
            The key under ``metadata["Events"]`` that namespaces this interface's events metadata. If None
            (default), it is named after the stream and the word, ``"spikeglx_imec0_sy"`` for ``imec0`` and
            ``"spikeglx_obx0_sy"`` for ``obx0``.
        verbose : bool, default: False
            Whether to print status messages.
        """
        if "-SYNC" not in stream_id:
            raise ValueError(
                f"stream_id must be a sync stream, for example 'imec0.ap-SYNC' or 'obx0-SYNC'. Got: {stream_id}"
            )

        from spikeinterface.extractors.extractor_classes import (
            SpikeGLXRecordingExtractor,
        )

        self._recording_extractor = SpikeGLXRecordingExtractor(
            folder_path=folder_path,
            stream_id=stream_id,
            all_annotations=True,
        )
        # "imec0.ap-SYNC" is the AP band of the stream "imec0". A OneBox stream, "obx0-SYNC", has no band.
        parent_stream_id = stream_id.replace("-SYNC", "")
        stream, _, band = parent_stream_id.partition(".")
        self._stream = stream
        self._band = band.upper()
        self._parent_stream_id = parent_stream_id
        self._meta = self._recording_extractor.neo_reader.signals_info_dict[(0, parent_stream_id)]["meta"]
        # word name -> channel id. The reader prefixes the channel with its stream ("imec0.ap#SY0").
        self._word_channel_ids = {
            str(channel_id).split("#")[-1]: channel_id for channel_id in self._recording_extractor.get_channel_ids()
        }

        default_configuration = event_extraction_configuration is None
        if default_configuration:
            event_extraction_configuration = self._get_default_event_extraction_configuration()

        available_sources = {word: {"supported_operations": ["event_detection"]} for word in self._word_channel_ids}
        configuration = self._resolve_event_sources(event_extraction_configuration, available_sources)
        self._event_extraction_configuration = configuration
        self._default_configuration = default_configuration

        events_data_dict = None
        if default_configuration:
            # With no configuration the sync line gets a table only when it changes, so the word is read here.
            self._events_data_dict = None
            events_data_dict = {
                event_type_id: events
                for event_type_id, events in self._get_events_data_dict().items()
                if len(events.timestamps)
            }
            self._event_extraction_configuration = {
                event_type_id: configuration[event_type_id] for event_type_id in events_data_dict
            }

        super().__init__(
            folder_path=folder_path,
            stream_id=stream_id,
            event_extraction_configuration=event_extraction_configuration,
            verbose=verbose,
        )
        # The base class empties the cache, so the events of a default run are kept instead of read again.
        self._events_data_dict = events_data_dict
        self.metadata_key = metadata_key or f"spikeglx_{stream}_sy"

    @classmethod
    def get_available_event_sources(cls, folder_path: DirectoryPath, stream_id: str) -> list[str]:
        """List the SY words of a sync stream, ``["SY0"]`` for every stream but those of a quad-base probe."""
        from spikeinterface.extractors.extractor_classes import (
            SpikeGLXRecordingExtractor,
        )

        recording_extractor = SpikeGLXRecordingExtractor(folder_path=folder_path, stream_id=stream_id)
        return [str(channel_id).split("#")[-1] for channel_id in recording_extractor.get_channel_ids()]

    def get_event_type_ids(self) -> list[str]:
        """The event types the configuration names, read from nothing."""
        return list(self._event_extraction_configuration)

    def _get_default_event_extraction_configuration(self) -> dict:
        """The sync line of each SY word as an event type, with one row per change.

        A stream has one word and its event type is ``sync``. A quad-base probe has one word per shank, and
        the event type of word ``SY{k}`` is ``sync_shank{k}``.
        """
        words = list(self._word_channel_ids)
        event_extraction_configuration = {}
        for word in words:
            event_type_id = "sync" if len(words) == 1 else f"sync_shank{word.removeprefix('SY')}"
            event_extraction_configuration[event_type_id] = {
                "event_source": word,
                "event_detection": {"lines": [_SYNC_LINE], "on_change": {"onset": "either"}},
            }
        return event_extraction_configuration

    def get_metadata(self) -> DeepDict:
        """Seed one ``event_types`` entry per event type, and the session start time from the stream.

        With no configuration the sync events are named after the stream, ``Imec0Sync`` or ``Obx0Sync``, and
        described. A configured event type is named after its identifier.
        """
        metadata = super().get_metadata()
        session_start_time = self._meta.get("fileCreateTime")
        # SpikeGLX writes zeros in place of a date that was removed, as is done to anonymize human recordings.
        if session_start_time and not session_start_time.startswith("0000-00-00"):
            metadata["NWBFile"]["session_start_time"] = datetime.fromisoformat(session_start_time)

        stream_name = self._stream.capitalize()
        if self._stream.startswith("imec"):
            device = f"Neuropixels probe {self._stream.removeprefix('imec')}"
            stream_description = f"its {self._band} stream ({self._parent_stream_id})"
        else:
            device = f"OneBox {self._stream.removeprefix('obx')}"
            stream_description = f"its stream ({self._parent_stream_id})"

        event_types = metadata["Events"][self.metadata_key]["event_types"]
        for event_type_id in self.get_event_type_ids():
            entry = self._event_extraction_configuration[event_type_id]
            event_types[event_type_id] = {"event_name": event_type_id, "columns": _on_change_columns(entry)}
            if self._default_configuration:
                word = entry["event_source"]
                shank = "" if event_type_id == "sync" else f"Shank{word.removeprefix('SY')}"
                event_types[event_type_id]["event_name"] = f"{stream_name}Sync{shank}"
                event_types[event_type_id]["event_description"] = (
                    f"Changes of the sync line of {device}, read from line {_SYNC_LINE} of the {word} word of "
                    f"{stream_description}. SpikeGLX records the sync square wave, 1 Hz by default, in the SY "
                    "word of every imec and OneBox stream, and its edges are used to align the streams of a run."
                )
        return metadata

    def _get_events_data_dict(self) -> dict[str, _EventsData]:
        """Read the word of each entry, detect its events and emit one :class:`_EventsData`, cached.

        The word is read unscaled, because its value is the state of its lines and the reader gives the channel
        the gain of the stream's voltage channels. SpikeGLX derives its clock from the sampling rate instead of
        storing one, so the clock is passed as a callable and only the samples the events landed on are computed.

        A recording with several segments is read one segment at a time, each on its own clock, and the events of
        the segments are joined in order.
        """
        if self._events_data_dict is not None:
            return self._events_data_dict

        recording = self._recording_extractor
        traces = {}  # read once per word and segment, however many entries take it as their source
        events_data_dict = {}
        for event_type_id, entry in self._event_extraction_configuration.items():
            word = entry["event_source"]
            segment_onsets = []
            segment_durations = []
            segment_payloads = []
            for segment_index in range(recording.get_num_segments()):
                if (word, segment_index) not in traces:
                    traces[word, segment_index] = np.ravel(
                        recording.get_traces(channel_ids=[self._word_channel_ids[word]], segment_index=segment_index)
                    )
                onsets, durations, payload = _detect_occurrences(
                    entry=entry,
                    trace=traces[word, segment_index],
                    timestamps=partial(recording.sample_index_to_time, segment_index=segment_index),
                )
                segment_onsets.append(onsets)
                segment_durations.append(durations)
                segment_payloads.append(payload)
            events_data_dict[event_type_id] = _EventsData(
                event_type_id=event_type_id,
                timestamps=np.concatenate(segment_onsets),
                durations=None if segment_durations[0] is None else np.concatenate(segment_durations),
                payload={
                    field: np.concatenate([payload[field] for payload in segment_payloads])
                    for field in segment_payloads[0]
                },
            )

        self._events_data_dict = events_data_dict
        return self._events_data_dict

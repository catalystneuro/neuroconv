"""Interface for the discrete events written by the Open Ephys GUI's binary format."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from pydantic import DirectoryPath, validate_call

from ..baseeventsinterface import BaseEventsInterface, _EventsData
from ....tools.events import _detect_on_line_changes, _separate_events
from ....utils import DeepDict


class OpenEphysBinaryEventsInterface(BaseEventsInterface):
    """Data interface for the discrete events of an Open Ephys binary recording.

    A Record Node writes one event record the moment a digital line changes state, into
    ``events/<stream>/TTL/`` as parallel ``.npy`` arrays: ``states.npy`` (the line number as the
    magnitude and the edge direction as the sign), ``timestamps.npy``, and ``full_words.npy`` (the
    state of the first 64 lines latched at that moment). Text annotations live beside them in a
    ``MessageCenter`` folder.

    Each event folder of the experiment is a source, named by its folder (``NI-DAQmx-103.PXIe-6341``,
    ``MessageCenter``; before v0.6 the folder path, ``Rhythm_FPGA-100.0/TTL_1``). By default every stream becomes one ``pynwb.event.EventsTable`` in
    ``nwbfile.events``. A row of a digital input stream keeps the recorded signed ``open_ephys_state``, its
    ``line`` counted from 0 and ``onset``, and the recorded ``full_word`` when the recording supplies it.
    ``event_extraction_configuration`` chooses streams, keeps the edges of one line, pairs them into pulses,
    or splits them by payload.

    One interface reads one experiment folder (``Record Node 104/experiment1``), and its recordings are read
    together because they share its clock. The session start time is the computer clock at the moment the
    experiment's sample count started, taken from the first recording's ``sync_messages.txt``.
    """

    display_name = "OpenEphys Binary Events"
    keywords = ("events", "TTL", "OpenEphys")
    associated_suffixes = (".npy", ".oebin")
    info = "Interface for converting discrete events from OpenEphys binary recordings."

    @classmethod
    def get_available_experiments(cls, folder_path: DirectoryPath) -> list[Path]:
        """
        Get the experiment folders under a folder of Open Ephys binary data, each one a possible ``folder_path``.

        Each Record Node writes its own copy of an experiment, so two Record Nodes give two experiment folders.

        Parameters
        ----------
        folder_path : DirectoryPath
            Path to a directory containing Open Ephys binary data.

        Returns
        -------
        list of Path
            The experiment folders, by Record Node and then by experiment number.
        """
        return _find_experiment_folders(folder_path=Path(folder_path))

    @classmethod
    def get_available_event_sources(cls, folder_path: DirectoryPath) -> list[str]:
        """
        Get the names of the event streams of an Open Ephys binary experiment, the sources of its events.

        Parameters
        ----------
        folder_path : DirectoryPath
            Path to an experiment folder (``Record Node 104/experiment1``), or to a folder above it that holds
            only that experiment.

        Returns
        -------
        list of str
            The names of the event streams.
        """
        experiment_folder = _select_experiment_folder(folder_path=Path(folder_path))
        return sorted(_discover_event_streams(experiment_folder=experiment_folder))

    @validate_call
    def __init__(
        self,
        folder_path: DirectoryPath,
        *,
        event_extraction_configuration: dict | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """Initialize reading of the events of an Open Ephys binary recording.

        Parameters
        ----------
        folder_path : DirectoryPath
            Path to the experiment folder to read (``Record Node 104/experiment1``). A folder above it is
            accepted when it holds only that experiment. Call
            ``OpenEphysBinaryEventsInterface.get_available_experiments(folder_path=...)`` to list them.
        event_extraction_configuration : dict, optional
            The event types to write, keyed by output name, each reading the event stream named by its
            ``source``. Call ``OpenEphysBinaryEventsInterface.get_available_event_sources(folder_path=...)`` to
            see the streams. On a digital input stream, ``detection`` with ``lines`` and ``on_change`` keeps the
            edges of one line in one direction, or with an ``end`` pairs them into pulses, and ``separation``
            splits the edges by a payload field such as ``line``. If None (default), every stream is one table
            with a row per recorded edge or message.
        metadata_key : str, optional
            The key under ``metadata["Events"]`` that namespaces this interface's events metadata.
            If None (default), ``"open_ephys_events"`` is used.
        verbose : bool, optional
            Whether to print status messages, default = False.
        """
        self._experiment_folder = _select_experiment_folder(folder_path=Path(folder_path))
        streams = _discover_event_streams(experiment_folder=self._experiment_folder)

        self.metadata_key = metadata_key or "open_ephys_events"
        # Each stream maps to the recordings of the experiment, in order. They share the experiment's
        # clock, so their arrays are concatenated rather than treated as separate sources.
        self._streams = {stream_name: streams[stream_name] for stream_name in sorted(streams)}

        available_sources = {
            stream_name: {
                "supported_operations": (
                    ["separation"] if stream_sources[0]["kind"] == "text" else ["detection", "separation"]
                )
            }
            for stream_name, stream_sources in self._streams.items()
        }
        resolved_configuration = self._resolve_event_sources(event_extraction_configuration, available_sources)
        if resolved_configuration is None:
            # One event type per stream, with every recorded edge or message as an occurrence.
            resolved_configuration = {
                re.sub(r"[^a-zA-Z0-9]+", "_", stream_name).strip("_"): {"source": stream_name}
                for stream_name in self._streams
            }
        self._event_extraction_configuration = resolved_configuration

        # Last, because the base registers the event types with `temporal_alignment`, which reads the streams
        super().__init__(
            folder_path=folder_path,
            event_extraction_configuration=event_extraction_configuration,
            verbose=verbose,
        )

    def get_metadata(self) -> DeepDict:
        """
        Get metadata for the OpenEphysBinaryEventsInterface.

        Returns
        -------
        DeepDict
            The metadata dictionary for this interface.
        """
        metadata = super().get_metadata()
        session_start_time = _read_session_start_time(experiment_folder=self._experiment_folder)
        if session_start_time is not None:
            metadata["NWBFile"].update(session_start_time=session_start_time)

        for event_type_source_id, event in self._get_events_data_dict().items():
            # The columns are seeded from what the payload carries. What the file states about itself is
            # stated here (the sign of a state is the edge direction, a full word is the latched port);
            # what only the experimenter knows (which wire is the reward line) is left for the metadata.
            columns = {}
            if "open_ephys_state" in event.payload:
                columns["open_ephys_state"] = {
                    "column_name": "open_ephys_state",
                    "description": "The signed state stored in the recording: the line plus one, negative for a fall.",
                }
                columns["line"] = {
                    "column_name": "line",
                    "description": "The line that changed, counted from 0.",
                }
                columns["onset"] = {
                    "column_name": "onset",
                    "description": "The direction of the recorded change.",
                    "column_categories": {"labels": {"rising": "rising", "falling": "falling"}},
                }
            if "full_word" in event.payload:
                columns["full_word"] = {
                    "column_name": "full_word",
                    "description": "The state of the first 64 TTL lines at the moment of this event.",
                }
            if "full_word_at_onset" in event.payload:
                columns["full_word_at_onset"] = {
                    "column_name": "full_word_at_onset",
                    "description": "The state of the first 64 TTL lines at the onset of this event.",
                }
            if "full_word_at_end" in event.payload:
                columns["full_word_at_end"] = {
                    "column_name": "full_word_at_end",
                    "description": (
                        "The state of the first 64 TTL lines at the end of this event, NaN when the end was "
                        "not recorded."
                    ),
                }
            if "full_word_pattern" in event.payload:
                columns["full_word_pattern"] = {
                    "column_name": "full_word_pattern",
                    "description": "The recorded port states in binary, highest line first.",
                }
            if "text" in event.payload:
                columns["text"] = {"column_name": "text", "description": "The text of this message."}
            metadata["Events"][self.metadata_key]["event_types"][event_type_source_id] = {
                "event_name": event_type_source_id,
                "columns": columns,
            }
        return metadata

    def _get_events_data_dict(self) -> dict[str, _EventsData]:
        """Build the internal event representation from the streams' ``.npy`` arrays, cached after the first call.

        Each entry of the configuration reads every record of its stream. An entry with ``detection`` keeps the
        edges of its line, or pairs them into pulses, and ``separation`` then splits an entry by payload.
        """
        if self._events_data_dict is not None:
            return self._events_data_dict

        records_by_stream = {}
        events_by_entry = {}
        for entry_name, entry in self._event_extraction_configuration.items():
            stream_name = entry["source"]
            if stream_name not in records_by_stream:
                records_by_stream[stream_name] = _read_stream_records(stream_sources=self._streams[stream_name])
            timestamps, payload = records_by_stream[stream_name]
            records = _EventsData(event_type_source_id=entry_name, timestamps=timestamps, payload=payload)
            if "detection" in entry:
                onset_indices, end_indices = _detect_on_line_changes(entry=entry, edges=records)
                durations = None
                detected_payload = {}
                if end_indices is None:
                    if "full_word" in payload:
                        detected_payload["full_word"] = payload["full_word"][onset_indices]
                else:
                    durations = np.full(len(onset_indices), np.nan)
                    closed = end_indices >= 0
                    durations[closed] = timestamps[end_indices[closed]] - timestamps[onset_indices[closed]]
                    if "full_word" in payload:
                        detected_payload["full_word_at_onset"] = payload["full_word"][onset_indices]
                        # A pulse left open has no closing word, so the column is float to hold NaN there.
                        full_word_at_end = np.full(len(onset_indices), np.nan)
                        full_word_at_end[closed] = payload["full_word"][end_indices[closed]]
                        detected_payload["full_word_at_end"] = full_word_at_end
                records = _EventsData(
                    event_type_source_id=entry_name,
                    timestamps=timestamps[onset_indices],
                    durations=durations,
                    payload=detected_payload,
                )
            events_by_entry[entry_name] = records

        self._events_data_dict = _separate_events(self._event_extraction_configuration, events_by_entry)
        return self._events_data_dict


def _read_stream_records(stream_sources: list[dict]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read the timestamps and payload of one event stream, its recordings concatenated in order.

    A digital input stream gives one record per edge, and a Message Center stream one per message.
    """
    timestamps = np.concatenate([_read_timestamps(source=source) for source in stream_sources])
    if stream_sources[0]["kind"] == "text":
        text = np.concatenate([np.char.decode(np.load(source["path"] / "text.npy")) for source in stream_sources])
        return timestamps, {"text": text}

    states = np.concatenate([_read_states(path=source["path"]) for source in stream_sources])
    full_words = [_read_full_words(path=source["path"]) for source in stream_sources]

    # A state stores line k as k + 1, so that line 0 can carry the sign of the direction.
    payload = {
        "open_ephys_state": states,
        "line": np.abs(states) - 1,
        "onset": np.where(states > 0, "rising", "falling"),
    }
    if all(word is not None for word in full_words):
        payload["full_word"] = np.concatenate(full_words)
        widths = {source["num_channels"] for source in stream_sources}
        if len(widths) == 1:
            width = next(iter(widths))
            if width and width <= 64 and np.all(payload["full_word"] < 1 << width):
                payload["full_word_pattern"] = np.asarray(
                    [format(int(word), f"0{width}b") for word in payload["full_word"]], dtype=str
                )
    return timestamps, payload


def _find_experiment_folders(folder_path: Path) -> list[Path]:
    """List the experiment folders at or under ``folder_path``, by Record Node and then by experiment number.

    An experiment folder is the parent of a recording folder, the one holding a ``structure.oebin``.
    """
    recording_folders = [path.parent for path in folder_path.rglob("structure.oebin")]
    if not recording_folders:
        raise ValueError(
            f"No Open Ephys binary recording was found in '{folder_path}'. Please check that the folder "
            "contains sub-folders of the following form: 'experiment<index>' -> 'recording<index>', each "
            "holding a 'structure.oebin' file."
        )

    experiment_folders = {recording_folder.parent for recording_folder in recording_folders}
    inside_one_experiment = [folder for folder in experiment_folders if folder_path not in (folder, *folder.parents)]
    if inside_one_experiment:
        raise ValueError(
            f"'{folder_path}' is inside the experiment folder '{inside_one_experiment[0]}'. Please point "
            "`folder_path` at the experiment folder, since its recordings share one clock and are read together."
        )
    return sorted(experiment_folders, key=lambda folder: (str(folder.parent), _folder_sort_key(folder.name)))


def _select_experiment_folder(folder_path: Path) -> Path:
    """Return the one experiment folder at or under ``folder_path``, or raise listing the experiments found."""
    experiment_folders = _find_experiment_folders(folder_path=folder_path)
    if len(experiment_folders) > 1:
        listed = "\n".join(f"  {folder}" for folder in experiment_folders)
        raise ValueError(
            f"'{folder_path}' holds more than one experiment. Please point `folder_path` at one of them "
            f"(listed by `OpenEphysBinaryEventsInterface.get_available_experiments`):\n{listed}"
        )
    return experiment_folders[0]


def _discover_event_streams(experiment_folder: Path) -> dict[str, list[dict]]:
    """Map each event stream of an experiment to its per-recording sources.

    Reads the ``structure.oebin`` of every recording of the experiment and takes its ``events`` list as the
    catalogue of that recording's event streams. A stream the catalogue lists but the Record Node never
    wrote is skipped, since the folder is simply absent on disk.
    """
    # Sorted so that the recordings are concatenated in the order they were recorded, which is their index
    # order rather than their lexicographic one (recording10 follows recording9).
    recording_folders = sorted(
        (path.parent for path in experiment_folder.glob("*/structure.oebin")),
        key=lambda folder: _folder_sort_key(folder.name),
    )

    streams = {}
    for recording_folder in recording_folders:
        structure = json.loads((recording_folder / "structure.oebin").read_text(encoding="utf-8"))
        for entry in structure.get("events", []):
            folder_name = entry["folder_name"].rstrip("/")
            path = recording_folder / "events" / folder_name
            if not path.is_dir():
                continue
            kind = _get_stream_kind(path=path)
            if kind is None:
                continue  # a tracking (BINARY) stream, whose structured payload this reader does not read
            stream_name = _get_stream_name(folder_name=folder_name)
            streams.setdefault(stream_name, []).append(
                dict(
                    path=path,
                    recording_folder=recording_folder,
                    sample_rate=entry["sample_rate"],
                    kind=kind,
                    num_channels=entry.get("num_channels"),
                )
            )
    if not streams:
        raise ValueError(f"No event streams were found: '{experiment_folder}' holds no events folder to read.")
    return streams


def _folder_sort_key(folder_name: str) -> tuple[int, str]:
    """Order the ``experiment<index>`` and ``recording<index>`` folders by their index, so 10 follows 9."""
    match = re.search(r"(\d+)$", folder_name)
    return (int(match.group()) if match else 0, folder_name)


def _get_stream_name(*, folder_name: str) -> str:
    """Name an event stream after the folder that holds it.

    The ``TTL`` leaf that v0.6 and later write is dropped, which leaves the stream's own folder name
    (``NI-DAQmx-103.PXIe-6341``). Older versions number their event groups instead
    (``Rhythm_FPGA-100.0/TTL_1``), and there the leaf is what tells one group of a processor from another,
    so it is kept.
    """
    return folder_name[: -len("/TTL")] if folder_name.endswith("/TTL") else folder_name


def _get_stream_kind(path: Path) -> str | None:
    """Classify an event stream by the arrays it holds, or return None for one this reader does not read."""
    if (path / "states.npy").exists() or (path / "channel_states.npy").exists():
        return "ttl"
    if (path / "text.npy").exists():
        return "text"
    return None


def _read_timestamps(source: dict) -> np.ndarray:
    """Read one source's event times, in seconds.

    From v0.6 on, ``timestamps.npy`` holds seconds and the sample count moved to ``sample_numbers.npy``;
    before that there was no ``sample_numbers.npy`` and ``timestamps.npy`` held the sample count itself,
    which the stream's sampling rate turns into seconds.
    """
    path = source["path"]
    timestamps = np.load(path / "timestamps.npy")
    if (path / "sample_numbers.npy").exists():
        return timestamps.astype(float)
    return timestamps / source["sample_rate"]


def _read_session_start_time(experiment_folder: Path) -> datetime | None:
    """Read the computer clock at the moment the experiment's sample count started.

    From v0.6 on, each recording's ``sync_messages.txt`` gives the computer clock at the recording's start
    (milliseconds since 1970, UTC) and the sample number each stream had reached then. The experiment's
    count started that many samples earlier, so the start is the clock minus the first stream's start sample
    over its rate, in UTC. When that file is empty or older than v0.6, the start falls back to the date the
    GUI wrote in the experiment's settings file, to the second and in local time. Returns None when neither
    is there.
    """
    recording_folders = sorted(
        (path.parent for path in experiment_folder.glob("*/structure.oebin")),
        key=lambda folder: _folder_sort_key(folder.name),
    )
    session_start_time = _read_sync_messages_start_time(sync_messages_path=recording_folders[0] / "sync_messages.txt")
    if session_start_time is not None:
        return session_start_time
    return _read_settings_start_time(experiment_folder=experiment_folder)


def _read_sync_messages_start_time(sync_messages_path: Path) -> datetime | None:
    """Return the start of the experiment's sample count from a v0.6 or later ``sync_messages.txt``, or None."""
    if not sync_messages_path.is_file():
        return None
    text = sync_messages_path.read_text(encoding="utf-8")
    software_time = re.search(r"Software Time \(milliseconds since midnight Jan 1st 1970 UTC\): (\d+)", text)
    first_stream_start = re.search(r"^Start Time for .* @ ([\d.]+) Hz: (\d+)", text, flags=re.MULTILINE)
    if software_time is None or first_stream_start is None:
        return None
    sample_rate, start_sample = float(first_stream_start.group(1)), int(first_stream_start.group(2))
    start_seconds = int(software_time.group(1)) / 1000 - start_sample / sample_rate
    return datetime.fromtimestamp(start_seconds, tz=timezone.utc)


def _read_settings_start_time(experiment_folder: Path) -> datetime | None:
    """Read the date the GUI wrote in the experiment's settings file, or None when it wrote none.

    The GUI writes one settings file per experiment, next to the ``experiment<index>`` folders, named
    ``settings.xml`` for the first and ``settings_<index>.xml`` for the rest, so the file is the one naming
    this experiment rather than whichever the folder happens to hold. It is parsed with the standard library
    instead of ``neuroconv.datainterfaces.ecephys.openephys._openephys_utils``'s reader, which searches the
    whole tree and needs ``lxml``, a dependency the events of a recording do not otherwise carry.
    """
    experiment_index = _folder_sort_key(experiment_folder.name)[0]
    settings_name = "settings.xml" if experiment_index <= 1 else f"settings_{experiment_index}.xml"
    settings_path = experiment_folder.parent / settings_name
    if not settings_path.is_file():
        return None

    from ...ecephys.openephys._openephys_utils import _get_session_start_time

    return _get_session_start_time(element=ElementTree.parse(settings_path).getroot())


def _read_states(path: Path) -> np.ndarray:
    """Read one source's signed line states (``channel_states.npy`` before v0.6, ``states.npy`` after)."""
    states_path = path / "states.npy"
    if not states_path.exists():
        states_path = path / "channel_states.npy"
    return np.load(states_path)


def _read_full_words(path: Path) -> np.ndarray | None:
    """Read one source's latched TTL words, or None when the stream carries none."""
    full_words_path = path / "full_words.npy"
    return np.load(full_words_path) if full_words_path.exists() else None

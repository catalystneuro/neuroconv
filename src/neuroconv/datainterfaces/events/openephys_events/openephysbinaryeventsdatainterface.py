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
    magnitude and the edge direction as the sign), ``sample_numbers.npy``, and ``full_words.npy`` (the
    state of the first 64 lines latched at that moment). Text annotations live beside them in a
    ``MessageCenter`` folder.

    The sources are the event folders that a device wrote and the Message Center. A device's events are named
    by its stream and the event folder (``PXIe-6341/TTL``, ``ProbeA-AP/TTL``), the Message Center is
    ``MessageCenter``, and before v0.6 a source is named by its folder path (``Rhythm_FPGA-100.0/TTL_1``). Two
    devices whose streams share a name take their folder names (``NI-DAQmx-103.PXIe-6341/TTL``). Events written
    by a plugin, such as Phase Detector or Network Events, are not read.

    By default every source with events becomes one ``pynwb.event.EventsTable`` in ``nwbfile.events``. A row of
    a digital input source keeps its ``sample_number``, the recorded signed ``open_ephys_state``, its
    ``line_index`` counted from 0 and ``line_change``, and the recorded ``full_word`` when the recording supplies
    it. The time of an event is
    its sample number over the sampling rate of its stream, the same clock ``OpenEphysBinaryRecordingInterface``
    gives the stream's signals. ``event_extraction_configuration`` chooses sources, keeps the edges of one line,
    pairs them into pulses, or splits them by payload.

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
        Get the names of the event sources of an Open Ephys binary experiment.

        Parameters
        ----------
        folder_path : DirectoryPath
            Path to an experiment folder (``Record Node 104/experiment1``), or to a folder above it that holds
            only that experiment.

        Returns
        -------
        list of str
            The names of the event sources: the events of each device (``PXIe-6341/TTL``) and the Message Center.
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
            ``event_source``. Call ``OpenEphysBinaryEventsInterface.get_available_event_sources(folder_path=...)`` to
            see the streams. On a digital input stream, ``detection`` with ``lines`` and ``on_change`` keeps the
            edges of one line in one direction, or with an ``end`` pairs them into pulses, and ``separation``
            splits the edges by a payload field such as ``line``. If None (default), every stream with events is
            one table with a row per recorded edge or message.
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
        self._default_event_names = {}
        if resolved_configuration is None:
            # One event type per stream with events, with every recorded edge or message as an occurrence. A
            # stream with no events gets no table, so the sample numbers of every stream are read here.
            populated_streams = [
                stream_name
                for stream_name, stream_sources in self._streams.items()
                if any(_read_sample_numbers(path=source["path"]).size for source in stream_sources)
            ]
            metadata_keys = {stream_name: _to_default_metadata_key(stream_name) for stream_name in populated_streams}
            event_names = {stream_name: _to_default_event_name(stream_name) for stream_name in populated_streams}
            for label, default_names in (("metadata key", metadata_keys), ("table name", event_names)):
                for default_name in default_names.values():
                    clashing = [source for source, name in default_names.items() if name == default_name]
                    if len(clashing) > 1:
                        raise ValueError(
                            f"The event sources {clashing} give the same default {label} {default_name!r}. Please "
                            "pass an `event_extraction_configuration` that names the event type of each source."
                        )
            resolved_configuration = {
                metadata_keys[stream_name]: {"event_source": stream_name} for stream_name in populated_streams
            }
            self._default_event_names = {
                metadata_keys[stream_name]: event_names[stream_name] for stream_name in populated_streams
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
            if "sample_number" in event.payload:
                columns["sample_number"] = {
                    "column_name": "sample_number",
                    "description": "The position of this event in the sample count of its stream.",
                }
            if "open_ephys_state" in event.payload:
                columns["open_ephys_state"] = {
                    "column_name": "open_ephys_state",
                    "description": "The signed state stored in the recording: the line plus one, negative for a fall.",
                }
            if "line_change" in event.payload:
                columns["line_index"] = {
                    "column_name": "line_index",
                    "description": "The position of the line that changed, counted from 0.",
                }
                columns["line_change"] = {
                    "column_name": "line_change",
                    "description": "The direction of the recorded change.",
                    "column_categories": {"labels": {"rising": "rising", "falling": "falling"}},
                }
            if "full_word" in event.payload:
                columns["full_word"] = {
                    "column_name": "full_word",
                    "description": "The state of the first 64 TTL lines at the moment of this event.",
                }
            if "full_word_at_end" in event.payload:
                columns["full_word_at_end"] = {
                    "column_name": "full_word_at_end",
                    "description": (
                        "The state of the first 64 TTL lines at the end of this event, -1 when the end was "
                        "not recorded."
                    ),
                }
            if "lines_pattern" in event.payload:
                columns["lines_pattern"] = {
                    "column_name": "lines_pattern",
                    "description": (
                        "The port state in binary, highest line first, with x for a line the event does not concern."
                    ),
                }
            if "text" in event.payload:
                columns["text"] = {"column_name": "text", "description": "The text of this message."}
            metadata["Events"][self.metadata_key]["event_types"][event_type_source_id] = {
                "event_name": self._default_event_names.get(event_type_source_id, event_type_source_id),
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
            stream_name = entry["event_source"]
            if stream_name not in records_by_stream:
                records_by_stream[stream_name] = _read_stream_records(stream_sources=self._streams[stream_name])
            timestamps, payload = records_by_stream[stream_name]
            records = _EventsData(event_type_source_id=entry_name, timestamps=timestamps, payload=payload)
            if "detection" in entry:
                onset_indices, end_indices = _detect_on_line_changes(entry=entry, edges=records)
                durations = None
                detected_payload = {
                    "line_index": payload["line_index"][onset_indices],
                    "line_change": payload["line_change"][onset_indices],
                }
                if "lines_pattern" in payload:
                    # The watched line at the onset, highest line first, and x for the lines the entry does not read.
                    line = entry["detection"]["lines"][0]
                    detected_payload["lines_pattern"] = np.asarray(
                        [
                            "x" * (len(pattern) - 1 - line) + ("1" if change == "rising" else "0") + "x" * line
                            for pattern, change in zip(
                                payload["lines_pattern"][onset_indices], detected_payload["line_change"]
                            )
                        ],
                        dtype=str,
                    )
                if "full_word" in payload:
                    detected_payload["full_word"] = payload["full_word"][onset_indices]
                if end_indices is not None:
                    durations = np.full(len(onset_indices), np.nan)
                    closed = end_indices >= 0
                    durations[closed] = timestamps[end_indices[closed]] - timestamps[onset_indices[closed]]
                    if "full_word" in payload:
                        # A pulse left open has no closing word. The two words are int64 so that -1, which no
                        # word can be, marks it and the columns can still be compared bit by bit.
                        full_word = payload["full_word"]
                        if full_word.size and int(full_word.max()) > np.iinfo("int64").max:
                            raise ValueError(
                                f"Event extraction entry {entry_name!r} pairs edges into pulses, and the recorded "
                                f"word of {stream_name!r} uses line 64, which the int64 word columns of a pulse "
                                "cannot hold."
                            )
                        detected_payload["full_word"] = detected_payload["full_word"].astype("int64")
                        full_word_at_end = np.full(len(onset_indices), -1, dtype="int64")
                        full_word_at_end[closed] = full_word[end_indices[closed]]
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
    sample_numbers = [_read_sample_numbers(path=source["path"]) for source in stream_sources]
    # An event's time is its sample number over the stream's rate, the clock the stream's signals are read on.
    # The seconds a v0.6 or later recording also stores are on the clock of the main stream and are not used.
    timestamps = np.concatenate(
        [numbers / source["sample_rate"] for numbers, source in zip(sample_numbers, stream_sources)]
    )
    sample_numbers = np.concatenate(sample_numbers)
    if stream_sources[0]["kind"] == "text":
        text = np.concatenate([np.char.decode(np.load(source["path"] / "text.npy")) for source in stream_sources])
        return timestamps, {"sample_number": sample_numbers, "text": text}

    states = np.concatenate([_read_states(path=source["path"]) for source in stream_sources])
    full_words = [_read_full_words(path=source["path"]) for source in stream_sources]

    # A state stores line k as k + 1, so that line 0 can carry the sign of the direction.
    payload = {
        "sample_number": sample_numbers,
        "open_ephys_state": states,
        "line_index": np.abs(states) - 1,
        "line_change": np.where(states > 0, "rising", "falling"),
    }
    if all(word is not None for word in full_words):
        payload["full_word"] = np.concatenate(full_words)
        widths = {source["num_channels"] for source in stream_sources}
        if len(widths) == 1:
            width = next(iter(widths))
            if width and width <= 64:
                if not np.all(payload["full_word"] < 1 << width):
                    raise ValueError(
                        f"The event stream '{stream_sources[0]['path']}' declares {width} lines in structure.oebin, "
                        f"but its full words hold the value {int(payload['full_word'].max())}, which needs more lines."
                    )
                payload["lines_pattern"] = np.asarray(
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
    """Map each event source of an experiment to its folders, one per recording.

    Reads the ``structure.oebin`` of every recording of the experiment and takes its ``events`` list as the
    catalogue of that recording's event folders. A source is the Message Center or a folder of line events
    that a device wrote. Line events written by a plugin and events with custom data are left out, and a
    folder the catalogue lists but the Record Node never wrote is skipped, since it is absent on disk.
    """
    # Sorted so that the recordings are concatenated in the order they were recorded, which is their index
    # order rather than their lexicographic one (recording10 follows recording9).
    recording_folders = sorted(
        (path.parent for path in experiment_folder.glob("*/structure.oebin")),
        key=lambda folder: _folder_sort_key(folder.name),
    )

    source_names = {}
    sources_by_folder = {}
    for recording_folder in recording_folders:
        structure = json.loads((recording_folder / "structure.oebin").read_text(encoding="utf-8"))
        device_streams = _read_device_streams(recording_folder=recording_folder, structure=structure)
        for entry in structure.get("events", []):
            folder_name = entry["folder_name"].rstrip("/")
            path = recording_folder / "events" / folder_name
            if not path.is_dir():
                continue
            kind = _get_stream_kind(path=path)
            if kind == "text":
                if entry.get("source_processor") != "Message Center":
                    continue  # text written by a plugin
                source_name = folder_name
            elif kind == "ttl":
                # The folder is `<processor>-<id>.<stream>/<event folder>`, and a processor name has no dot.
                stream_folder, _, event_folder = folder_name.partition("/")
                processor, _, stream = stream_folder.partition(".")
                processor_id = re.search(r"-(\d+)$", processor)
                if processor_id is None or (int(processor_id.group(1)), stream) not in device_streams:
                    continue  # line events written by a plugin
                # Before v0.6 a stream has no name, only its index under the processor, so the path names it.
                source_name = f"{stream}/{event_folder}" if "stream_name" in entry else folder_name
            else:
                continue  # events with custom data, such as the positions of a tracking plugin
            source_names[folder_name] = source_name
            sources_by_folder.setdefault(folder_name, []).append(
                dict(
                    path=path,
                    recording_folder=recording_folder,
                    sample_rate=entry["sample_rate"],
                    kind=kind,
                    num_channels=entry.get("num_channels"),
                )
            )
    if not sources_by_folder:
        raise ValueError(f"No event sources were found: '{experiment_folder}' holds no events folder to read.")

    # Two devices whose streams share a name are told apart by their folder names, which carry the processor id.
    names = list(source_names.values())
    return {
        (folder_name if names.count(source_name) > 1 else source_name): sources_by_folder[folder_name]
        for folder_name, source_name in source_names.items()
    }


def _read_device_streams(*, recording_folder: Path, structure: dict) -> set[tuple[int, str]]:
    """Return the streams of a recording that a device created, each as its processor id and its stream.

    ``sync_messages.txt`` has one line per stream reaching the Record Node and names the processor that created
    it, so an event folder of one of these streams holds a device's own events and any other was written by a
    plugin. Before v0.6 a stream is identified by its index under the processor. When the file is missing or
    lists no stream, the streams are those of the ``continuous`` entries of ``structure.oebin``.
    """
    device_streams = set()
    sync_messages_path = recording_folder / "sync_messages.txt"
    if sync_messages_path.is_file():
        text = sync_messages_path.read_text(encoding="utf-8")
        named_streams = re.findall(r"^Start Time for .* \((\d+)\) - (.+) @ [\d.]+ Hz: \d+", text, flags=re.MULTILINE)
        indexed_streams = re.findall(
            r"^Processor: .* Id: (\d+) subProcessor: (\d+) start time: ", text, flags=re.MULTILINE
        )
        device_streams = {(int(processor_id), stream) for processor_id, stream in named_streams + indexed_streams}
    if not device_streams:
        for entry in structure.get("continuous", []):
            stream = entry["stream_name"] if "stream_name" in entry else str(entry["source_processor_sub_idx"])
            device_streams.add((entry["source_processor_id"], stream))
    return device_streams


def _folder_sort_key(folder_name: str) -> tuple[int, str]:
    """Order the ``experiment<index>`` and ``recording<index>`` folders by their index, so 10 follows 9."""
    match = re.search(r"(\d+)$", folder_name)
    return (int(match.group()) if match else 0, folder_name)


def _to_default_metadata_key(source_name: str) -> str:
    """``"ProbeA-AP/TTL"`` -> ``probe_a_ap_ttl``: snake case, with a break where a lowercase letter meets a capital."""
    with_breaks = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", source_name)
    return re.sub(r"[^a-zA-Z0-9]+", "_", with_breaks).strip("_").lower()


def _to_default_event_name(source_name: str) -> str:
    """``"ProbeA-AP/TTL"`` -> ``ProbeAAPTTL``: the parts joined with their capitals kept.

    The events writer takes a name with no underscore as the table name, where it would lowercase the inner
    capitals of a snake case name (``Probea``).
    """
    parts = re.split(r"[^a-zA-Z0-9]+", source_name)
    return "".join(part[:1].upper() + part[1:] for part in parts)


def _get_stream_kind(path: Path) -> str | None:
    """Classify an event stream by the arrays it holds, or return None for one this reader does not read."""
    if (path / "states.npy").exists() or (path / "channel_states.npy").exists():
        return "ttl"
    if (path / "text.npy").exists():
        return "text"
    return None


def _read_sample_numbers(path: Path) -> np.ndarray:
    """Read the position of each event of one source in the sample count of its stream.

    From v0.6 on the count is in ``sample_numbers.npy`` (``samples.npy`` in its first builds), beside a
    ``timestamps.npy`` in seconds. Before that there were no seconds and ``timestamps.npy`` held the count itself.
    """
    for file_name in ("sample_numbers.npy", "samples.npy", "timestamps.npy"):
        if (path / file_name).exists():
            return np.load(path / file_name)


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

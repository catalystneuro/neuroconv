"""Read the Event and Marker variables of NeuroExplorer ``.nex`` and ``.nex5`` files.

The layouts are ``NexFileHeader`` and ``NexVarHeader`` in ``NexFile.h`` and ``Nex5FileHeader`` and
``Nex5VarHeader`` in ``Nex5File.h``, from the specification archives NeuroExplorer publishes
(https://www.neuroexplorer.com/downloadspage/). A file is a file header, one header per variable, and the data
arrays the variable headers point at. Timestamps are stored as ticks of the file's timestamp frequency.
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from struct import Struct

import numpy as np

_EVENT, _INTERVAL, _MARKER = 1, 2, 6
_VARIABLE_KINDS = {_EVENT: "event", _INTERVAL: "interval", _MARKER: "marker"}

_NEX_MAGIC, _NEX5_MAGIC = b"NEX1", b"NEX5"
_NAME_SIZE = 64

# NexFileHeader and Nex5FileHeader after the magic number: version, comment, timestamp frequency, a skipped pair of
# 32-bit tick counts or one 64-bit start tick, and the number of variables.
_FILE_FIELDS = Struct("<i256sd8xi")

_NEX_FILE_HEADER_SIZE = 544
_NEX_VARIABLE_HEADER_SIZE = 208
# NexVarHeader up to MarkerLength. DataOffset is read unsigned: it is stored as a signed 32-bit integer, so
# variables placed past 2 GB wrap to negative values whose low 32 bits are still the right position.
_NEX_VARIABLE_FIELDS = Struct("<ii64sIi52xii")

_NEX5_FILE_HEADER_SIZE = 356
_NEX5_VARIABLE_HEADER_SIZE = 244
# Nex5VarHeader up to MarkerLength.
_NEX5_VARIABLE_FIELDS = Struct("<ii64sQQi76xiii")


@dataclass
class _Variable:
    """The header of one NeuroExplorer variable."""

    name: str
    kind: str
    data_offset: int
    count: int
    timestamp_dtype: np.dtype
    marker_values_are_numbers: bool = False
    number_of_marker_fields: int = 0
    marker_length: int = 0


@dataclass
class _NeuroExplorerFile:
    """The headers of a NeuroExplorer file that the events reader needs."""

    file_path: Path
    version: int
    timestamp_frequency: float
    text_encoding: str
    variables: dict[str, _Variable] = field(default_factory=dict)

    def get_default_event_sources(self) -> list[str]:
        return [name for name, variable in self.variables.items() if variable.count > 0]


def _decode_name(raw: bytes, encoding: str) -> str:
    return raw.split(b"\0", 1)[0].decode(encoding)


def _read_neuroexplorer_header(file_path: Path) -> _NeuroExplorerFile:
    """Read the file header and the headers of the Event and Marker variables, in file order."""
    with open(file_path, "rb") as stream:
        magic = stream.read(4)
        if magic == _NEX_MAGIC:
            file_header_size, variable_header_size = _NEX_FILE_HEADER_SIZE, _NEX_VARIABLE_HEADER_SIZE
            variable_fields = _NEX_VARIABLE_FIELDS
            # The .nex specification does not state the text encoding; the .nex5 one says UTF-8.
            text_encoding = "latin-1"
        elif magic == _NEX5_MAGIC:
            file_header_size, variable_header_size = _NEX5_FILE_HEADER_SIZE, _NEX5_VARIABLE_HEADER_SIZE
            variable_fields = _NEX5_VARIABLE_FIELDS
            text_encoding = "utf-8"
        else:
            raise ValueError(f"'{file_path}' is not a NeuroExplorer file: it does not start with NEX1 or NEX5.")

        file_header = stream.read(file_header_size - 4)
        version, _, timestamp_frequency, number_of_variables = _FILE_FIELDS.unpack_from(file_header)
        variable_headers = stream.read(number_of_variables * variable_header_size)
    if len(variable_headers) != number_of_variables * variable_header_size:
        raise ValueError(f"'{file_path}' is truncated: it declares {number_of_variables} variable headers.")

    neuroexplorer_file = _NeuroExplorerFile(
        file_path=Path(file_path),
        version=version,
        timestamp_frequency=timestamp_frequency,
        text_encoding=text_encoding,
    )
    frame_interval = None
    for position in range(0, len(variable_headers), variable_header_size):
        if magic == _NEX_MAGIC:
            variable_type, _, raw_name, data_offset, count, number_of_marker_fields, marker_length = (
                variable_fields.unpack_from(variable_headers, position)
            )
            timestamp_dtype, marker_values_are_numbers = np.dtype("<i4"), False
        else:
            (
                variable_type,
                _,
                raw_name,
                data_offset,
                count,
                timestamp_data_type,
                marker_data_type,
                number_of_marker_fields,
                marker_length,
            ) = variable_fields.unpack_from(variable_headers, position)
            timestamp_dtype = np.dtype("<i8" if timestamp_data_type == 1 else "<i4")
            marker_values_are_numbers = marker_data_type == 1
        if variable_type not in _VARIABLE_KINDS:
            continue
        if variable_type == _INTERVAL and raw_name.split(b"\0", 1)[0] != b"Frame":
            continue
        name = _decode_name(raw_name, text_encoding)
        variable = _Variable(
            name=name,
            kind=_VARIABLE_KINDS[variable_type],
            data_offset=data_offset,
            count=count,
            timestamp_dtype=timestamp_dtype,
            marker_values_are_numbers=marker_values_are_numbers,
            number_of_marker_fields=number_of_marker_fields if variable_type == _MARKER else 0,
            marker_length=marker_length if variable_type == _MARKER else 0,
        )
        if variable_type == _INTERVAL:
            frame_interval = variable
            continue
        if name in neuroexplorer_file.variables:
            raise ValueError(f"'{file_path}' declares two variables named {name!r}.")
        neuroexplorer_file.variables[name] = variable
    if frame_interval is not None:
        _remove_duplicate_frame_events(neuroexplorer_file, frame_interval)
    return neuroexplorer_file


def _remove_duplicate_frame_events(neuroexplorer_file: _NeuroExplorerFile, frame_interval: _Variable) -> None:
    """Omit frame Event variables whose timestamps are all present in the corresponding Frame endpoints."""
    variables = neuroexplorer_file.variables
    frame_events = {
        name: endpoint
        for endpoint, name in enumerate(("FrameStart", "FrameEnd"))
        if name in variables and variables[name].kind == "event" and 0 < variables[name].count <= frame_interval.count
    }
    if not frame_events:
        return

    with open(neuroexplorer_file.file_path, "rb") as stream:
        stream.seek(frame_interval.data_offset)
        endpoint_count = 2 * frame_interval.count
        frame_ticks = np.fromfile(stream, dtype=frame_interval.timestamp_dtype, count=endpoint_count)
        if frame_ticks.size != endpoint_count:
            return
        endpoints = frame_ticks.reshape(2, frame_interval.count)

        for name, endpoint in frame_events.items():
            variable = variables[name]
            stream.seek(variable.data_offset)
            event_ticks = np.fromfile(stream, dtype=variable.timestamp_dtype, count=variable.count)
            if event_ticks.size != variable.count:
                continue
            endpoint_ticks = endpoints[endpoint]
            if np.array_equal(event_ticks, endpoint_ticks) or Counter(event_ticks) <= Counter(endpoint_ticks):
                del variables[name]


def _read_variable(neuroexplorer_file: _NeuroExplorerFile, name: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read one variable as timestamps in seconds and any recorded marker fields.

    Marker fields are keyed by their stored names, with each value in its stored encoding: text cut at its
    first null byte, or an unsigned 32-bit integer.
    """
    variable = neuroexplorer_file.variables[name]
    frequency = neuroexplorer_file.timestamp_frequency
    count = variable.count
    with open(neuroexplorer_file.file_path, "rb") as stream:
        stream.seek(variable.data_offset)
        timestamps = np.fromfile(stream, dtype=variable.timestamp_dtype, count=count)
        marker_fields = {}
        for _ in range(variable.number_of_marker_fields):
            field_name = _decode_name(stream.read(_NAME_SIZE), neuroexplorer_file.text_encoding)
            if variable.marker_values_are_numbers:
                values = np.fromfile(stream, dtype="<u4", count=count).astype(np.uint32)
            else:
                raw_values = stream.read(count * variable.marker_length)
                values = np.asarray(
                    [
                        _decode_name(
                            raw_values[start : start + variable.marker_length], neuroexplorer_file.text_encoding
                        )
                        for start in range(0, len(raw_values), variable.marker_length)
                    ],
                    dtype=str,
                )
            marker_fields[field_name] = values

    read_counts = [timestamps.size, *(values.size for values in marker_fields.values())]
    if any(read_count != count for read_count in read_counts):
        raise ValueError(f"'{neuroexplorer_file.file_path}' is truncated in the data of variable {name!r}.")
    return timestamps / frequency, marker_fields

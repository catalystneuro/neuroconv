"""Read the digital input, serial input, comment and recording event packets of Blackrock event files (`.nev`).

The layouts follow the Blackrock file specification documents LB-0110 revision 7.0 (file spec 3.0) and LB-0023
revision 7.00, with the 2.x layouts as implemented by python-neo's `BlackrockRawIO`. Spec 2.0 event files share the
spec 2.1 layout.

An event file is a basic header, extended headers, and fixed-size packets. A packet starts with a timestamp and a
packet identifier. Identifier 0 is the digital input port, or the serial input when the serial flag of the
insertion reason is set, 0xFFFF a comment and 0xFFF9 a recording event, the only kinds of packet read here.
Identifiers from 1 to 0x7FFF are spike packets of that electrode, and the other identifiers from 0xFFFA up are video
sync, button triggers, log entries and configuration changes.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_NEV_BASIC_HEADER = np.dtype(
    [
        ("file_id", "S8"),
        ("ver_major", "u1"),
        ("ver_minor", "u1"),
        ("additional_flags", "<u2"),
        ("bytes_in_headers", "<u4"),
        ("bytes_in_data_packets", "<u4"),
        ("timestamp_resolution", "<u4"),
        ("sample_resolution", "<u4"),
        ("year", "<u2"),
        ("month", "<u2"),
        ("weekday", "<u2"),
        ("day", "<u2"),
        ("hour", "<u2"),
        ("minute", "<u2"),
        ("second", "<u2"),
        ("millisecond", "<u2"),
        ("application", "S32"),
        ("comment", "S256"),
        ("extended_header_count", "<u4"),
    ]
)

_DIGITAL_PACKET_ID = 0
_COMMENT_PACKET_ID = 0xFFFF
_SERIAL_FLAG = 0b10000000
_RECORDING_EVENT_PACKET_ID = 0xFFF9


@dataclass
class _NEVEvents:
    file_path: Path
    spec: str
    timestamp_resolution: int
    """Ticks per second of every timestamp in the file: 30,000, or 1,000,000,000 for PTP (Precision Time
    Protocol) files."""
    time_origin: datetime | None
    application: str
    comment: str
    digital_events: np.ndarray
    """Structured: `timestamp`, `insertion_reason` (the flags of the packet as a word, such as
    `data_lines_changed`) and `value`, the 16-bit word of the digital input port. The packets of the serial input
    are not here."""
    serial_events: np.ndarray
    """Structured, one per byte received at the serial input: `timestamp` and `value`, the byte (0 to 255)."""
    comments: np.ndarray
    """Structured, one per comment: `timestamp` (the start of the comment, or the timestamp of its packet when the
    file does not store the start), `comment` (the text), `start_to_entry_ticks` (the ticks from the start to the
    packet, not a number when the file does not store the start) and `color` (the color code of the comment in
    hexadecimal, empty when the file does not store one)."""
    recording_events: np.ndarray
    """Structured, one per recording event packet: `timestamp` and `reason` (the event reason of the packet as a
    word: `start`, `stop`, `pause` or `resume`)."""


def _read_time_origin(header: np.void) -> datetime | None:
    """The time origin is a Windows SYSTEMTIME, in UTC since spec 2.3 (LB-0110, table 4-1)."""
    if header["year"] == 0:
        return None
    return datetime(
        year=int(header["year"]),
        month=int(header["month"]),
        day=int(header["day"]),
        hour=int(header["hour"]),
        minute=int(header["minute"]),
        second=int(header["second"]),
        microsecond=int(header["millisecond"]) * 1000,
        tzinfo=timezone.utc,
    )


def read_event_file(file_path: str | Path) -> _NEVEvents:
    """Read the headers and the digital input, serial input, comment and recording event packets of a Blackrock
    event file."""
    file_path = Path(file_path)
    file_size = file_path.stat().st_size
    if file_size < _NEV_BASIC_HEADER.itemsize:
        raise ValueError(
            f"'{file_path.name}' is {file_size} bytes long, shorter than the {_NEV_BASIC_HEADER.itemsize}-byte "
            "basic header of a Blackrock event file."
        )
    basic_header = np.fromfile(file_path, dtype=_NEV_BASIC_HEADER, count=1)[0]
    if basic_header["file_id"] not in (b"NEURALEV", b"BREVENTS"):
        raise ValueError(f"'{file_path.name}' does not start with a Blackrock event file identifier.")
    spec = f"{basic_header['ver_major']}.{basic_header['ver_minor']}"
    bytes_in_headers = int(basic_header["bytes_in_headers"])
    packet_size = int(basic_header["bytes_in_data_packets"])
    timestamp_resolution = int(basic_header["timestamp_resolution"])

    timestamp_type = "<u8" if spec == "3.0" else "<u4"
    timestamp_size = np.dtype(timestamp_type).itemsize
    packet_count = max(file_size - bytes_in_headers, 0) // packet_size
    common_dtype = np.dtype(
        [("timestamp", timestamp_type), ("packet_id", "<u2"), ("body", f"V{packet_size - timestamp_size - 2}")]
    )
    if packet_count == 0:
        packets = np.zeros(0, dtype=common_dtype)
    else:
        packets = np.memmap(file_path, dtype=common_dtype, mode="r", offset=bytes_in_headers, shape=(packet_count,))

    packet_ids = np.asarray(packets["packet_id"])
    # A packet whose timestamp is all ones continues the previous packet's payload (LB-0110, section 4.3).
    is_continuation = np.asarray(packets["timestamp"]) == np.iinfo(timestamp_type).max

    digital_fields = [("insertion_reason", "u1"), ("reserved", "u1"), ("value", "<u2")]
    remainder = packet_size - timestamp_size - 2 - np.dtype(digital_fields).itemsize
    digital_dtype = np.dtype(
        [("timestamp", timestamp_type), ("packet_id", "<u2"), *digital_fields]
        + ([("unused", f"V{remainder}")] if remainder > 0 else [])
    )
    port_packets = np.asarray(packets[(packet_ids == _DIGITAL_PACKET_ID) & ~is_continuation]).view(digital_dtype)
    # The insertion reason is a byte of flags (LB-0110, table 4-7). Bit 7 marks a byte received at the serial input,
    # which holds the byte in the low 8 bits of the value. The other packets are those of the digital input port.
    is_serial = (port_packets["insertion_reason"] & _SERIAL_FLAG) != 0
    serial_packets = port_packets[is_serial]
    serial_events = np.zeros(len(serial_packets), dtype=[("timestamp", "<u8"), ("value", "u1")])
    serial_events["timestamp"] = serial_packets["timestamp"]
    serial_events["value"] = serial_packets["value"] & 0xFF

    # For the digital input, bit 0 of the insertion reason is a change on the data lines, bit 1 the strobe, and bits
    # 2 to 6 are reserved. A packet with a reserved bit, or with no bit at all, keeps its number.
    digital_packets = port_packets[~is_serial]
    reason_numbers = np.asarray(digital_packets["insertion_reason"])
    insertion_reasons = np.select(
        [
            ((reason_numbers & 0b01111100) != 0) | (reason_numbers == 0),
            (reason_numbers & 0b00000010) != 0,
        ],
        [np.char.add("reserved_", reason_numbers.astype(str)), "strobe_pin_rose"],
        default="data_lines_changed",
    )
    digital_events = np.zeros(
        len(digital_packets),
        dtype=[("timestamp", "<u8"), ("insertion_reason", insertion_reasons.dtype), ("value", "<u2")],
    )
    digital_events["timestamp"] = digital_packets["timestamp"]
    digital_events["insertion_reason"] = insertion_reasons
    digital_events["value"] = digital_packets["value"]

    # The text of a comment fills the rest of the packet and does not need to be null terminated (LB-0110, table
    # 4-9). It is read as bytes, as a byte string would lose the zero bytes that end UTF-16 text. A packet with
    # character set 255 is a region of interest event of NeuroMotive and holds no text (LB-0023), so it is left out.
    comment_dtype = np.dtype(
        [
            ("timestamp", timestamp_type),
            ("packet_id", "<u2"),
            ("character_set", "u1"),
            ("flag", "u1"),
            ("data", "<u4"),
            ("text", f"V{packet_size - timestamp_size - 8}"),
        ]
    )
    comment_packets = np.asarray(packets[(packet_ids == _COMMENT_PACKET_ID) & ~is_continuation]).view(comment_dtype)
    comment_packets = comment_packets[comment_packets["character_set"] != 255]
    comment_texts = np.array(
        [
            (
                bytes(packet["text"]).decode("utf-16-le", errors="replace")
                if packet["character_set"] == 1
                else bytes(packet["text"]).decode("latin-1")
            ).split("\x00", 1)[0]
            for packet in comment_packets
        ],
        dtype=str,
    )
    # The flag of a packet says what its data field holds: 0 a color and 1 the start of the comment (LB-0110, table
    # 4-9). Central 7 writes a comment as two packets, one with each, so a packet with a color directly followed by
    # one with a start, at the same timestamp and with the same text, is one comment.
    comment_timestamps = comment_packets["timestamp"].astype("<i8")
    has_color = comment_packets["flag"] == 0
    has_start = comment_packets["flag"] == 1
    is_first_of_pair = np.zeros(len(comment_packets), dtype=bool)
    is_first_of_pair[:-1] = (
        has_color[:-1]
        & has_start[1:]
        & (comment_timestamps[:-1] == comment_timestamps[1:])
        & (comment_texts[:-1] == comment_texts[1:])
    )
    is_second_of_pair = np.roll(is_first_of_pair, 1)
    # The timestamp of the packet is the moment the comment was completed, the press of Enter for a comment typed in
    # Central. Spec 2.x stores the start as a timestamp. Spec 3.0 stores the time from the start to the packet: in
    # ticks when the file counts ticks, as measured by typing comments in Central 7.7.0, and in microseconds in a
    # PTP file, whose timestamps do not fit in the 4 bytes of the field.
    comment_data = comment_packets["data"].astype("<i8")
    if spec != "3.0":
        start_to_entry_ticks = comment_timestamps - comment_data
    elif timestamp_resolution == 1_000_000_000:
        start_to_entry_ticks = comment_data * 1000
    else:
        start_to_entry_ticks = comment_data
    start_to_entry_ticks = np.where(has_start, start_to_entry_ticks, 0)
    start_to_entry_ticks[is_first_of_pair] = start_to_entry_ticks[is_second_of_pair]
    has_start[is_first_of_pair] = True
    colors = np.array(
        [f"0x{number:08X}" if is_color else "" for number, is_color in zip(comment_data, has_color)], dtype=str
    )
    comments = np.zeros(
        np.count_nonzero(~is_second_of_pair),
        dtype=[
            ("timestamp", "<u8"),
            ("comment", comment_texts.dtype),
            ("start_to_entry_ticks", "<f8"),
            ("color", colors.dtype),
        ],
    )
    comments["timestamp"] = (comment_timestamps - start_to_entry_ticks)[~is_second_of_pair]
    comments["comment"] = comment_texts[~is_second_of_pair]
    comments["start_to_entry_ticks"] = np.where(has_start, start_to_entry_ticks, np.nan)[~is_second_of_pair]
    comments["color"] = colors[~is_second_of_pair]

    # The event reason is a 16-bit number (LB-0110, table 4-13), read here into a word for what it says. A number
    # the specification does not define keeps its number.
    recording_event_dtype = np.dtype(
        [
            ("timestamp", timestamp_type),
            ("packet_id", "<u2"),
            ("event_reason", "<u2"),
            ("reserved", f"V{packet_size - timestamp_size - 4}"),
        ]
    )
    recording_event_packets = np.asarray(packets[(packet_ids == _RECORDING_EVENT_PACKET_ID) & ~is_continuation]).view(
        recording_event_dtype
    )
    event_reason_numbers = np.asarray(recording_event_packets["event_reason"])
    reasons = np.select(
        [event_reason_numbers == 0, event_reason_numbers == 1, event_reason_numbers == 2, event_reason_numbers == 3],
        ["start", "stop", "pause", "resume"],
        default=np.char.add("unknown_", event_reason_numbers.astype(str)),
    )
    recording_events = np.zeros(len(recording_event_packets), dtype=[("timestamp", "<u8"), ("reason", reasons.dtype)])
    recording_events["timestamp"] = recording_event_packets["timestamp"]
    recording_events["reason"] = reasons

    return _NEVEvents(
        file_path=file_path,
        spec=spec,
        timestamp_resolution=timestamp_resolution,
        time_origin=_read_time_origin(basic_header),
        application=basic_header["application"].split(b"\x00", 1)[0].decode("latin-1").strip(),
        comment=basic_header["comment"].split(b"\x00", 1)[0].decode("latin-1").strip(),
        digital_events=digital_events,
        serial_events=serial_events,
        comments=comments,
        recording_events=recording_events,
    )

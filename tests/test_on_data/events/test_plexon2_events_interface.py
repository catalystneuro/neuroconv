import re
import struct
from datetime import datetime, timezone

import numpy as np
import pytest
from pynwb import NWBHDF5IO, read_nwb

from neuroconv import NWBConverter
from neuroconv.datainterfaces import Plexon2EventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH

PL2_DATA_PATH = ECEPHY_DATA_PATH / "plexon" / "pl2"
TETRODE_PATH = PL2_DATA_PATH / "trode_layout" / "tetrode" / "spikes_wideband_field_potentials_auxiliary_and_events.pl2"
PLEXUTIL_PATH = PL2_DATA_PATH / "header_variant" / "plexutil_conversion" / "spikes_and_events.pl2"
SHIFTED_SOURCE_NUMBERS_PATH = (
    PL2_DATA_PATH
    / "source_numbering"
    / "configuration_dependent_source_ids"
    / "spikes_wideband_spike_filtered_field_potentials_and_auxiliary.pl2"
)


class TestTetrodeRecording(EventsInterfaceTestMixin):
    """A tetrode recording with events on three single-bit channels and four strobed words."""

    data_interface_cls = Plexon2EventsInterface
    interface_kwargs = {"file_path": TETRODE_PATH}
    expected_temporal_alignment_keys = ("EVT01", "EVT02", "EVT03", "Strobed")
    # The digital channel headers of the file, in header order, including the channels with no events.
    expected_event_sources = (
        "KBD1",
        "KBD2",
        "KBD3",
        "KBD4",
        "KBD5",
        "KBD6",
        "KBD7",
        "KBD8",
        "EVT01",
        "EVT02",
        "EVT03",
        "EVT04",
        "EVT05",
        "EVT06",
        "EVT07",
        "EVT08",
        "EVT09",
        "EVT10",
        "EVT11",
        "EVT12",
        "EVT13",
        "EVT14",
        "EVT15",
        "EVT16",
        "EVT17",
        "EVT18",
        "EVT19",
        "EVT20",
        "EVT21",
        "EVT22",
        "EVT23",
        "EVT24",
        "EVT25",
        "EVT26",
        "EVT27",
        "EVT28",
        "EVT29",
        "EVT30",
        "EVT31",
        "EVT32",
        "Strobed",
        "RSTART",
        "RSTOP",
        "CPX1",
        "CPX2",
        "CPX3",
    )

    def check_extracted_metadata(self, metadata: dict):
        # The date and time in the header of the file.
        expected_session_start_time = datetime(2013, 11, 20, 16, 4, 21)
        # The description comes from one place in the interface, so it is checked once, here.
        expected_strobed_columns = {
            "strobed_word": {
                "column_name": "strobed_word",
                "description": "Complete unsigned 16-bit word captured by the strobed input.",
            }
        }
        expected_evt01_event_type = {"event_name": "EVT01"}

        session_start_time = metadata["NWBFile"]["session_start_time"]
        event_types = metadata["Events"]["spikes_wideband_field_potentials_auxiliary_and_events"]["event_types"]
        strobed_columns = event_types["Strobed"]["columns"]
        evt01_event_type = event_types["EVT01"]
        assert session_start_time == expected_session_start_time
        assert strobed_columns == expected_strobed_columns
        assert evt01_event_type == expected_evt01_event_type

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # The timestamps of each channel in seconds, from ticks of the 40 kHz clock. The data blocks count ticks from
        # the start of the recording, which the header places at tick 3339180 of the file clock, and the written ticks
        # add the two: the first EVT01 event is at tick 27242 of its block, so at 3366422.
        expected_evt01_timestamps = np.array([3366422, 3374740]) / 40000
        expected_evt02_timestamps = np.array([3370581, 3374777]) / 40000
        expected_evt03_timestamps = np.array([3378980]) / 40000
        expected_strobed_timestamps = np.array([3366459, 3370619, 3374817, 3379017]) / 40000
        # The 16-bit values of the Strobed channel.
        expected_strobed_words = [65281, 65282, 65283, 65284]
        expected_strobed_word_dtype = np.uint16
        expected_evt01_colnames = ("timestamp",)
        expected_strobed_colnames = ("timestamp", "strobed_word")

        evt01_timestamps = nwbfile.events["EVT01"]["timestamp"][:]
        evt02_timestamps = nwbfile.events["EVT02"]["timestamp"][:]
        evt03_timestamps = nwbfile.events["EVT03"]["timestamp"][:]
        strobed_timestamps = nwbfile.events["Strobed"]["timestamp"][:]
        strobed_words = list(nwbfile.events["Strobed"]["strobed_word"][:])
        strobed_word_dtype = nwbfile.events["Strobed"]["strobed_word"][:].dtype
        evt01_colnames = nwbfile.events["EVT01"].colnames
        strobed_colnames = nwbfile.events["Strobed"].colnames
        assert np.array_equal(evt01_timestamps, expected_evt01_timestamps)
        assert np.array_equal(evt02_timestamps, expected_evt02_timestamps)
        assert np.array_equal(evt03_timestamps, expected_evt03_timestamps)
        assert np.array_equal(strobed_timestamps, expected_strobed_timestamps)
        assert strobed_words == expected_strobed_words
        assert strobed_word_dtype == expected_strobed_word_dtype
        assert evt01_colnames == expected_evt01_colnames
        assert strobed_colnames == expected_strobed_colnames
        nwbfile.read_io.close()


class TestPlexUtilConversion(EventsInterfaceTestMixin):
    """A file converted to PL2 by PlexUtil, with events over the whole recording and repeated strobed words."""

    data_interface_cls = Plexon2EventsInterface
    interface_kwargs = {"file_path": PLEXUTIL_PATH}
    expected_temporal_alignment_keys = ("Event001", "Event002", "Event003", "Strobed")
    # The digital channel headers of the file, in header order.
    expected_event_sources = ("Event001", "Event002", "Event003", "RSTART", "RSTOP", "Strobed")

    def check_extracted_metadata(self, metadata: dict):
        # The date and time in the header of the file.
        expected_session_start_time = datetime(2017, 9, 8, 10, 56, 4)

        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # The number of timestamps of each channel in its data blocks.
        expected_number_of_event001_events = 1071
        expected_number_of_event002_events = 12056
        expected_number_of_event003_events = 563
        expected_number_of_strobed_events = 1071
        # The first seven and the last timestamps of the Strobed channel, ticks of the 40 kHz clock, in seconds. The
        # start of the recording is at tick 0 in this file. The last one, 2985 s in, shows the reader reaches the end
        # of the recording across the gaps between data blocks.
        expected_first_strobed_timestamps = np.array([101580, 132752, 247086, 278258, 349820, 455172, 561543]) / 40000
        expected_last_strobed_timestamp = 119401956 / 40000
        # The 16-bit values of the first seven strobed words. The word 18 repeats, and each repeat is its own event.
        expected_first_strobed_words = [18, 13, 14, 5, 12, 18, 8]

        number_of_event001_events = len(nwbfile.events["Event001"])
        number_of_event002_events = len(nwbfile.events["Event002"])
        number_of_event003_events = len(nwbfile.events["Event003"])
        strobed_timestamps = nwbfile.events["Strobed"]["timestamp"][:]
        number_of_strobed_events = len(strobed_timestamps)
        first_strobed_timestamps = strobed_timestamps[:7]
        last_strobed_timestamp = strobed_timestamps[-1]
        first_strobed_words = list(nwbfile.events["Strobed"]["strobed_word"][:7])
        assert number_of_event001_events == expected_number_of_event001_events
        assert number_of_event002_events == expected_number_of_event002_events
        assert number_of_event003_events == expected_number_of_event003_events
        assert number_of_strobed_events == expected_number_of_strobed_events
        assert np.array_equal(first_strobed_timestamps, expected_first_strobed_timestamps)
        assert last_strobed_timestamp == expected_last_strobed_timestamp
        assert first_strobed_words == expected_first_strobed_words
        nwbfile.read_io.close()


class TestPlexUtilStrobedWordsSeparated(EventsInterfaceTestMixin):
    """The PlexUtil file, with the Strobed channel separated into one event type per word."""

    data_interface_cls = Plexon2EventsInterface
    interface_kwargs = {
        "file_path": PLEXUTIL_PATH,
        "event_extraction_configuration": {
            "strobes": {"source": "Strobed", "separation": {"by_payload_fields": ["strobed_word"]}}
        },
    }
    # The file holds the 25 words 0 to 24, and each word is an event type, in the order the words first appear.
    expected_temporal_alignment_keys = (
        "strobes_18",
        "strobes_13",
        "strobes_14",
        "strobes_5",
        "strobes_12",
        "strobes_8",
        "strobes_11",
        "strobes_1",
        "strobes_21",
        "strobes_6",
        "strobes_19",
        "strobes_2",
        "strobes_22",
        "strobes_16",
        "strobes_20",
        "strobes_0",
        "strobes_9",
        "strobes_7",
        "strobes_15",
        "strobes_24",
        "strobes_10",
        "strobes_17",
        "strobes_4",
        "strobes_23",
        "strobes_3",
    )
    expected_event_sources = ("Event001", "Event002", "Event003", "RSTART", "RSTOP", "Strobed")

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        # The 41 timestamps of the Strobed channel whose word is 18, ticks of the 40 kHz clock, in seconds. Each
        # repeat of the word is its own event, the first two being the first and the sixth strobed words of the file.
        expected_word_18_timestamps = (
            np.array(
                [
                    101580,
                    455172,
                    6702488,
                    7148584,
                    8861869,
                    11533864,
                    11704726,
                    17702977,
                    18836103,
                    23725795,
                    26074977,
                    38793152,
                    39377566,
                    42507139,
                    43679448,
                    46551441,
                    48676640,
                    49566446,
                    49830667,
                    55288838,
                    57273371,
                    58557434,
                    64619548,
                    64803453,
                    64882985,
                    66042635,
                    66158141,
                    66402790,
                    67630058,
                    73536547,
                    76867996,
                    78502882,
                    78644794,
                    80244408,
                    80504875,
                    82038043,
                    82810740,
                    86227619,
                    91847673,
                    92826075,
                    94909125,
                ]
            )
            / 40000
        )

        word_18_timestamps = nwbfile.events["Strobes18"]["timestamp"][:]
        assert np.array_equal(word_18_timestamps, expected_word_18_timestamps)
        nwbfile.read_io.close()


class TestShiftedSourceNumbers:
    """A file whose source numbers depend on the acquisition configuration, with digital channels and no events.

    Not a mixin class: the shared temporal alignment tests need events to move.
    """

    def test_event_source_discovery(self):
        # The digital channel headers of the file, in header order. None of them holds events.
        expected_event_sources = [
            "KBD1",
            "KBD2",
            "KBD3",
            "KBD4",
            "KBD5",
            "KBD6",
            "KBD7",
            "KBD8",
            "EVT01",
            "EVT02",
            "EVT03",
            "EVT04",
            "EVT05",
            "EVT06",
            "EVT07",
            "EVT08",
            "EVT09",
            "EVT10",
            "EVT11",
            "EVT12",
            "EVT13",
            "EVT14",
            "EVT15",
            "EVT16",
            "EVT17",
            "EVT18",
            "EVT19",
            "EVT20",
            "EVT21",
            "EVT22",
            "EVT23",
            "EVT24",
            "EVT25",
            "EVT26",
            "EVT27",
            "EVT28",
            "EVT29",
            "EVT30",
            "EVT31",
            "EVT32",
            "Strobed",
            "RSTART",
            "RSTOP",
            "CPX1",
            "CPX2",
            "CPX3",
        ]

        event_sources = Plexon2EventsInterface.get_available_event_sources(file_path=SHIFTED_SOURCE_NUMBERS_PATH)
        assert event_sources == expected_event_sources

    def test_default_configuration_has_no_event_types(self):
        # With no configuration only the channels that hold events are read, and this file has none.
        expected_event_type_source_ids = []

        interface = Plexon2EventsInterface(file_path=SHIFTED_SOURCE_NUMBERS_PATH)
        event_type_source_ids = interface.get_event_type_source_ids()
        assert event_type_source_ids == expected_event_type_source_ids

    def test_requested_channels_are_written_as_tables_with_no_rows(self, tmp_path):
        configuration = {"EVT04": {"source": "EVT04"}, "Strobed": {"source": "Strobed"}}
        expected_number_of_evt04_events = 0
        expected_number_of_strobed_events = 0
        # The strobed words are 16-bit values, also in a table with no rows.
        expected_strobed_word_dtype = np.uint16

        interface = Plexon2EventsInterface(
            file_path=SHIFTED_SOURCE_NUMBERS_PATH, event_extraction_configuration=configuration
        )
        nwbfile_path = tmp_path / "silent.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path)
        with NWBHDF5IO(nwbfile_path, mode="r") as io:
            events = io.read().events
            number_of_evt04_events = len(events["EVT04"])
            number_of_strobed_events = len(events["Strobed"])
            strobed_word_dtype = events["Strobed"]["strobed_word"].data.dtype
        assert number_of_evt04_events == expected_number_of_evt04_events
        assert number_of_strobed_events == expected_number_of_strobed_events
        assert strobed_word_dtype == expected_strobed_word_dtype


class TestPlexon2EventsInterfaceEdgeCases:
    """A file built in a temporary folder, and the configurations the interface refuses."""

    @pytest.fixture
    def footerless_file_path(self, tmp_path):
        """A PL2 file with no footer and three digital channels, all with channel number 1.

        Sources 12 and 13 share the name "Repeated" and source 14 has no name. Source 13 has a control block with
        the same source and channel numbers as its digital block, which the reader skips by its record type. Its
        digital block holds two events at the same tick and is padded with zeros. The start of the recording is at
        tick 10 and the clock runs at 40 kHz.
        """

        def channel_header(source, channel, name, source_name):
            record = bytearray(368)
            struct.pack_into("<BBH", record, 0, 0xD6, source, 176)
            record[16 : 16 + len(name)] = name
            struct.pack_into("<II", record, 80, source, channel)
            record[112 : 112 + len(source_name)] = source_name
            return record

        def event_block(kind, source, channel, ticks, values, padding=0):
            count = len(ticks)
            record = struct.pack("<BBHHQ2x", kind, source, 5 * count + padding, channel, count)
            record += struct.pack(f"<{count}Q{count}H", *ticks, *values) + bytes(2 * padding)
            return record + bytes(-len(record) % 16)

        header = bytearray(0x480)
        header[:16] = b"\xfe\x00\x00\x00\x00\x00\x00\x00\x03\x00PLEXON"
        header[0x10], header[0x11], header[0xD0] = 0xD2, 0x0E, 0xD3
        struct.pack_into("<dI", header, 0x258, 40000.0, 3)
        channels = (
            channel_header(12, 1, b"Repeated", b"Single-bit events")
            + channel_header(13, 1, b"Repeated", b"Other events")
            + channel_header(14, 1, b"", b"Multi-DI strobed")
        )
        blocks = (
            event_block(0x59, 13, 1, [0], [1])
            + event_block(0x5A, 12, 1, [20], [1])
            + event_block(0x5A, 13, 1, [2**33, 2**33], [65535, 65535], padding=12)
            + event_block(0x5A, 14, 1, [2**33 + 40], [32785])
        )
        data_start = len(header) + len(channels)
        struct.pack_into("<5Q", header, 0x20, data_start, data_start, data_start + len(blocks), 0, 10)
        path = tmp_path / "footerless.pl2"
        path.write_bytes(header + channels + blocks)
        return path

    def test_channels_sharing_a_name_take_their_source_and_channel_numbers(self, footerless_file_path, tmp_path):
        # A name shared by two channels takes the source and channel numbers, and a channel with no name takes them
        # alone. The one event of source 12 is at tick 20 of its block, and the start of the recording at tick 10,
        # so it is at tick 30.
        expected_table_names = ["RepeatedSource12Channel1", "RepeatedSource13Channel1", "Source14Channel1"]
        expected_repeated_source12_timestamps = [30 / 40000]

        interface = Plexon2EventsInterface(file_path=footerless_file_path)
        metadata = interface.get_metadata()
        metadata["NWBFile"]["session_start_time"] = datetime(2026, 11, 19, tzinfo=timezone.utc)
        nwbfile_path = tmp_path / "default.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)
        with NWBHDF5IO(nwbfile_path, mode="r") as io:
            events = io.read().events
            table_names = sorted(events)
            repeated_source12_timestamps = list(events["RepeatedSource12Channel1"]["timestamp"][:])
        assert table_names == expected_table_names
        assert repeated_source12_timestamps == expected_repeated_source12_timestamps

    def test_selected_words_keep_every_event_at_the_same_tick(self, footerless_file_path, tmp_path):
        configuration = {
            "words": {
                "source": "Repeated_source13_channel1",
                "separation": {"by_payload_fields": ["strobed_word"], "select": [65535, 17, None]},
            },
            "other": {"source": "source14_channel1"},
        }
        # One table per selected word and one for the second entry. The file holds no event with the word 17 or with
        # a missing word, so their tables have no rows.
        expected_table_names = ["Other", "Words17", "Words65535", "WordsMissing"]
        # The two events of source 13 are at tick 2**33 of their block, which is 8589934592, and the one of source 14
        # is 40 ticks later. The start of the recording is at tick 10, so they are at ticks 8589934602 and 8589934642.
        expected_words_65535_timestamps = [8589934602 / 40000, 8589934602 / 40000]
        expected_words_65535_words = [65535, 65535]
        expected_other_timestamps = [8589934642 / 40000]
        expected_other_words = [32785]
        expected_number_of_words_17_events = 0
        expected_number_of_words_missing_events = 0
        # The strobed words are 16-bit values, also in a table with no rows.
        expected_words_17_word_dtype = np.uint16
        expected_words_missing_word_dtype = np.uint16

        interface = Plexon2EventsInterface(file_path=footerless_file_path, event_extraction_configuration=configuration)
        metadata = interface.get_metadata()
        metadata["NWBFile"]["session_start_time"] = datetime(2026, 11, 19, tzinfo=timezone.utc)
        nwbfile_path = tmp_path / "selected.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)
        with NWBHDF5IO(nwbfile_path, mode="r") as io:
            events = io.read().events
            table_names = sorted(events)
            words_65535_timestamps = list(events["Words65535"]["timestamp"][:])
            words_65535_words = list(events["Words65535"]["strobed_word"][:])
            other_timestamps = list(events["Other"]["timestamp"][:])
            other_words = list(events["Other"]["strobed_word"][:])
            number_of_words_17_events = len(events["Words17"])
            number_of_words_missing_events = len(events["WordsMissing"])
            words_17_word_dtype = events["Words17"]["strobed_word"].data.dtype
            words_missing_word_dtype = events["WordsMissing"]["strobed_word"].data.dtype
        assert table_names == expected_table_names
        assert words_65535_timestamps == expected_words_65535_timestamps
        assert words_65535_words == expected_words_65535_words
        assert other_timestamps == expected_other_timestamps
        assert other_words == expected_other_words
        assert number_of_words_17_events == expected_number_of_words_17_events
        assert number_of_words_missing_events == expected_number_of_words_missing_events
        assert words_17_word_dtype == expected_words_17_word_dtype
        assert words_missing_word_dtype == expected_words_missing_word_dtype

    def test_unsupported_source_raises(self):
        configuration = {"key": {"source": "KBD1"}}
        expected_error = (
            "Event extraction entry 'key' cannot read 'KBD1': "
            "Only individual digital inputs and strobed words are supported."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            Plexon2EventsInterface(file_path=TETRODE_PATH, event_extraction_configuration=configuration)

    def test_float_word_in_select_raises_in_interface_and_converter(self):
        class Plexon2Converter(NWBConverter):
            data_interface_classes = {"events": Plexon2EventsInterface}

        source_data = {
            "file_path": TETRODE_PATH,
            "event_extraction_configuration": {
                "strobes": {
                    "source": "Strobed",
                    "separation": {"by_payload_fields": ["strobed_word"], "select": [65281.0]},
                },
            },
        }
        # The message ends with a link to the pydantic documentation, which names the installed pydantic version.
        expected_error = (
            "1 validation error for Plexon2EventsInterface.__init__\n"
            "event_extraction_configuration.strobes.separation.select.0\n"
            "  Input should be a valid integer [type=int_type, input_value=65281.0, input_type=float]"
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}"):
            Plexon2EventsInterface(**source_data)
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}"):
            Plexon2Converter(source_data={"events": source_data})

import re
from datetime import datetime

import numpy as np
import pytest
from pynwb import read_nwb

from neuroconv.datainterfaces import Plexon2EventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH

PL2_DATA_PATH = ECEPHY_DATA_PATH / "plexon" / "pl2"
TETRODE_PATH = PL2_DATA_PATH / "trode_layout" / "tetrode" / "spikes_wideband_field_potentials_auxiliary_and_events.pl2"
PLEXUTIL_PATH = PL2_DATA_PATH / "header_variant" / "plexutil_conversion" / "spikes_and_events.pl2"


class TestSingleBitInputsAndStrobedWords(EventsInterfaceTestMixin):
    """OmniPlex file where three single-bit inputs and the strobed input fired.

    Each gets a table, and the 29 inputs that are declared but never fired get none.
    """

    data_interface_cls = Plexon2EventsInterface
    interface_kwargs = {"file_path": TETRODE_PATH}
    expected_temporal_alignment_keys = ("EVT01", "EVT02", "EVT03", "Strobed")
    # The readable digital channels that hold events, in header order. The file declares 29 more inputs with no events,
    # and keyboard, recording-control and CinePlex channels, which the interface cannot read.
    expected_event_sources = ("EVT01", "EVT02", "EVT03", "Strobed")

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


class TestLegacyChannelNamesAndRepeatedWords(EventsInterfaceTestMixin):
    """PlexUtil file whose tables take the legacy channel names.

    It covers a 50-minute recording, and each repeated strobed word is its own row.
    """

    data_interface_cls = Plexon2EventsInterface
    interface_kwargs = {"file_path": PLEXUTIL_PATH}
    expected_temporal_alignment_keys = ("Event001", "Event002", "Event003", "Strobed")
    # The readable digital channels that hold events, in header order. RSTART and RSTOP are left out.
    expected_event_sources = ("Event001", "Event002", "Event003", "Strobed")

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


class TestPlexon2EventsInterfaceEdgeCases:
    """The configurations the interface refuses."""

    def test_unsupported_source_raises(self):
        configuration = {"key": {"source": "KBD1"}}
        expected_error = (
            "Event extraction entry 'key' cannot read 'KBD1': "
            "Only individual digital inputs and strobed words are supported."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            Plexon2EventsInterface(file_path=TETRODE_PATH, event_extraction_configuration=configuration)

    def test_float_word_in_select_raises(self):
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

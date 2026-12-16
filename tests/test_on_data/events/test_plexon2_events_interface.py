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
    # The recording starts at file tick 3339180. The first EVT01 offset of 27242 gives tick 3366422 at 40 kHz.
    expected_tables = {
        "EVT01": {"row_count": 2, "columns": ("timestamp",), "rows": {0: (3366422 / 40_000,), 1: (3374740 / 40_000,)}},
        "EVT02": {"row_count": 2, "columns": ("timestamp",), "rows": {0: (3370581 / 40_000,), 1: (3374777 / 40_000,)}},
        "EVT03": {"row_count": 1, "columns": ("timestamp",), "rows": {0: (3378980 / 40_000,)}},
        "Strobed": {
            "row_count": 4,
            "columns": ("timestamp", "strobed_word"),
            "rows": {
                0: (3366459 / 40_000, 65281),
                1: (3370619 / 40_000, 65282),
                2: (3374817 / 40_000, 65283),
                3: (3379017 / 40_000, 65284),
            },
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        # The date and time in the header of the file.
        expected_session_start_time = datetime(2013, 11, 20, 16, 4, 21)
        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time

        event_types = metadata["Events"]["spikes_wideband_field_potentials_auxiliary_and_events"]["event_types"]

        # The description comes from one place in the interface, so it is checked once, here.
        expected_strobed_columns = {
            "strobed_word": {
                "column_name": "strobed_word",
                "description": "Complete unsigned 16-bit word captured by the strobed input.",
            }
        }
        strobed_columns = event_types["Strobed"]["columns"]
        assert strobed_columns == expected_strobed_columns

        expected_evt01_event_type = {"event_name": "EVT01"}
        evt01_event_type = event_types["EVT01"]
        assert evt01_event_type == expected_evt01_event_type

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        expected_strobed_word_dtype = np.uint16
        strobed_word_dtype = nwbfile.events["Strobed"]["strobed_word"][:].dtype
        assert strobed_word_dtype == expected_strobed_word_dtype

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
    # The 40 kHz clock starts at tick zero. The sixth strobe repeats the first word, 18.
    # The final strobe checks the end of the recording across the gaps between data blocks.
    expected_tables = {
        "Event001": {
            "row_count": 1071,
            "columns": ("timestamp",),
            "rows": {
                0: (95198 / 40_000,),
                1: (125971 / 40_000,),
                2: (243967 / 40_000,),
                3: (274378 / 40_000,),
                4: (344381 / 40_000,),
            },
        },
        "Event002": {
            "row_count": 12056,
            "columns": ("timestamp",),
            "rows": {
                0: (133113 / 40_000,),
                1: (137110 / 40_000,),
                2: (141108 / 40_000,),
                3: (145105 / 40_000,),
                4: (149102 / 40_000,),
            },
        },
        "Event003": {
            "row_count": 563,
            "columns": ("timestamp",),
            "rows": {
                0: (102337 / 40_000,),
                1: (247843 / 40_000,),
                2: (319397 / 40_000,),
                3: (924203 / 40_000,),
                4: (1187232 / 40_000,),
            },
        },
        "Strobed": {
            "row_count": 1071,
            "columns": ("timestamp", "strobed_word"),
            "rows": {
                0: (101580 / 40_000, 18),
                1: (132752 / 40_000, 13),
                2: (247086 / 40_000, 14),
                3: (278258 / 40_000, 5),
                4: (349820 / 40_000, 12),
                5: (455172 / 40_000, 18),
                1070: (119401956 / 40_000, 15),
            },
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        # The date and time in the header of the file.
        expected_session_start_time = datetime(2017, 9, 8, 10, 56, 4)

        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time


class TestPlexon2EventsInterfaceEdgeCases:
    """The configurations the interface refuses."""

    def test_unsupported_source_raises(self):
        configuration = {"key": {"event_source": "KBD1"}}
        expected_error = (
            "Event extraction entry 'key' cannot read 'KBD1': "
            "Only individual digital inputs and strobed words are supported."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            Plexon2EventsInterface(file_path=TETRODE_PATH, event_extraction_configuration=configuration)

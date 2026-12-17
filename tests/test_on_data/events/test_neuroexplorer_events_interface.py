import re

import numpy as np
import pytest
from pynwb import read_nwb

from neuroconv.datainterfaces import NeuroExplorerEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH

DATA_PATH = ECEPHY_DATA_PATH / "neuroexplorer"


class TestOneTablePerEventOrMarkerVariable(EventsInterfaceTestMixin):
    """Write one table per Event and Marker variable, retaining all four text marker fields."""

    data_interface_cls = NeuroExplorerEventsInterface
    interface_kwargs = dict(file_path=DATA_PATH / "File_neuroexplorer_2.nex")
    expected_event_sources = (
        "Event04",
        "Event05",
        "Event06",
        "FrameEnd",
        "FrameStart",
        "SyncForContChan01",
        "Strobed",
    )
    expected_temporal_alignment_keys = expected_event_sources
    expected_session_start_time = None
    # The stored event times use the file clock and marker fields retain their original padding.
    expected_tables = {
        "Event04": {
            "row_count": 862,
            "columns": ("timestamp",),
            "rows": {
                0: (21.196775,),
                1: (21.299375,),
                2: (21.350725,),
                3: (21.5049,),
                4: (21.556225,),
            },
        },
        "Event05": {
            "row_count": 752,
            "columns": ("timestamp",),
            "rows": {
                0: (21.864025,),
                1: (21.915375,),
                2: (21.9667,),
                3: (22.01805,),
                4: (22.069375,),
            },
        },
        "Event06": {
            "row_count": 385,
            "columns": ("timestamp",),
            "rows": {
                0: (23.04485,),
                1: (23.0962,),
                2: (23.198825,),
                3: (23.301725,),
                4: (23.4556,),
            },
        },
        "FrameEnd": {
            "row_count": 105,
            "columns": ("timestamp",),
            "rows": {
                0: (26.597725,),
                1: (69.077725,),
                2: (113.8902,),
                3: (144.1602,),
                4: (202.954175,),
            },
        },
        "FrameStart": {
            "row_count": 105,
            "columns": ("timestamp",),
            "rows": {
                0: (0.0,),
                1: (27.5977,),
                2: (70.0777,),
                3: (114.890175,),
                4: (145.160175,),
            },
        },
        "Strobed": {
            "row_count": 26,
            "columns": ("timestamp", "DIO", "Bit_14", "Bits_13_10", "Bits_9_0"),
            "rows": {
                0: (0.306175, "00001", "0", "0", "   1"),
                1: (0.704925, "00001", "0", "0", "   1"),
                2: (1.1037, "00001", "0", "0", "   1"),
                3: (1.50255, "00001", "0", "0", "   1"),
                4: (1.9014, "00001", "0", "0", "   1"),
            },
        },
        "SyncForContChan01": {
            "row_count": 364,
            "columns": ("timestamp",),
            "rows": {
                0: (0.7468,),
                1: (1.4529,),
                2: (2.175,),
                3: (2.694275,),
                4: (2.967675,),
            },
        },
    }

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        # The source file also has Frame and AllFile intervals. This conversion writes event tables.
        with nwbfile.read_io:
            expected_interval_names = set()
            interval_names = set(nwbfile.intervals)
            assert interval_names == expected_interval_names


class TestMarkerColumnsPreserveTextAndIntegerTypes(EventsInterfaceTestMixin):
    """Write separate marker variables with their original text and integer fields."""

    data_interface_cls = NeuroExplorerEventsInterface
    expected_session_start_time = None
    interface_kwargs = dict(file_path=DATA_PATH / "TestDataFileForHowTo.nex5")
    expected_event_sources = (
        "Event04",
        "Event05",
        "Trial_start",
        "Strobed",
        "StrobedStoredAsNumbers",
    )
    expected_temporal_alignment_keys = expected_event_sources
    # Timestamps use the file clock. Each marker variable keeps its stored values.
    expected_tables = {
        "Event04": {
            "row_count": 66,
            "columns": ("timestamp",),
            "rows": {
                0: (21.196775,),
                1: (21.299375,),
                2: (21.350725,),
                3: (21.5049,),
                4: (21.556225,),
            },
        },
        "Event05": {
            "row_count": 86,
            "columns": ("timestamp",),
            "rows": {
                0: (21.864025,),
                1: (21.915375,),
                2: (21.9667,),
                3: (22.01805,),
                4: (22.069375,),
            },
        },
        "Strobed": {
            "row_count": 45,
            "columns": ("timestamp", "DIO", "Bit_14", "Bits_13_10", "Bits_9_0"),
            "rows": {
                0: (1.7191, "25624", "1", "9", "  24"),
                1: (1.73595, "01000", "0", "0", "1000"),
                2: (1.7527, "00000", "0", "0", "   0"),
                3: (1.76995, "26624", "1", "10", "   0"),
                4: (1.787075, "27688", "1", "11", "  40"),
            },
        },
        "StrobedStoredAsNumbers": {
            "row_count": 352,
            "columns": ("timestamp", "DIO"),
            "rows": {
                0: (0.01365, 22034),
                1: (0.01375, 22969),
                2: (0.0139, 24106),
                3: (0.014025, 24991),
                4: (0.04675, 22034),
            },
        },
        "TrialStart": {
            "row_count": 7,
            "columns": ("timestamp",),
            "rows": {
                0: (0.0,),
                1: (77.15,),
                2: (138.1906,),
                3: (213.899625,),
                4: (276.2261,),
            },
        },
    }

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        with nwbfile.read_io:
            # The numeric marker stores an unsigned 32-bit field.
            expected_dio_dtype = np.dtype("uint32")
            dio_dtype = nwbfile.events["StrobedStoredAsNumbers"]["DIO"][:].dtype
            assert dio_dtype == expected_dio_dtype


class TestDefaultConversionSkipsEmptyEventVariables(EventsInterfaceTestMixin):
    """Write tables for populated variables by default while still listing empty variables in discovery."""

    data_interface_cls = NeuroExplorerEventsInterface
    expected_session_start_time = None
    interface_kwargs = dict(file_path=DATA_PATH / "nex_version_106" / "nonzero_prethreshold.nex")
    expected_event_sources = (
        "Event04",
        "Event05",
        "Event06",
        "FrameEnd",
        "FrameStart",
        "ResponseCorrect",
        "ResponseIncorrect",
        "SyncForContChan01",
        "Trial_end",
        "Trial_start",
        "Strobed",
    )
    expected_temporal_alignment_keys = (
        "Event04",
        "Event05",
        "Event06",
        "FrameEnd",
        "FrameStart",
        "ResponseIncorrect",
        "SyncForContChan01",
        "Trial_end",
        "Trial_start",
        "Strobed",
    )
    # The excerpt has one incorrect response at 10 seconds and no correct responses.
    expected_tables = {
        "Event04": {
            "row_count": 6,
            "columns": ("timestamp",),
            "rows": {
                0: (21.196775,),
                1: (21.299375,),
                2: (21.350725,),
                3: (21.5049,),
                4: (21.556225,),
            },
        },
        "Event05": {
            "row_count": 10,
            "columns": ("timestamp",),
            "rows": {
                0: (21.864025,),
                1: (21.915375,),
                2: (21.9667,),
                3: (22.01805,),
                4: (22.069375,),
            },
        },
        "Event06": {
            "row_count": 10,
            "columns": ("timestamp",),
            "rows": {
                0: (23.04485,),
                1: (23.0962,),
                2: (23.198825,),
                3: (23.301725,),
                4: (23.4556,),
            },
        },
        "FrameEnd": {
            "row_count": 1,
            "columns": ("timestamp",),
            "rows": {0: (26.597725,)},
        },
        "FrameStart": {
            "row_count": 2,
            "columns": ("timestamp",),
            "rows": {0: (0.0,), 1: (27.5977,)},
        },
        "ResponseIncorrect": {
            "row_count": 1,
            "columns": ("timestamp",),
            "rows": {0: (10.0,)},
        },
        "Strobed": {
            "row_count": 45,
            "columns": ("timestamp", "DIO", "Bit_14", "Bits_13_10", "Bits_9_0"),
            "rows": {
                0: (1.7191, "25624", "1", "9", "  24"),
                1: (1.73595, "01000", "0", "0", "1000"),
                2: (1.7527, "00000", "0", "0", "   0"),
                3: (1.76995, "26624", "1", "10", "   0"),
                4: (1.787075, "27688", "1", "11", "  40"),
            },
        },
        "SyncForContChan01": {
            "row_count": 355,
            "columns": ("timestamp",),
            "rows": {
                0: (0.7468,),
                1: (1.4529,),
                2: (2.175,),
                3: (2.694275,),
                4: (2.967675,),
            },
        },
        "TrialEnd": {
            "row_count": 1,
            "columns": ("timestamp",),
            "rows": {0: (49.1859,)},
        },
        "TrialStart": {
            "row_count": 1,
            "columns": ("timestamp",),
            "rows": {0: (0.0,)},
        },
    }


class TestEventTablePreservesTimestampFrom64BitTicks(EventsInterfaceTestMixin):
    """Write the full timestamp of an event beyond the signed 32-bit tick range."""

    data_interface_cls = NeuroExplorerEventsInterface
    expected_session_start_time = None
    interface_kwargs = dict(file_path=DATA_PATH / "nex5_version_502" / "int64_timestamps.nex5")
    expected_event_sources = ("stimulus",)
    expected_temporal_alignment_keys = expected_event_sources
    # The stored event is at tick 2,400,020,000 on the 40,000 Hz recording clock.
    expected_tables = {
        "Stimulus": {
            "row_count": 1,
            "columns": ("timestamp",),
            "rows": {
                0: (2_400_020_000 / 40_000,),
            },
        },
    }


class TestEventSourceDiscoveryAndValidation:
    """Discover readable variables and validate the names of selected marker fields."""

    def test_discovery_on_file_without_event_variables(self):
        file_path = DATA_PATH / "nex_version_106" / "nonzero_mv_offset.nex"
        expected_sources = []
        sources = NeuroExplorerEventsInterface.get_available_event_sources(file_path=file_path)
        assert sources == expected_sources

    def test_selection_field_is_missing(self):
        interface = NeuroExplorerEventsInterface(
            file_path=DATA_PATH / "File_neuroexplorer_2.nex",
            event_extraction_configuration={"strobe": {"event_source": "Strobed", "event_selection": {"word": [1]}}},
        )
        expected_error = (
            "Event extraction entry 'strobe' selects on ['word'], which the marker 'Strobed' does not have. "
            "Its fields are ['DIO', 'Bit_14', 'Bits_13_10', 'Bits_9_0']."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            interface.get_metadata()

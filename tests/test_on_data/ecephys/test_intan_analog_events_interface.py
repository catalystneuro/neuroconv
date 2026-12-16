"""On-data tests for deriving events from Intan USB-board ADC channels."""

import re

import pytest
from pynwb import read_nwb

from neuroconv.datainterfaces import IntanAnalogEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH


class TestIntanAnalogEventsInterfaceErrors:
    FILE_PATH = ECEPHY_DATA_PATH / "intan" / "test_tetrode_240502_162925" / "test_tetrode_240502_162925.rhd"
    CONFIGURATION = {
        "ANALOG-IN-1": {
            "event_source": "ANALOG-IN-1",
            "signal_conditioning": {"binarize": "midpoint"},
            "event_detection": {"on_change": {"onset": "rising"}},
        }
    }

    def test_no_adc_streams_raises(self):
        assert IntanAnalogEventsInterface.get_available_event_sources(self.FILE_PATH) == []
        expected_error = f"'{self.FILE_PATH}' carries no channels in its ADC input or output streams."
        with pytest.raises(ValueError, match=re.escape(expected_error)):
            IntanAnalogEventsInterface(
                file_path=self.FILE_PATH,
                event_extraction_configuration=self.CONFIGURATION,
                saved_files_are_split=True,
            )


class TestIntanAnalogEventsInterface(EventsInterfaceTestMixin):
    """The RHS fixture has eight ADC inputs and two ADC outputs."""

    FILE_PATH = ECEPHY_DATA_PATH / "intan" / "rhs_stim_data_single_file_format" / "intanTestFile.rhs"
    CONFIGURATION = {
        "ANALOG-IN-1": {
            "event_source": "ANALOG-IN-1",
            "signal_conditioning": {"binarize": "midpoint"},
            "event_detection": {"on_change": {"onset": "rising"}},
        }
    }
    data_interface_cls = IntanAnalogEventsInterface
    expected_session_start_time = None
    expected_event_sources = (
        "ANALOG-IN-1",
        "ANALOG-IN-2",
        "ANALOG-IN-3",
        "ANALOG-IN-4",
        "ANALOG-IN-5",
        "ANALOG-IN-6",
        "ANALOG-IN-7",
        "ANALOG-IN-8",
        "ANALOG-OUT-1",
        "ANALOG-OUT-2",
    )
    # Upward midpoint crossings on the first analog input, sampled at 25 kHz.
    expected_tables = {
        "ANALOG-IN-1": {
            "row_count": 4072,
            "columns": ("timestamp", "line_change"),
            "rows": {
                0: (4 / 25_000, "rising"),
                1: (8 / 25_000, "rising"),
                2: (12 / 25_000, "rising"),
                3: (18 / 25_000, "rising"),
                4: (21 / 25_000, "rising"),
            },
        },
    }
    expected_temporal_alignment_keys = ("ANALOG-IN-1",)
    interface_kwargs = dict(
        file_path=FILE_PATH,
        event_extraction_configuration=CONFIGURATION,
    )

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        assert not nwbfile.acquisition

        nwbfile.read_io.close()

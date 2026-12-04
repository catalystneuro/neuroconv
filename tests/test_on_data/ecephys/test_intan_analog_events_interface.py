"""On-data tests for deriving events from Intan USB-board ADC channels."""

import re

import numpy as np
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
            "detection": {"on_change": {"onset": "rising"}},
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
            "detection": {"on_change": {"onset": "rising"}},
        }
    }
    data_interface_cls = IntanAnalogEventsInterface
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
    expected_rows_per_table = {"ANALOG-IN-1": 4072}
    expected_columns_per_table = {"ANALOG-IN-1": ("timestamp", "line_change")}
    expected_temporal_alignment_keys = ("ANALOG-IN-1",)
    interface_kwargs = dict(
        file_path=FILE_PATH,
        event_extraction_configuration=CONFIGURATION,
    )

    def check_extracted_metadata(self, metadata):
        event_types = metadata["Events"]["intan_analog_events"]["event_types"]

        expected_event_names = {"ANALOG-IN-1": "ANALOG-IN-1"}
        event_names = {source_id: event_type["event_name"] for source_id, event_type in event_types.items()}
        assert event_names == expected_event_names

        # A line cut out of an analog signal has no position, so only the direction is a column. Its description
        # comes from `_on_change_columns`, which has its own tests.
        expected_column_names = {"ANALOG-IN-1": ["line_change"]}
        column_names = {source_id: list(event_type["columns"]) for source_id, event_type in event_types.items()}
        assert column_names == expected_column_names

    def run_custom_checks(self):
        nwbfile = read_nwb(self.nwbfile_path)

        assert not nwbfile.acquisition
        assert set(nwbfile.events) == {"ANALOG-IN-1"}
        timestamps = np.asarray(nwbfile.events["ANALOG-IN-1"]["timestamp"][:])
        assert len(timestamps) == 4_072
        np.testing.assert_allclose(timestamps[:3], [0.00016, 0.00032, 0.00048])

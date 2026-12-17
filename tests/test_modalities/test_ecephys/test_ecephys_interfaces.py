import re
import sys
from datetime import datetime, timezone
from platform import processor
from platform import python_version as get_python_version

import jsonschema
import numpy as np
import pytest
from hdmf.testing import TestCase
from packaging.version import Version
from probeinterface import Probe, ProbeGroup
from pynwb import NWBHDF5IO
from spikeinterface.core import NumpySorting

from neuroconv import ConverterPipe
from neuroconv.datainterfaces import Spike2RecordingInterface
from neuroconv.tools.testing.mock_interfaces import (
    MockIcephysInterface,
    MockRecordingInterface,
    MockSortingInterface,
)

python_version = Version(get_python_version())

from neuroconv.tools.testing.data_interface_mixins import (
    RecordingExtractorInterfaceTestMixin,
    SortingExtractorInterfaceTestMixin,
)


class TestSortingInterface(SortingExtractorInterfaceTestMixin):

    data_interface_cls = MockSortingInterface
    expected_session_start_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
    expected_temporal_alignment_keys = ("mock_sorting_0",)
    interface_kwargs = dict(num_units=4, durations=[0.100])

    def test_canonical_units_table_description_from_metadata(self):
        """A sorting naming no table writes into the canonical one ("units") and gets
        the table description from the metadata"""
        interface = MockSortingInterface(num_units=3)
        units_table_metadata_key = "canonical_units_table"
        metadata = interface.get_metadata()
        metadata["Ecephys"]["UnitsTables"] = {units_table_metadata_key: {"description": "Kilosort 4, curated in Phy."}}

        nwbfile = interface.create_nwbfile(metadata=metadata)

        assert nwbfile.units.name == "units"
        assert nwbfile.units.description == "Kilosort 4, curated in Phy."

    def test_units_table_metadata_key_selects_the_units_table(self):
        """The sorting's entry names its table, and that table's entry gives the name and description written."""
        metadata_key = "kilosort_sorting"
        interface = MockSortingInterface(num_units=3, metadata_key=metadata_key)
        units_table_metadata_key = "processed"
        metadata = interface.get_metadata()
        metadata["Ecephys"]["UnitsTables"] = {
            units_table_metadata_key: {"name": "ProcessedUnits", "description": "Units after manual curation."}
        }
        metadata["Ecephys"]["Sortings"] = {metadata_key: {"units_table_metadata_key": units_table_metadata_key}}

        nwbfile = interface.create_nwbfile(metadata=metadata)

        units_table = nwbfile.processing["ecephys"]["ProcessedUnits"]
        assert nwbfile.units is None
        assert units_table.description == "Units after manual curation."
        assert len(units_table) == 3

    def test_metadata_propagation(self):
        """Check sorting metadata propagation from the mock interface to the written units table.

        Add future sorting metadata fields and their written-value assertions to this test.
        """
        metadata_key = "kilosort_sorting"
        interface = MockSortingInterface(num_units=3, durations=[0.100], metadata_key=metadata_key)
        metadata = interface.get_metadata()
        metadata["Ecephys"]["Sortings"] = {
            metadata_key: {
                "name": "CuratedUnits",
                "description": "Units after manual curation.",
                "sorting_name": "probe_0_kilosort",
            }
        }
        metadata["Ecephys"]["UnitProperties"] = [
            {"name": "sorting_name", "description": "Sorting output for each unit."}
        ]
        interface.validate_metadata(metadata=metadata)

        nwbfile = interface.create_nwbfile(metadata=metadata)

        units_table = nwbfile.processing["ecephys"]["CuratedUnits"]
        assert nwbfile.units is None
        assert units_table.description == "Units after manual curation."
        assert len(units_table) == 3
        assert list(units_table["sorting_name"][:]) == ["probe_0_kilosort"] * 3
        assert units_table["sorting_name"].description == "Sorting output for each unit."

    def test_sorting_entry_name_and_description_are_ignored_in_a_shared_table(self):
        """A sorting writing a shared table takes the name and description of the table's entry, and the name and
        description on its own entry are ignored."""
        metadata_key = "probe_0_sorting"
        interface = MockSortingInterface(num_units=3, metadata_key=metadata_key)
        units_table_metadata_key = "all_probes"
        metadata = interface.get_metadata()
        metadata["Ecephys"]["UnitsTables"] = {
            units_table_metadata_key: {"name": "AllProbes", "description": "Units of both probes."}
        }
        metadata["Ecephys"]["Sortings"] = {
            metadata_key: {
                "units_table_metadata_key": units_table_metadata_key,
                "name": "Probe0Units",
                "description": "Units of probe 0.",
            }
        }

        nwbfile = interface.create_nwbfile(metadata=metadata)

        assert list(nwbfile.processing["ecephys"].data_interfaces) == ["AllProbes"]
        assert nwbfile.processing["ecephys"]["AllProbes"].description == "Units of both probes."

    def test_two_sortings_write_into_the_canonical_units_table(self):
        """Two sortings with no entry both write their units into the default table, nwbfile.units."""
        probe_0_interface = MockSortingInterface(num_units=3, metadata_key="probe_0_sorting")
        probe_1_interface = MockSortingInterface(num_units=2, metadata_key="probe_1_sorting")
        probe_1_interface.rename_unit_ids({unit_id: f"probe_1_{unit_id}" for unit_id in probe_1_interface.units_ids})
        converter = ConverterPipe(data_interfaces={"probe_0": probe_0_interface, "probe_1": probe_1_interface})

        nwbfile = converter.create_nwbfile()

        assert len(nwbfile.units) == 5
        assert "ecephys" not in nwbfile.processing

    def test_named_sorting_appended_on_disk_fills_earlier_unnamed_rows(self, tmp_path):
        """A named sorting appended to a file whose units table has no `sorting_name` column adds the column,
        and the units already on disk read as unnamed."""
        nwbfile_path = tmp_path / "test.nwb"
        unnamed_interface = MockSortingInterface(num_units=3, metadata_key="probe_0_sorting")
        unnamed_interface.run_conversion(nwbfile_path=nwbfile_path)

        metadata_key = "probe_1_sorting"
        named_interface = MockSortingInterface(num_units=2, metadata_key=metadata_key)
        metadata = named_interface.get_metadata()
        metadata["Ecephys"]["Sortings"] = {metadata_key: {"sorting_name": "probe_1_kilosort"}}
        named_interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, append_on_disk_nwbfile=True)

        with NWBHDF5IO(nwbfile_path, mode="r") as io:
            units_table = io.read().units
            assert list(units_table["sorting_name"][:]) == ["", "", "", "probe_1_kilosort", "probe_1_kilosort"]

    def test_two_sortings_write_into_one_processed_units_table(self):
        """Two sortings pointing at one table write their units into it, described once in its entry."""
        probe_0_metadata_key = "probe_0_sorting"
        probe_1_metadata_key = "probe_1_sorting"
        probe_0_interface = MockSortingInterface(num_units=3, metadata_key=probe_0_metadata_key)
        probe_1_interface = MockSortingInterface(num_units=2, metadata_key=probe_1_metadata_key)
        probe_1_interface.rename_unit_ids({unit_id: f"probe_1_{unit_id}" for unit_id in probe_1_interface.units_ids})
        converter = ConverterPipe(data_interfaces={"probe_0": probe_0_interface, "probe_1": probe_1_interface})
        units_table_metadata_key = "all_probes"
        metadata = converter.get_metadata()
        metadata["Ecephys"]["UnitsTables"] = {
            units_table_metadata_key: {"name": "AllProbes", "description": "Units of both probes."}
        }
        metadata["Ecephys"]["Sortings"] = {
            probe_0_metadata_key: {"units_table_metadata_key": units_table_metadata_key},
            probe_1_metadata_key: {"units_table_metadata_key": units_table_metadata_key},
        }

        nwbfile = converter.create_nwbfile(metadata=metadata)

        units_table = nwbfile.processing["ecephys"]["AllProbes"]
        assert len(units_table) == 5
        assert units_table.description == "Units of both probes."

    def test_two_sortings_write_into_their_own_processed_units_tables(self):
        """Two sortings pointing at different tables each write their units into their own, described by its entry."""
        probe_0_metadata_key = "probe_0_sorting"
        probe_1_metadata_key = "probe_1_sorting"
        probe_0_interface = MockSortingInterface(num_units=3, metadata_key=probe_0_metadata_key)
        probe_1_interface = MockSortingInterface(num_units=2, metadata_key=probe_1_metadata_key)
        converter = ConverterPipe(data_interfaces={"probe_0": probe_0_interface, "probe_1": probe_1_interface})
        probe_0_units_table_metadata_key = "probe_0_units_table"
        probe_1_units_table_metadata_key = "probe_1_units_table"
        metadata = converter.get_metadata()
        metadata["Ecephys"]["UnitsTables"] = {
            probe_0_units_table_metadata_key: {"name": "Probe0Units", "description": "Units of probe 0."},
            probe_1_units_table_metadata_key: {"name": "Probe1Units", "description": "Units of probe 1."},
        }
        metadata["Ecephys"]["Sortings"] = {
            probe_0_metadata_key: {"units_table_metadata_key": probe_0_units_table_metadata_key},
            probe_1_metadata_key: {"units_table_metadata_key": probe_1_units_table_metadata_key},
        }

        nwbfile = converter.create_nwbfile(metadata=metadata)

        probe_0_units_table = nwbfile.processing["ecephys"]["Probe0Units"]
        probe_1_units_table = nwbfile.processing["ecephys"]["Probe1Units"]
        assert len(probe_0_units_table) == 3
        assert len(probe_1_units_table) == 2
        assert probe_0_units_table.description == "Units of probe 0."
        assert probe_1_units_table.description == "Units of probe 1."

    def test_undeclared_units_table_raises(self):
        """A sorting entry naming a table that UnitsTables does not declare raises, listing the declared ones."""
        metadata_key = "probe_0_sorting"
        declared_units_table_metadata_key = "curated"
        undeclared_units_table_metadata_key = "processed"
        interface = MockSortingInterface(num_units=3, metadata_key=metadata_key)
        metadata = interface.get_metadata()
        metadata["Ecephys"]["UnitsTables"] = {declared_units_table_metadata_key: {"name": "CuratedUnits"}}
        metadata["Ecephys"]["Sortings"] = {
            metadata_key: {"units_table_metadata_key": undeclared_units_table_metadata_key}
        }

        expected_error = re.escape(
            f"metadata['Ecephys']['Sortings']['{metadata_key}'] writes into the units table "
            f"'{undeclared_units_table_metadata_key}', which metadata['Ecephys']['UnitsTables'] does not declare. "
            f"Declared: ['{declared_units_table_metadata_key}']."
        )
        with pytest.raises(ValueError, match=expected_error):
            interface.create_nwbfile(metadata=metadata)

    def test_shifting_one_segment_moves_only_its_spikes(self):
        """Each segment is its own time-bearing object, so shifting one moves only that segment's spikes."""
        metadata_key = "mock_sorting"
        shift = 100.0
        interface = MockSortingInterface(num_units=3, durations=[1.0, 1.0], metadata_key=metadata_key)
        sorting = interface.sorting_extractor

        interface.temporal_alignment[f"{metadata_key}_1"].shift_times(shift)
        nwbfile = interface.create_nwbfile()

        for row_index, unit_id in enumerate(sorting.unit_ids):
            segment_0_spike_times = sorting.get_unit_spike_train(unit_id=unit_id, segment_index=0, return_times=True)
            segment_1_spike_times = sorting.get_unit_spike_train(unit_id=unit_id, segment_index=1, return_times=True)
            expected_spike_times = np.concatenate([segment_0_spike_times, segment_1_spike_times + shift])
            np.testing.assert_array_equal(nwbfile.units["spike_times"][row_index], expected_spike_times)

    def test_stub_writes_the_aligned_spikes_it_keeps(self):
        """The stub keeps each unit's first spikes, and those are written with the alignment applied."""
        shift = 100.0
        interface = MockSortingInterface(num_units=3, durations=[1.0])
        stub_sorting = interface.subset_sorting()

        interface.temporal_alignment.shift_times(shift)
        nwbfile = interface.create_nwbfile(stub_test=True)

        for row_index, unit_id in enumerate(stub_sorting.unit_ids):
            expected_spike_times = stub_sorting.get_unit_spike_train(unit_id=unit_id, return_times=True) + shift
            np.testing.assert_array_equal(nwbfile.units["spike_times"][row_index], expected_spike_times)

    def test_set_times_raises(self):
        """A segment's times are its units' spikes flattened in unit order, which replacement times cannot address."""
        metadata_key = "mock_sorting"
        interface = MockSortingInterface(num_units=3, durations=[1.0], metadata_key=metadata_key)
        segment = interface.temporal_alignment[f"{metadata_key}_0"]

        expected_error = re.escape(
            "A sorting's times are its units' spikes flattened in unit order, so `set_times` cannot say which "
            "spike is which. Use `shift_times` or `remap_times`."
        )
        with pytest.raises(NotImplementedError, match=expected_error):
            segment.set_times(segment.get_times())

    def test_placing_one_segment_uses_the_earliest_spike_across_units(self):
        interface = MockSortingInterface(num_units=3, durations=[1.0])
        earliest_spike = 2
        segment_0 = {
            "later": np.array([earliest_spike + 3, earliest_spike + 6]),
            "earlier": np.array([earliest_spike, earliest_spike + 5]),
            "empty": np.array([], dtype=int),
        }
        interface.sorting_extractor = NumpySorting.from_unit_dict(
            [segment_0],
            sampling_frequency=1.0,
        )

        new_earliest_spike = 10.0
        shift = new_earliest_spike - earliest_spike
        interface.temporal_alignment["mock_sorting_0"].move_earliest_observation_to(new_earliest_spike)
        nwbfile = interface.create_nwbfile()

        np.testing.assert_array_equal(nwbfile.units["unit_name"][:], ["later", "earlier", "empty"])
        np.testing.assert_allclose(nwbfile.units["spike_times"][0], segment_0["later"] + shift)
        np.testing.assert_allclose(nwbfile.units["spike_times"][1], segment_0["earlier"] + shift)
        assert nwbfile.units["spike_times"][2].size == 0

    def test_placing_sorting_matches_shifting(self):
        earliest_spike = 2
        segment_0 = {
            "later": np.array([earliest_spike + 3, earliest_spike + 6]),
            "earlier": np.array([earliest_spike, earliest_spike + 5]),
        }
        expected_interface = MockSortingInterface(num_units=2, durations=[1.0])
        placed_interface = MockSortingInterface(num_units=2, durations=[1.0])
        for interface in (expected_interface, placed_interface):
            interface.sorting_extractor = NumpySorting.from_unit_dict(
                [segment_0],
                sampling_frequency=1.0,
            )

        new_earliest_spike = 10.0
        equivalent_shift = new_earliest_spike - earliest_spike
        expected_interface.temporal_alignment.shift_times(equivalent_shift)
        expected_nwbfile = expected_interface.create_nwbfile()

        placed_interface.temporal_alignment.move_earliest_observation_to(new_earliest_spike)
        placed_nwbfile = placed_interface.create_nwbfile()

        np.testing.assert_array_equal(placed_nwbfile.units["unit_name"][:], expected_nwbfile.units["unit_name"][:])
        for row_index in range(len(expected_nwbfile.units)):
            np.testing.assert_allclose(
                placed_nwbfile.units["spike_times"][row_index], expected_nwbfile.units["spike_times"][row_index]
            )

    def test_placing_remapped_spikes_matches_shifting(self):
        earliest_spike = 2
        segment_0 = {
            "later": np.array([earliest_spike + 3, earliest_spike + 6]),
            "earlier": np.array([earliest_spike, earliest_spike + 5]),
        }
        clock_scale = 2.0
        clock_offset = 20.0
        local_sync_times = np.array([0.0, 10.0])
        reference_sync_times = local_sync_times * clock_scale + clock_offset
        expected_interface = MockSortingInterface(num_units=2, durations=[1.0])
        placed_interface = MockSortingInterface(num_units=2, durations=[1.0])
        for interface in (expected_interface, placed_interface):
            interface.sorting_extractor = NumpySorting.from_unit_dict(
                [segment_0],
                sampling_frequency=1.0,
            )
            interface.temporal_alignment["mock_sorting_0"].remap_times(
                local_sync_times=local_sync_times, reference_sync_times=reference_sync_times
            )

        remapped_earliest_spike = earliest_spike * clock_scale + clock_offset
        new_earliest_spike = 10.0
        equivalent_shift = new_earliest_spike - remapped_earliest_spike
        expected_interface.temporal_alignment["mock_sorting_0"].shift_times(equivalent_shift)
        expected_nwbfile = expected_interface.create_nwbfile()

        placed_interface.temporal_alignment["mock_sorting_0"].move_earliest_observation_to(new_earliest_spike)
        placed_nwbfile = placed_interface.create_nwbfile()

        np.testing.assert_array_equal(placed_nwbfile.units["unit_name"][:], expected_nwbfile.units["unit_name"][:])
        for row_index in range(len(expected_nwbfile.units)):
            np.testing.assert_allclose(
                placed_nwbfile.units["spike_times"][row_index], expected_nwbfile.units["spike_times"][row_index]
            )

    def test_stub(self):

        interface = MockSortingInterface(num_units=4, durations=[1.0])
        sorting_extractor = interface.sorting_extractor
        unit_ids = sorting_extractor.unit_ids
        first_unit_spike = {
            unit_id: sorting_extractor.get_unit_spike_train(unit_id=unit_id, return_times=True)[0]
            for unit_id in unit_ids
        }

        nwbfile = interface.create_nwbfile(stub_test=True)
        units_table = nwbfile.units.to_dataframe()

        for unit_id, first_spike_time in first_unit_spike.items():
            unit_row = units_table[units_table["unit_name"] == unit_id]
            unit_spike_times = unit_row["spike_times"].values[0]
            np.testing.assert_almost_equal(unit_spike_times[0], first_spike_time, decimal=6)

    def test_stub_with_recording(self):
        interface = MockSortingInterface(num_units=4, durations=[1.0])

        recording_interface = MockRecordingInterface(num_channels=4, durations=[2.0])
        interface.register_recording(recording_interface)

        sorting_extractor = interface.sorting_extractor
        unit_ids = sorting_extractor.unit_ids
        first_unit_spike = {
            unit_id: sorting_extractor.get_unit_spike_train(unit_id=unit_id, return_times=True)[0]
            for unit_id in unit_ids
        }

        nwbfile = interface.create_nwbfile(stub_test=True)
        units_table = nwbfile.units.to_dataframe()

        for unit_id, first_spike_time in first_unit_spike.items():
            unit_row = units_table[units_table["unit_name"] == unit_id]
            unit_spike_times = unit_row["spike_times"].values[0]
            np.testing.assert_almost_equal(unit_spike_times[0], first_spike_time, decimal=6)

    def test_electrode_indices(self, setup_interface):

        recording_interface = MockRecordingInterface(num_channels=4, durations=[0.100], calibration="uniform")
        recording_extractor = recording_interface.recording_extractor
        recording_extractor = recording_extractor.rename_channels(new_channel_ids=["a", "b", "c", "d"])
        recording_extractor.set_property(key="property", values=["A", "B", "C", "D"])
        recording_interface.recording_extractor = recording_extractor

        nwbfile = recording_interface.create_nwbfile()

        unit_electrode_indices = [[3], [0, 1], [1], [2]]
        expected_properties_matching = [["D"], ["A", "B"], ["B"], ["C"]]
        self.interface.add_to_nwbfile(nwbfile=nwbfile, unit_electrode_indices=unit_electrode_indices)

        unit_table = nwbfile.units

        for unit_row, electrode_indices, property in zip(
            unit_table.to_dataframe().itertuples(index=False),
            unit_electrode_indices,
            expected_properties_matching,
        ):
            electrode_table_region = unit_row.electrodes
            electrode_table_region_indices = electrode_table_region.index.to_list()
            assert electrode_table_region_indices == electrode_indices

            electrode_table_region_properties = electrode_table_region["property"].to_list()
            assert electrode_table_region_properties == property

    def test_electrode_indices_assertion_error_when_missing_table(self, setup_interface):
        with pytest.raises(
            ValueError,
            match="Electrodes table is required to map units to electrodes. Add an electrode table to the NWBFile first.",
        ):
            self.interface.create_nwbfile(unit_electrode_indices=[[0], [1], [2], [3]])

    def test_rename_unit_ids(self):
        interface = MockSortingInterface(num_units=3)

        # Rename all units
        unit_ids_map = {"0": "neuron_1", "1": "neuron_2", "2": "neuron_3"}
        interface.rename_unit_ids(unit_ids_map)

        new_unit_ids = interface.units_ids
        expected_unit_ids = ["neuron_1", "neuron_2", "neuron_3"]
        assert new_unit_ids.tolist() == expected_unit_ids

    def test_rename_unit_ids_partial(self):
        interface = MockSortingInterface(num_units=3)

        # Rename only some units
        unit_ids_map = {"0": "neuron_1", "2": "neuron_3"}
        interface.rename_unit_ids(unit_ids_map)

        new_unit_ids = interface.units_ids
        expected_unit_ids = ["neuron_1", "1", "neuron_3"]  # Unit "1" remains unchanged
        assert new_unit_ids.tolist() == expected_unit_ids

    def test_rename_unit_ids_invalid_input_type(self):
        interface = MockSortingInterface(num_units=3)

        with pytest.raises(TypeError, match="unit_ids_map must be a dictionary"):
            interface.rename_unit_ids("not_a_dict")

        with pytest.raises(TypeError, match="unit_ids_map must be a dictionary"):
            interface.rename_unit_ids(["0", "1"])

    def test_rename_unit_ids_nonexistent_unit(self):
        interface = MockSortingInterface(num_units=3)

        unit_ids_map = {"0": "unit_a", "nonexistent": "unit_b"}

        with pytest.raises(ValueError, match="Unit IDs \\['nonexistent'\\] not found in sorting extractor"):
            interface.rename_unit_ids(unit_ids_map)

    def test_waveform_data_dict_propagation(self, setup_interface):
        """Test that waveform_data_dict is properly passed through add_to_nwbfile."""
        interface = self.interface
        nwbfile = interface.create_nwbfile(metadata=interface.get_metadata())

        # Get number of units from the interface
        num_units = len(interface.sorting_extractor.get_unit_ids())
        waveform_means = np.random.randn(num_units, 82, 32).astype(np.float32)
        waveform_sds = np.random.randn(num_units, 82, 32).astype(np.float32)

        # Create a fresh nwbfile to test with waveform_data_dict
        from datetime import datetime

        from pynwb import NWBFile

        nwbfile = NWBFile(
            session_description="test session",
            identifier="test_identifier",
            session_start_time=datetime.now(),
        )

        interface.add_to_nwbfile(
            nwbfile=nwbfile,
            metadata=interface.get_metadata(),
            waveform_data_dict={
                "means": waveform_means,
                "sds": waveform_sds,
                "sampling_rate": 30000.0,
                "unit": "microvolts",
            },
        )

        # Verify waveform metadata is set on units table
        assert nwbfile.units.waveform_rate == 30000.0
        assert nwbfile.units.waveform_unit == "microvolts"
        assert "waveform_mean" in nwbfile.units.colnames
        assert "waveform_sd" in nwbfile.units.colnames

        # Verify waveform data
        np.testing.assert_array_equal(nwbfile.units["waveform_mean"][0], waveform_means[0])
        np.testing.assert_array_equal(nwbfile.units["waveform_sd"][0], waveform_sds[0])


class TestRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = MockRecordingInterface
    expected_session_start_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
    interface_kwargs = dict(num_channels=4, durations=[0.100], calibration="uniform")
    expected_temporal_alignment_keys = ("ElectricalSeries_0",)

    def check_extracted_metadata(self, metadata: dict):
        # New dict-based format: the interface emits only the ElectricalSeries entry keyed by
        # metadata_key. The device and electrode groups are filled by the pipeline placeholders, so
        # they are deliberately absent here (mirrors the ophys interfaces, which assert
        # "Devices" not in metadata).
        assert "Devices" not in metadata
        metadata_key = self.interface.metadata_key
        # No description: the base emits none, leaving it to the interfaces and the write pipeline.
        assert metadata["Ecephys"] == {"ElectricalSeries": {metadata_key: {"name": "ElectricalSeries"}}}

    def test_metadata_key_passed_to_add_recording(self, setup_interface):
        from unittest.mock import patch

        from pynwb.testing.mock.file import mock_NWBFile

        interface = MockRecordingInterface(num_channels=4, durations=[0.100], metadata_key="probeA")

        # Dict-based metadata routes metadata_key through to the pipeline.
        new_metadata = interface.get_metadata(use_new_metadata_format=True)
        with patch("neuroconv.tools.spikeinterface.spikeinterface._add_recording_to_nwbfile") as mock_add:
            interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=new_metadata)
            assert mock_add.call_args.kwargs["metadata_key"] == "probeA"

        # Old list-based metadata must pass metadata_key=None so the pipeline routes through es_key
        # (the two are mutually exclusive downstream).
        old_metadata = interface.get_metadata(use_new_metadata_format=False)
        with patch("neuroconv.tools.spikeinterface.spikeinterface._add_recording_to_nwbfile") as mock_add:
            interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=old_metadata)
            assert mock_add.call_args.kwargs["metadata_key"] is None

    def test_heterogeneous_offset_error_points_to_conversion_option(self):
        """Heterogeneous offsets on the default path raise an interface-oriented error that points at
        passing data_representation as a conversion option (distinct from the tools-level message)."""
        from pynwb.testing.mock.file import mock_NWBFile

        interface = MockRecordingInterface(num_channels=5, durations=[0.100], calibration="uniform")
        interface.recording_extractor.set_channel_offsets(offsets=[0, 0, 1, 1, 2])  # heterogeneous

        expected_error_msg = (
            "The channels of this recording have heterogeneous offsets, which a single NWB "
            "ElectricalSeries cannot represent.\n"
            "Multiple offsets were found per channel IDs:\n"
            "  Offset 0: Channel IDs ['channel_a', 'channel_b']\n"
            "  Offset 1: Channel IDs ['channel_c', 'channel_d']\n"
            "  Offset 2: Channel IDs ['channel_e']\n"
            "\n"
            "If these channels are all the same kind of signal and the offsets come from "
            "per-channel scaling, pass data_representation='physical_units' as a conversion "
            "option to add_to_nwbfile() or run_conversion() to write them as one series (this "
            "folds each channel's offset into the data and writes float physical values). If the "
            "channels carrying the odd offsets are not electrode channels, drop them with "
            "interface.remove_channels(channel_ids=[...]) and write them as TimeSeries instead. "
            "See https://neuroconv.readthedocs.io/en/main/how_to/handle_heterogeneous_offsets.html"
        )
        with pytest.raises(ValueError, match=re.escape(expected_error_msg)):
            interface.add_to_nwbfile(nwbfile=mock_NWBFile())

    def test_remove_channels(self):
        """`remove_channels` is the drop the offset error points at: it replaces the held recording with
        the reduced one, so everything downstream of the interface sees only the channels that are left."""
        interface = MockRecordingInterface(num_channels=5, durations=[0.100])

        returned_interface = interface.remove_channels(channel_ids=["channel_b", "channel_d"])

        assert returned_interface is interface  # returns self so the call can be chained
        assert list(interface.channel_ids) == ["channel_a", "channel_c", "channel_e"]

    def test_channels_to_exclude_names_a_channel_the_interface_does_not_have(self):
        expected_error_msg = (
            "`channels_to_exclude` names ['channel_z'], which are not channels of this MockRecordingInterface. "
            "Its channels are ['channel_a', 'channel_b', 'channel_c']."
        )
        with pytest.raises(ValueError, match=re.escape(expected_error_msg)):
            MockRecordingInterface(num_channels=3, durations=[0.100], channels_to_exclude=["channel_b", "channel_z"])

    def test_stub(self, setup_interface):
        interface = self.interface
        metadata = interface.get_metadata()
        interface.create_nwbfile(stub_test=True, metadata=metadata)

    def test_stub_with_starting_time(self, setup_interface):

        interface = MockRecordingInterface(durations=[1.0], calibration="uniform")

        recording = interface.recording_extractor
        recording.shift_times(2.0)

        interface.create_nwbfile(stub_test=True)

    def test_stub_multi_segment_with_timestamps(self):
        interface = MockRecordingInterface(durations=[0.1, 0.1], calibration="uniform")
        recording = interface.recording_extractor
        random_number_generator = np.random.default_rng(seed=0)
        all_segment_times = []
        for segment_index in range(2):
            native_times = recording.get_times(segment_index=segment_index)
            # The segments start 10 s apart, so times written on the wrong segment fail the check
            irregular_times = (
                native_times + 10.0 * segment_index + random_number_generator.random(size=native_times.size) * 1e-5
            )
            recording.set_times(times=irregular_times, segment_index=segment_index)
            all_segment_times.append(irregular_times)

        nwbfile = interface.create_nwbfile(stub_test=True)

        for segment_index, segment_times in enumerate(all_segment_times):
            electrical_series = nwbfile.acquisition[f"ElectricalSeriesSegment{segment_index}"]
            number_of_written_samples = electrical_series.data.maxshape[0]
            assert number_of_written_samples < segment_times.size
            np.testing.assert_array_equal(electrical_series.timestamps, segment_times[:number_of_written_samples])

    def test_stub_multi_segment(self):

        interface = MockRecordingInterface(durations=[0.100, 0.100], calibration="uniform")
        metadata = interface.get_metadata()
        interface.create_nwbfile(stub_test=True, metadata=metadata)

    def test_segment_entry_overrides_only_its_segment(self):
        interface = MockRecordingInterface(durations=[0.100, 0.100, 0.100], calibration="uniform")
        metadata = interface.get_metadata()
        electrical_series_metadata = metadata["Ecephys"]["ElectricalSeries"]
        electrical_series_metadata[interface.metadata_key]["description"] = "Shared description."
        electrical_series_metadata[f"{interface.metadata_key}_1"] = dict(name="SecondSegment")

        nwbfile = interface.create_nwbfile(metadata=metadata)

        descriptions = {name: series.description for name, series in nwbfile.acquisition.items()}
        assert descriptions == {
            "ElectricalSeriesSegment0": "Shared description. Segment 0 of 3.",
            "SecondSegment": "Shared description. Segment 1 of 3.",
            "ElectricalSeriesSegment2": "Shared description. Segment 2 of 3.",
        }

    def test_always_write_timestamps(self, setup_interface):

        nwbfile = self.interface.create_nwbfile(always_write_timestamps=True)
        electrical_series = nwbfile.acquisition["ElectricalSeries"]
        expected_timestamps = self.interface.recording_extractor.get_times()
        np.testing.assert_array_equal(electrical_series.timestamps[:], expected_timestamps)

    def test_group_naming_not_adding_extra_devices(self, setup_interface):

        interface = self.interface
        recording_extractor = interface.recording_extractor
        recording_extractor.set_channel_groups(groups=[0, 1, 2, 3])
        recording_extractor.set_property(key="group_name", values=["group1", "group2", "group3", "group4"])

        nwbfile = interface.create_nwbfile()

        assert len(nwbfile.devices) == 1
        assert len(nwbfile.electrode_groups) == 4

    def test_error_for_append_with_in_memory_file(self, setup_interface, tmp_path):

        nwbfile_path = tmp_path / "test.nwb"
        self.interface.run_conversion(nwbfile_path=nwbfile_path)

        nwbfile = self.interface.create_nwbfile()

        expected_error_message = (
            "Cannot append to an existing file while also providing an in-memory NWBFile. "
            "Either set overwrite=True to replace the existing file, or remove the nwbfile parameter to append to the existing file on disk."
        )
        with pytest.raises(ValueError, match=expected_error_message):
            self.interface.run_conversion(
                nwbfile=nwbfile,
                nwbfile_path=nwbfile_path,
                overwrite=True,
                append_on_disk_nwbfile=True,
            )

        converter = ConverterPipe(data_interfaces=[self.interface])
        with pytest.raises(ValueError, match=expected_error_message):
            converter.run_conversion(
                nwbfile=nwbfile,
                nwbfile_path=nwbfile_path,
                overwrite=True,
                append_on_disk_nwbfile=True,
            )

    def test_no_slash_in_name(self, setup_interface):
        interface = self.interface
        metadata = interface.get_metadata()
        metadata["Ecephys"]["ElectricalSeries"]["name"] = "test/slash"
        with pytest.raises(jsonschema.exceptions.ValidationError):
            interface.validate_metadata(metadata)

    def test_set_probe(self, setup_interface):
        """Test setting probe with by_probe group mode."""
        # Create a simple probe
        probe = Probe(ndim=2, si_units="um")
        positions = np.array([[0, 0], [0, 20], [0, 40], [0, 60]])
        probe.set_contacts(positions=positions, shapes="circle", shape_params={"radius": 5})

        # Set device channel indices to match our recording
        probe.set_device_channel_indices(np.arange(4))

        self.interface.set_probe(probe, group_mode="by_probe")

        # Check that probe is now set
        assert self.interface.has_probe()

        # With by_probe mode, all channels should be in the same group (group 0)
        recording = self.interface.recording_extractor
        groups = recording.get_property("group")
        expected_groups = np.array([0, 0, 0, 0])
        np.testing.assert_array_equal(groups, expected_groups)

        # Check that group_name property was set
        group_names = recording.get_property("group_name")
        expected_group_names = np.array(["0", "0", "0", "0"])
        np.testing.assert_array_equal(group_names, expected_group_names)

        # Check NWB file structure
        nwbfile = self.interface.create_nwbfile()

        # Should have 1 electrode group (all channels in one probe)
        assert len(nwbfile.electrode_groups) == 1
        assert "0" in nwbfile.electrode_groups

        # Check electrodes table
        electrodes_df = nwbfile.electrodes.to_dataframe()
        electrode_group_names = electrodes_df["group_name"].values
        expected_electrode_groups = ["0", "0", "0", "0"]
        np.testing.assert_array_equal(electrode_group_names, expected_electrode_groups)

    def test_set_probe_group(self, setup_interface):
        """Test setting a ProbeGroup with multiple probes."""
        # Create first probe (2 channels)
        probe1 = Probe(ndim=2, si_units="um")
        positions1 = np.array([[0, 0], [0, 20]])
        probe1.set_contacts(positions=positions1, shapes="circle", shape_params={"radius": 5})
        probe1.set_device_channel_indices([0, 1])

        # Create second probe (2 channels)
        probe2 = Probe(ndim=2, si_units="um")
        positions2 = np.array([[100, 0], [100, 20]])
        probe2.set_contacts(positions=positions2, shapes="circle", shape_params={"radius": 5})
        probe2.set_device_channel_indices([2, 3])

        # Create ProbeGroup
        probe_group = ProbeGroup()
        probe_group.add_probe(probe1)
        probe_group.add_probe(probe2)

        # Set the ProbeGroup using the interface's set_probe method
        self.interface.set_probe(probe_group, group_mode="by_probe")

        # Check that probe is now set
        assert self.interface.has_probe()

        # Check that group property was set correctly - each probe should have its own group
        recording = self.interface.recording_extractor
        groups = recording.get_property("group")
        expected_groups = np.array([0, 0, 1, 1])  # First 2 channels in group 0, next 2 in group 1
        np.testing.assert_array_equal(groups, expected_groups)

        # Check that group_name property was set
        group_names = recording.get_property("group_name")
        expected_group_names = np.array(["0", "0", "1", "1"])
        np.testing.assert_array_equal(group_names, expected_group_names)

        # Check NWB file structure
        nwbfile = self.interface.create_nwbfile()

        # Should have 2 electrode groups (one per probe)
        assert len(nwbfile.electrode_groups) == 2
        assert "0" in nwbfile.electrode_groups
        assert "1" in nwbfile.electrode_groups

        # Check electrodes table
        electrodes_df = nwbfile.electrodes.to_dataframe()
        electrode_group_names = electrodes_df["group_name"].values
        expected_electrode_groups = ["0", "0", "1", "1"]
        np.testing.assert_array_equal(electrode_group_names, expected_electrode_groups)

    def test_set_probe_by_shank(self, setup_interface):
        """Test setting probe with by_shank group mode."""
        # Create a probe with multiple shanks (6 channels for this test)
        interface = MockRecordingInterface(num_channels=6, durations=[0.100], calibration="uniform")

        probe = Probe(ndim=2, si_units="um")
        positions = np.array([[0, 0], [0, 20], [50, 0], [50, 20], [100, 0], [100, 20]])  # shank 0  # shank 1  # shank 2
        probe.set_contacts(positions=positions, shapes="circle", shape_params={"radius": 5})

        # Set shank IDs - two channels per shank
        shank_ids = [0, 0, 1, 1, 2, 2]
        probe.set_shank_ids(shank_ids)

        # Set device channel indices
        probe.set_device_channel_indices(np.arange(6))

        interface.set_probe(probe, group_mode="by_shank")

        # Check that probe is now set
        assert interface.has_probe()

        # With by_shank mode, each shank should be a separate group
        recording = interface.recording_extractor
        groups = recording.get_property("group")
        expected_groups = np.array([0, 0, 1, 1, 2, 2])  # Each pair of channels in different group
        np.testing.assert_array_equal(groups, expected_groups)

        # Check that group_name property was set
        group_names = recording.get_property("group_name")
        expected_group_names = np.array(["0", "0", "1", "1", "2", "2"])
        np.testing.assert_array_equal(group_names, expected_group_names)

        # Check NWB file structure
        nwbfile = interface.create_nwbfile()

        # Should have 3 electrode groups (one per shank)
        assert len(nwbfile.electrode_groups) == 3
        assert "0" in nwbfile.electrode_groups
        assert "1" in nwbfile.electrode_groups
        assert "2" in nwbfile.electrode_groups

        # Check electrodes table
        electrodes_df = nwbfile.electrodes.to_dataframe()
        electrode_group_names = electrodes_df["group_name"].values
        expected_electrode_groups = ["0", "0", "1", "1", "2", "2"]
        np.testing.assert_array_equal(electrode_group_names, expected_electrode_groups)

    def test_set_probe_group_by_shank(self):
        """Test setting a ProbeGroup with multiple probes using by_shank group mode."""
        # Create interface with 6 channels to accommodate two probes with 3 channels each
        interface = MockRecordingInterface(num_channels=6, durations=[0.100], calibration="uniform")

        # Create first probe with 2 shanks (3 channels total)
        probe1 = Probe(ndim=2, si_units="um")
        positions1 = np.array([[0, 0], [0, 20], [50, 0]])  # 2 channels on shank 0, 1 channel on shank 1
        probe1.set_contacts(positions=positions1, shapes="circle", shape_params={"radius": 5})
        probe1.set_device_channel_indices([0, 1, 2])
        probe1.set_shank_ids([0, 0, 1])  # First 2 channels on shank 0, last channel on shank 1

        # Create second probe with 2 shanks (3 channels total)
        probe2 = Probe(ndim=2, si_units="um")
        positions2 = np.array([[100, 0], [150, 0], [150, 20]])  # 1 channel on shank 0, 2 channels on shank 1
        probe2.set_contacts(positions=positions2, shapes="circle", shape_params={"radius": 5})
        probe2.set_device_channel_indices([3, 4, 5])
        probe2.set_shank_ids([0, 1, 1])  # First channel on shank 0, last 2 channels on shank 1
        # Note that in probe interface, shanks are local to the project and those will still be defined
        # as separate groups when added to the interface.

        # Create ProbeGroup
        probe_group = ProbeGroup()
        probe_group.add_probe(probe1)
        probe_group.add_probe(probe2)

        # Set the ProbeGroup using by_shank mode
        interface.set_probe(probe_group, group_mode="by_shank")

        # Check that probe is now set
        assert interface.has_probe()

        # With by_shank mode, each shank from each probe should be a separate group
        # Expected groups: probe1_shank0=0, probe1_shank1=1, probe2_shank0=2, probe2_shank1=3
        recording = interface.recording_extractor
        groups = recording.get_property("group")
        expected_groups = np.array(
            [0, 0, 1, 2, 3, 3]
        )  # [probe1_shank0, probe1_shank0, probe1_shank1, probe2_shank0, probe2_shank1, probe2_shank1]
        np.testing.assert_array_equal(groups, expected_groups)

        # Check that group_name property was set
        group_names = recording.get_property("group_name")
        expected_group_names = np.array(["0", "0", "1", "2", "3", "3"])
        np.testing.assert_array_equal(group_names, expected_group_names)

        # Check NWB file structure
        nwbfile = interface.create_nwbfile()

        # Should have 4 electrode groups (2 shanks from each probe)
        assert len(nwbfile.electrode_groups) == 4
        for group_id in ["0", "1", "2", "3"]:
            assert group_id in nwbfile.electrode_groups

        # Check electrodes table
        electrodes_df = nwbfile.electrodes.to_dataframe()
        electrode_group_names = electrodes_df["group_name"].values
        expected_electrode_groups = ["0", "0", "1", "2", "3", "3"]
        np.testing.assert_array_equal(electrode_group_names, expected_electrode_groups)

    def test_electrode_name_column_added_with_probe(self):
        """Test that electrode_name column is added when probe is attached."""
        # Create interface with probe attached
        interface = MockRecordingInterface(num_channels=4, durations=[0.100], set_probe=True, calibration="uniform")

        # Verify probe is attached
        assert interface.has_probe()

        # Create NWB file
        nwbfile = interface.create_nwbfile()

        # Check that electrode_name column exists
        assert "electrode_name" in nwbfile.electrodes.colnames, "electrode_name column should be present with probe"

        # Check that electrode names match expected format (e0, e1, e2, e3)
        electrode_names = nwbfile.electrodes["electrode_name"][:]
        expected_electrode_names = ["e0", "e1", "e2", "e3"]
        np.testing.assert_array_equal(electrode_names, expected_electrode_names)

        # Verify electrode names match probe contact IDs
        probe = interface.recording_extractor.get_probe()
        expected_contact_ids = probe.contact_ids
        np.testing.assert_array_equal(electrode_names, expected_contact_ids)


def test_recording_routes_on_its_own_block_in_a_mixed_converter_old_list_format():
    """A converter builds one metadata dictionary and hands the same one to every interface, so an
    interface that emits only the dict-based format contributes a dict-shaped top-level ``Devices``
    while a recording interface contributes a list-based ``Ecephys``. One dictionary, two shapes: the
    recording has to read its own block rather than the dictionary's overall shape, or it looks for a
    keyed ``ElectricalSeries`` entry its own ``get_metadata`` never wrote."""
    from pynwb.testing.mock.file import mock_NWBFile

    recording_interface = MockRecordingInterface(num_channels=4, durations=[0.100], calibration="uniform")
    dict_only_interface = MockIcephysInterface()
    converter = ConverterPipe(data_interfaces=dict(Recording=recording_interface, Icephys=dict_only_interface))

    metadata = converter.get_metadata(use_new_metadata_format=False)
    assert isinstance(metadata["Devices"], dict)  # contributed by the dict-only interface
    assert "name" in metadata["Ecephys"]["ElectricalSeries"]  # list-based: a flat dict of fields, not entries

    nwbfile = mock_NWBFile()
    recording_interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

    assert "ElectricalSeries" in nwbfile.acquisition
    # The electrode groups route on the Ecephys block too, so the device is the one the recording's own
    # metadata names rather than the placeholder the dict path falls back to.
    assert "DeviceEcephys" in nwbfile.devices
    assert "Device" not in nwbfile.devices


def test_run_conversion_through_converter(tmp_path):
    # Dict metadata has to survive validation to reach the writer, and a converter validates against its own
    # merged schema rather than an interface's. The interface-level equivalent of this test was removed once
    # the shared test mixins started writing dict metadata for every interface on real data.
    interface = MockRecordingInterface(num_channels=4, durations=[0.100], calibration="uniform")
    converter = ConverterPipe(data_interfaces=dict(Recording=interface))

    metadata = interface.get_metadata(use_new_metadata_format=True)
    nwbfile_path = tmp_path / "converter_conversion.nwb"
    converter.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

    with NWBHDF5IO(path=nwbfile_path, mode="r") as io:
        nwbfile = io.read()
        assert metadata["Ecephys"]["ElectricalSeries"][interface.metadata_key]["name"] in nwbfile.acquisition


class TestAssertions(TestCase):
    @pytest.mark.skipif(
        sys.platform == "win32" or python_version >= Version("3.14"),
        reason="sonpy is installable on Windows for all supported versions, and on other platforms from 3.14",
    )
    def test_spike2_import_assertions(self):
        platform_string = f"darwin:{processor()}" if sys.platform == "darwin" else sys.platform
        with self.assertRaisesWith(
            exc_type=ModuleNotFoundError,
            exc_msg=(
                f"\nThe package 'sonpy' is not available on the {platform_string} platform for "
                f"Python version 3.{python_version.minor}!"
            ),
        ):
            Spike2RecordingInterface.get_all_channels_info(file_path="does_not_matter.smrx")


# This is a temporary test class to show that the migration path to kwargs only works as intended.

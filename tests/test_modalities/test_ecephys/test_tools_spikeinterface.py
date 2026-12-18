import re
import unittest
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from unittest.mock import Mock

import numpy as np
import psutil
import pynwb.ecephys
import pytest
from hdmf.testing import TestCase
from pynwb import NWBHDF5IO, NWBFile, read_nwb
from pynwb.testing.mock.ecephys import mock_ElectrodesTable
from pynwb.testing.mock.file import mock_NWBFile
from spikeinterface.core import NumpySorting
from spikeinterface.core.generate import (
    generate_ground_truth_recording,
    generate_recording,
    generate_sorting,
)
from spikeinterface.extractors import NumpyRecording

from neuroconv.tools.iterative_write import get_electrical_series_chunk_shape
from neuroconv.tools.spikeinterface import (
    _add_electrode_groups_to_nwbfile,
    _add_electrodes_to_nwbfile,
    _check_if_recording_traces_fit_into_memory,
    _stub_recording,
    add_recording_as_spatial_series_to_nwbfile,
    add_recording_as_time_series_to_nwbfile,
    add_recording_metadata_to_nwbfile,
    add_recording_to_nwbfile,
    add_sorting_analyzer_to_nwbfile,
    add_sorting_to_nwbfile,
)
from neuroconv.tools.spikeinterface.spikeinterface import (
    _get_ecephys_metadata_placeholders,
    _get_probe_device_metadata,
)
from neuroconv.tools.spikeinterface.spikeinterfacerecordingdatachunkiterator import (
    SpikeInterfaceRecordingDataChunkIterator,
)
from neuroconv.utils import DeepDict

testing_session_time = datetime.now().astimezone()


class TestAddElectricalSeriesWriting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Use common recording objects and values."""
        cls.num_channels = 3
        cls.sampling_frequency = 1.0
        cls.durations = [3.0]  # 3 samples in the recorder
        cls.test_recording_extractor = generate_recording(
            sampling_frequency=cls.sampling_frequency, num_channels=cls.num_channels, durations=cls.durations
        )
        # TODO: Add calibration presets to spikeinterface.core.generate.generate_recording.
        cls.test_recording_extractor.set_channel_gains(gains=[1.0] * cls.num_channels)
        cls.test_recording_extractor.set_channel_offsets(offsets=[0.0] * cls.num_channels)

    def setUp(self):
        """Start with a fresh NWBFile, ElectrodeTable, and remapped BaseRecordings each time."""
        self.nwbfile = NWBFile(
            session_description="session_description1", identifier="file_id1", session_start_time=testing_session_time
        )

    def test_default_values(self):
        add_recording_to_nwbfile(recording=self.test_recording_extractor, nwbfile=self.nwbfile, iterator_type=None)

        acquisition_module = self.nwbfile.acquisition
        assert "ElectricalSeries" in acquisition_module
        electrical_series = acquisition_module["ElectricalSeries"]

        extracted_data = electrical_series.data[:]
        expected_data = self.test_recording_extractor.get_traces(segment_index=0)
        np.testing.assert_array_almost_equal(expected_data, extracted_data)

    def test_shifted_recording_uses_starting_time(self):
        recording = generate_recording(
            sampling_frequency=self.sampling_frequency,
            num_channels=self.num_channels,
            durations=self.durations,
        )
        # TODO: Add calibration presets to spikeinterface.core.generate.generate_recording.
        recording.set_channel_gains(gains=[1.0] * self.num_channels)
        recording.set_channel_offsets(offsets=[0.0] * self.num_channels)
        recording.shift_times(2.0)

        add_recording_to_nwbfile(recording=recording, nwbfile=self.nwbfile, iterator_type=None)

        electrical_series = self.nwbfile.acquisition["ElectricalSeries"]
        assert electrical_series.starting_time == 2.0
        assert electrical_series.rate == self.sampling_frequency

    def test_write_as_lfp(self):
        parent_container = "processing/LFP"
        add_recording_to_nwbfile(
            recording=self.test_recording_extractor,
            nwbfile=self.nwbfile,
            iterator_type=None,
            parent_container=parent_container,
        )

        processing_module = self.nwbfile.processing
        assert "ecephys" in processing_module

        ecephys_module = processing_module["ecephys"]
        assert "LFP" in ecephys_module.data_interfaces

        lfp_container = ecephys_module.data_interfaces["LFP"]
        assert isinstance(lfp_container, pynwb.ecephys.LFP)
        assert "ElectricalSeriesLFP" in lfp_container.electrical_series

        electrical_series = lfp_container.electrical_series["ElectricalSeriesLFP"]
        extracted_data = electrical_series.data[:]
        expected_data = self.test_recording_extractor.get_traces(segment_index=0)
        np.testing.assert_array_almost_equal(expected_data, extracted_data)

    def test_write_as_processing(self):
        parent_container = "processing/FilteredEphys"
        add_recording_to_nwbfile(
            recording=self.test_recording_extractor,
            nwbfile=self.nwbfile,
            iterator_type=None,
            parent_container=parent_container,
        )

        processing_module = self.nwbfile.processing
        assert "ecephys" in processing_module

        ecephys_module = processing_module["ecephys"]
        assert "Processed" in ecephys_module.data_interfaces

        filtered_ephys_container = ecephys_module.data_interfaces["Processed"]
        assert isinstance(filtered_ephys_container, pynwb.ecephys.FilteredEphys)
        assert "ElectricalSeries" in filtered_ephys_container.electrical_series

        electrical_series = filtered_ephys_container.electrical_series["ElectricalSeries"]
        extracted_data = electrical_series.data[:]
        expected_data = self.test_recording_extractor.get_traces(segment_index=0)
        np.testing.assert_array_almost_equal(expected_data, extracted_data)

    def test_write_multiple_electrical_series_from_same_electrode_group(self):
        metadata = dict(
            Ecephys=dict(
                ElectricalSeriesRaw=dict(name="ElectricalSeriesRaw", description="raw series"),
                ElectricalSeriesLFP=dict(name="ElectricalSeriesLFP", description="lfp series"),
            )
        )
        add_recording_to_nwbfile(
            recording=self.test_recording_extractor,
            nwbfile=self.nwbfile,
            metadata=metadata,
            es_key="ElectricalSeriesRaw",
            iterator_type=None,
        )
        self.assertEqual(len(self.nwbfile.electrodes), len(self.test_recording_extractor.channel_ids))
        self.assertIn("ElectricalSeriesRaw", self.nwbfile.acquisition)

        add_recording_to_nwbfile(
            recording=self.test_recording_extractor,
            nwbfile=self.nwbfile,
            metadata=metadata,
            es_key="ElectricalSeriesLFP",
            iterator_type=None,
        )
        self.assertIn("ElectricalSeriesRaw", self.nwbfile.acquisition)
        self.assertIn("ElectricalSeriesLFP", self.nwbfile.acquisition)
        self.assertEqual(len(self.nwbfile.electrodes), len(self.test_recording_extractor.channel_ids))

    def test_write_multiple_electrical_series_with_different_electrode_groups(self):
        metadata = dict(
            Ecephys=dict(
                ElectricalSeriesRaw1=dict(name="ElectricalSeriesRaw1", description="raw series"),
                ElectricalSeriesRaw2=dict(name="ElectricalSeriesRaw2", description="lfp series"),
            )
        )
        original_groups = self.test_recording_extractor.get_channel_groups()
        self.test_recording_extractor.set_channel_groups(["group0"] * len(self.test_recording_extractor.channel_ids))
        add_recording_to_nwbfile(
            recording=self.test_recording_extractor,
            nwbfile=self.nwbfile,
            metadata=metadata,
            es_key="ElectricalSeriesRaw1",
            iterator_type=None,
        )
        self.assertEqual(len(self.nwbfile.electrodes), len(self.test_recording_extractor.channel_ids))
        self.assertIn("ElectricalSeriesRaw1", self.nwbfile.acquisition)
        # check channel names and group names
        electrodes = self.nwbfile.acquisition["ElectricalSeriesRaw1"].electrodes[:]
        np.testing.assert_equal(electrodes["channel_name"], self.test_recording_extractor.channel_ids.astype("str"))
        np.testing.assert_equal(
            electrodes["group_name"], self.test_recording_extractor.get_channel_groups().astype("str")
        )
        # set new channel groups to create a new  electrode_group
        self.test_recording_extractor.set_channel_groups(["group1"] * len(self.test_recording_extractor.channel_ids))
        add_recording_to_nwbfile(
            recording=self.test_recording_extractor,
            nwbfile=self.nwbfile,
            metadata=metadata,
            es_key="ElectricalSeriesRaw2",
            iterator_type=None,
        )
        self.assertIn("ElectricalSeriesRaw1", self.nwbfile.acquisition)
        self.assertIn("ElectricalSeriesRaw2", self.nwbfile.acquisition)
        self.assertEqual(len(self.nwbfile.electrodes), 2 * len(self.test_recording_extractor.channel_ids))
        # check channel names and group names
        electrodes = self.nwbfile.acquisition["ElectricalSeriesRaw2"].electrodes[:]
        np.testing.assert_equal(electrodes["channel_name"], self.test_recording_extractor.channel_ids.astype("str"))
        np.testing.assert_equal(
            electrodes["group_name"], self.test_recording_extractor.get_channel_groups().astype("str")
        )

        self.test_recording_extractor.set_channel_groups(original_groups)

    def test_invalid_parent_container_argument(self):
        parent_container = "not_a_valid_container"

        reg_expression = "should be one of 'acquisition', 'processing/LFP', or 'processing/FilteredEphys'"

        with self.assertRaisesRegex(ValueError, reg_expression):
            add_recording_to_nwbfile(
                recording=self.test_recording_extractor,
                nwbfile=self.nwbfile,
                iterator_type=None,
                parent_container=parent_container,
            )


class TestAddElectricalSeriesSavingTimestampsVsRates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Use common recording objects and values."""
        cls.num_channels = 3
        cls.sampling_frequency = 1.0
        cls.durations = [3.0]  # 3 samples in the recorder

    def setUp(self):
        """Start with a fresh NWBFile, ElectrodeTable, and remapped BaseRecordings each time."""
        self.nwbfile = NWBFile(
            session_description="session_description1", identifier="file_id1", session_start_time=testing_session_time
        )
        self.test_recording_extractor = generate_recording(
            sampling_frequency=self.sampling_frequency, num_channels=self.num_channels, durations=self.durations
        )
        # TODO: Add calibration presets to spikeinterface.core.generate.generate_recording.
        self.test_recording_extractor.set_channel_gains(gains=[1.0] * self.num_channels)
        self.test_recording_extractor.set_channel_offsets(offsets=[0.0] * self.num_channels)

    def test_uniform_timestamps(self):
        add_recording_to_nwbfile(recording=self.test_recording_extractor, nwbfile=self.nwbfile, iterator_type=None)

        acquisition_module = self.nwbfile.acquisition
        electrical_series = acquisition_module["ElectricalSeries"]

        expected_rate = self.sampling_frequency
        extracted_rate = electrical_series.rate

        assert extracted_rate == expected_rate

    def test_non_uniform_timestamps(self):
        expected_timestamps = np.array([0.0, 2.0, 10.0])
        self.test_recording_extractor.set_times(times=expected_timestamps)
        add_recording_to_nwbfile(recording=self.test_recording_extractor, nwbfile=self.nwbfile, iterator_type=None)

        acquisition_module = self.nwbfile.acquisition
        electrical_series = acquisition_module["ElectricalSeries"]

        assert electrical_series.rate is None

        extracted_timestamps = electrical_series.timestamps.data
        np.testing.assert_array_almost_equal(extracted_timestamps, expected_timestamps)

    def test_timestamps_rate_overrides_nominal_sampling_frequency(self):
        """The rate written is the one the timestamps measure, not the one the extractor reports."""
        number_of_samples = self.test_recording_extractor.get_num_samples()
        measured_sampling_frequency = self.sampling_frequency * (1 + 100e-6)  # a 100 ppm faster clock
        timestamps = np.arange(number_of_samples) / measured_sampling_frequency
        self.test_recording_extractor.set_times(times=timestamps)

        add_recording_to_nwbfile(recording=self.test_recording_extractor, nwbfile=self.nwbfile, iterator_type=None)

        electrical_series = self.nwbfile.acquisition["ElectricalSeries"]
        assert electrical_series.rate == pytest.approx(measured_sampling_frequency, rel=1e-12)
        assert electrical_series.rate != self.test_recording_extractor.get_sampling_frequency()


class TestAddElectricalSeriesVoltsScaling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Use common recording objects and values."""
        cls.sampling_frequency = 1.0
        cls.num_channels = 3
        cls.num_frames = 5
        cls.channel_ids = ["a", "b", "c"]
        cls.traces_list = [np.ones(shape=(cls.num_frames, cls.num_channels))]

        # Combinations of gains and default
        cls.gains_default = [1, 1, 1]
        cls.offset_defaults = [0, 0, 0]
        cls.gains_uniform = [2, 2, 2]
        cls.offsets_uniform = [3, 3, 3]
        cls.gains_variable = [1, 2, 3]
        cls.offsets_variable = [1, 2, 3]

    def setUp(self):
        """Start with a fresh NWBFile, ElectrodeTable, and remapped BaseRecordings each time."""
        self.nwbfile = NWBFile(
            session_description="session_description1", identifier="file_id1", session_start_time=testing_session_time
        )

        # Flat traces [1, 1, 1] per channel
        self.test_recording_extractor = NumpyRecording(
            self.traces_list, self.sampling_frequency, channel_ids=self.channel_ids
        )

    def test_uniform_values(self):
        gains = self.gains_default
        offsets = self.offset_defaults
        self.test_recording_extractor.set_channel_gains(gains=gains)
        self.test_recording_extractor.set_channel_offsets(offsets=offsets)

        add_recording_to_nwbfile(recording=self.test_recording_extractor, nwbfile=self.nwbfile, iterator_type=None)

        acquisition_module = self.nwbfile.acquisition
        electrical_series = acquisition_module["ElectricalSeries"]

        # Test conversion factor
        conversion_factor_scalar = electrical_series.conversion
        assert conversion_factor_scalar == 1e-6

        # Test offset scalar
        offset_scalar = electrical_series.offset
        assert offset_scalar == offsets[0] * 1e-6

        # Test equality of data in Volts. Data in spikeextractors is in microvolts when scaled
        extracted_data = electrical_series.data[:]
        data_in_volts = extracted_data * conversion_factor_scalar + offset_scalar
        traces_data_in_volts = self.test_recording_extractor.get_traces(segment_index=0, return_in_uV=True) * 1e-6
        np.testing.assert_array_almost_equal(data_in_volts, traces_data_in_volts)

    def test_uniform_non_default(self):
        gains = self.gains_uniform
        offsets = self.offsets_uniform
        self.test_recording_extractor.set_channel_gains(gains=gains)
        self.test_recording_extractor.set_channel_offsets(offsets=offsets)

        add_recording_to_nwbfile(recording=self.test_recording_extractor, nwbfile=self.nwbfile, iterator_type=None)

        acquisition_module = self.nwbfile.acquisition
        electrical_series = acquisition_module["ElectricalSeries"]

        # Test conversion factor
        conversion_factor_scalar = electrical_series.conversion
        assert conversion_factor_scalar == 2e-6

        # Test offset scalar
        offset_scalar = electrical_series.offset
        assert offset_scalar == offsets[0] * 1e-6

        # Test equality of data in Volts. Data in spikeextractors is in microvolts when scaled
        extracted_data = electrical_series.data[:]
        data_in_volts = extracted_data * conversion_factor_scalar + offset_scalar
        traces_data_in_volts = self.test_recording_extractor.get_traces(segment_index=0, return_in_uV=True) * 1e-6
        np.testing.assert_array_almost_equal(data_in_volts, traces_data_in_volts)

    def test_variable_gains(self):
        gains = self.gains_variable
        offsets = self.offsets_uniform
        self.test_recording_extractor.set_channel_gains(gains=gains)
        self.test_recording_extractor.set_channel_offsets(offsets=offsets)

        add_recording_to_nwbfile(recording=self.test_recording_extractor, nwbfile=self.nwbfile, iterator_type=None)

        acquisition_module = self.nwbfile.acquisition
        electrical_series = acquisition_module["ElectricalSeries"]

        # Test offset scalar
        offset_scalar = electrical_series.offset
        assert offset_scalar == offsets[0] * 1e-6

        # Test channel conversion vector
        channel_conversion_vector = electrical_series.channel_conversion
        gains_to_V = np.array(gains) * 1e-6
        np.testing.assert_array_almost_equal(channel_conversion_vector, gains_to_V)

        # Test equality of data in Volts. Data in spikeextractors is in microvolts when scaled
        extracted_data = electrical_series.data[:]
        data_in_volts = extracted_data * channel_conversion_vector + offset_scalar
        traces_data_in_volts = self.test_recording_extractor.get_traces(segment_index=0, return_in_uV=True) * 1e-6
        np.testing.assert_array_almost_equal(data_in_volts, traces_data_in_volts)

    def test_variable_offsets_assertion(self):
        gains = self.gains_default
        offsets = self.offsets_variable
        self.test_recording_extractor.set_channel_gains(gains=gains)
        self.test_recording_extractor.set_channel_offsets(offsets=offsets)

        reg_expression = "Recording extractors with heterogeneous offsets are not supported"

        with self.assertRaisesRegex(ValueError, reg_expression):
            add_recording_to_nwbfile(recording=self.test_recording_extractor, nwbfile=self.nwbfile, iterator_type=None)


def test_error_with_multiple_offset():
    # Generate a mock recording with 5 channels and 1 second duration
    recording = generate_recording(num_channels=5, durations=[1.0])
    # Rename channels to specific identifiers for clarity in error messages
    recording = recording.rename_channels(new_channel_ids=["a", "b", "c", "d", "e"])
    # Set different offsets for the channels
    recording.set_channel_gains(gains=[1, 1, 1, 1, 1])
    recording.set_channel_offsets(offsets=[0, 0, 1, 1, 2])

    # Create a mock NWBFile object
    nwbfile = mock_NWBFile()

    # Expected error message
    expected_message_lines = [
        "Recording extractors with heterogeneous offsets are not supported.",
        "Multiple offsets were found per channel IDs:",
        "  Offset 0: Channel IDs ['a', 'b']",
        "  Offset 1: Channel IDs ['c', 'd']",
        "  Offset 2: Channel IDs ['e']",
    ]
    expected_message = "\n".join(expected_message_lines)

    # Use re.escape to escape any special regex characters in the expected message
    expected_message_regex = re.escape(expected_message)

    # Attempt to add electrical series to the NWB file
    # Expecting a ValueError due to multiple offsets, matching the expected message
    with pytest.raises(ValueError, match=expected_message_regex):
        add_recording_to_nwbfile(recording=recording, nwbfile=nwbfile)


class TestAddElectricalSeriesChunking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Use common recording objects and values."""
        cls.sampling_frequency = 1.0
        cls.num_channels = 3
        cls.num_frames = 20
        cls.channel_ids = ["a", "b", "c"]
        cls.traces_list = [np.ones(shape=(cls.num_frames, cls.num_channels))]
        # Flat traces [1, 1, 1] per channel
        cls.test_recording_extractor = NumpyRecording(
            cls.traces_list, cls.sampling_frequency, channel_ids=cls.channel_ids
        )

        # Combinations of gains and default
        cls.gains_default = [2, 2, 2]
        cls.offset_default = [1, 1, 1]

        cls.test_recording_extractor.set_channel_gains(gains=cls.gains_default)
        cls.test_recording_extractor.set_channel_offsets(offsets=cls.offset_default)

    def setUp(self):
        """Start with a fresh NWBFile, ElectrodeTable, and remapped BaseRecordings each time."""

        self.nwbfile = NWBFile(
            session_description="session_description1", identifier="file_id1", session_start_time=testing_session_time
        )

    def test_default_iterative_writer(self):
        add_recording_to_nwbfile(recording=self.test_recording_extractor, nwbfile=self.nwbfile)

        acquisition_module = self.nwbfile.acquisition
        electrical_series = acquisition_module["ElectricalSeries"]
        electrical_series_data_iterator = electrical_series.data

        assert isinstance(electrical_series_data_iterator, SpikeInterfaceRecordingDataChunkIterator)

        extracted_data = np.concatenate([data_chunk.data for data_chunk in electrical_series_data_iterator])
        expected_data = self.test_recording_extractor.get_traces(segment_index=0)
        np.testing.assert_array_almost_equal(expected_data, extracted_data)

    def test_iterator_options_propagation(self):
        iterator_options = dict(chunk_shape=(10, 3))
        add_recording_to_nwbfile(
            recording=self.test_recording_extractor, nwbfile=self.nwbfile, iterator_options=iterator_options
        )

        acquisition_module = self.nwbfile.acquisition
        electrical_series = acquisition_module["ElectricalSeries"]
        electrical_series_data_iterator = electrical_series.data

        assert electrical_series_data_iterator.chunk_shape == iterator_options["chunk_shape"]

    def test_non_iterative_write(self):
        add_recording_to_nwbfile(recording=self.test_recording_extractor, nwbfile=self.nwbfile, iterator_type=None)

        acquisition_module = self.nwbfile.acquisition
        electrical_series = acquisition_module["ElectricalSeries"]
        isinstance(electrical_series.data, np.ndarray)

    def test_non_iterative_write_assertion(self):
        # Estimate num of frames required to exceed memory capabilities
        dtype = self.test_recording_extractor.get_dtype()
        element_size_in_bytes = dtype.itemsize
        num_channels = self.test_recording_extractor.get_num_channels()

        available_memory_in_bytes = psutil.virtual_memory().available

        excess = 1.5  # Of what is available in memory
        num_frames_to_overflow = (available_memory_in_bytes * excess) / (element_size_in_bytes * num_channels)

        # Mock recording extractor with as many frames as necessary to overflow memory
        mock_recorder = Mock()
        mock_recorder.get_dtype.return_value = dtype
        mock_recorder.get_num_channels.return_value = num_channels
        mock_recorder.get_num_samples.return_value = num_frames_to_overflow

        reg_expression = "Memory error, full electrical series is (.*?) GiB are available. Use iterator_type='V2'"

        with self.assertRaisesRegex(MemoryError, reg_expression):
            _check_if_recording_traces_fit_into_memory(recording=mock_recorder)

    def test_invalid_iterator_type_assertion(self):
        iterator_type = "invalid_iterator_type"

        reg_expression = "iterator_type (.*?)"
        with self.assertRaisesRegex(ValueError, reg_expression):
            add_recording_to_nwbfile(
                recording=self.test_recording_extractor, nwbfile=self.nwbfile, iterator_type=iterator_type
            )


class TestWriteRecording(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 3 samples in each segment
        cls.num_channels = 3
        cls.sampling_frequency = 1.0
        cls.single_segment_recording_extractor = generate_recording(
            sampling_frequency=cls.sampling_frequency, num_channels=cls.num_channels, durations=[3.0]
        )
        cls.multiple_segment_recording_extractor = generate_recording(
            sampling_frequency=cls.sampling_frequency, num_channels=cls.num_channels, durations=[3.0, 3.0]
        )

        # Add gains and offsets
        cls.gains_default = [1, 1, 1]
        cls.offset_default = [0, 0, 0]

        cls.single_segment_recording_extractor.set_channel_gains(cls.gains_default)
        cls.single_segment_recording_extractor.set_channel_offsets(cls.offset_default)

        cls.multiple_segment_recording_extractor.set_channel_gains(cls.gains_default)
        cls.multiple_segment_recording_extractor.set_channel_offsets(cls.offset_default)

    def setUp(self):
        """Start with a fresh NWBFile, ElectrodeTable, and remapped BaseRecordings each time."""

        self.nwbfile = NWBFile(
            session_description="session_description1", identifier="file_id1", session_start_time=testing_session_time
        )

    def test_write_multiple_segments(self):
        add_recording_to_nwbfile(
            recording=self.multiple_segment_recording_extractor, nwbfile=self.nwbfile, iterator_type=None
        )

        acquisition_module = self.nwbfile.acquisition
        assert len(acquisition_module) == 2

        assert "ElectricalSeriesSegment0" in acquisition_module
        assert "ElectricalSeriesSegment1" in acquisition_module

        electrical_series0 = acquisition_module["ElectricalSeriesSegment0"]
        extracted_data = electrical_series0.data[:]
        expected_data = self.multiple_segment_recording_extractor.get_traces(segment_index=0)
        np.testing.assert_array_almost_equal(expected_data, extracted_data)

        electrical_series1 = acquisition_module["ElectricalSeriesSegment1"]
        assert electrical_series1.description == "Raw acquired data. Segment 1 of 2."
        extracted_data = electrical_series1.data[:]
        expected_data = self.multiple_segment_recording_extractor.get_traces(segment_index=1)
        np.testing.assert_array_almost_equal(expected_data, extracted_data)

    def test_write_bool_properties(self):
        """ """
        bool_property = np.array([False] * len(self.single_segment_recording_extractor.channel_ids))
        bool_property[::2] = True
        self.single_segment_recording_extractor.set_property("test_bool", bool_property)
        _add_electrodes_to_nwbfile(
            recording=self.single_segment_recording_extractor,
            nwbfile=self.nwbfile,
        )
        self.assertIn("test_bool", self.nwbfile.electrodes.colnames)
        assert all(tb in [False, True] for tb in self.nwbfile.electrodes["test_bool"][:])


class TestAddElectrodes(TestCase):
    @classmethod
    def setUpClass(cls):
        """Use common recording objects and values."""
        cls.num_channels = 4
        cls.base_recording = generate_recording(num_channels=cls.num_channels, durations=[3], set_probe=False)
        # Set group property to match the electrode group that will be created in setUp
        cls.base_recording.set_channel_groups([0] * cls.num_channels)

    def setUp(self):
        """Start with a fresh NWBFile, ElectrodeTable, and remapped BaseRecordings each time."""
        self.nwbfile = NWBFile(
            session_description="session_description1", identifier="file_id1", session_start_time=testing_session_time
        )
        self.recording_1 = self.base_recording.rename_channels(new_channel_ids=["a", "b", "c", "d"])
        self.recording_2 = self.base_recording.rename_channels(new_channel_ids=["c", "d", "e", "f"])

        self.device = self.nwbfile.create_device(name="extra_device")
        self.electrode_group = self.nwbfile.create_electrode_group(
            name="0", description="description", location="location", device=self.device
        )
        self.common_electrode_row_kwargs = dict(
            group=self.electrode_group,
            group_name="0",
            location="unknown",
        )

    def test_default_electrode_column_names(self):
        _add_electrodes_to_nwbfile(recording=self.base_recording, nwbfile=self.nwbfile)

        expected_electrode_column_names = ["location", "group", "group_name", "channel_name"]
        actual_electrode_column_names = list(self.nwbfile.electrodes.colnames)
        self.assertCountEqual(actual_electrode_column_names, expected_electrode_column_names)

    def test_electrode_column_order_is_naturally_sorted(self):
        """Custom properties become columns in natural sorted order.

        The columns used to be iterated as a set, so the order depended on string hashing and the
        same recording produced a different electrodes table on every run.
        See https://github.com/catalystneuro/neuroconv/issues/792
        """
        # Built locally so the extra properties do not leak into the other tests of this class
        recording = generate_recording(num_channels=self.num_channels, durations=[3], set_probe=False)
        recording.set_channel_groups([0] * self.num_channels)
        # Deliberately unsorted, and numbered so a plain `sorted` would place `shank_10` before `shank_2`
        for property_name in ["shank_10", "shank_2", "acx_z", "acx_a"]:
            recording.set_property(property_name, np.arange(self.num_channels))

        _add_electrodes_to_nwbfile(recording=recording, nwbfile=self.nwbfile)

        expected_electrode_column_names = [
            "location",
            "group",
            "group_name",
            "channel_name",
            "acx_a",
            "acx_z",
            "shank_2",
            "shank_10",
        ]
        self.assertListEqual(list(self.nwbfile.electrodes.colnames), expected_electrode_column_names)

    def test_physical_unit_properties_excluded(self):
        """Test that SpikeInterface physical unit properties are excluded from electrodes table."""
        # Set the properties that should be excluded
        num_channels = len(self.base_recording.channel_ids)
        self.base_recording.set_property(key="gain_to_physical_unit", values=[1.0] * num_channels)
        self.base_recording.set_property(key="offset_to_physical_unit", values=[0.0] * num_channels)
        self.base_recording.set_property(key="physical_unit", values=["uV"] * num_channels)

        _add_electrodes_to_nwbfile(recording=self.base_recording, nwbfile=self.nwbfile)

        # Verify that these properties are NOT in the electrodes table
        actual_electrode_column_names = list(self.nwbfile.electrodes.colnames)
        excluded_properties = ["gain_to_physical_unit", "offset_to_physical_unit", "physical_unit"]

        for prop in excluded_properties:
            self.assertNotIn(
                prop, actual_electrode_column_names, f"Property '{prop}' should be excluded from electrodes table"
            )

    def test_integer_channel_names(self):
        """Ensure channel names merge correctly after appending when channel names are integers."""
        channel_ids = self.base_recording.get_channel_ids()
        channel_ids_with_offset = [int(channel_id) + 2 for channel_id in channel_ids]
        recorder_with_offset_channels = self.base_recording.rename_channels(new_channel_ids=channel_ids_with_offset)

        _add_electrodes_to_nwbfile(recording=self.base_recording, nwbfile=self.nwbfile)
        _add_electrodes_to_nwbfile(recording=recorder_with_offset_channels, nwbfile=self.nwbfile)

        expected_channel_names_in_electrodes_table = ["0", "1", "2", "3", "4", "5"]
        actual_channel_names_in_electrodes_table = list(self.nwbfile.electrodes["channel_name"].data)
        self.assertListEqual(actual_channel_names_in_electrodes_table, expected_channel_names_in_electrodes_table)

    def test_string_channel_names(self):
        """Ensure channel names merge correctly after appending when channel names are strings."""
        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)
        _add_electrodes_to_nwbfile(recording=self.recording_2, nwbfile=self.nwbfile)

        expected_channel_names_in_electrodes_table = ["a", "b", "c", "d", "e", "f"]
        actual_channel_names_in_electrodes_table = list(self.nwbfile.electrodes["channel_name"].data)
        self.assertListEqual(actual_channel_names_in_electrodes_table, expected_channel_names_in_electrodes_table)

    def test_non_overwriting_channel_names_property(self):
        "_add_electrodes_to_nwbfile function should not overwrite the recording object channel name property"
        channel_names = ["name a", "name b", "name c", "name d"]
        self.recording_1.set_property(key="channel_name", values=channel_names)
        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)

        expected_channel_names_in_electrodes_table = channel_names
        channel_names_in_electrodes_table = list(self.nwbfile.electrodes["channel_name"].data)
        self.assertListEqual(channel_names_in_electrodes_table, expected_channel_names_in_electrodes_table)

    def test_channel_group_names_table(self):
        "_add_electrodes_to_nwbfile function should add new rows if same channel names, but different group_names"
        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)
        original_groups = self.recording_1.get_channel_groups()
        self.recording_1.set_channel_groups(["1"] * len(self.recording_1.channel_ids))
        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)
        # reset channel_groups
        self.recording_1.set_channel_groups(original_groups)
        assert len(self.nwbfile.electrodes) == 2 * len(self.recording_1.channel_ids)
        expected_channel_names_in_electrodes_table = list(self.recording_1.channel_ids) + list(
            self.recording_1.channel_ids
        )
        channel_names_in_electrodes_table = list(self.nwbfile.electrodes["channel_name"].data)
        self.assertListEqual(channel_names_in_electrodes_table, expected_channel_names_in_electrodes_table)
        group_names_in_electrodes_table = list(self.nwbfile.electrodes["group_name"].data)
        self.assertEqual(len(np.unique(group_names_in_electrodes_table)), 2)

    def test_common_property_extension(self):
        """Add a property for a first recording that is then extended by a second recording."""
        self.recording_1.set_property(key="common_property", values=["value_1"] * self.num_channels)
        self.recording_2.set_property(key="common_property", values=["value_1", "value_1", "value_2", "value_2"])

        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)
        _add_electrodes_to_nwbfile(recording=self.recording_2, nwbfile=self.nwbfile)

        actual_properties_in_electrodes_table = list(self.nwbfile.electrodes["common_property"].data)
        expected_properties_in_electrodes_table = ["value_1", "value_1", "value_1", "value_1", "value_2", "value_2"]
        self.assertListEqual(actual_properties_in_electrodes_table, expected_properties_in_electrodes_table)

    def test_add_electrodes_addition_to_nwbfile(self):
        """
        Keep the old logic of not allowing integer channel_ids to match electrodes.table.ids
        """
        self.nwbfile.add_electrode_column("channel_name", description="channel_name")

        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=0, channel_name="0")
        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=1, channel_name="1")
        # The self.base_recording channel_ids are [0, 1, 2, 3], so only '3' and '4' should be added
        _add_electrodes_to_nwbfile(recording=self.base_recording, nwbfile=self.nwbfile)
        self.assertEqual(len(self.nwbfile.electrodes), len(self.base_recording.channel_ids))

    def test_new_property_addition(self):
        """Add a property only available in a second recording."""
        self.recording_2.set_property(key="added_property", values=["added_value"] * self.num_channels)

        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)
        _add_electrodes_to_nwbfile(recording=self.recording_2, nwbfile=self.nwbfile)

        actual_properties_in_electrodes_table = list(self.nwbfile.electrodes["added_property"].data)
        expected_properties_in_electrodes_table = ["", "", "added_value", "added_value", "added_value", "added_value"]
        self.assertListEqual(actual_properties_in_electrodes_table, expected_properties_in_electrodes_table)

    def test_manual_row_adition_before_add_electrodes_function_to_nwbfile(self):
        """Add some rows to the electrode tables before using the _add_electrodes_to_nwbfile function"""
        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=123)
        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=124)

        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)

        expected_ids = [123, 124, 2, 3, 4, 5]
        expected_names = ["123", "124", "a", "b", "c", "d"]
        self.assertListEqual(list(self.nwbfile.electrodes.id.data), expected_ids)
        self.assertListEqual(list(self.nwbfile.electrodes["channel_name"].data), expected_names)

    def test_manual_row_adition_after_add_electrodes_function_to_nwbfile(self):
        """Add some rows to the electrode table after using the _add_electrodes_to_nwbfile function"""
        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)

        # Since we're not using a probe, rel_x and rel_y columns won't exist
        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=123, channel_name="123")
        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=124, channel_name="124")
        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=None, channel_name="6")  # automatic ID set

        expected_ids = [0, 1, 2, 3, 123, 124, 6]
        expected_names = ["a", "b", "c", "d", "123", "124", "6"]
        self.assertListEqual(list(self.nwbfile.electrodes.id.data), expected_ids)
        self.assertListEqual(list(self.nwbfile.electrodes["channel_name"].data), expected_names)

    def test_manual_row_adition_before_add_electrodes_function_optional_columns_to_nwbfile(self):
        """Add some rows including optional columns to the electrode tables before using the _add_electrodes_to_nwbfile function."""
        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=123, x=0.0, y=1.0, z=2.0)
        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=124, x=1.0, y=2.0, z=3.0)

        # recording_1 does not have x, y, z positions
        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)

        expected_ids = [123, 124, 2, 3, 4, 5]
        expected_x = [0, 1, np.nan, np.nan, np.nan, np.nan]
        expected_y = [1, 2, np.nan, np.nan, np.nan, np.nan]
        expected_z = [2, 3, np.nan, np.nan, np.nan, np.nan]
        self.assertListEqual(list(self.nwbfile.electrodes.id.data), expected_ids)
        self.assertListEqual(list(self.nwbfile.electrodes["x"].data), expected_x)
        self.assertListEqual(list(self.nwbfile.electrodes["y"].data), expected_y)
        self.assertListEqual(list(self.nwbfile.electrodes["z"].data), expected_z)

    def test_no_new_electrodes_with_custom_property_without_default(self):
        """
        Test that _add_electrodes_to_nwbfile doesn't fail when:
        - Electrode table has a custom property without a sensible default
        - All channels from the recording already exist in the table
        - No null values should be computed since no new rows are added

        This is a regression test for https://github.com/catalystneuro/neuroconv/issues/1629
        """
        # Add channel_name column and an integer property
        # We use an integer property because integers do not have a clear default value,
        # so if we were adding new rows, we would need to specify a null value for this property
        self.nwbfile.add_electrode_column("channel_name", description="channel name")
        self.nwbfile.add_electrode_column("custom_int_property", description="integer property without default")

        # Add all electrodes from recording_1
        for i, channel_id in enumerate(self.recording_1.channel_ids):
            self.nwbfile.add_electrode(
                **self.common_electrode_row_kwargs, id=i, channel_name=channel_id, custom_int_property=i * 10
            )

        # This should not raise an error even though custom_int_property has no clear default
        # because no new rows need to be added
        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)

        # Verify no additional electrodes were added
        self.assertEqual(len(self.nwbfile.electrodes), len(self.recording_1.channel_ids))

    def test_row_matching_by_channel_name_with_existing_property(self):
        """
        Adding new electrodes to an already existing electrode table should match
        properties and information by channel name.
        """
        self.nwbfile.add_electrode_column(name="channel_name", description="a string reference for the channel")
        self.nwbfile.add_electrode_column(name="property", description="existing property")

        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=20, channel_name="c", property="value_c")
        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=21, channel_name="d", property="value_d")
        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=22, channel_name="f", property="value_f")

        property_values = ["value_a", "value_b", "value_c", "value_d"]
        self.recording_1.set_property(key="property", values=property_values)

        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)

        # Remaining ids are filled positionally.
        expected_ids = [20, 21, 22, 3, 4]
        # Properties are matched by channel name.
        expected_names = ["c", "d", "f", "a", "b"]
        expected_property_values = ["value_c", "value_d", "value_f", "value_a", "value_b"]

        self.assertListEqual(list(self.nwbfile.electrodes.id.data), expected_ids)
        self.assertListEqual(list(self.nwbfile.electrodes["channel_name"].data), expected_names)
        self.assertListEqual(list(self.nwbfile.electrodes["property"].data), expected_property_values)

    def test_adding_new_property_with_identifical_channels_but_different_groups(self):

        recording1 = generate_recording(num_channels=3)
        recording1 = recording1.rename_channels(new_channel_ids=["a", "b", "c"])
        recording1.set_property(key="group_name", values=["group1"] * 3)
        recording2 = generate_recording(num_channels=3)
        recording2 = recording2.rename_channels(new_channel_ids=["a", "b", "c"])
        recording2.set_property(key="group_name", values=["group2"] * 3)

        recording2.set_property(key="added_property", values=["value"] * 3)

        _add_electrodes_to_nwbfile(recording=recording1, nwbfile=self.nwbfile)
        _add_electrodes_to_nwbfile(recording=recording2, nwbfile=self.nwbfile)

        expected_property = ["", "", "", "value", "value", "value"]
        property = self.nwbfile.electrodes["added_property"].data

        assert np.array_equal(property, expected_property)

    def test_row_matching_by_channel_name_with_new_property(self):
        """
        Adding new electrodes to an already existing electrode table should match
        properties and information by channel name.
        """
        self.nwbfile.add_electrode_column(name="channel_name", description="a string reference for the channel")

        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=20, channel_name="c")
        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=21, channel_name="d")
        self.nwbfile.add_electrode(**self.common_electrode_row_kwargs, id=22, channel_name="f")

        property_values = ["value_a", "value_b", "value_c", "value_d"]
        self.recording_1.set_property(key="property", values=property_values)

        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)

        # Remaining ids are filled positionally.
        expected_ids = [20, 21, 22, 3, 4]
        # Properties are matched by channel name.
        expected_names = ["c", "d", "f", "a", "b"]
        expected_property_values = ["value_c", "value_d", "", "value_a", "value_b"]

        self.assertListEqual(list(self.nwbfile.electrodes.id.data), expected_ids)
        self.assertListEqual(list(self.nwbfile.electrodes["channel_name"].data), expected_names)
        self.assertListEqual(list(self.nwbfile.electrodes["property"].data), expected_property_values)

    def test_adding_ragged_array_properties(self):

        ragged_array_values1 = [[1, 2], [3, 4], [5, 6], [7, 8]]
        self.recording_1.set_property(key="ragged_property", values=ragged_array_values1)
        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)

        written_values = self.nwbfile.electrodes.to_dataframe()["ragged_property"].to_list()
        np.testing.assert_array_equal(written_values, ragged_array_values1)

        # Add a new recording that contains more properties for the ragged array
        ragged_array_values2 = [[5, 6], [7, 8], [9, 10], [11, 12]]
        self.recording_2.set_property(key="ragged_property", values=ragged_array_values2)
        second_ragged_array_values = [["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"], ["j", "k", "l"]]
        self.recording_2.set_property(key="ragged_property2", values=second_ragged_array_values)

        _add_electrodes_to_nwbfile(recording=self.recording_2, nwbfile=self.nwbfile)

        written_values = self.nwbfile.electrodes.to_dataframe()["ragged_property"].to_list()
        expected_values = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]]
        np.testing.assert_array_equal(written_values, expected_values)

        written_values = self.nwbfile.electrodes.to_dataframe()["ragged_property2"].to_list()
        values_appended_to_table = [[], []]
        expected_values = values_appended_to_table + second_ragged_array_values

        # We need a for loop because this is a non-homogenous ragged array
        for i, value in enumerate(written_values):
            np.testing.assert_array_equal(value, expected_values[i])

    def test_adding_doubled_ragged_arrays(self):

        # Simple test for a double ragged array
        doubled_nested_array1 = [
            [[1, 2], [3, 4]],
            [[5, 6], [7, 8]],
            [[9, 10], [11, 12]],
            [[13, 14], [15, 16]],
        ]
        self.recording_1.set_property(key="double_ragged_property", values=doubled_nested_array1)

        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)
        written_values = self.nwbfile.electrodes.to_dataframe()["double_ragged_property"].to_list()
        np.testing.assert_array_equal(written_values, doubled_nested_array1)

        # Add a new recording that contains a continuation of the previous double ragged array
        # There is overlapping in the channel names
        doubled_nested_array2 = [
            [[9, 10], [11, 12]],
            [[13, 14], [15, 16]],
            [[17, 18], [19, 20]],
            [[21, 22], [23, 24]],
        ]
        self.recording_2.set_property(key="double_ragged_property", values=doubled_nested_array2)
        _add_electrodes_to_nwbfile(recording=self.recording_2, nwbfile=self.nwbfile)

        written_values = self.nwbfile.electrodes.to_dataframe()["double_ragged_property"].to_list()

        # Note this adds a combination of both arrays
        expected_values = [
            [[1, 2], [3, 4]],
            [[5, 6], [7, 8]],
            [[9, 10], [11, 12]],
            [[13, 14], [15, 16]],
            [[17, 18], [19, 20]],
            [[21, 22], [23, 24]],
        ]

        np.testing.assert_array_equal(written_values, expected_values)

        second_doubled_nested_array = [
            [["a", "b", "c"], ["d", "e", "f"]],
            [["g", "h", "i"], ["j", "k", "l"]],
            [["m", "n", "o"], ["p", "q", "r"]],
            [["s", "t", "u"], ["v", "w", "x"]],
        ]

        # We add another property to recording 2 which is not in recording 1
        self.recording_2.set_property(key="double_ragged_property2", values=second_doubled_nested_array)
        _add_electrodes_to_nwbfile(recording=self.recording_2, nwbfile=self.nwbfile)

        written_values = self.nwbfile.electrodes.to_dataframe()["double_ragged_property2"].to_list()

        values_appended_to_table = [
            [],
            [],
        ]

        expected_values = values_appended_to_table + second_doubled_nested_array
        # We need a for loop because this is a non-homogenous ragged array
        for i, value in enumerate(written_values):
            np.testing.assert_array_equal(value, expected_values[i])

    def test_property_metadata_mismatch(self):
        """
        Adding recordings that do not contain all properties described in
        metadata should not error.
        """
        self.recording_1.set_property(key="common_property", values=["value_1"] * self.num_channels)
        self.recording_2.set_property(key="common_property", values=["value_1", "value_1", "value_2", "value_2"])
        self.recording_1.set_property(key="property_1", values=[f"value_{n+1}" for n in range(self.num_channels)])
        self.recording_2.set_property(key="property_2", values=[f"value_{n+1}" for n in range(self.num_channels)])

        metadata = dict(
            Ecephys=dict(
                Electrodes=[
                    dict(name="common_property", description="no description."),
                    dict(name="property_1", description="no description."),
                    dict(name="property_2", description="no description."),
                ]
            )
        )

        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile, metadata=metadata)
        _add_electrodes_to_nwbfile(recording=self.recording_2, nwbfile=self.nwbfile, metadata=metadata)

        actual_common_property_values = list(self.nwbfile.electrodes["common_property"].data)
        expected_common_property_values = ["value_1", "value_1", "value_1", "value_1", "value_2", "value_2"]
        self.assertListEqual(actual_common_property_values, expected_common_property_values)

        actual_property_1_values = list(self.nwbfile.electrodes["property_1"].data)
        expected_property_1_values = ["value_1", "value_2", "value_3", "value_4", "", ""]
        self.assertListEqual(actual_property_1_values, expected_property_1_values)

        actual_property_2_values = list(self.nwbfile.electrodes["property_2"].data)
        expected_property_2_values = ["", "", "value_1", "value_2", "value_3", "value_4"]
        self.assertListEqual(actual_property_2_values, expected_property_2_values)

    def test_missing_int_values(self):

        recording1 = generate_recording(num_channels=2, durations=[1.0])
        recording1 = recording1.rename_channels(new_channel_ids=["a", "b"])
        recording1.set_property(key="complete_int_property", values=[1, 2])
        _add_electrodes_to_nwbfile(recording=recording1, nwbfile=self.nwbfile)

        expected_property = np.asarray([1, 2])
        extracted_property = self.nwbfile.electrodes["complete_int_property"].data
        assert np.array_equal(extracted_property, expected_property)

        recording2 = generate_recording(num_channels=2, durations=[1.0])
        recording2 = recording2.rename_channels(new_channel_ids=["c", "d"])

        recording2.set_property(key="incomplete_int_property", values=[10, 11])
        with self.assertRaises(ValueError):
            _add_electrodes_to_nwbfile(recording=recording2, nwbfile=self.nwbfile)

        null_values_for_properties = {"complete_int_property": -1, "incomplete_int_property": -3}
        _add_electrodes_to_nwbfile(
            recording=recording2, nwbfile=self.nwbfile, null_values_for_properties=null_values_for_properties
        )

        expected_complete_property = np.asarray([1, 2, -1, -1])
        expected_incomplete_property = np.asarray([-3, -3, 10, 11])

        extracted_complete_property = self.nwbfile.electrodes["complete_int_property"].data
        extracted_incomplete_property = self.nwbfile.electrodes["incomplete_int_property"].data

        assert np.array_equal(extracted_complete_property, expected_complete_property)
        assert np.array_equal(extracted_incomplete_property, expected_incomplete_property)

    def test_missing_ragged_values(self):
        """Channels added without a ragged property get an empty row for it.

        Reading a sample value to work out a null does not work for a ragged column, whose rows
        have no shape in common, so the empty row is used directly.
        """
        recording1 = generate_recording(num_channels=2, durations=[1.0])
        recording1 = recording1.rename_channels(new_channel_ids=["a", "b"])
        recording1.set_property(key="ragged_property", values=np.ones(shape=(2, 3)))
        _add_electrodes_to_nwbfile(recording=recording1, nwbfile=self.nwbfile)

        recording2 = generate_recording(num_channels=2, durations=[1.0])
        recording2 = recording2.rename_channels(new_channel_ids=["c", "d"])
        _add_electrodes_to_nwbfile(recording=recording2, nwbfile=self.nwbfile)

        ragged_property = self.nwbfile.electrodes["ragged_property"]
        assert list(ragged_property[0]) == [1.0, 1.0, 1.0]
        assert list(ragged_property[2]) == []
        assert list(ragged_property[3]) == []

    def test_missing_bool_values(self):
        recording1 = generate_recording(num_channels=2)
        recording1 = recording1.rename_channels(new_channel_ids=["a", "b"])
        recording1.set_property(key="complete_bool_property", values=[True, False])
        _add_electrodes_to_nwbfile(recording=recording1, nwbfile=self.nwbfile)

        expected_property = np.asarray([True, False])
        extracted_property = self.nwbfile.electrodes["complete_bool_property"].data.astype(bool)
        assert np.array_equal(extracted_property, expected_property)

        recording2 = generate_recording(num_channels=2)
        recording2 = recording2.rename_channels(new_channel_ids=["c", "d"])

        recording2.set_property(key="incomplete_bool_property", values=[True, False])
        with self.assertRaises(ValueError):
            _add_electrodes_to_nwbfile(recording=recording2, nwbfile=self.nwbfile)

        null_values_for_properties = {"complete_bool_property": False, "incomplete_bool_property": False}
        _add_electrodes_to_nwbfile(
            recording=recording2, nwbfile=self.nwbfile, null_values_for_properties=null_values_for_properties
        )

        expected_complete_property = np.asarray([True, False, False, False])
        expected_incomplete_property = np.asarray([False, False, True, False])

        extracted_complete_property = self.nwbfile.electrodes["complete_bool_property"].data.astype(bool)
        extracted_incomplete_property = self.nwbfile.electrodes["incomplete_bool_property"].data.astype(bool)

        assert np.array_equal(extracted_complete_property, expected_complete_property)
        assert np.array_equal(extracted_incomplete_property, expected_incomplete_property)

    def test_electrode_name_column_added_with_probe(self):
        """Test that electrode_name column is written when probe is attached."""
        from probeinterface import Probe

        # Create recording with probe
        recording = generate_recording(num_channels=4)
        probe = Probe(ndim=2, si_units="um")
        positions = [[0, i * 25] for i in range(4)]
        probe.set_contacts(positions=positions, shapes="circle", shape_params={"radius": 5})
        probe.set_device_channel_indices([0, 1, 2, 3])
        contact_ids = ["e0", "e1", "e2", "e3"]
        probe.set_contact_ids(contact_ids)

        recording.set_probe(probe, group_mode="by_probe")

        # Add electrodes to nwbfile
        _add_electrodes_to_nwbfile(recording=recording, nwbfile=self.nwbfile)

        # Verify electrode_name column exists
        assert "electrode_name" in self.nwbfile.electrodes.colnames
        actual_electrode_names = list(self.nwbfile.electrodes["electrode_name"][:])
        self.assertListEqual(actual_electrode_names, contact_ids)

    def test_electrode_table_with_probe_and_multiple_recordings(self):
        """
        Test electrode table behavior with probes across multiple scenarios.

        The electrode table uses (group_name, electrode_name, channel_name) as the unique
        identifier. This allows storing channel-specific metadata while the electrode_name
        column indicates which physical electrode each channel records from.

        This test verifies:
        1. Same everything (group, electrode, channel) → deduplicated (same row reused)
        2. Same electrode, different channel → new row (for channel-specific properties)
        3. Different group, same electrode_name → new row (different physical location)
        """
        from probeinterface import Probe

        # Create a probe with 3 electrodes
        probe = Probe(ndim=2, si_units="um")
        positions = [[0, i * 25] for i in range(3)]
        probe.set_contacts(positions=positions, shapes="circle", shape_params={"radius": 5})
        probe.set_device_channel_indices([0, 1, 2])
        probe.set_contact_ids(["e0", "e1", "e2"])

        # Scenario 1: Add first recording with channel names ch0, ch1, ch2
        recording1 = generate_recording(num_channels=3)
        recording1 = recording1.rename_channels(new_channel_ids=["ch0", "ch1", "ch2"])
        recording1.set_probe(probe, group_mode="by_probe")

        _add_electrodes_to_nwbfile(recording=recording1, nwbfile=self.nwbfile)

        # Should have 3 rows
        assert len(self.nwbfile.electrodes) == 3
        electrode_names = list(self.nwbfile.electrodes["electrode_name"][:])
        channel_names = list(self.nwbfile.electrodes["channel_name"][:])
        group_names = list(self.nwbfile.electrodes["group_name"][:])
        self.assertListEqual(electrode_names, ["e0", "e1", "e2"])
        self.assertListEqual(channel_names, ["ch0", "ch1", "ch2"])
        self.assertListEqual(group_names, ["0", "0", "0"])

        # Scenario 2: Add same recording again (same group, electrode, channel)
        # This should deduplicate - no new rows added
        _add_electrodes_to_nwbfile(recording=recording1, nwbfile=self.nwbfile)

        assert len(self.nwbfile.electrodes) == 3  # Still 3 rows (deduplicated)

        # Scenario 3: Same electrodes, but DIFFERENT channel names (e.g., AP vs LF bands)
        # This creates new rows to store channel-specific properties
        recording2 = generate_recording(num_channels=3)
        recording2 = recording2.rename_channels(new_channel_ids=["AP0", "AP1", "AP2"])
        recording2.set_probe(probe, group_mode="by_probe")

        _add_electrodes_to_nwbfile(recording=recording2, nwbfile=self.nwbfile)

        # Now should have 6 rows: 3 original + 3 new (different channel names)
        assert len(self.nwbfile.electrodes) == 6
        electrode_names = list(self.nwbfile.electrodes["electrode_name"][:])
        channel_names = list(self.nwbfile.electrodes["channel_name"][:])
        # electrode_name shows which channels share physical electrodes
        self.assertListEqual(electrode_names, ["e0", "e1", "e2", "e0", "e1", "e2"])
        self.assertListEqual(channel_names, ["ch0", "ch1", "ch2", "AP0", "AP1", "AP2"])

        # Scenario 4: Different group (different physical probe), same electrode_name
        # This creates new rows because it's a different physical location
        probe2 = Probe(ndim=2, si_units="um")
        positions2 = [[100, i * 25] for i in range(2)]  # Different location
        probe2.set_contacts(positions=positions2, shapes="circle", shape_params={"radius": 5})
        probe2.set_device_channel_indices([0, 1])
        probe2.set_contact_ids(["e0", "e1"])  # Same names but different probe!

        recording3 = generate_recording(num_channels=2)
        recording3 = recording3.rename_channels(new_channel_ids=["probe2_ch0", "probe2_ch1"])
        recording3.set_probe(probe2, group_mode="by_probe")
        # Manually set different group name to represent a second probe
        recording3.set_property(key="group_name", values=["ProbeB", "ProbeB"])

        _add_electrodes_to_nwbfile(recording=recording3, nwbfile=self.nwbfile)

        # Now should have 8 rows: 6 previous + 2 new (different group)
        assert len(self.nwbfile.electrodes) == 8
        electrode_names = list(self.nwbfile.electrodes["electrode_name"][:])
        channel_names = list(self.nwbfile.electrodes["channel_name"][:])
        group_names = list(self.nwbfile.electrodes["group_name"][:])
        # Last 2 rows have same electrode_name but different group_name
        self.assertListEqual(electrode_names[-2:], ["e0", "e1"])
        self.assertListEqual(channel_names[-2:], ["probe2_ch0", "probe2_ch1"])
        self.assertListEqual(group_names[-2:], ["ProbeB", "ProbeB"])  # Different group

    def test_differing_value_on_reused_row_raises(self):
        """A reused row keeps its written values, so a recording supplying another value for it raises."""
        self.recording_1.set_property(key="quality", values=["good", "good", "good", "good"])
        self.recording_2.set_property(key="quality", values=["bad", "good", "good", "good"])
        _add_electrodes_to_nwbfile(recording=self.recording_1, nwbfile=self.nwbfile)

        expected_message = (
            "Electrode with group_name='0' and channel_name='c' is already in the electrodes table with "
            "quality='good', and this recording supplies quality='bad'. When an electrode is already in the table, "
            "a write adds no new row for it and leaves the values in its existing row unchanged. To resolve this, "
            "either:\n"
            "- Keep quality='good' by removing the 'quality' property from this recording before writing it.\n"
            "- Write quality='bad' by rebuilding the file, giving the recording that is written first the same "
            "'quality' values."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            _add_electrodes_to_nwbfile(recording=self.recording_2, nwbfile=self.nwbfile)

        expected_channel_names = ["a", "b", "c", "d"]
        assert list(self.nwbfile.electrodes["channel_name"].data) == expected_channel_names


class TestAddTimeSeries:
    def test_default_values(self):
        """Test that default values are correctly set."""
        # Create a recording object for testing
        num_channels = 3
        sampling_frequency = 1.0
        durations = [3.0]  # 3 samples in the recorder
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        recording.set_property("physical_unit", values=["uV"] * num_channels)
        recording.set_property("gain_to_physical_unit", values=[1.0] * num_channels)
        recording.set_property("offset_to_physical_unit", values=[0.0] * num_channels)

        # Create a fresh NWBFile for testing
        nwbfile = mock_NWBFile()

        add_recording_as_time_series_to_nwbfile(recording=recording, nwbfile=nwbfile, iterator_type=None)

        acquisition_module = nwbfile.acquisition
        assert "TimeSeries" in acquisition_module
        time_series = acquisition_module["TimeSeries"]

        extracted_data = time_series.data[:]
        expected_data = recording.get_traces(segment_index=0)
        np.testing.assert_array_almost_equal(expected_data, extracted_data)

    def test_shifted_recording_uses_starting_time(self):
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_property("physical_unit", values=["uV"] * 3)
        recording.set_property("gain_to_physical_unit", values=[1.0] * 3)
        recording.set_property("offset_to_physical_unit", values=[0.0] * 3)
        recording.shift_times(2.0)

        nwbfile = mock_NWBFile()

        add_recording_as_time_series_to_nwbfile(recording=recording, nwbfile=nwbfile, iterator_type=None)

        time_series = nwbfile.acquisition["TimeSeries"]
        assert time_series.starting_time == 2.0
        assert time_series.rate == 1.0

    def test_metadata_key(self):
        """Test that metadata_key is used to look up metadata."""
        # Create a recording object for testing
        num_channels = 3
        sampling_frequency = 1.0
        durations = [3.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        recording.set_property("physical_unit", values=["uV"] * num_channels)
        recording.set_property("gain_to_physical_unit", values=[1.0] * num_channels)
        recording.set_property("offset_to_physical_unit", values=[0.0] * num_channels)

        # Create a fresh NWBFile for testing
        nwbfile = mock_NWBFile()

        metadata = {
            "TimeSeries": {
                "CustomTimeSeries": {
                    "name": "CustomTimeSeries",
                    "description": "Custom description",
                    "unit": "custom_unit",
                }
            }
        }

        add_recording_as_time_series_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="CustomTimeSeries",
            iterator_type=None,
        )

        assert "CustomTimeSeries" in nwbfile.acquisition
        time_series = nwbfile.acquisition["CustomTimeSeries"]
        assert time_series.unit == "custom_unit"
        assert time_series.description == "Custom description"

    def test_custom_metadata_with_metadata_key(self):
        """Test that custom metadata is applied when metadata_key is provided."""
        # Create a recording object for testing
        num_channels = 3
        sampling_frequency = 1.0
        durations = [3.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        recording.set_property("physical_unit", values=["uV"] * num_channels)
        recording.set_property("gain_to_physical_unit", values=[1.0] * num_channels)
        recording.set_property("offset_to_physical_unit", values=[0.0] * num_channels)

        # Create a fresh NWBFile for testing
        nwbfile = mock_NWBFile()

        # Create metadata with a custom time series entry
        metadata = {
            "TimeSeries": {
                "MyCustomSeries": {
                    "name": "MyCustomSeries",
                    "description": "Very custom description",
                    "unit": "custom_unit",
                    "comments": "This is a custom time series",
                }
            }
        }

        add_recording_as_time_series_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="MyCustomSeries",
            iterator_type=None,
        )

        # Verify the custom time series was created with the correct metadata
        assert "MyCustomSeries" in nwbfile.acquisition
        time_series = nwbfile.acquisition["MyCustomSeries"]
        assert time_series.name == "MyCustomSeries"
        assert time_series.description == "Very custom description"
        assert time_series.unit == "custom_unit"
        assert time_series.comments == "This is a custom time series"

    def test_homogeneous_units_with_scaling(self):
        """Test when recording has homogeneous units and scaling factors."""
        # Create a recording object for testing
        num_channels = 3
        sampling_frequency = 1.0
        durations = [3.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        # Set properties with homogeneous units and scaling factors
        units = ["mV"] * num_channels
        gains = [2.0] * num_channels
        offsets = [0.5] * num_channels

        recording.set_property("physical_unit", units)
        recording.set_property("gain_to_physical_unit", gains)
        recording.set_property("offset_to_physical_unit", offsets)

        # Create a fresh NWBFile for testing
        nwbfile = mock_NWBFile()

        add_recording_as_time_series_to_nwbfile(recording=recording, nwbfile=nwbfile, iterator_type=None)

        # Verify the time series has the correct unit and conversion
        time_series = nwbfile.acquisition["TimeSeries"]
        assert time_series.unit == "mV"
        assert time_series.conversion == 2.0

    def test_heterogeneous_units_raises(self):
        """A TimeSeries states one unit for all of its channels, so channels that disagree cannot be written."""
        # Create a recording object for testing
        num_channels = 3
        sampling_frequency = 1.0
        durations = [3.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        # Set properties with heterogeneous units
        units = ["mV", "V", "uV"]
        gains = [2.0] * num_channels
        offsets = [0.5] * num_channels

        recording.set_property("physical_unit", units)
        recording.set_property("gain_to_physical_unit", gains)
        recording.set_property("offset_to_physical_unit", offsets)

        # Create a fresh NWBFile for testing
        nwbfile = mock_NWBFile()

        with pytest.raises(ValueError, match="state different units"):
            add_recording_as_time_series_to_nwbfile(recording=recording, nwbfile=nwbfile, iterator_type=None)

        assert "TimeSeries" not in nwbfile.acquisition

    def test_missing_scaling_factors_warning(self):
        """Test warning when recording is missing scaling factors."""
        # Create a recording object for testing
        num_channels = 3
        sampling_frequency = 1.0
        durations = [3.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        # Set only units but no scaling factors
        units = ["mV"] * num_channels
        recording.set_property("physical_unit", units)

        # Create a fresh NWBFile for testing
        nwbfile = mock_NWBFile()

        with pytest.warns(UserWarning, match="lacking scaling factors"):
            add_recording_as_time_series_to_nwbfile(recording=recording, nwbfile=nwbfile, iterator_type=None)

        # Verify the time series has the default unit
        time_series = nwbfile.acquisition["TimeSeries"]
        assert time_series.unit == "n.a."

    def test_metadata_priority(self):
        """Test that metadata takes priority over recording properties."""
        # Create a recording object for testing
        num_channels = 3
        sampling_frequency = 1.0
        durations = [3.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )
        values = ["recording_unit"] * num_channels
        recording.set_property("physical_unit", values=values)

        # Create a fresh NWBFile for testing
        nwbfile = mock_NWBFile()

        metadata = {
            "TimeSeries": {
                "TimeSeriesRaw": {"name": "TimeSeriesRaw", "description": "Custom description", "unit": "metadata_unit"}
            }
        }

        add_recording_as_time_series_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="TimeSeriesRaw",
        )

        time_series = nwbfile.acquisition["TimeSeriesRaw"]
        assert time_series.unit == "metadata_unit"
        assert time_series.description == "Custom description"

    def test_metadata_unit_priority(self):
        """Test that metadata unit takes priority over recording properties."""
        # Create a recording object for testing
        num_channels = 3
        sampling_frequency = 1.0
        durations = [3.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        # Set properties with homogeneous units and scaling factors
        units = ["mV"] * num_channels
        gains = [2.0] * num_channels
        offsets = [0.5] * num_channels

        recording.set_property("physical_unit", units)
        recording.set_property("gain_to_physical_unit", gains)
        recording.set_property("offset_to_physical_unit", offsets)

        # Create metadata with a different unit
        metadata = {"TimeSeries": {"my_time_series": {"unit": "custom_unit"}}}

        # Create a fresh NWBFile for testing
        nwbfile = mock_NWBFile()

        add_recording_as_time_series_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="my_time_series",
            iterator_type=None,
        )

        # Verify the time series has the unit from metadata. The key addressed the entry; the name
        # still comes from the default, which is what keeps the two independent.
        time_series = nwbfile.acquisition["TimeSeries"]
        assert time_series.unit == "custom_unit"

    def test_metadata_conversion_offset_priority(self):
        """Test that metadata unit, conversion, and offset take priority over recording properties."""
        # Create a recording object for testing
        num_channels = 3
        sampling_frequency = 1.0
        durations = [3.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        # Set properties with homogeneous units and scaling factors
        units = ["mV"] * num_channels
        gains = [2.0] * num_channels
        offsets = [0.5] * num_channels

        recording.set_property("physical_unit", units)
        recording.set_property("gain_to_physical_unit", gains)
        recording.set_property("offset_to_physical_unit", offsets)

        # Create metadata with custom unit, conversion, and offset
        metadata = {"TimeSeries": {"my_time_series": {"unit": "custom_unit", "conversion": 3.0, "offset": 1.5}}}

        # Create a fresh NWBFile for testing
        nwbfile = mock_NWBFile()

        add_recording_as_time_series_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="my_time_series",
            iterator_type=None,
        )

        # Verify the time series has the values from metadata
        time_series = nwbfile.acquisition["TimeSeries"]
        assert time_series.unit == "custom_unit"
        assert time_series.conversion == 3.0
        assert time_series.offset == 1.5

    def test_segment_entry_overrides_only_its_segment(self):
        recording = generate_recording(sampling_frequency=1.0, num_channels=2, durations=[3.0, 3.0, 3.0])
        metadata = {
            "TimeSeries": {
                "analog": {"name": "Analog", "description": "Shared description.", "unit": "V"},
                "analog_1": {"name": "SecondSegment"},
            }
        }
        nwbfile = mock_NWBFile()

        add_recording_as_time_series_to_nwbfile(
            recording=recording, nwbfile=nwbfile, metadata=metadata, metadata_key="analog", iterator_type=None
        )

        assert set(nwbfile.acquisition) == {"AnalogSegment0", "SecondSegment", "AnalogSegment2"}
        assert {series.description for series in nwbfile.acquisition.values()} == {"Shared description."}

    def test_multiple_segments_without_a_name(self):
        recording = generate_recording(sampling_frequency=1.0, num_channels=2, durations=[3.0, 3.0])
        recording.set_property("physical_unit", values=["uV"] * 2)
        recording.set_property("gain_to_physical_unit", values=[1.0] * 2)
        recording.set_property("offset_to_physical_unit", values=[0.0] * 2)
        nwbfile = mock_NWBFile()

        add_recording_as_time_series_to_nwbfile(recording=recording, nwbfile=nwbfile, iterator_type=None)

        assert set(nwbfile.acquisition) == {"TimeSeriesSegment0", "TimeSeriesSegment1"}

    def test_timing_in_the_entry_is_deprecated(self):
        recording = generate_recording(sampling_frequency=1.0, num_channels=2, durations=[3.0])
        metadata = {"TimeSeries": {"analog": {"name": "Analog", "unit": "V", "starting_time": 5.0}}}
        nwbfile = mock_NWBFile()

        expected_warning = re.escape(
            "metadata['TimeSeries']['analog'] sets ['starting_time'], which the writer computes from the recording."
        )
        with pytest.warns(FutureWarning, match=expected_warning):
            add_recording_as_time_series_to_nwbfile(
                recording=recording, nwbfile=nwbfile, metadata=metadata, metadata_key="analog", iterator_type=None
            )


class TestAddTimeSeriesMetadataKeyResolution:
    """``metadata_key`` addresses an entry, so it is required exactly when there is one to address."""

    @staticmethod
    def _recording():
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_property("physical_unit", values=["uV"] * 3)
        recording.set_property("gain_to_physical_unit", values=[1.0] * 3)
        recording.set_property("offset_to_physical_unit", values=[0.0] * 3)
        return recording

    def test_no_metadata_needs_no_key(self):
        """The bare call stays legal: nothing is addressed, so the series is built from the recording."""
        nwbfile = mock_NWBFile()

        add_recording_as_time_series_to_nwbfile(recording=self._recording(), nwbfile=nwbfile, iterator_type=None)

        assert "TimeSeries" in nwbfile.acquisition

    def test_metadata_without_a_time_series_block_needs_no_key(self):
        """A converter passes the whole metadata dict; only a TimeSeries block makes a key meaningful."""
        nwbfile = mock_NWBFile()
        metadata = {"NWBFile": {"session_description": "no TimeSeries block here"}}

        add_recording_as_time_series_to_nwbfile(
            recording=self._recording(), nwbfile=nwbfile, metadata=metadata, iterator_type=None
        )

        assert "TimeSeries" in nwbfile.acquisition

    def test_deep_dict_without_a_time_series_block_does_not_raise(self):
        """``get_metadata`` returns a DeepDict, whose ``[]`` would vivify the block the guard tests for."""
        nwbfile = mock_NWBFile()
        metadata = DeepDict()
        metadata["NWBFile"]["session_description"] = "no TimeSeries block here"

        add_recording_as_time_series_to_nwbfile(
            recording=self._recording(), nwbfile=nwbfile, metadata=metadata, iterator_type=None
        )

        assert "TimeSeries" in nwbfile.acquisition

    def test_time_series_block_without_a_key_raises(self):
        nwbfile = mock_NWBFile()
        metadata = {"TimeSeries": {"my_time_series": {"unit": "custom_unit"}}}

        with pytest.raises(ValueError, match="no `metadata_key` was provided"):
            add_recording_as_time_series_to_nwbfile(
                recording=self._recording(), nwbfile=nwbfile, metadata=metadata, iterator_type=None
            )

    def test_key_absent_from_the_block_raises(self):
        """A stale key must fail loudly rather than write defaults over the caller's edits."""
        nwbfile = mock_NWBFile()
        metadata = {"TimeSeries": {"my_time_series": {"unit": "custom_unit"}}}

        expected = (
            "metadata_key 'stale_key' was not found in metadata['TimeSeries']. Available keys are:\n"
            "['my_time_series']"
        )
        with pytest.raises(ValueError, match=re.escape(expected)):
            add_recording_as_time_series_to_nwbfile(
                recording=self._recording(),
                nwbfile=nwbfile,
                metadata=metadata,
                metadata_key="stale_key",
                iterator_type=None,
            )

    def test_explicit_key_without_a_time_series_block_raises(self):
        metadata = {"NWBFile": {}}
        original = deepcopy(metadata)
        expected = (
            "metadata_key 'my_metadata_key' was not found in metadata['TimeSeries']. metadata has no 'TimeSeries'. "
            "Available keys are:\n['NWBFile']"
        )

        with pytest.raises(ValueError, match=re.escape(expected)):
            add_recording_as_time_series_to_nwbfile(
                recording=self._recording(),
                nwbfile=mock_NWBFile(),
                metadata=metadata,
                metadata_key="my_metadata_key",
                iterator_type=None,
            )

        assert metadata == original


class TestAddSpatialSeries:
    def test_default_values_spatial_series(self):
        """Test that default values are correctly set for SpatialSeries."""
        num_channels = 2  # x, y coordinates
        sampling_frequency = 30.0  # 30 Hz tracking
        durations = [1.0]  # 1 second
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        nwbfile = mock_NWBFile()

        metadata = {"SpatialSeries": {"SpatialSeries": {"reference_frame": "origin at top-left corner"}}}

        add_recording_as_spatial_series_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            iterator_type=None,
        )

        acquisition_module = nwbfile.acquisition
        assert "SpatialSeries" in acquisition_module
        spatial_series = acquisition_module["SpatialSeries"]

        # Verify data
        extracted_data = spatial_series.data[:]
        expected_data = recording.get_traces(segment_index=0)
        np.testing.assert_array_almost_equal(expected_data, extracted_data)

        # Verify attributes
        assert spatial_series.reference_frame == "origin at top-left corner"
        assert spatial_series.unit == "meters"  # Default unit

    def test_custom_metadata(self):
        """Test SpatialSeries with custom metadata."""
        num_channels = 2
        sampling_frequency = 30.0
        durations = [1.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        nwbfile = mock_NWBFile()

        metadata = {
            "SpatialSeries": {
                "SpatialSeries": {
                    "name": "position",
                    "description": "Animal position in 2D arena",
                    "reference_frame": "origin at top-left, x right, y down",
                    "unit": "centimeters",
                }
            }
        }

        add_recording_as_spatial_series_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            iterator_type=None,
        )

        assert "position" in nwbfile.acquisition
        position_series = nwbfile.acquisition["position"]
        assert position_series.description == "Animal position in 2D arena"
        assert position_series.unit == "centimeters"
        assert position_series.reference_frame == "origin at top-left, x right, y down"

    def test_write_to_processing_module(self):
        """Test writing spatial series to processing module instead of acquisition."""
        num_channels = 2
        sampling_frequency = 30.0
        durations = [1.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        nwbfile = mock_NWBFile()

        metadata = {"SpatialSeries": {"SpatialSeries": {"reference_frame": "test reference frame"}}}

        add_recording_as_spatial_series_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            parent_container="processing",
            iterator_type=None,
        )

        # Verify it's in processing module, not acquisition
        assert "SpatialSeries" not in nwbfile.acquisition

        processing_module = nwbfile.processing
        assert "behavior" in processing_module
        behavior_module = processing_module["behavior"]
        assert "SpatialSeries" in behavior_module.data_interfaces

    def test_reference_frame_from_metadata(self):
        """Test that reference_frame can be provided via metadata."""
        num_channels = 2
        sampling_frequency = 30.0
        durations = [1.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        nwbfile = mock_NWBFile()

        metadata = {
            "SpatialSeries": {
                "SpatialSeries": {
                    "reference_frame": "metadata reference frame",
                }
            }
        }

        add_recording_as_spatial_series_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            iterator_type=None,
        )

        spatial_series = nwbfile.acquisition["SpatialSeries"]
        assert spatial_series.reference_frame == "metadata reference frame"

    def test_no_metadata_mutation(self):
        """Test that add_recording_as_spatial_series_to_nwbfile does not mutate the input metadata."""
        num_channels = 2
        sampling_frequency = 30.0
        durations = [1.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        nwbfile = mock_NWBFile()

        # Create metadata with partial fields
        metadata = {
            "SpatialSeries": {
                "SpatialSeries": {
                    "reference_frame": "test frame",
                    "unit": "centimeters",
                }
            }
        }

        # Make a deep copy to compare against later
        from copy import deepcopy

        metadata_before = deepcopy(metadata)

        add_recording_as_spatial_series_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            iterator_type=None,
        )

        # Verify metadata was not mutated - compare entire dict structure
        assert metadata == metadata_before, "Metadata was mutated"

    def test_validates_channel_count(self):
        """Test that SpatialSeries rejects recordings with more than 3 channels."""
        num_channels = 5  # Too many for SpatialSeries
        sampling_frequency = 30.0
        durations = [1.0]
        recording = generate_recording(
            sampling_frequency=sampling_frequency, num_channels=num_channels, durations=durations
        )

        nwbfile = mock_NWBFile()

        metadata = {"SpatialSeries": {"SpatialSeries": {"reference_frame": "test"}}}

        with pytest.raises(ValueError, match="SpatialSeries only supports 1D, 2D, or 3D data"):
            add_recording_as_spatial_series_to_nwbfile(
                recording=recording,
                nwbfile=nwbfile,
                metadata=metadata,
                iterator_type=None,
            )

    def test_segment_entry_overrides_only_its_segment(self):
        recording = generate_recording(sampling_frequency=30.0, num_channels=2, durations=[0.1, 0.1, 0.1])
        metadata = {
            "SpatialSeries": {
                "SpatialSeries": {"name": "Position", "description": "Shared description.", "reference_frame": "test"},
                "SpatialSeries_1": {"name": "SecondSegment"},
            }
        }
        nwbfile = mock_NWBFile()

        add_recording_as_spatial_series_to_nwbfile(
            recording=recording, nwbfile=nwbfile, metadata=metadata, iterator_type=None
        )

        assert set(nwbfile.acquisition) == {"PositionSegment0", "SecondSegment", "PositionSegment2"}
        assert {series.description for series in nwbfile.acquisition.values()} == {"Shared description."}

    def test_multiple_segments_without_a_name(self):
        recording = generate_recording(sampling_frequency=30.0, num_channels=2, durations=[0.1, 0.1])
        nwbfile = mock_NWBFile()

        add_recording_as_spatial_series_to_nwbfile(recording=recording, nwbfile=nwbfile, iterator_type=None)

        assert set(nwbfile.acquisition) == {"SpatialSeriesSegment0", "SpatialSeriesSegment1"}

    def test_timing_in_the_entry_is_deprecated(self):
        recording = generate_recording(sampling_frequency=30.0, num_channels=2, durations=[0.1])
        metadata = {"SpatialSeries": {"SpatialSeries": {"reference_frame": "test", "starting_time": 5.0}}}
        nwbfile = mock_NWBFile()

        expected_warning = re.escape(
            "metadata['SpatialSeries']['SpatialSeries'] sets ['starting_time'], which the writer computes from the "
            "recording."
        )
        with pytest.warns(FutureWarning, match=expected_warning):
            add_recording_as_spatial_series_to_nwbfile(
                recording=recording, nwbfile=nwbfile, metadata=metadata, iterator_type=None
            )


def _probe_naming(**probe_fields):
    """A four-contact probe with whatever identity fields the test needs set on it."""
    from probeinterface import generate_linear_probe

    probe = generate_linear_probe(num_elec=4)
    probe.set_device_channel_indices(np.arange(4))
    for field, value in probe_fields.items():
        setattr(probe, field, value)
    return probe


def _recording_with_probe(**probe_fields):
    recording = generate_recording(num_channels=4, durations=[1.0])
    recording.set_probe(_probe_naming(**probe_fields))
    return recording


def test_two_probes_of_one_model_report_one_model_and_keep_their_own_serials():
    """Two units of one product are two devices and one ``DeviceModel``, which is what rules out keying
    the device on the model number. Every caller keys the model off these fields, so they have to match
    while the device fields do not."""
    first, second = (
        _get_probe_device_metadata(probe=_probe_naming(model_name="NP1000", manufacturer="imec", serial_number=serial))
        for serial in ("18194809281", "22327214192")
    )

    assert first["device_model"] == second["device_model"]
    assert first["device"]["serial_number"] == "18194809281"
    assert second["device"]["serial_number"] == "22327214192"


class TestAddElectrodeGroups:
    def test_group_naming_not_matching_group_number(self):
        recording = generate_recording(num_channels=4)
        recording.set_channel_groups(groups=[0, 1, 2, 3])
        recording.set_property(key="group_name", values=["A", "A", "A", "A"])

        nwbfile = mock_NWBFile()
        # The message names the two properties and the remedy, because the counts on their own do not point
        # at the one that went stale when the channels were re-grouped.
        expected_message = re.escape("1 names ('A') against 4 groups")
        with pytest.raises(ValueError, match=expected_message) as error:
            _add_electrode_groups_to_nwbfile(nwbfile=nwbfile, recording=recording)
        assert "delete the property" in str(error.value)

    def test_inconsistent_group_name_mapping(self):
        recording = generate_recording(num_channels=3)
        # Set up groups where the same group name is used for different group numbers
        recording.set_channel_groups(groups=[0, 1, 0])
        recording.set_property(
            key="group_name", values=["A", "B", "B"]  # Inconsistent: group 0 maps to names "A" and "B"
        )

        nwbfile = mock_NWBFile()
        with pytest.raises(ValueError, match=re.escape("group '0' is named both 'A' and 'B'")):
            _add_electrode_groups_to_nwbfile(nwbfile=nwbfile, recording=recording)

    # A group naming no device falls to the attached probe before it falls to the placeholder. This is
    # what a bare ``add_recording_to_nwbfile`` relies on, so a caller who passes no metadata still gets
    # the identity. The tier only fires when the probe names a model, since a ``DeviceModel`` without a
    # ``model_number`` reconstructs nothing and a ``Device`` carrying neither a model nor a serial number
    # says no more than the placeholder.

    def test_a_probe_naming_a_model_becomes_the_group_device(self):
        recording = _recording_with_probe(model_name="NP1000", manufacturer="imec", serial_number="18194809281")
        nwbfile = mock_NWBFile()

        _add_electrode_groups_to_nwbfile(nwbfile=nwbfile, recording=recording)

        device = nwbfile.devices["Probe18194809281"]
        assert device.serial_number == "18194809281"
        assert device.model is nwbfile.device_models["NP1000"]
        assert device.model.manufacturer == "imec"
        assert device.model.model_number == "NP1000"
        assert all(group.device is device for group in nwbfile.electrode_groups.values())

    @pytest.mark.parametrize(
        "probe_fields, expected_name",
        [
            (dict(name="ProbeA", model_name="NP1110", manufacturer="imec", serial_number="21144110211"), "ProbeA"),
            (dict(model_name="PRB_1_4_0480_1", manufacturer="imec", serial_number="18194809281"), "Probe18194809281"),
            (dict(model_name="NP1000", manufacturer="imec"), "ProbeNP1000"),
        ],
        ids=["reader_label", "serial_number", "model_number"],
    )
    def test_probe_naming_policy(self, probe_fields, expected_name):
        """The device name falls from the reader's own label, to the serial number, to the model number.

        Readability first, subject to uniqueness: devices are reused by name, so two probes sharing one
        would silently become a single device. The first two rungs are unique per physical probe, the
        last is not, and it exists only because the alternative is no name at all."""
        recording = _recording_with_probe(**probe_fields)
        nwbfile = mock_NWBFile()

        _add_electrode_groups_to_nwbfile(nwbfile=nwbfile, recording=recording)

        assert set(nwbfile.devices) == {expected_name}

    def test_user_specified_device_overrides_the_probe(self):
        """A caller who described their own device gets that device, and the probe-derived one is never
        created rather than created and left unreferenced."""
        recording = _recording_with_probe(model_name="NP1000", manufacturer="imec", serial_number="123")
        nwbfile = mock_NWBFile()
        group_name = str(recording.get_channel_groups()[0])
        metadata = {
            "Devices": {"my_device": {"name": "MyLabProbe"}},
            "Ecephys": {"ElectrodeGroups": {"g": {"name": group_name, "device_metadata_key": "my_device"}}},
        }

        _add_electrode_groups_to_nwbfile(nwbfile=nwbfile, recording=recording, metadata=metadata)

        assert set(nwbfile.devices) == {"MyLabProbe"}
        assert len(nwbfile.device_models) == 0


class TestAddUnitsTable(TestCase):
    @classmethod
    def setUpClass(cls):
        """Use common recording objects and values."""
        cls.num_units = 4
        cls.single_segment_sorting = generate_sorting(num_units=cls.num_units, durations=[3])
        cls.multiple_segment_sorting = generate_sorting(num_units=cls.num_units, durations=[3, 4])
        cls.base_sorting = cls.single_segment_sorting
        # Base sorting unit ids are [0, 1, 2, 3]

    def setUp(self):
        """Start with a fresh NWBFile, and remapped sorters each time."""
        self.nwbfile = NWBFile(
            session_description="session_description1", identifier="file_id1", session_start_time=testing_session_time
        )
        unit_ids = self.base_sorting.get_unit_ids()
        # These two sortings share unit names "c" and "d". Tests that write both under one name treat the shared
        # names as the same units.
        self.sorting_1 = self.base_sorting.select_units(unit_ids=unit_ids, renamed_unit_ids=["a", "b", "c", "d"])
        self.sorting_2 = self.base_sorting.select_units(unit_ids=unit_ids, renamed_unit_ids=["c", "d", "e", "f"])

        self.common_unit_row_kwargs = dict(spike_times=[1, 1, 1])

    def test_sorting_name_metadata_overrides_annotation(self):
        self.sorting_1.annotate(sorting_name="source_sorting")
        metadata_key = "selected_sorting"
        metadata = {
            "Ecephys": {
                "Sortings": {
                    "other_sorting": {"sorting_name": "other"},
                    metadata_key: {"sorting_name": "curated"},
                }
            }
        }
        original_metadata = deepcopy(metadata)

        add_sorting_to_nwbfile(
            sorting=self.sorting_1, nwbfile=self.nwbfile, metadata=metadata, metadata_key=metadata_key
        )

        assert list(self.nwbfile.units["sorting_name"][:]) == ["curated"] * self.num_units
        assert metadata == original_metadata
        assert self.sorting_1.get_annotation("sorting_name") == "source_sorting"

    def test_sorting_name_from_annotation(self):
        self.sorting_1.annotate(sorting_name="source_sorting")

        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)

        assert list(self.nwbfile.units["sorting_name"][:]) == ["source_sorting"] * self.num_units

    def test_unnamed_sorting_writes_no_sorting_name_column(self):
        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)

        assert "sorting_name" not in self.nwbfile.units.colnames
        assert "sorting_name" not in self.sorting_1.get_annotation_keys()

    def test_named_sorting_fills_earlier_unnamed_rows(self):
        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)
        self.sorting_2.annotate(sorting_name="curated")
        add_sorting_to_nwbfile(sorting=self.sorting_2, nwbfile=self.nwbfile)

        assert list(self.nwbfile.units["sorting_name"][:]) == [""] * self.num_units + ["curated"] * self.num_units
        assert list(self.nwbfile.units["unit_name"][:]) == ["a", "b", "c", "d", "c", "d", "e", "f"]

    def test_new_property_follows_unit_identity_after_shuffle(self):
        """
        Values of a new property are placed by unit identity (`sorting_name`, `unit_name`), not by the order the
        units arrive in.

        The sorting is written, then written again with a new property and its units shuffled. Every row is reused,
        and each value must land on the row of its own unit, not in the shuffled order.
        """
        self.sorting_1.annotate(sorting_name="curated")
        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)
        self.sorting_1.set_property("spike_count", [10, 20, 30, 40])

        shuffled_sorting = self.sorting_1.select_units(["c", "a", "d", "b"])
        add_sorting_to_nwbfile(sorting=shuffled_sorting, nwbfile=self.nwbfile)

        assert list(self.nwbfile.units["spike_count"][:]) == [10, 20, 30, 40]

    def test_electrodes_disambiguate_rows_and_new_properties(self):
        mock_ElectrodesTable(n_rows=2, nwbfile=self.nwbfile)
        sorting_1 = generate_sorting(num_units=1, durations=[1.0], seed=0)
        sorting_2 = generate_sorting(num_units=1, durations=[1.0], seed=1)
        sorting_1.annotate(sorting_name="curated")
        sorting_2.annotate(sorting_name="curated")
        add_sorting_to_nwbfile(sorting_1, self.nwbfile, unit_electrode_indices=[[0]])
        add_sorting_to_nwbfile(sorting_2, self.nwbfile, unit_electrode_indices=[[1]])

        assert len(self.nwbfile.units) == 2
        sorting_2.set_property("quality", ["good"])
        add_sorting_to_nwbfile(sorting_2, self.nwbfile, unit_electrode_indices=[[1]])

        assert len(self.nwbfile.units) == 2
        assert list(self.nwbfile.units["quality"][:]) == ["", "good"]
        for row in range(2):
            assert list(self.nwbfile.units["electrodes"].get(row, index=True)) == [row]

    def test_unit_electrode_indices_needed_only_for_ambiguous_matches(self):
        """
        Electrodes are a tie-breaker for units that share `sorting_name` and `unit_name`.

        Before `sorting_name` existed, electrodes were the only way the writer could keep apart two units with the
        same `unit_name`: a unit whose electrode indices differed from the stored ones was added as a new row. That
        behavior is kept for backward compatibility. Rows are matched first by `sorting_name` and `unit_name`, and
        when `unit_electrode_indices` is given, electrodes choose among the matching rows. A unit whose electrodes
        differ from those of every matching row is added as a new row.

        When `unit_electrode_indices` is not given, the writer relies on `sorting_name` and `unit_name` alone:

        * If one row matches, it is reused and keeps its electrodes.
        * If several rows match, they were told apart by electrodes in an earlier write, and without electrodes the
          writer can't know which one is meant. It raises and asks for `unit_electrode_indices`, before adding any
          row or column. The previous behavior silently used the first matching row, so a new property could land
          on the wrong unit.
        """
        mock_ElectrodesTable(n_rows=2, nwbfile=self.nwbfile)
        self.sorting_1.annotate(sorting_name="curated")
        unit_a = self.sorting_1.select_units(["a"])
        add_sorting_to_nwbfile(unit_a, self.nwbfile, unit_electrode_indices=[[0]])

        # One match: reused without electrodes
        unit_a.set_property("quality", ["good"])
        add_sorting_to_nwbfile(unit_a, self.nwbfile)
        assert len(self.nwbfile.units) == 1
        assert list(self.nwbfile.units["quality"][:]) == ["good"]
        assert list(self.nwbfile.units["electrodes"].get(0, index=True)) == [0]

        # Two matches: raises before modifying the table
        add_sorting_to_nwbfile(unit_a, self.nwbfile, unit_electrode_indices=[[1]])
        original_columns = self.nwbfile.units.colnames
        incoming_sorting = self.sorting_1.select_units(["b", "a"])
        incoming_sorting.set_property("snr", [1.0, 2.0])
        message = (
            "Multiple rows in units table 'units' match sorting_name='curated' and unit_name='a'. "
            "Supply 'unit_electrode_indices' to identify the unit."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            add_sorting_to_nwbfile(incoming_sorting, self.nwbfile)

        assert len(self.nwbfile.units) == 2
        assert self.nwbfile.units.colnames == original_columns

    def test_units_column_order_is_naturally_sorted(self):
        """The units table had the same set iteration problem as the electrodes table.

        See https://github.com/catalystneuro/neuroconv/issues/792
        """
        # Deliberately unsorted, and numbered so a plain `sorted` would place `snr_10` before `snr_2`
        for property_name in ["snr_10", "snr_2", "quality", "amplitude_cutoff"]:
            self.sorting_1.set_property(property_name, np.arange(self.num_units))

        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)

        expected_unit_column_names = [
            "unit_name",
            "amplitude_cutoff",
            "quality",
            "snr_2",
            "snr_10",
            "spike_times",
        ]
        self.assertListEqual(list(self.nwbfile.units.colnames), expected_unit_column_names)

    def test_integer_unit_names(self):
        """Ensure add units_table gets the right units name for integer units ids."""
        add_sorting_to_nwbfile(sorting=self.base_sorting, nwbfile=self.nwbfile)

        expected_unit_names_in_units_table = ["0", "1", "2", "3"]
        unit_names_in_units_table = list(self.nwbfile.units["unit_name"].data)
        self.assertListEqual(unit_names_in_units_table, expected_unit_names_in_units_table)

    def test_string_unit_names(self):
        """Ensure add_sorting_to_nwbfile gets the right units name for string units ids"""
        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)

        expected_unit_names_in_units_table = ["a", "b", "c", "d"]
        unit_names_in_units_table = list(self.nwbfile.units["unit_name"].data)
        self.assertListEqual(unit_names_in_units_table, expected_unit_names_in_units_table)

    def test_non_overwriting_unit_names_sorting_property(self):
        "add_sorting_to_nwbfile function should not overwrite the sorting object unit_name property"
        unit_names = ["name a", "name b", "name c", "name d"]
        self.sorting_1.set_property(key="unit_name", values=unit_names)
        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)

        expected_unit_names_in_units_table = unit_names
        unit_names_in_units_table = list(self.nwbfile.units["unit_name"].data)
        self.assertListEqual(unit_names_in_units_table, expected_unit_names_in_units_table)

    def test_property_matching_by_unit_name_with_quotes(self):
        """Ensure matching by unit_name works when names contain apostrophes.

        This test was added in PR #1666, which removed pandas DataFrame/query matching
        (`to_dataframe().query(...)`) from units-table extension logic. It protects
        against regressions to query-string based matching (e.g., `pandas.query`),
        which can fail or mis-parse when unit_name contains quotes.
        """
        quoted_unit_names = ["unit'a", "unit'b", "unit'c", "unit'd"]
        self.sorting_1.set_property(key="unit_name", values=quoted_unit_names)
        self.sorting_1.set_property(key="property", values=["value_a", "value_b", "value_c", "value_d"])

        self.sorting_1.annotate(sorting_name="curated")
        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)

        self.sorting_2.set_property(key="unit_name", values=["unit'c", "unit'd", "unit'e", "unit'f"])
        self.sorting_2.set_property(key="property", values=["value_c", "value_d", "value_e", "value_f"])
        self.sorting_2.annotate(sorting_name="curated")

        add_sorting_to_nwbfile(sorting=self.sorting_2, nwbfile=self.nwbfile)

        expected_unit_names = ["unit'a", "unit'b", "unit'c", "unit'd", "unit'e", "unit'f"]
        expected_property_values = ["value_a", "value_b", "value_c", "value_d", "value_e", "value_f"]
        self.assertListEqual(list(self.nwbfile.units["unit_name"].data), expected_unit_names)
        self.assertListEqual(list(self.nwbfile.units["property"].data), expected_property_values)

    def test_integer_unit_names_overwrite(self):
        """Ensure unit names merge correctly after appending when unit names are integers."""
        unit_ids = self.base_sorting.get_unit_ids()
        sorting = self.base_sorting.select_units(unit_ids=unit_ids)
        sorting.annotate(sorting_name="curated")
        offset_unit_ids = [int(unit_id) + 2 for unit_id in unit_ids]
        sorting_with_offset_unit_ids = sorting.rename_units(new_unit_ids=offset_unit_ids)

        add_sorting_to_nwbfile(sorting=sorting, nwbfile=self.nwbfile)
        add_sorting_to_nwbfile(sorting=sorting_with_offset_unit_ids, nwbfile=self.nwbfile)

        expected_unit_names_in_units_table = ["0", "1", "2", "3", "4", "5"]
        unit_names_in_units_table = list(self.nwbfile.units["unit_name"].data)
        self.assertListEqual(unit_names_in_units_table, expected_unit_names_in_units_table)

    def test_string_unit_names_overwrite(self):
        """Ensure unit names merge correctly after appending when channel names are strings."""
        self.sorting_1.annotate(sorting_name="curated")
        self.sorting_2.annotate(sorting_name="curated")
        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)
        add_sorting_to_nwbfile(sorting=self.sorting_2, nwbfile=self.nwbfile)

        expected_unit_names_in_units_table = ["a", "b", "c", "d", "e", "f"]
        unit_names_in_units_table = list(self.nwbfile.units["unit_name"].data)
        self.assertListEqual(unit_names_in_units_table, expected_unit_names_in_units_table)

    def test_common_property_extension(self):
        """Add a property for a first sorting that is then extended by a second sorting."""
        self.sorting_1.set_property(key="common_property", values=["value_1"] * self.num_units)
        self.sorting_2.set_property(key="common_property", values=["value_2"] * self.num_units)
        self.sorting_1.annotate(sorting_name="sorting_1")
        self.sorting_2.annotate(sorting_name="sorting_2")

        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)
        add_sorting_to_nwbfile(sorting=self.sorting_2, nwbfile=self.nwbfile)

        properties_in_units_table = list(self.nwbfile.units["common_property"].data)
        expected_properties_in_units_table = ["value_1"] * self.num_units + ["value_2"] * self.num_units
        self.assertListEqual(properties_in_units_table, expected_properties_in_units_table)

    def test_property_addition(self):
        """Add a property only available in a second sorting."""
        self.sorting_2.set_property(key="added_property", values=["added_value"] * self.num_units)
        self.sorting_1.annotate(sorting_name="curated")
        self.sorting_2.annotate(sorting_name="curated")

        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)
        add_sorting_to_nwbfile(sorting=self.sorting_2, nwbfile=self.nwbfile)

        properties_in_units_table = list(self.nwbfile.units["added_property"].data)
        expected_properties_in_units_table = ["", "", "added_value", "added_value", "added_value", "added_value"]
        self.assertListEqual(properties_in_units_table, expected_properties_in_units_table)

    def test_units_table_extension_after_manual_unit_addition(self):
        """Rows added before the `unit_name` column existed get an empty `unit_name`, not their id."""
        unit_row_kwargs = self.common_unit_row_kwargs.copy()

        unit_row_kwargs.update(id=123, spike_times=[0, 1, 2])
        self.nwbfile.add_unit(**unit_row_kwargs)

        unit_row_kwargs.update(id=124, spike_times=[2, 3, 4])
        self.nwbfile.add_unit(**unit_row_kwargs)

        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)

        expected_units_ids = [123, 124, 2, 3, 4, 5]
        expected_unit_names = ["", "", "a", "b", "c", "d"]
        self.assertListEqual(list(self.nwbfile.units.id.data), expected_units_ids)
        self.assertListEqual(list(self.nwbfile.units["unit_name"].data), expected_unit_names)

    def test_manual_extension_after_add_sorting_to_nwbfile(self):
        """Add some units to the units table after using the add_sorting_to_nwbfile function"""

        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)

        # Previous properties
        self.nwbfile.units.add_unit(**self.common_unit_row_kwargs, id=123, unit_name="123")
        self.nwbfile.units.add_unit(**self.common_unit_row_kwargs, id=124, unit_name="124")
        self.nwbfile.units.add_unit(**self.common_unit_row_kwargs, id=None, unit_name="6")  # automatic ID set

        expected_unit_ids = [0, 1, 2, 3, 123, 124, 6]
        expected_unit_names = ["a", "b", "c", "d", "123", "124", "6"]
        self.assertListEqual(list(self.nwbfile.units.id.data), expected_unit_ids)
        self.assertListEqual(list(self.nwbfile.units["unit_name"].data), expected_unit_names)

    def test_property_matching_by_unit_name_with_existing_property(self):
        """
        Add some units to the units tables before using the add_sorting_to_nwbfile function.
        Previous properties that are also available in the sorting are matched with unit_name
        """
        self.nwbfile.add_unit_column(name="unit_name", description="a string reference for the unit")
        self.nwbfile.add_unit_column(name="sorting_name", description="the sorting output containing the unit")
        self.nwbfile.add_unit_column(name="property", description="property_added_before")
        self.common_unit_row_kwargs["sorting_name"] = "curated"

        self.nwbfile.add_unit(**self.common_unit_row_kwargs, id=20, unit_name="c", property="value_c")
        self.nwbfile.add_unit(**self.common_unit_row_kwargs, id=21, unit_name="d", property="value_d")
        self.nwbfile.add_unit(**self.common_unit_row_kwargs, id=22, unit_name="f", property="value_f")

        property_values = ["value_a", "value_b", "value_c", "value_d"]
        self.sorting_1.set_property(key="property", values=property_values)
        self.sorting_1.annotate(sorting_name="curated")

        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)

        # Properties correspond with unit names, ids are filled positionally
        expected_units_ids = [20, 21, 22, 3, 4]
        expected_unit_names = ["c", "d", "f", "a", "b"]
        expected_property_values = ["value_c", "value_d", "value_f", "value_a", "value_b"]

        self.assertListEqual(list(self.nwbfile.units.id.data), expected_units_ids)
        self.assertListEqual(list(self.nwbfile.units["unit_name"].data), expected_unit_names)
        self.assertListEqual(list(self.nwbfile.units["property"].data), expected_property_values)

    def test_differing_value_on_reused_row_raises(self):
        sorting = generate_sorting(num_units=2, durations=[1.0], seed=0)
        sorting.annotate(sorting_name="curated")
        sorting.set_property("quality", ["good", "mua"])
        add_sorting_to_nwbfile(sorting=sorting, nwbfile=self.nwbfile)

        reconstructed_sorting = generate_sorting(num_units=2, durations=[1.0], seed=0)
        reconstructed_sorting.annotate(sorting_name="curated")
        reconstructed_sorting.set_property("quality", ["good", "noise"])
        reconstructed_sorting.set_property("snr", [1.0, 2.0])
        message = (
            "Unit with sorting_name='curated' and unit_name='1' is already in units table 'units' with "
            "quality='mua', and this write supplies quality='noise'."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            add_sorting_to_nwbfile(sorting=reconstructed_sorting, nwbfile=self.nwbfile)

        assert len(self.nwbfile.units) == 2
        assert "snr" not in self.nwbfile.units.colnames
        assert list(self.nwbfile.units["quality"][:]) == ["good", "mua"]

    def test_placeholder_value_on_reused_row_raises(self):
        """A column added by another sorting leaves a placeholder in this sorting's rows, which a later write can't fill."""
        curated_sorting = generate_sorting(num_units=2, durations=[1.0], seed=0)
        curated_sorting.annotate(sorting_name="curated")
        add_sorting_to_nwbfile(sorting=curated_sorting, nwbfile=self.nwbfile)

        raw_sorting = generate_sorting(num_units=2, durations=[1.0], seed=1)
        raw_sorting.annotate(sorting_name="raw")
        raw_sorting.set_property("snr", [3.0, 4.0])
        add_sorting_to_nwbfile(sorting=raw_sorting, nwbfile=self.nwbfile)

        curated_sorting.set_property("snr", [1.0, 2.0])
        message = (
            "Unit with sorting_name='curated' and unit_name='0' is already in units table 'units' with snr=nan, and "
            "this write supplies snr=1.0. When a unit is already in the table, a write adds no new row for it and "
            "leaves the values in its existing row unchanged. snr=nan may be the placeholder the table filled in when "
            "another sorting added the 'snr' column. To resolve this, either:\n"
            "- Keep snr=nan by passing skip_properties=['snr'].\n"
            "- Write snr=1.0 by rebuilding the file, giving the sorting with sorting_name='curated' its 'snr' values "
            "the first time it is written to the table."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            add_sorting_to_nwbfile(sorting=curated_sorting, nwbfile=self.nwbfile)

    def test_equal_values_on_reused_row_are_accepted(self):
        """Two missing values count as equal, so a NaN written again does not raise."""
        sorting = generate_sorting(num_units=2, durations=[1.0], seed=0)
        sorting.annotate(sorting_name="curated")
        sorting.set_property("quality", ["good", "mua"])
        sorting.set_property("snr", [1.0, np.nan])
        add_sorting_to_nwbfile(sorting=sorting, nwbfile=self.nwbfile)
        add_sorting_to_nwbfile(sorting=sorting, nwbfile=self.nwbfile)

        assert len(self.nwbfile.units) == 2

    def test_unnamed_sorting_matching_unnamed_rows_raises(self):
        """Without a name, the same sorting written again and a different sorting with the same unit names look the same."""
        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)

        self.sorting_2.set_property("snr", np.arange(self.num_units, dtype=float))
        message = (
            "Units of an unnamed sorting match unnamed units already in units table 'units', starting with "
            "unit_name='c'."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            add_sorting_to_nwbfile(sorting=self.sorting_2, nwbfile=self.nwbfile)

        assert len(self.nwbfile.units) == self.num_units
        assert "snr" not in self.nwbfile.units.colnames

    def test_property_matching_by_unit_name_with_new_property(self):
        """
        Add some units to the units tables before using the add_sorting_to_nwbfile function.
        New properties in the sorter are matched by unit name
        """
        self.nwbfile.add_unit_column(name="unit_name", description="a string reference for the unit")
        self.nwbfile.add_unit_column(name="sorting_name", description="the sorting output containing the unit")
        self.common_unit_row_kwargs["sorting_name"] = "curated"

        # A unit "c" from another sorting comes first, so matching by unit name alone would pick it
        self.nwbfile.add_unit(spike_times=[1, 1, 1], sorting_name="other_sorting", id=19, unit_name="c")
        self.nwbfile.add_unit(**self.common_unit_row_kwargs, id=20, unit_name="c")
        self.nwbfile.add_unit(**self.common_unit_row_kwargs, id=21, unit_name="d")
        self.nwbfile.add_unit(**self.common_unit_row_kwargs, id=22, unit_name="f")

        property_values = ["value_a", "value_b", "value_c", "value_d"]
        self.sorting_1.set_property(key="property", values=property_values)
        self.sorting_1.annotate(sorting_name="curated")

        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)

        # Properties correspond with unit names, ids are filled positionally
        expected_units_ids = [19, 20, 21, 22, 4, 5]
        expected_unit_names = ["c", "c", "d", "f", "a", "b"]
        expected_property_values = ["", "value_c", "value_d", "", "value_a", "value_b"]

        self.assertListEqual(list(self.nwbfile.units.id.data), expected_units_ids)
        self.assertListEqual(list(self.nwbfile.units["unit_name"].data), expected_unit_names)
        self.assertListEqual(list(self.nwbfile.units["property"].data), expected_property_values)

    def test_no_new_units_with_custom_property_without_default(self):
        """
        Test that add_sorting_to_nwbfile doesn't fail when:
        - Units table has a custom property without a sensible default
        - All units from the sorting already exist in the table
        - No null values should be computed since no new rows are added

        This is a regression test for https://github.com/catalystneuro/neuroconv/issues/1629
        """
        # Add unit_name column and an integer property
        # We use an integer property because integers do not have a clear default value,
        # so if we were adding new rows, we would need to specify a null value for this property
        self.nwbfile.add_unit_column("unit_name", description="unit name")
        self.nwbfile.add_unit_column("sorting_name", description="sorting name")
        self.nwbfile.add_unit_column("custom_int_property", description="integer property without default")

        # Add all units from sorting_1 manually
        for i, unit_id in enumerate(self.sorting_1.unit_ids):
            self.nwbfile.add_unit(
                **self.common_unit_row_kwargs,
                id=i,
                unit_name=unit_id,
                sorting_name="curated",
                custom_int_property=i * 100,
            )
        self.sorting_1.annotate(sorting_name="curated")

        # This should not raise an error even though custom_int_property has no clear default
        # because no new rows need to be added
        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)

        # Verify no additional units were added
        self.assertEqual(len(self.nwbfile.units), len(self.sorting_1.unit_ids))

    def test_write_subset_units(self):
        """ """
        subset_unit_ids = self.base_sorting.unit_ids[::2]
        add_sorting_to_nwbfile(
            sorting=self.base_sorting,
            nwbfile=self.nwbfile,
            unit_ids=subset_unit_ids,
        )

        self.assertEqual(len(self.nwbfile.units), len(subset_unit_ids))
        self.assertTrue(all(str(unit_id) in self.nwbfile.units["unit_name"][:] for unit_id in subset_unit_ids))

    def test_write_bool_properties(self):
        """ """
        bool_property = np.array([False] * len(self.base_sorting.unit_ids))
        bool_property[::2] = True
        self.base_sorting.set_property("test_bool", bool_property)
        add_sorting_to_nwbfile(
            sorting=self.base_sorting,
            nwbfile=self.nwbfile,
        )
        self.assertIn("test_bool", self.nwbfile.units.colnames)
        assert all(tb in [False, True] for tb in self.nwbfile.units["test_bool"][:])

    def test_adding_ragged_array_properties(self):

        sorting1 = generate_sorting(num_units=4)
        sorting1 = sorting1.rename_units(new_unit_ids=["a", "b", "c", "d"])
        sorting2 = generate_sorting(num_units=4)
        sorting2 = sorting2.rename_units(new_unit_ids=["e", "f", "g", "h"])

        ragged_array_values1 = [[1, 2], [3, 4], [5, 6], [7, 8]]
        sorting1.set_property(key="ragged_property", values=ragged_array_values1)
        add_sorting_to_nwbfile(sorting=sorting1, nwbfile=self.nwbfile)

        written_values = self.nwbfile.units.to_dataframe()["ragged_property"].to_list()
        np.testing.assert_array_equal(written_values, ragged_array_values1)

        # Add a new recording that contains more properties for the ragged array
        ragged_array_values2 = [[9, 10], [11, 12], [13, 14], [15, 16]]
        sorting2.set_property(key="ragged_property", values=ragged_array_values2)
        second_ragged_array_values = [["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"], ["j", "k", "l"]]
        sorting2.set_property(key="ragged_property2", values=second_ragged_array_values)
        add_sorting_to_nwbfile(sorting=sorting2, nwbfile=self.nwbfile)

        written_values = self.nwbfile.units.to_dataframe()["ragged_property"].to_list()
        expected_values = ragged_array_values1 + ragged_array_values2
        np.testing.assert_array_equal(written_values, expected_values)

        written_values = self.nwbfile.units.to_dataframe()["ragged_property2"].to_list()
        number_of_rows_added_before = sorting1.get_num_units()
        values_appended_to_table = [[] for _ in range(number_of_rows_added_before)]
        expected_values = values_appended_to_table + second_ragged_array_values

        # We need a for loop because this is a non-homogenous ragged array
        for i, value in enumerate(written_values):
            np.testing.assert_array_equal(value, expected_values[i])

    def test_adding_doubled_ragged_arrays(self):

        sorting1 = generate_sorting(num_units=4)
        sorting1 = sorting1.rename_units(new_unit_ids=["a", "b", "c", "d"])
        sorting2 = generate_sorting(num_units=4)
        sorting2 = sorting2.rename_units(new_unit_ids=["e", "f", "g", "h"])

        doubled_nested_array = [[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]], [[13, 14], [15, 16]]]
        sorting1.set_property(key="double_ragged_property", values=doubled_nested_array)
        add_sorting_to_nwbfile(sorting=sorting1, nwbfile=self.nwbfile)

        written_values = self.nwbfile.units.to_dataframe()["double_ragged_property"].to_list()
        np.testing.assert_array_equal(written_values, doubled_nested_array)

        # Add a new recording that contains more properties for the ragged array
        doubled_nested_array2 = [[[17, 18], [19, 20]], [[21, 22], [23, 24]], [[25, 26], [27, 28]], [[29, 30], [31, 32]]]
        sorting2.set_property(key="double_ragged_property", values=doubled_nested_array2)
        second_doubled_nested_array = [
            [["a", "b", "c"], ["d", "e", "f"]],
            [["g", "h", "i"], ["j", "k", "l"]],
            [["m", "n", "o"], ["p", "q", "r"]],
            [["s", "t", "u"], ["v", "w", "x"]],
        ]
        sorting2.set_property(key="double_ragged_property2", values=second_doubled_nested_array)
        add_sorting_to_nwbfile(sorting=sorting2, nwbfile=self.nwbfile)

        written_values = self.nwbfile.units.to_dataframe()["double_ragged_property"].to_list()
        expected_values = doubled_nested_array + doubled_nested_array2
        np.testing.assert_array_equal(written_values, expected_values)

        written_values = self.nwbfile.units.to_dataframe()["double_ragged_property2"].to_list()
        number_of_rows_added_before = sorting1.get_num_units()
        values_appended_to_table = [[] for _ in range(number_of_rows_added_before)]
        expected_values = values_appended_to_table + second_doubled_nested_array

        # We need a for loop because this is a non-homogenous ragged array
        for i, value in enumerate(written_values):
            np.testing.assert_array_equal(value, expected_values[i])

    def test_missing_int_values(self):

        sorting1 = generate_sorting(num_units=2, durations=[1.0])
        sorting1 = sorting1.rename_units(new_unit_ids=["a", "b"])
        sorting1.set_property(key="complete_int_property", values=[1, 2])
        add_sorting_to_nwbfile(sorting=sorting1, nwbfile=self.nwbfile)

        expected_property = np.asarray([1, 2])
        extracted_property = self.nwbfile.units["complete_int_property"].data
        assert np.array_equal(extracted_property, expected_property)

        sorting2 = generate_sorting(num_units=2, durations=[1.0])
        sorting2 = sorting2.rename_units(new_unit_ids=["c", "d"])

        sorting2.set_property(key="incomplete_int_property", values=[10, 11])
        with self.assertRaises(ValueError):
            add_sorting_to_nwbfile(sorting=sorting2, nwbfile=self.nwbfile)

        null_values_for_properties = {"complete_int_property": -1, "incomplete_int_property": -3}
        add_sorting_to_nwbfile(
            sorting=sorting2, nwbfile=self.nwbfile, null_values_for_properties=null_values_for_properties
        )

        expected_complete_property = np.asarray([1, 2, -1, -1])
        expected_incomplete_property = np.asarray([-3, -3, 10, 11])

        extracted_complete_property = self.nwbfile.units["complete_int_property"].data
        extracted_incomplete_property = self.nwbfile.units["incomplete_int_property"].data

        assert np.array_equal(extracted_complete_property, expected_complete_property)
        assert np.array_equal(extracted_incomplete_property, expected_incomplete_property)

    def test_missing_bool_values(self):
        sorting1 = generate_sorting(num_units=2, durations=[1.0])
        sorting1 = sorting1.rename_units(new_unit_ids=["a", "b"])
        sorting1.set_property(key="complete_bool_property", values=[True, False])
        add_sorting_to_nwbfile(sorting=sorting1, nwbfile=self.nwbfile)

        expected_property = np.asarray([True, False])
        extracted_property = self.nwbfile.units["complete_bool_property"].data.astype(bool)
        assert np.array_equal(extracted_property, expected_property)

        sorting2 = generate_sorting(num_units=2, durations=[1.0])
        sorting2 = sorting2.rename_units(new_unit_ids=["c", "d"])

        sorting2.set_property(key="incomplete_bool_property", values=[True, False])
        with self.assertRaises(ValueError):
            add_sorting_to_nwbfile(sorting=sorting2, nwbfile=self.nwbfile)

        null_values_for_properties = {"complete_bool_property": False, "incomplete_bool_property": False}
        add_sorting_to_nwbfile(
            sorting=sorting2, nwbfile=self.nwbfile, null_values_for_properties=null_values_for_properties
        )

        expected_complete_property = np.asarray([True, False, False, False])
        expected_incomplete_property = np.asarray([False, False, True, False])

        extracted_complete_property = self.nwbfile.units["complete_bool_property"].data.astype(bool)
        extracted_incomplete_property = self.nwbfile.units["incomplete_bool_property"].data.astype(bool)

        assert np.array_equal(extracted_complete_property, expected_complete_property)
        assert np.array_equal(extracted_incomplete_property, expected_incomplete_property)

    def test_add_electrodes(self):

        sorting = generate_sorting(num_units=4)
        sorting = sorting.rename_units(new_unit_ids=["a", "b", "c", "d"])

        unit_electrode_indices = [[0], [1], [2], [0, 1, 2]]

        recording = generate_recording(num_channels=4, durations=[1.0])
        recording = recording.rename_channels(new_channel_ids=["A", "B", "C", "D"])
        # TODO: Add calibration presets to spikeinterface.core.generate.generate_recording.
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())

        add_recording_to_nwbfile(recording=recording, nwbfile=self.nwbfile)

        assert self.nwbfile.electrodes is not None

        # add units table
        add_sorting_to_nwbfile(
            sorting=sorting,
            nwbfile=self.nwbfile,
            unit_electrode_indices=unit_electrode_indices,
        )

        units_table = self.nwbfile.units
        assert "electrodes" in units_table.colnames

        electrode_table = self.nwbfile.electrodes
        assert units_table["electrodes"].target.table == electrode_table

        assert units_table["electrodes"][0]["channel_name"].item() == "A"
        assert units_table["electrodes"][1]["channel_name"].item() == "B"
        assert units_table["electrodes"][2]["channel_name"].item() == "C"
        assert units_table["electrodes"][3]["channel_name"].values.tolist() == ["A", "B", "C"]

    def test_add_electrodes_with_unit_ids(self):
        """`unit_electrode_indices` has one entry per unit of the sorting, so `unit_ids` selects from it too."""
        recording = generate_recording(num_channels=4, durations=[1.0])
        add_recording_metadata_to_nwbfile(recording=recording, nwbfile=self.nwbfile)

        # The selected units are not the first ones of the sorting
        add_sorting_to_nwbfile(
            sorting=self.sorting_1,
            nwbfile=self.nwbfile,
            unit_ids=["b", "d"],
            unit_electrode_indices=[[0], [1], [2], [3]],
        )
        units_table = self.nwbfile.units
        assert list(units_table["unit_name"].data) == ["b", "d"]
        assert list(units_table["electrodes"].get(0, index=True)) == [1]
        assert list(units_table["electrodes"].get(1, index=True)) == [3]

        # The units can have different numbers of electrodes
        add_sorting_to_nwbfile(
            sorting=self.sorting_2,
            nwbfile=self.nwbfile,
            unit_ids=["f"],
            unit_electrode_indices=[[0], [1], [2], [2, 3]],
        )
        assert list(units_table["unit_name"].data) == ["b", "d", "f"]
        assert list(units_table["electrodes"].get(2, index=True)) == [2, 3]

    def test_add_units_without_electrodes_to_a_table_that_has_them(self):
        """Units with no electrode indices can be appended to a table that already has the column.

        This happens with multiple probes when the electrodes of the second one cannot be matched
        (e.g. its group names are not in the electrodes table); those units get an empty region.
        """
        recording = generate_recording(num_channels=4, durations=[1.0])
        recording = recording.rename_channels(new_channel_ids=["A", "B", "C", "D"])
        # TODO: Add calibration presets to spikeinterface.core.generate.generate_recording.
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())

        add_recording_to_nwbfile(recording=recording, nwbfile=self.nwbfile)

        self.sorting_1.annotate(sorting_name="curated")
        self.sorting_2.annotate(sorting_name="curated")
        add_sorting_to_nwbfile(
            sorting=self.sorting_1,
            nwbfile=self.nwbfile,
            unit_electrode_indices=[[0], [1], [2], [3]],
        )
        add_sorting_to_nwbfile(sorting=self.sorting_2, nwbfile=self.nwbfile)

        units_table = self.nwbfile.units
        unit_names = list(units_table["unit_name"].data)
        self.assertListEqual(unit_names, ["a", "b", "c", "d", "e", "f"])

        # Reads the stored electrode indices without building a DataFrame; indexing directly also
        # raises on an empty region in memory until https://github.com/hdmf-dev/hdmf/pull/1549 is released.
        electrodes_of_units = units_table["electrodes"]
        assert list(electrodes_of_units.get(0, index=True)) == [0]
        assert list(electrodes_of_units.get(4, index=True)) == []
        assert list(electrodes_of_units.get(5, index=True)) == []

    def test_add_units_without_waveforms_to_a_table_that_has_them(self):
        """Units with no waveforms can be appended to a table that already has the columns.

        `waveform_mean` is not ragged, so its rows all share one shape and the null for a unit
        without waveforms has to be an array of that same shape rather than a scalar.
        """
        num_samples, num_channels = 10, 4
        waveform_means = np.ones(shape=(self.num_units, num_samples, num_channels))
        self.sorting_1.annotate(sorting_name="curated")
        self.sorting_2.annotate(sorting_name="curated")

        add_sorting_to_nwbfile(
            sorting=self.sorting_1,
            nwbfile=self.nwbfile,
            waveform_data_dict=dict(means=waveform_means, sds=waveform_means, sampling_rate=30_000.0),
        )
        add_sorting_to_nwbfile(sorting=self.sorting_2, nwbfile=self.nwbfile)

        units_table = self.nwbfile.units
        for column in ["waveform_mean", "waveform_sd"]:
            assert units_table[column][0].shape == (num_samples, num_channels)
            assert units_table[column][4].shape == (num_samples, num_channels)
            assert np.isnan(units_table[column][4]).all()

    def test_add_units_with_waveforms_to_a_table_without_them(self):
        """Waveforms added on a later call are extended over the units already in the table.

        This is the mirror of the case above: the column does not exist yet, so it is created for
        the whole table and the units written earlier are the ones needing a null.
        """
        num_samples, num_channels = 10, 4
        waveform_means = np.ones(shape=(self.num_units, num_samples, num_channels))
        self.sorting_1.annotate(sorting_name="curated")
        self.sorting_2.annotate(sorting_name="curated")

        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)
        add_sorting_to_nwbfile(
            sorting=self.sorting_2,
            nwbfile=self.nwbfile,
            waveform_data_dict=dict(means=waveform_means, sds=waveform_means, sampling_rate=30_000.0),
        )

        units_table = self.nwbfile.units
        assert units_table["waveform_mean"][:].shape == (6, num_samples, num_channels)
        assert np.isnan(units_table["waveform_mean"][0]).all()
        assert (units_table["waveform_mean"][4] == 1.0).all()

    def test_add_units_without_a_ragged_property_to_a_table_that_has_it(self):
        """A ragged property missing from a later call gets an empty row, not a null value.

        There is no shape to match for a ragged column, and an empty row is what the column
        extending path already writes for units that lack the property.
        """
        self.sorting_1.set_property(key="ragged_property", values=np.ones(shape=(self.num_units, 2)))
        self.sorting_1.annotate(sorting_name="curated")
        self.sorting_2.annotate(sorting_name="curated")

        add_sorting_to_nwbfile(sorting=self.sorting_1, nwbfile=self.nwbfile)
        add_sorting_to_nwbfile(sorting=self.sorting_2, nwbfile=self.nwbfile)

        units_table = self.nwbfile.units
        assert list(units_table["ragged_property"][0]) == [1.0, 1.0]
        assert list(units_table["ragged_property"][4]) == []
        assert list(units_table["ragged_property"][5]) == []


class TestAddSorting:
    """Tests for the units table a sorting writes into, read from ``metadata["Ecephys"]`` by ``add_sorting_to_nwbfile``."""

    def test_canonical_units_table_entry_cannot_have_a_name(self):
        """The canonical units table is nwbfile.units, always named "units", so its entry raises on any name, "units"
        included."""
        sorting = generate_sorting(num_units=3, durations=[1.0])
        metadata = {"Ecephys": {"UnitsTables": {"canonical_units_table": {"name": "units"}}}}

        expected_error = re.escape(
            "metadata['Ecephys']['UnitsTables']['canonical_units_table'] names the table 'units', but the canonical "
            "units table is nwbfile.units, which is always named 'units'. Remove 'name' from the entry, or declare a "
            "table with another name under another key in metadata['Ecephys']['UnitsTables']."
        )
        with pytest.raises(ValueError, match=expected_error):
            add_sorting_to_nwbfile(
                sorting=sorting, nwbfile=mock_NWBFile(), metadata=metadata, metadata_key="kilosort_sorting"
            )

    def test_metadata_with_sortings_passed_without_metadata_key_raises(self):
        """``metadata_key`` selects which Sortings entry describes this sorting, so it is required whenever the
        metadata carries any."""
        sorting = generate_sorting(num_units=3, durations=[1.0])
        units_table_metadata_key = "curated"
        metadata = {
            "Ecephys": {
                "UnitsTables": {
                    units_table_metadata_key: {"name": "CuratedUnits", "description": "Units after manual curation."}
                },
                "Sortings": {"kilosort_sorting": {"units_table_metadata_key": units_table_metadata_key}},
            }
        }

        expected_error = re.escape(
            "Metadata with entries in metadata['Ecephys']['Sortings'] was passed but no `metadata_key` was "
            "provided. `metadata_key` selects which entry describes this sorting."
        )
        with pytest.raises(ValueError, match=expected_error):
            add_sorting_to_nwbfile(sorting=sorting, nwbfile=mock_NWBFile(), metadata=metadata)

    def test_processed_units_table_entry_without_name_raises(self):
        """A table other than the canonical one is written in processing under its entry's name, so an entry without
        one raises instead of writing a table named "units" that another nameless entry would also write into."""
        sorting = generate_sorting(num_units=3, durations=[1.0])
        metadata_key = "kilosort_sorting"
        units_table_metadata_key = "processed"
        metadata = {
            "Ecephys": {
                "UnitsTables": {units_table_metadata_key: {"description": "Units after manual curation."}},
                "Sortings": {metadata_key: {"units_table_metadata_key": units_table_metadata_key}},
            }
        }

        expected_error = re.escape(
            f"metadata['Ecephys']['UnitsTables']['{units_table_metadata_key}'] gives no 'name'. A table other than "
            "'canonical_units_table' is written in processing and needs a name of its own, so that two tables "
            "never share one."
        )
        with pytest.raises(ValueError, match=expected_error):
            add_sorting_to_nwbfile(
                sorting=sorting, nwbfile=mock_NWBFile(), metadata=metadata, metadata_key=metadata_key
            )

    def test_two_units_table_entries_with_the_same_name_raise(self):
        """Two UnitsTables entries with one name would be written as one table, so the first write raises before
        anything is written."""
        sorting = generate_sorting(num_units=3, durations=[1.0])
        nwbfile = mock_NWBFile()
        metadata_key = "phy_sorting"
        curated_units_table_metadata_key = "curated"
        raw_units_table_metadata_key = "raw"
        units_table_name = "ProcessedUnits"
        metadata = {
            "Ecephys": {
                "UnitsTables": {
                    curated_units_table_metadata_key: {"name": units_table_name, "description": "Curated in Phy."},
                    raw_units_table_metadata_key: {"name": units_table_name, "description": "Raw Kilosort output."},
                },
                "Sortings": {metadata_key: {"units_table_metadata_key": curated_units_table_metadata_key}},
            }
        }

        expected_error = re.escape(
            f"metadata['Ecephys']['UnitsTables']['{curated_units_table_metadata_key}'] and "
            f"metadata['Ecephys']['UnitsTables']['{raw_units_table_metadata_key}'] both use the name "
            f"'{units_table_name}'.\n"
            "For two tables, give each its own name:\n"
            f"    metadata['Ecephys']['UnitsTables']['{raw_units_table_metadata_key}']['name'] = '<another name>'\n"
            "For one table shared by several sortings, declare it once and point each sorting's entry at its key:\n"
            f"    metadata['Ecephys']['UnitsTables'] = {{'<table key>': {{'name': '{units_table_name}'}}}}\n"
            "    metadata['Ecephys']['Sortings']['<sorting key>']['units_table_metadata_key'] = '<table key>'"
        )
        with pytest.raises(ValueError, match=expected_error):
            add_sorting_to_nwbfile(sorting=sorting, nwbfile=nwbfile, metadata=metadata, metadata_key=metadata_key)
        assert "ecephys" not in nwbfile.processing

    def test_two_sorting_entries_with_the_same_name_raise(self):
        """Two sorting entries giving one name would write one table that neither declared shared, so the first
        write raises before anything is written."""
        sorting = generate_sorting(num_units=3, durations=[1.0])
        nwbfile = mock_NWBFile()
        probe_0_metadata_key = "probe_0_sorting"
        probe_1_metadata_key = "probe_1_sorting"
        units_table_name = "ProcessedUnits"
        metadata = {
            "Ecephys": {
                "Sortings": {
                    probe_0_metadata_key: {"name": units_table_name},
                    probe_1_metadata_key: {"name": units_table_name},
                }
            }
        }

        expected_error = re.escape(
            f"metadata['Ecephys']['Sortings']['{probe_0_metadata_key}'] and "
            f"metadata['Ecephys']['Sortings']['{probe_1_metadata_key}'] both use the name '{units_table_name}'.\n"
            "For two tables, give each its own name:\n"
            f"    metadata['Ecephys']['Sortings']['{probe_1_metadata_key}']['name'] = '<another name>'\n"
            "For one table shared by several sortings, declare it once and point each sorting's entry at its key:\n"
            f"    metadata['Ecephys']['UnitsTables'] = {{'<table key>': {{'name': '{units_table_name}'}}}}\n"
            "    metadata['Ecephys']['Sortings']['<sorting key>']['units_table_metadata_key'] = '<table key>'"
        )
        with pytest.raises(ValueError, match=expected_error):
            add_sorting_to_nwbfile(
                sorting=sorting, nwbfile=nwbfile, metadata=metadata, metadata_key=probe_0_metadata_key
            )
        assert "ecephys" not in nwbfile.processing

    def test_sorting_entry_description_without_name_raises(self):
        """A sorting entry without a name writes nwbfile.units, which only its UnitsTables entry describes, so a
        description on the sorting entry raises instead of being dropped."""
        sorting = generate_sorting(num_units=3, durations=[1.0])
        metadata_key = "kilosort_sorting"
        metadata = {"Ecephys": {"Sortings": {metadata_key: {"description": "Kilosort 4, curated in Phy."}}}}

        expected_error = re.escape(
            f"metadata['Ecephys']['Sortings']['{metadata_key}'] gives a 'description' but no 'name', so the sorting "
            "writes nwbfile.units, which only metadata['Ecephys']['UnitsTables']['canonical_units_table'] "
            "describes.\n"
            "To describe nwbfile.units:\n"
            "    metadata['Ecephys']['UnitsTables']['canonical_units_table'] = {'description': '<description>'}\n"
            "To write the sorting into a table of its own in processing, give its entry a name:\n"
            f"    metadata['Ecephys']['Sortings']['{metadata_key}']['name'] = '<table name>'"
        )
        with pytest.raises(ValueError, match=expected_error):
            add_sorting_to_nwbfile(
                sorting=sorting, nwbfile=mock_NWBFile(), metadata=metadata, metadata_key=metadata_key
            )

    def test_caller_metadata_is_not_mutated(self):
        """The write path reads the caller's metadata and never writes back into it."""
        sorting = generate_sorting(num_units=3, durations=[1.0])
        metadata_key = "kilosort_sorting"
        units_table_metadata_key = "processed"
        metadata = {
            "Ecephys": {
                "UnitsTables": {units_table_metadata_key: {"name": "ProcessedUnits"}},
                "Sortings": {metadata_key: {"units_table_metadata_key": units_table_metadata_key}},
            }
        }
        metadata_before = deepcopy(metadata)

        add_sorting_to_nwbfile(sorting=sorting, nwbfile=mock_NWBFile(), metadata=metadata, metadata_key=metadata_key)

        assert metadata == metadata_before


class TestWaveformParametersAdditionToUnitsTable:
    """Tests for waveform_data_dict parameter and related metadata propagation."""

    def test_waveform_data_dict_sets_metadata_and_data(self):
        """Test that waveform_data_dict properly sets waveform metadata and data on Units table."""
        sorting = generate_sorting(num_units=2, sampling_frequency=30000.0)
        nwbfile = mock_NWBFile()

        waveform_means = np.random.randn(2, 82, 32).astype(np.float32)
        waveform_sds = np.random.randn(2, 82, 32).astype(np.float32)

        add_sorting_to_nwbfile(
            sorting,
            nwbfile=nwbfile,
            waveform_data_dict={
                "means": waveform_means,
                "sds": waveform_sds,
                "sampling_rate": 30000.0,
                "unit": "microvolts",
            },
        )

        # Verify metadata is set
        assert nwbfile.units.waveform_rate == 30000.0
        assert nwbfile.units.waveform_unit == "microvolts"
        assert nwbfile.units.resolution == 1.0 / 30000.0

        # Verify waveform data
        assert "waveform_mean" in nwbfile.units.colnames
        assert "waveform_sd" in nwbfile.units.colnames
        np.testing.assert_array_equal(nwbfile.units["waveform_mean"][0], waveform_means[0])
        np.testing.assert_array_equal(nwbfile.units["waveform_sd"][0], waveform_sds[0])

    def test_resolution_from_sampling_frequency(self):
        """Test that resolution is automatically set from sorting sampling frequency."""
        sorting = generate_sorting(num_units=2, sampling_frequency=40000.0)
        nwbfile = mock_NWBFile()

        add_sorting_to_nwbfile(sorting, nwbfile=nwbfile)

        # Resolution should be 1/sampling_frequency
        assert nwbfile.units.resolution == 1.0 / 40000.0


def is_macos_intel():
    import platform

    return platform.system() == "Darwin" and platform.machine() != "arm64"


@pytest.mark.skipif(
    is_macos_intel(),
    reason="Test skipped on macOS with Intel processors because of installation conflicts with Numba.",
)
class TestWriteSortingAnalyzer(TestCase):
    @classmethod
    def setUpClass(cls):
        # import submodules to unlock extensions
        from spikeinterface import create_sorting_analyzer

        cls.num_units = 4
        cls.num_channels = 4
        duration_1 = 6
        duration_2 = 7
        single_segment_rec, single_segment_sort = generate_ground_truth_recording(
            num_channels=cls.num_channels, durations=[duration_1]
        )
        multi_segment_rec, multi_segment_sort = generate_ground_truth_recording(
            num_channels=cls.num_channels, durations=[duration_1, duration_2]
        )
        single_segment_rec.annotate(is_filtered=True)
        multi_segment_rec.annotate(is_filtered=True)
        single_segment_sort.delete_property("gt_unit_locations")
        multi_segment_sort.delete_property("gt_unit_locations")
        # SpikeInterface 0.105 gives generated sortings a "main_channel_id" property holding channel *ids*.
        # The recording is channel-sliced further down (to mimic bad channel removal) and reused with this
        # same sorting, at which point those ids no longer exist and `create_sorting_analyzer` refuses the
        # pair. This class tests NWB writing, not main channel estimation, so drop the property up front and
        # let every analyzer here estimate from its own recording, as it already does on 0.104.
        # TODO: drop the guard once spikeinterface>=0.105.0 is the minimum pin; 0.104 never sets the property.
        for sorting in (single_segment_sort, multi_segment_sort):
            if "main_channel_id" in sorting.get_property_keys():
                sorting.delete_property("main_channel_id")

        cls.single_segment_analyzer = create_sorting_analyzer(single_segment_sort, single_segment_rec, sparse=False)
        cls.single_segment_analyzer_sparse = create_sorting_analyzer(
            single_segment_sort, single_segment_rec, sparse=True
        )
        cls.multi_segment_analyzer = create_sorting_analyzer(multi_segment_sort, multi_segment_rec, sparse=False)
        cls.multi_segment_analyzer_sparse = create_sorting_analyzer(multi_segment_sort, multi_segment_rec, sparse=True)

        # add quality/template metrics to test property propagation
        extension_list = ["random_spikes", "noise_levels", "templates", "template_metrics", "quality_metrics"]
        cls.single_segment_analyzer.compute(extension_list)
        cls.single_segment_analyzer_sparse.compute(extension_list)
        cls.multi_segment_analyzer.compute(extension_list)
        cls.multi_segment_analyzer_sparse.compute(extension_list)

        # slice sorting
        cls.analyzer_slice = cls.single_segment_analyzer.select_units(
            unit_ids=cls.single_segment_analyzer.unit_ids[::2]
        )

        # recordingless
        cls.tmpdir = Path(mkdtemp())
        # create analyzer without recording
        cls.analyzer_recless = cls.single_segment_analyzer.copy()
        cls.analyzer_recless._recording = None
        cls.analyzer_recless_recording = single_segment_rec

        # slice recording before analyzer (to mimic bad channel removal)
        single_segment_rec_sliced = single_segment_rec.select_channels(["0", "2", "3"])
        cls.analyzer_channel_sliced = create_sorting_analyzer(single_segment_sort, single_segment_rec_sliced)
        cls.analyzer_channel_sliced.compute(extension_list)
        cls.analyzer_rec_sliced = single_segment_rec_sliced

        cls.nwbfile_path = cls.tmpdir / "test.nwb"
        if cls.nwbfile_path.exists():
            cls.nwbfile_path.unlink()

    @classmethod
    def tearDownClass(cls):
        rmtree(cls.tmpdir)

    def setUp(self):
        """Start with a fresh NWBFile, and remapped sorters each time."""
        self.nwbfile = NWBFile(
            session_description="session_description1", identifier="file_id1", session_start_time=testing_session_time
        )

    def _test_analyzer_write(self, analyzer, nwbfile, test_properties=True):
        # test unit columns
        self.assertIn("waveform_mean", nwbfile.units.colnames)
        self.assertIn("waveform_sd", nwbfile.units.colnames)
        if test_properties:
            self.assertIn("peak_to_trough_duration", nwbfile.units.colnames)
            self.assertIn("isi_violations_ratio", nwbfile.units.colnames)

        # test that electrode table has been saved
        assert nwbfile.electrodes is not None
        assert len(analyzer.unit_ids) == len(nwbfile.units)
        # test that waveforms and stds are the same
        unit_ids = analyzer.unit_ids
        template_extension = analyzer.get_extension("templates")
        for unit_index, _ in enumerate(nwbfile.units.id):
            wf_mean_si = template_extension.get_templates(unit_ids=[unit_ids[unit_index]])[0]
            wf_mean_nwb = nwbfile.units[unit_index]["waveform_mean"].values[0]
            np.testing.assert_array_almost_equal(wf_mean_si, wf_mean_nwb)
            wf_sd_si = template_extension.get_templates(unit_ids=[unit_ids[unit_index]], operator="std")[0]
            wf_sd_nwb = nwbfile.units[unit_index]["waveform_sd"].values[0]
            np.testing.assert_array_almost_equal(wf_sd_si, wf_sd_nwb)

    def test_analyzer_single_segment(self):
        """This tests that the analyzer is written appropriately for the single segment case"""
        add_recording_to_nwbfile(
            recording=self.single_segment_analyzer.recording,
            nwbfile=self.nwbfile,
        )
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.single_segment_analyzer,
            nwbfile=self.nwbfile,
        )
        self._test_analyzer_write(self.single_segment_analyzer, self.nwbfile)
        self.assertIn("ElectricalSeries", self.nwbfile.acquisition)

    def test_analyzer_single_segment_sparse(self):
        """This tests that the analyzer is written appropriately for the single segment case"""
        add_recording_to_nwbfile(
            recording=self.single_segment_analyzer_sparse.recording,
            nwbfile=self.nwbfile,
        )
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.single_segment_analyzer_sparse,
            nwbfile=self.nwbfile,
        )
        self._test_analyzer_write(self.single_segment_analyzer_sparse, self.nwbfile)
        self.assertIn("ElectricalSeries", self.nwbfile.acquisition)

    def test_analyzer_multiple_segments(self):
        """This tests that the analyzer is written appropriately for the multi segment case"""
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.multi_segment_analyzer,
            nwbfile=self.nwbfile,
        )
        self._test_analyzer_write(self.multi_segment_analyzer, self.nwbfile)

    def test_analyzer_multiple_segments_sparse(self):
        """This tests that the analyzer is written appropriately for the multi segment case"""
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.multi_segment_analyzer_sparse,
            nwbfile=self.nwbfile,
        )
        self._test_analyzer_write(self.multi_segment_analyzer_sparse, self.nwbfile)

    def test_write_subset_units(self):
        """This tests that the analyzer is sliced properly based on unit_ids"""
        subset_unit_ids = self.single_segment_analyzer.unit_ids[::2]
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.single_segment_analyzer, nwbfile=self.nwbfile, unit_ids=subset_unit_ids
        )
        self._test_analyzer_write(self.analyzer_slice, self.nwbfile, test_properties=False)

        self.assertEqual(len(self.nwbfile.units), len(subset_unit_ids))
        self.assertTrue(all(str(unit_id) in self.nwbfile.units["unit_name"][:] for unit_id in subset_unit_ids))

    def test_write_recordingless_to_add_sorting_analyzer(self):
        """This tests that the analyzer is written properly in recordingless mode"""
        add_recording_to_nwbfile(
            recording=self.analyzer_recless_recording,
            nwbfile=self.nwbfile,
        )
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.analyzer_recless,
            nwbfile=self.nwbfile,
            recording=self.analyzer_recless_recording,
        )
        self._test_analyzer_write(self.analyzer_recless, self.nwbfile, test_properties=False)

        # check that not passing the recording raises and Exception
        with self.assertRaises(Exception) as context:
            add_sorting_analyzer_to_nwbfile(
                sorting_analyzer=self.analyzer_recless,
                nwbfile=self.nwbfile,
                recording=None,
            )

    def test_write_multiple_probes_without_electrical_series(self):
        """This test that the analyzer is written to different electrode groups"""
        # we write the first set of waveforms as belonging to group 0
        original_channel_groups = self.analyzer_recless_recording.get_channel_groups()
        self.analyzer_recless_recording.set_channel_groups([0] * len(self.analyzer_recless_recording.channel_ids))
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.analyzer_recless,
            nwbfile=self.nwbfile,
            recording=self.analyzer_recless_recording,
        )
        # now we set new channel groups to mimic a different probe and call the function again
        self.analyzer_recless_recording.set_channel_groups([1] * len(self.analyzer_recless_recording.channel_ids))
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.analyzer_recless,
            nwbfile=self.nwbfile,
            recording=self.analyzer_recless_recording,
        )
        # check that we have 2 groups
        self.assertEqual(len(self.nwbfile.electrode_groups), 2)
        self.assertEqual(len(np.unique(self.nwbfile.electrodes["group_name"])), 2)
        # check that we have correct number of units
        self.assertEqual(len(self.nwbfile.units), 2 * len(self.analyzer_recless.unit_ids))
        # check electrode regions of units
        for row in self.nwbfile.units.id:
            if row < len(self.analyzer_recless.unit_ids):
                np.testing.assert_array_equal(self.nwbfile.units[row].electrodes.values[0], [0, 1, 2, 3])
            else:
                np.testing.assert_array_equal(self.nwbfile.units[row].electrodes.values[0], [4, 5, 6, 7])

        # reset original channel groups
        self.analyzer_recless_recording.set_channel_groups(original_channel_groups)

    def test_write_multiple_probes_with_electrical_series(self):
        """This test that the analyzer is written to different electrode groups"""
        # we write the first set of waveforms as belonging to group 0
        recording = self.single_segment_analyzer.recording
        original_channel_groups = recording.get_channel_groups()
        self.single_segment_analyzer.recording.set_channel_groups([0] * len(recording.channel_ids))
        metadata = dict(
            Ecephys=dict(
                ElectricalSeriesRaw1=dict(name="ElectricalSeriesRaw1", description="raw series"),
                ElectricalSeriesRaw2=dict(name="ElectricalSeriesRaw2", description="lfp series"),
            )
        )
        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=self.nwbfile,
            metadata=metadata,
            es_key="ElectricalSeriesRaw1",
        )
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.single_segment_analyzer,
            nwbfile=self.nwbfile,
            metadata=metadata,
        )
        self.assertEqual(len(self.nwbfile.electrodes), len(recording.channel_ids))
        self.assertIn("ElectricalSeriesRaw1", self.nwbfile.acquisition)

        # now we set new channel groups to mimic a different probe and call the function again
        self.single_segment_analyzer.recording.set_channel_groups([1] * len(recording.channel_ids))
        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=self.nwbfile,
            metadata=metadata,
            es_key="ElectricalSeriesRaw2",
        )
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.single_segment_analyzer,
            nwbfile=self.nwbfile,
            metadata=metadata,
        )
        # check that we have 2 groups
        self.assertEqual(len(self.nwbfile.electrode_groups), 2)
        self.assertEqual(len(np.unique(self.nwbfile.electrodes["group_name"])), 2)
        self.assertIn("ElectricalSeriesRaw1", self.nwbfile.acquisition)
        self.assertIn("ElectricalSeriesRaw2", self.nwbfile.acquisition)
        self.assertEqual(len(self.nwbfile.electrodes), 2 * len(recording.channel_ids))

        # check that we have correct number of units
        self.assertEqual(len(self.nwbfile.units), 2 * len(self.analyzer_recless.unit_ids))
        # check electrode regions of units
        for row in self.nwbfile.units.id:
            if row < len(self.analyzer_recless.unit_ids):
                np.testing.assert_array_equal(self.nwbfile.units[row].electrodes.values[0], [0, 1, 2, 3])
            else:
                np.testing.assert_array_equal(self.nwbfile.units[row].electrodes.values[0], [4, 5, 6, 7])

        # reset original channel groups
        self.single_segment_analyzer.recording.set_channel_groups(original_channel_groups)

    def test_missing_electrode_group(self):
        """This tests that analyzer is correctly written even if the 'group' property is not available"""
        groups = self.single_segment_analyzer.recording.get_channel_groups()
        self.single_segment_analyzer.recording.delete_property("group")
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.single_segment_analyzer,
            nwbfile=self.nwbfile,
        )
        self.single_segment_analyzer.recording.set_channel_groups(groups)

    def test_group_name_property(self):
        """This tests that the 'group_name' property is correctly used to instantiate electrode groups"""
        num_channels = len(self.single_segment_analyzer.recording.channel_ids)
        self.single_segment_analyzer.recording.set_property("group_name", ["my-fancy-group"] * num_channels)
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.single_segment_analyzer,
            nwbfile=self.nwbfile,
        )
        self.assertIn("my-fancy-group", self.nwbfile.electrode_groups)
        self.assertEqual(len(self.nwbfile.electrode_groups), 1)
        self.single_segment_analyzer.recording.delete_property("group_name")

    def test_units_table_name(self):
        """This tests the units naming exception"""
        units_table_metadata_key = "canonical_units_table"
        metadata = {"Ecephys": {"UnitsTables": {units_table_metadata_key: {"name": "units1"}}}}
        expected_error = re.escape(
            f"metadata['Ecephys']['UnitsTables']['{units_table_metadata_key}'] names the table 'units1', but the "
            "canonical units table is nwbfile.units, which is always named 'units'. Remove 'name' from the entry, or "
            "declare a table with another name under another key in metadata['Ecephys']['UnitsTables']."
        )
        with pytest.raises(ValueError, match=expected_error):
            add_sorting_analyzer_to_nwbfile(
                sorting_analyzer=self.single_segment_analyzer,
                nwbfile=self.nwbfile,
                metadata=metadata,
            )

    @pytest.mark.filterwarnings("ignore::UserWarning:spikeinterface\\..*")
    @pytest.mark.filterwarnings("ignore::DeprecationWarning:spikeinterface\\..*")
    def test_analyzer_channel_sliced(self):
        """This tests that the analyzer is written appropriately when the recording has been channel-sliced"""
        add_recording_to_nwbfile(
            recording=self.analyzer_rec_sliced,
            nwbfile=self.nwbfile,
        )
        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=self.analyzer_channel_sliced,
            nwbfile=self.nwbfile,
            recording=self.analyzer_rec_sliced,
        )
        self._test_analyzer_write(self.analyzer_channel_sliced, self.nwbfile, test_properties=True)
        # check unit electrodes are all in the sliced channels
        self.assertEqual(len(self.nwbfile.electrodes), len(self.analyzer_rec_sliced.channel_ids))
        for unit_index, _ in enumerate(self.nwbfile.units.id):
            electrode_indices = self.nwbfile.units[unit_index].electrodes.values[0]
            electrode_channels = self.nwbfile.electrodes[electrode_indices]["channel_name"].tolist()
            for ch_name in electrode_channels:
                self.assertIn(ch_name, self.analyzer_rec_sliced.channel_ids)
        self.assertIn("ElectricalSeries", self.nwbfile.acquisition)

    def test_analyzer_channels_missing_from_the_recording(self):
        """A recording that lacks channels of the analyzer cannot say which electrodes its waveforms are on."""
        with pytest.raises(ValueError, match=re.escape("channels ['1'] are not in the recording")):
            add_sorting_analyzer_to_nwbfile(
                sorting_analyzer=self.single_segment_analyzer,
                nwbfile=self.nwbfile,
                recording=self.analyzer_rec_sliced,
            )
        assert self.nwbfile.electrodes is None


@pytest.mark.parametrize("channel_ids", [["0", "2", "3"], ["3", "1", "0", "2"]], ids=["channel_removed", "reordered"])
def test_sorting_analyzer_electrodes_follow_its_channels(channel_ids):
    """The electrodes of a unit are the channels of its waveforms, also when the file holds the raw recording."""
    from spikeinterface import create_sorting_analyzer

    raw_recording, sorting = generate_ground_truth_recording(num_channels=4, durations=[3.0])
    raw_recording.annotate(is_filtered=True)
    sorting.delete_property("gt_unit_locations")
    if "main_channel_id" in sorting.get_property_keys():
        sorting.delete_property("main_channel_id")

    analyzer = create_sorting_analyzer(sorting, raw_recording.select_channels(channel_ids), sparse=False)
    analyzer.compute(["random_spikes", "templates"])

    nwbfile = NWBFile(
        session_description="session_description1", identifier="file_id1", session_start_time=testing_session_time
    )
    add_recording_to_nwbfile(recording=raw_recording, nwbfile=nwbfile)
    add_sorting_analyzer_to_nwbfile(sorting_analyzer=analyzer, nwbfile=nwbfile)

    assert len(nwbfile.electrodes) == 4
    for unit_index in range(len(nwbfile.units)):
        assert nwbfile.units["electrodes"][unit_index]["channel_name"].tolist() == channel_ids
        assert nwbfile.units["waveform_mean"][unit_index].shape[1] == len(channel_ids)


@pytest.mark.parametrize("return_in_uV, expected_unit", [(True, "microvolts"), (False, "a.u.")])
def test_sorting_analyzer_waveform_metadata(tmp_path, return_in_uV, expected_unit):
    """The rate, unit and alignment point of the analyzer's templates reach the file."""
    from spikeinterface import create_sorting_analyzer

    recording, sorting = generate_ground_truth_recording(num_channels=4, durations=[3.0])
    recording.annotate(is_filtered=True)
    sorting.delete_property("gt_unit_locations")
    if "main_channel_id" in sorting.get_property_keys():
        sorting.delete_property("main_channel_id")

    analyzer = create_sorting_analyzer(sorting, recording, sparse=False, return_in_uV=return_in_uV)
    analyzer.compute("random_spikes")
    # 0.6 rather than the 1.0 default, so an alignment point that is not read off the analyzer cannot pass.
    analyzer.compute("templates", ms_before=0.6, ms_after=1.4)

    nwbfile = NWBFile(
        session_description="session_description1", identifier="file_id1", session_start_time=testing_session_time
    )
    add_sorting_analyzer_to_nwbfile(sorting_analyzer=analyzer, nwbfile=nwbfile)

    assert nwbfile.units.waveform_rate == analyzer.sampling_frequency
    assert nwbfile.units.waveform_unit == expected_unit
    assert nwbfile.units.waveform_time_before_peak_in_ms == 0.6

    nwbfile_path = tmp_path / "analyzer_waveform_metadata.nwb"
    with NWBHDF5IO(nwbfile_path, mode="w") as io:
        io.write(nwbfile)
    read_units_table = read_nwb(nwbfile_path).units
    assert read_units_table.waveform_rate == analyzer.sampling_frequency
    assert read_units_table.waveform_unit == expected_unit
    assert read_units_table.waveform_time_before_peak_in_ms == 0.6


def test_stub_recording_with_t_start():
    """Test that the _stub recording functionality does not fail when it has a start time. See issue #1355"""
    recording = generate_recording(durations=[1.0])
    recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
    recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
    recording.shift_times(2.0)

    _stub_recording(recording=recording)


class TestAddRecording:
    """Tests for the ecephys pipeline entry point ``add_recording_to_nwbfile``."""

    def test_basic(self):
        """Test expected values for no metadata specification."""
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        nwbfile = mock_NWBFile()

        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
        )

        defaults = _get_ecephys_metadata_placeholders()
        default_key = "default_metadata_key"
        device_meta = defaults["Devices"][default_key]
        group_meta = defaults["Ecephys"]["ElectrodeGroups"][default_key]

        assert device_meta["name"] in nwbfile.devices
        device = nwbfile.devices[device_meta["name"]]

        channel_group_names = {str(group) for group in recording.get_channel_groups()}
        assert channel_group_names.issubset(nwbfile.electrode_groups)
        for group_name in channel_group_names:
            group = nwbfile.electrode_groups[group_name]
            assert group.device is device
            assert group.location == group_meta["location"]

        # The ElectricalSeries name comes from ``_add_recording_segment_to_nwbfile``'s
        # per-``write_as`` defaults, not the placeholder factory.
        assert "ElectricalSeries" in nwbfile.acquisition
        assert len(nwbfile.electrodes) == recording.get_num_channels()

    def test_physical_units_writes_single_series_with_heterogeneous_offset(self):
        """`data_representation='physical_units'` folds each channel's gain and offset into float
        data, so channels with heterogeneous offsets fit in one ElectricalSeries."""
        recording = generate_recording(num_channels=5, durations=[0.1])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        recording = recording.rename_channels(new_channel_ids=["a", "b", "c", "d", "e"])
        recording.set_channel_gains(gains=[1.0, 1.0, 2.0, 2.0, 3.0])
        recording.set_channel_offsets(offsets=[0.0, 0.0, 1.0, 1.0, 2.0])  # heterogeneous offsets

        nwbfile = mock_NWBFile()
        add_recording_to_nwbfile(
            recording=recording, nwbfile=nwbfile, iterator_type=None, data_representation="physical_units"
        )

        electrical_series = nwbfile.acquisition["ElectricalSeries"]
        # The heterogeneous offsets are folded into the data: one series, scalar offset 0, only the
        # microvolt-to-volt conversion, and no per-channel channel_conversion.
        assert electrical_series.offset == 0.0
        assert electrical_series.conversion == 1e-6
        assert electrical_series.channel_conversion is None

        stored_data = electrical_series.data[:]
        assert np.issubdtype(stored_data.dtype, np.floating)
        assert stored_data.shape[1] == 5  # all five channels in a single series
        expected_microvolts = recording.get_traces(segment_index=0, return_in_uV=True)
        np.testing.assert_array_almost_equal(stored_data, expected_microvolts)

    def test_physical_units_error_points_to_option_on_heterogeneous_offset(self):
        """The default (`digital_counts`) still rejects heterogeneous offsets, and the error points
        the user at the `physical_units` option."""
        recording = generate_recording(num_channels=5, durations=[0.1])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        recording.set_channel_gains(gains=[1, 1, 1, 1, 1])
        recording.set_channel_offsets(offsets=[0, 0, 1, 1, 2])  # heterogeneous offsets

        nwbfile = mock_NWBFile()
        expected_error_msg = (
            "A single ElectricalSeries can store only one scalar offset. If these channels are all the same "
            "kind of signal and the offsets come from per-channel scaling, pass "
            "data_representation='physical_units' to add_recording_to_nwbfile to write them as one series "
            "(this folds each channel's offset into the data and writes float physical values). If the "
            "channels carrying the odd offsets are not electrode channels, drop them with "
            "recording.remove_channels(remove_channel_ids=[...]) and write them as TimeSeries instead. "
            "See https://neuroconv.readthedocs.io/en/main/how_to/handle_heterogeneous_offsets.html"
        )
        with pytest.raises(ValueError, match=re.escape(expected_error_msg)):
            add_recording_to_nwbfile(recording=recording, nwbfile=nwbfile, iterator_type=None)

    def test_physical_units_requires_scaleable_traces(self):
        """`physical_units` needs gains and offsets on the recording; without them it errors clearly,
        and it does so before anything is written, so a caller that catches the error is not left
        with the devices, groups and electrodes of a series that never arrives."""
        traces = np.ones(shape=(10, 3), dtype="float32")
        recording = NumpyRecording(traces_list=[traces], sampling_frequency=1000.0)  # no gains/offsets

        nwbfile = mock_NWBFile()
        expected_error_msg = (
            "data_representation='physical_units' requires the recording to have gains and offsets "
            "to convert the samples to microvolts, but this recording has none."
        )
        with pytest.raises(ValueError, match=re.escape(expected_error_msg)):
            add_recording_to_nwbfile(recording=recording, nwbfile=nwbfile, data_representation="physical_units")

        assert len(nwbfile.devices) == 0
        assert len(nwbfile.electrode_groups) == 0
        assert nwbfile.electrodes is None

    def test_physical_units_stores_float_values_through_the_default_iterator(self, tmp_path):
        """`physical_units` on the default (`v2`) iterator writes the physical values themselves.

        The dataset used to be allocated as the recording's own integer dtype while the iterator
        yielded scaled floats, so every value was cast back on write and truncated toward zero.
        """
        traces = np.array([[100, -3], [7, 2000]], dtype="int16")
        recording = NumpyRecording(traces_list=[traces], sampling_frequency=1000.0)
        recording.set_channel_gains(gains=[0.195, 0.195])  # fractional, so a cast to int is visible
        recording.set_channel_offsets(offsets=[0.0, 0.0])

        nwbfile = mock_NWBFile()
        add_recording_to_nwbfile(recording=recording, nwbfile=nwbfile, data_representation="physical_units")

        nwbfile_path = tmp_path / "physical_units.nwb"
        with NWBHDF5IO(path=nwbfile_path, mode="w") as io:
            io.write(nwbfile)

        stored_data = read_nwb(nwbfile_path).acquisition["ElectricalSeries"].data
        assert stored_data.dtype == np.dtype("float32")
        np.testing.assert_array_equal(stored_data[:], traces * np.float32(0.195))

    def test_scaled_chunk_shape_is_sized_on_the_dtype_written(self):
        """The chunk budget is in bytes, so sizing it on the recording's int16 while writing float32
        would put four times the requested megabytes in every chunk."""
        traces = np.ones(shape=(20_000, 4), dtype="int16")
        recording = NumpyRecording(traces_list=[traces], sampling_frequency=1000.0)
        recording.set_channel_gains(gains=[0.195] * 4)
        recording.set_channel_offsets(offsets=[0.0] * 4)

        chunk_mb = 0.01
        iterator = SpikeInterfaceRecordingDataChunkIterator(recording=recording, return_in_uV=True, chunk_mb=chunk_mb)

        chunk_bytes = np.prod(iterator.chunk_shape) * iterator._get_dtype().itemsize
        assert chunk_bytes <= chunk_mb * 1e6

    def test_electrical_series_chunk_shape_is_integers_when_the_budget_is_smaller_than_the_recording(self):
        chunk_shape = get_electrical_series_chunk_shape(
            number_of_channels=384, number_of_frames=30_000 * 3_600, dtype=np.dtype("int16"), chunk_mb=10.0
        )
        assert chunk_shape == (78_125, 64)
        assert all(type(size) is int for size in chunk_shape)

    def test_full_metadata_specification(self):
        """User-supplied fields land on every created object and the cross-links resolve.

        Verifies the whole chain: Devices entry to Device object, ElectrodeGroups entry to
        ElectrodeGroup linked to the right device, ElectricalSeries entry to ElectricalSeries
        in acquisition, and each electrodes-table row linked back to the same group.
        """
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        nwbfile = mock_NWBFile()

        metadata = {
            "Devices": {
                "probe_a": {
                    "name": "Neuropixels 1.0",
                    "description": "IMEC Neuropixels 1.0 probe",
                },
            },
            "Ecephys": {
                "ElectrodeGroups": {
                    "probe_a": {
                        "name": "0",
                        "description": "Shank 0",
                        "location": "V1",
                        "device_metadata_key": "probe_a",
                    },
                },
                "ElectricalSeries": {
                    "probe_a": {
                        "name": "ElectricalSeriesAP",
                        "description": "Raw AP traces",
                    },
                },
            },
        }

        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="probe_a",
            iterator_type=None,
        )

        # Exactly one of each entity, nothing extra
        assert len(nwbfile.devices) == 1
        assert len(nwbfile.electrode_groups) == 1
        assert len(nwbfile.acquisition) == 1

        # Device created with user-supplied name and description
        device = nwbfile.devices["Neuropixels 1.0"]
        assert device.name == "Neuropixels 1.0"
        assert device.description == "IMEC Neuropixels 1.0 probe"

        # ElectrodeGroup created with user-supplied fields, linked to the right device
        group = nwbfile.electrode_groups["0"]
        assert group.name == "0"
        assert group.description == "Shank 0"
        assert group.location == "V1"
        assert group.device is device

        # ElectricalSeries lives in acquisition (parent_container="acquisition" default), user fields applied
        series = nwbfile.acquisition["ElectricalSeriesAP"]
        assert series.name == "ElectricalSeriesAP"
        assert series.description == "Raw AP traces"

        # Series references the electrodes table; each row links to the same group
        assert series.electrodes.table is nwbfile.electrodes
        electrodes_df = nwbfile.electrodes.to_dataframe()
        assert len(electrodes_df) == recording.get_num_channels()
        assert all(row_group is group for row_group in electrodes_df["group"])
        assert electrodes_df["group_name"].tolist() == ["0"] * recording.get_num_channels()

    def test_missing_device_metadata_key_falls_back_to_default(self):
        """Electrode group entries without device_metadata_key get a default device.

        The recording's generated probe names no model, so it earns no ``DeviceModel`` and the group
        falls past the probe tier. This is the shape Biocam and Maxwell attach, a manufacturer and no
        part number."""
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        nwbfile = mock_NWBFile()

        channel_groups = sorted({str(group) for group in recording.get_channel_groups()})
        metadata = {
            "Devices": {},
            "Ecephys": {
                "ElectrodeGroups": {
                    channel_groups[0]: {
                        "name": channel_groups[0],
                        "description": "a group",
                        "location": "unknown",
                    },
                },
                "ElectricalSeries": {
                    "series": {"name": "ElectricalSeries", "description": "acq"},
                },
            },
        }

        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="series",
            iterator_type=None,
        )

        default_device_metadata = _get_ecephys_metadata_placeholders()["Devices"]["default_metadata_key"]
        device = nwbfile.devices[default_device_metadata["name"]]
        assert nwbfile.electrode_groups[channel_groups[0]].device is device
        assert len(nwbfile.device_models) == 0

    def test_shared_device_two_recordings(self):
        """Two recordings pointing at the same Devices entry share one device."""
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        nwbfile = mock_NWBFile()

        metadata = {
            "Devices": {
                "shared_probe": {"name": "SharedProbe", "description": "one probe"},
            },
            "Ecephys": {
                "ElectrodeGroups": {
                    "shared_probe": {
                        "name": "0",
                        "description": "shared group",
                        "location": "unknown",
                        "device_metadata_key": "shared_probe",
                    },
                },
                "ElectricalSeries": {
                    "ap_band": {"name": "ElectricalSeriesAP", "description": "AP"},
                    "lf_band": {"name": "ElectricalSeriesLF", "description": "LF"},
                },
            },
        }

        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="ap_band",
            iterator_type=None,
        )
        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="lf_band",
            iterator_type=None,
        )

        # Device, electrode group, and electrodes-table rows are all de-duplicated across calls:
        # the second recording's channels resolve to the existing rows rather than appending duplicates.
        assert list(nwbfile.devices.keys()) == ["SharedProbe"]
        device = nwbfile.devices["SharedProbe"]

        assert list(nwbfile.electrode_groups.keys()) == ["0"]
        group = nwbfile.electrode_groups["0"]
        assert group.device is device

        assert "ElectricalSeriesAP" in nwbfile.acquisition
        assert "ElectricalSeriesLF" in nwbfile.acquisition
        series_ap = nwbfile.acquisition["ElectricalSeriesAP"]
        series_lf = nwbfile.acquisition["ElectricalSeriesLF"]
        assert series_ap.electrodes.table is nwbfile.electrodes
        assert series_lf.electrodes.table is nwbfile.electrodes

        # Same recording, same channels, same group → existing rows reused, not duplicated.
        assert len(nwbfile.electrodes) == recording.get_num_channels()
        electrodes_df = nwbfile.electrodes.to_dataframe()
        assert all(row_group is group for row_group in electrodes_df["group"])

    def test_device_model_is_written_and_linked(self):
        """A device reached from an electrode group can name its model with ``device_model_metadata_key``.
        The model is resolved against ``metadata["DeviceModels"]``, so the whole metadata has to reach the
        device writer, not just the ``Devices`` registry."""
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        nwbfile = mock_NWBFile()

        channel_groups = sorted({str(group) for group in recording.get_channel_groups()})
        metadata = {
            "DeviceModels": {
                "utah_array_model": {"name": "UtahArray96", "manufacturer": "Blackrock Neurotech"},
            },
            "Devices": {
                "utah_array": {"name": "UtahArrayM1", "device_model_metadata_key": "utah_array_model"},
            },
            "Ecephys": {
                "ElectrodeGroups": {
                    "m1": {
                        "name": channel_groups[0],
                        "description": "a group",
                        "location": "M1",
                        "device_metadata_key": "utah_array",
                    },
                },
                "ElectricalSeries": {"series": {"name": "ElectricalSeries", "description": "acq"}},
            },
        }

        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="series",
            iterator_type=None,
        )

        device = nwbfile.devices["UtahArrayM1"]
        assert nwbfile.electrode_groups[channel_groups[0]].device is device
        assert device.model is nwbfile.device_models["UtahArray96"]
        assert device.model.manufacturer == "Blackrock Neurotech"

    def test_caller_metadata_is_not_mutated(self):
        """The write path reads the caller's metadata and never writes back into it, so the same dictionary
        can be reused across calls. Nothing else pins this on the ecephys path, which now hands its
        ``metadata`` straight down to the device writer rather than a private copy."""
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        nwbfile = mock_NWBFile()

        channel_groups = sorted({str(group) for group in recording.get_channel_groups()})
        metadata = {
            "DeviceModels": {"probe_model": {"name": "ProbeModel", "manufacturer": "ACME"}},
            "Devices": {"probe": {"name": "Probe", "device_model_metadata_key": "probe_model"}},
            "Ecephys": {
                "ElectrodeGroups": {
                    "shank": {"name": channel_groups[0], "device_metadata_key": "probe"},
                },
                "ElectricalSeries": {"series": {"name": "ElectricalSeries", "description": "acq"}},
            },
        }
        metadata_before = deepcopy(metadata)

        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="series",
            iterator_type=None,
        )

        assert metadata == metadata_before

    def test_missing_electrode_group_fields_are_defaulted(self):
        """An electrode group entry that omits description/location is not rejected; the write path fills
        those required NWB fields from the default template instead of raising, so an interface can
        provide just a name and a device link."""
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        nwbfile = mock_NWBFile()

        channel_groups = sorted({str(group) for group in recording.get_channel_groups()})
        metadata = {
            "Devices": {"d": {"name": "Device"}},
            "Ecephys": {
                "ElectrodeGroups": {
                    channel_groups[0]: {
                        "name": channel_groups[0],
                        # description and location intentionally omitted -> defaulted at write time
                        "device_metadata_key": "d",
                    },
                },
                "ElectricalSeries": {
                    "series": {"name": "ElectricalSeries", "description": "acq"},
                },
            },
        }

        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="series",
            iterator_type=None,
        )

        group = nwbfile.electrode_groups[channel_groups[0]]
        assert group.description == "no description"
        assert group.location == "unknown"
        assert group.device.name == "Device"

    def test_missing_metadata_key_raises(self):
        """An unknown metadata_key raises with the available keys listed."""
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        nwbfile = mock_NWBFile()

        metadata = _get_ecephys_metadata_placeholders()
        metadata["Ecephys"]["ElectricalSeries"] = {"known_key": {"name": "ElectricalSeries"}}

        expected_error = re.escape(
            "metadata_key 'missing_key' was not found in metadata['Ecephys']['ElectricalSeries']. Available keys "
            "are:\n['known_key']"
        )
        with pytest.raises(ValueError, match=expected_error):
            add_recording_to_nwbfile(
                recording=recording,
                nwbfile=nwbfile,
                metadata=metadata,
                metadata_key="missing_key",
                iterator_type=None,
            )

    def test_metadata_passed_without_metadata_key_raises(self):
        """Passing metadata without a metadata_key raises.

        ``metadata_key`` selects which ``ElectricalSeries`` entry to write, so it is required
        whenever metadata is passed. The only metadata-free path is passing no metadata at all,
        which writes the recording with default metadata.
        """
        recording = generate_recording()
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        nwbfile = mock_NWBFile()

        metadata = {"Ecephys": {"ElectricalSeries": {"my_key": {"name": "ElectricalSeries"}}}}

        expected_error = re.escape(
            "Metadata was passed but no `metadata_key` was provided. `metadata_key` selects which "
            "`metadata['Ecephys']['ElectricalSeries']` entry to write, so it is required whenever "
            "metadata is passed. To write the recording with default metadata, pass no metadata at all."
        )
        with pytest.raises(ValueError, match=expected_error):
            add_recording_to_nwbfile(recording=recording, nwbfile=nwbfile, metadata=metadata)

    def test_timing_in_the_entry_is_deprecated(self):
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        nwbfile = mock_NWBFile()

        metadata = _get_ecephys_metadata_placeholders()
        metadata["Ecephys"]["ElectricalSeries"] = {"series": {"name": "ElectricalSeries", "starting_time": 5.0}}

        expected_warning = re.escape(
            "metadata['Ecephys']['ElectricalSeries']['series'] sets ['starting_time'], which the writer computes "
            "from the recording."
        )
        with pytest.warns(FutureWarning, match=expected_warning):
            add_recording_to_nwbfile(
                recording=recording, nwbfile=nwbfile, metadata=metadata, metadata_key="series", iterator_type=None
            )

    def test_metadata_not_mutated(self):
        """add_recording_to_nwbfile does not mutate the input metadata dict."""
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        nwbfile = mock_NWBFile()

        channel_group_name = str(recording.get_channel_groups()[0])
        metadata = {
            "DeviceModels": {
                "neuropixels_1_0": {
                    "name": "Neuropixels 1.0",
                    "manufacturer": "IMEC",
                },
            },
            "Devices": {
                "probe_a": {
                    "name": "Neuropixels 1.0",
                    "description": "IMEC Neuropixels 1.0 probe",
                    "device_model_metadata_key": "neuropixels_1_0",
                },
            },
            "Ecephys": {
                "ElectrodeGroups": {
                    "probe_a": {
                        "name": channel_group_name,
                        "description": "Shank 0",
                        "location": "V1",
                        "device_metadata_key": "probe_a",
                    },
                },
                "ElectricalSeries": {
                    "probe_a": {
                        "name": "ElectricalSeriesAP",
                        "description": "Raw AP traces",
                    },
                },
            },
        }
        metadata_before = deepcopy(metadata)

        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="probe_a",
            iterator_type=None,
        )

        assert metadata == metadata_before, "Metadata was mutated"

    def test_metadata_not_mutated_when_generating_defaults(self):
        """Automatic addition of required fields for unspecified metadata must not modify the caller's metadata.

        Regression test for the case the sibling ``test_metadata_not_mutated`` does not cover:
        there every component is specified, whereas here the recording's channel groups are left
        unspecified so the pipeline has to generate defaults for them. Generating those defaults
        must leave the input metadata unchanged, so a dict reused across interfaces is never
        silently altered.
        """
        recording = generate_recording(sampling_frequency=1.0, num_channels=3, durations=[3.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        nwbfile = mock_NWBFile()

        # A user who has not annotated the probe simply omits ElectrodeGroups (and Devices)
        # rather than passing empty dicts. Every channel group then falls to the auto path,
        # and a mutation would materialize a "Devices" key the user never wrote.
        metadata = {
            "Ecephys": {
                "ElectricalSeries": {"session": {"name": "ElectricalSeries", "description": "raw"}},
            },
        }
        metadata_before = deepcopy(metadata)

        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="session",
            iterator_type=None,
        )

        assert metadata == metadata_before, "Metadata was mutated on the default-generation path"

    def test_partially_specified_electrode_groups(self):
        """Specified and default-generated electrode groups coexist correctly in one call.

        A recording can have some channel groups the user annotated and others they left
        unspecified. The specified groups must keep their user fields and device; the unspecified
        groups must get defaults; and every channel must map to its correct group.
        """
        recording = generate_recording(sampling_frequency=1.0, num_channels=4, durations=[1.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        recording.set_channel_groups([0, 0, 1, 1])
        nwbfile = mock_NWBFile()

        metadata = {
            "Devices": {
                "v1_probe": {"name": "V1 Probe", "description": "annotated probe"},
            },
            "Ecephys": {
                "ElectrodeGroups": {
                    # Only group "0" is described; group "1" is left to the default-generation path.
                    "v1_probe": {
                        "name": "0",
                        "description": "V1 shank",
                        "location": "V1",
                        "device_metadata_key": "v1_probe",
                    },
                },
                "ElectricalSeries": {
                    "session": {"name": "ElectricalSeries", "description": "raw"},
                },
            },
        }

        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="session",
            iterator_type=None,
        )

        defaults = _get_ecephys_metadata_placeholders()
        default_device_name = defaults["Devices"]["default_metadata_key"]["name"]
        default_location = defaults["Ecephys"]["ElectrodeGroups"]["default_metadata_key"]["location"]

        # The user device and the default device coexist.
        assert set(nwbfile.devices) == {"V1 Probe", default_device_name}

        # The specified group keeps its fields and its device.
        group_user = nwbfile.electrode_groups["0"]
        assert group_user.location == "V1"
        assert group_user.device is nwbfile.devices["V1 Probe"]

        # The unspecified group is generated with defaults and the default device.
        group_default = nwbfile.electrode_groups["1"]
        assert group_default.location == default_location
        assert group_default.device is nwbfile.devices[default_device_name]

        # Every channel maps to the right group.
        electrodes_df = nwbfile.electrodes.to_dataframe()
        assert electrodes_df["group_name"].tolist() == ["0", "0", "1", "1"]
        expected_groups = [group_user, group_user, group_default, group_default]
        assert list(electrodes_df["group"]) == expected_groups

    def test_multiple_devices(self):
        """Channels split across two devices, each its own ElectrodeGroup.

        Mirrors the Intan-style multi-headstage scenario documented in
        docs/how_to/annotate_ecephys_metadata.rst, where a single recording carries
        channels from physically distinct probes. Here we represent that purely at the
        metadata level (two Devices entries, two ElectrodeGroups, channels assigned via
        ``set_channel_groups``); no probeinterface probe is attached to the recording.
        """
        recording = generate_recording(sampling_frequency=1.0, num_channels=4, durations=[1.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        recording.set_channel_groups([0, 0, 1, 1])
        nwbfile = mock_NWBFile()

        metadata = {
            "Devices": {
                "v1_probe": {"name": "NeuropixelsV1", "description": "V1 probe"},
                "hpc_probe": {"name": "NeuropixelsHPC", "description": "HPC probe"},
            },
            "Ecephys": {
                "ElectrodeGroups": {
                    "v1_probe": {
                        "name": "0",
                        "description": "Port A probe",
                        "location": "V1",
                        "device_metadata_key": "v1_probe",
                    },
                    "hpc_probe": {
                        "name": "1",
                        "description": "Port B probe",
                        "location": "CA1",
                        "device_metadata_key": "hpc_probe",
                    },
                },
                "ElectricalSeries": {
                    "session": {"name": "ElectricalSeries", "description": "raw"},
                },
            },
        }

        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="session",
            iterator_type=None,
        )

        assert set(nwbfile.devices) == {"NeuropixelsV1", "NeuropixelsHPC"}
        assert set(nwbfile.electrode_groups) == {"0", "1"}
        group_v1 = nwbfile.electrode_groups["0"]
        group_hpc = nwbfile.electrode_groups["1"]
        assert group_v1.device is nwbfile.devices["NeuropixelsV1"]
        assert group_hpc.device is nwbfile.devices["NeuropixelsHPC"]

        # ElectricalSeries lives in acquisition, references the shared electrodes table.
        assert "ElectricalSeries" in nwbfile.acquisition
        series = nwbfile.acquisition["ElectricalSeries"]
        assert series.name == "ElectricalSeries"
        assert series.description == "raw"
        assert series.electrodes.table is nwbfile.electrodes

        # Each row's group_name column maps to the right channel group, and each row's
        # group object reference points at the matching ElectrodeGroup.
        electrodes_df = nwbfile.electrodes.to_dataframe()
        assert electrodes_df["group_name"].tolist() == ["0", "0", "1", "1"]
        expected_row_groups = [group_v1, group_v1, group_hpc, group_hpc]
        assert list(electrodes_df["group"]) == expected_row_groups

    def test_multiple_groups_share_one_device(self):
        """Multiple ElectrodeGroups entries reference the same Devices entry.

        Mirrors the NeuroNexus A4x8-style scenario documented in
        docs/how_to/annotate_ecephys_metadata.rst, where one physical multi-shank probe
        is described as one Devices entry plus N ElectrodeGroups entries all sharing the
        same ``device_metadata_key``. As with ``test_multiple_devices``, no probeinterface
        probe is attached; only the metadata representation is exercised.
        """
        recording = generate_recording(sampling_frequency=1.0, num_channels=4, durations=[1.0])
        recording.set_channel_gains(gains=[1.0] * recording.get_num_channels())
        recording.set_channel_offsets(offsets=[0.0] * recording.get_num_channels())
        recording.set_channel_groups([0, 1, 2, 3])
        nwbfile = mock_NWBFile()

        probe_key = "a4x8_probe"
        metadata = {
            "Devices": {
                probe_key: {
                    "name": "A4x8",
                    "description": "NeuroNexus A4x8 silicon probe",
                },
            },
            "Ecephys": {
                "ElectrodeGroups": {
                    f"shank_{shank_index}": {
                        "name": str(shank_index),
                        "description": f"Shank {shank_index}",
                        "location": "CA1",
                        "device_metadata_key": probe_key,
                    }
                    for shank_index in range(4)
                },
                "ElectricalSeries": {
                    "session": {"name": "ElectricalSeries", "description": "raw"},
                },
            },
        }

        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key="session",
            iterator_type=None,
        )

        # One device shared by four electrode groups (each group's device link must point at
        # the same Python object, not just at devices with the same name).
        assert list(nwbfile.devices) == ["A4x8"]
        device = nwbfile.devices["A4x8"]
        assert set(nwbfile.electrode_groups) == {"0", "1", "2", "3"}
        shank_groups = [nwbfile.electrode_groups[str(i)] for i in range(4)]
        for group in shank_groups:
            assert group.device is device

        # ElectricalSeries lives in acquisition, references the shared electrodes table.
        assert "ElectricalSeries" in nwbfile.acquisition
        series = nwbfile.acquisition["ElectricalSeries"]
        assert series.name == "ElectricalSeries"
        assert series.description == "raw"
        assert series.electrodes.table is nwbfile.electrodes

        # Each channel goes into its own shank: group_name string and group object both correct.
        electrodes_df = nwbfile.electrodes.to_dataframe()
        assert electrodes_df["group_name"].tolist() == ["0", "1", "2", "3"]
        assert list(electrodes_df["group"]) == shank_groups


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("backend", ["hdf5", "zarr"])
def test_write_recording_to_nwbfile_append_on_disk(tmp_path, backend):
    """The append branch reads the backend off the file, so it is reached without naming one."""
    from neuroconv.tools.spikeinterface import write_recording_to_nwbfile

    nwbfile_path = tmp_path / ("recording.nwb" if backend == "hdf5" else "recording.nwb.zarr")
    metadata = dict(NWBFile=dict(session_start_time=datetime.now().astimezone()))

    first_recording = generate_recording(num_channels=2, durations=[0.1])
    write_recording_to_nwbfile(recording=first_recording, nwbfile_path=nwbfile_path, metadata=metadata, backend=backend)

    # The appended recording goes to a different container so it does not collide with the first one.
    second_recording = generate_recording(num_channels=2, durations=[0.1])
    write_recording_to_nwbfile(
        recording=second_recording,
        nwbfile_path=nwbfile_path,
        parent_container="processing/LFP",
        append_on_disk_nwbfile=True,
    )

    expected_io_class = "NWBHDF5IO" if backend == "hdf5" else "NWBZarrIO"
    nwbfile = read_nwb(nwbfile_path)
    assert type(nwbfile.read_io).__name__ == expected_io_class
    assert "ElectricalSeries" in nwbfile.acquisition
    assert "LFP" in nwbfile.processing["ecephys"].data_interfaces
    nwbfile.read_io.close()


class TestSortingWithoutUnits:
    """A sorting holding no unit has nothing to put in a units table."""

    @staticmethod
    def _sorting(unit_ids=None):
        """A sorting with no spikes at all, holding the unit ids it is given."""
        return NumpySorting.from_samples_and_labels(
            samples_list=[np.array([], dtype="int64")],
            labels_list=[np.array([], dtype="int64")],
            sampling_frequency=30_000.0,
            unit_ids=unit_ids,
        )

    def test_sorting_without_units_raises(self):
        with pytest.raises(ValueError, match="contains no units"):
            add_sorting_to_nwbfile(sorting=self._sorting(), nwbfile=mock_NWBFile())

    def test_units_without_spikes_are_written(self):
        """A unit that fired nothing in this session is a result, not an empty file."""
        nwbfile = mock_NWBFile()

        add_sorting_to_nwbfile(sorting=self._sorting(unit_ids=["0", "1"]), nwbfile=nwbfile)

        assert len(nwbfile.units.id) == 2
        assert "spike_times" in nwbfile.units.colnames
        assert list(nwbfile.units["spike_times"][0]) == []

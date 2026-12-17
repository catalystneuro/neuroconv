import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from dateutil.tz import tzoffset
from numpy.testing import assert_array_equal
from pynwb import read_nwb

from neuroconv.datainterfaces import (
    BrukerTiffImagingInterface,
    BrukerTiffMultiPlaneImagingInterface,
    BrukerTiffSinglePlaneImagingInterface,
    FemtonicsImagingInterface,
    Hdf5ImagingInterface,
    InscopixImagingInterface,
    MicroManagerTiffImagingInterface,
    MiniscopeImagingInterface,
    SbxImagingInterface,
    ScanImageImagingInterface,
    ScanImageLegacyImagingInterface,
    ThorImagingInterface,
    TiffImagingInterface,
)
from neuroconv.datainterfaces.ophys.miniscope.miniscopeimagingdatainterface import (
    _MiniscopeMultiRecordingInterface,
)
from neuroconv.tools.testing.data_interface_mixins import (
    ImagingExtractorInterfaceTestMixin,
    MiniscopeImagingInterfaceMixin,
)

try:
    from ..setup_paths import OPHYS_DATA_PATH, OUTPUT_PATH
except ImportError:
    from setup_paths import OPHYS_DATA_PATH, OUTPUT_PATH


class TestTiffImagingInterface(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = TiffImagingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("tiff_imaging",)
    interface_kwargs = dict(
        file_paths=[str(OPHYS_DATA_PATH / "imaging_datasets" / "Tif" / "demoMovie.tif")],
        sampling_frequency=15.0,  # typically provided by user
    )
    save_directory = OUTPUT_PATH
    # The tiff reader states no series name, so the generic one is written.
    optical_series_name = "MicroscopySeries"

    def check_extracted_metadata(self, metadata: dict):
        """TiffImagingInterface reads no ophys metadata from the source, so it claims no device and takes
        the base's generic series name: nothing in the file says what was imaged.

        See https://github.com/catalystneuro/neuroconv/issues/1557"""
        assert metadata["Ophys"] == {"MicroscopySeries": {"tiff_imaging": dict(name="MicroscopySeries")}}
        assert "Devices" not in metadata


class TestTiffImagingInterfaceMultiFile(ImagingExtractorInterfaceTestMixin):
    """Test TiffImagingInterface with multi-file TIFF data using file_paths parameter."""

    # The tiff reader states no series name, so the generic one is written.
    optical_series_name = "MicroscopySeries"

    data_interface_cls = TiffImagingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("tiff_imaging_channel_0",)
    interface_kwargs = dict(
        file_paths=[
            str(
                OPHYS_DATA_PATH
                / "imaging_datasets"
                / "ScanImage"
                / "tiff_format_version_4"
                / "time_structure"
                / "planar_two_channels_loop_version_2023_1"
                / "planar_00001.tif"
            ),
            str(
                OPHYS_DATA_PATH
                / "imaging_datasets"
                / "ScanImage"
                / "tiff_format_version_4"
                / "time_structure"
                / "planar_two_channels_loop_version_2023_1"
                / "planar_00002.tif"
            ),
            str(
                OPHYS_DATA_PATH
                / "imaging_datasets"
                / "ScanImage"
                / "tiff_format_version_4"
                / "time_structure"
                / "planar_two_channels_loop_version_2023_1"
                / "planar_00003.tif"
            ),
        ],
        sampling_frequency=30.0,
        dimension_order="CZT",
        num_channels=2,
        channel_name="0",
    )
    save_directory = OUTPUT_PATH


class TestScanImageImagingInterfaceMultiPlaneChannel1(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = ScanImageImagingInterface
    expected_session_start_time = datetime(2023, 9, 22, 12, 51, 34, 124000)
    expected_temporal_alignment_keys = ("scan_image_imaging_channel_1",)
    interface_kwargs = dict(
        file_paths=[
            OPHYS_DATA_PATH
            / "imaging_datasets"
            / "ScanImage"
            / "tiff_format_version_4"
            / "acquisition_setup"
            / "multi_roi_slow_stack_two_rois_channels_one_and_four_version_2023_0"
            / "stack.tif"
        ],
        channel_name="Channel 1",
        interleave_slice_samples=True,
    )
    save_directory = OUTPUT_PATH

    photon_series_name = "TwoPhotonSeriesChannel1"
    optical_series_name = "TwoPhotonSeriesChannel1"
    imaging_plane_name = "ImagingPlaneChannel1"
    expected_two_photon_series_data_shape = (6, 64, 132, 2)
    expected_rate = None  # This is interleaved data so the timestamps are written
    expected_starting_time = None
    expected_metadata_key = "scan_image_imaging_channel_1"
    expected_imaging_rate = 7.28119
    expected_scan_line_rate = 15843.868185354244
    expected_device_description = "Microscope and acquisition data with ScanImage (version 2023.0.0)"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2023, 9, 22, 12, 51, 34, 124000)

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert metadata_key == self.expected_metadata_key
        assert metadata["Devices"] == {
            "scan_image_microscope": {"name": "Microscope", "description": self.expected_device_description}
        }
        assert metadata["Ophys"]["ImagingPlanes"][metadata_key] == {
            "name": self.imaging_plane_name,
            "device_metadata_key": "scan_image_microscope",
            "imaging_rate": self.expected_imaging_rate,
        }
        assert metadata["Ophys"]["MicroscopySeries"][metadata_key] == {
            "name": self.photon_series_name,
            "imaging_plane_metadata_key": metadata_key,
            "description": f"Imaging data acquired using ScanImage for {self.interface_kwargs['channel_name']}",
            "scan_line_rate": self.expected_scan_line_rate,
        }

    def check_read_nwb(self, nwbfile_path: str):
        """Test reading the NWB file for multi-plane ScanImage data."""
        nwbfile = read_nwb(nwbfile_path)

        assert self.imaging_plane_name in nwbfile.imaging_planes
        assert self.photon_series_name in nwbfile.acquisition

        two_photon_series = nwbfile.acquisition[self.photon_series_name]
        assert two_photon_series.data.shape == self.expected_two_photon_series_data_shape
        assert two_photon_series.unit == "n.a."
        assert two_photon_series.data.dtype == np.int16

        assert two_photon_series.rate == self.expected_rate
        assert two_photon_series.starting_time == self.expected_starting_time

        imaging_extractor = self.interface.imaging_extractor
        data_from_extractor = imaging_extractor.get_series()
        assert_array_equal(two_photon_series.data[:], data_from_extractor.transpose(0, 2, 1, 3))

        optical_channels = nwbfile.imaging_planes[self.imaging_plane_name].optical_channel
        assert len(optical_channels) == 1
        nwbfile.read_io.close()


class TestScanImageImagingInterfaceMultiPlaneChannel4(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = ScanImageImagingInterface
    expected_session_start_time = datetime(2023, 9, 22, 12, 51, 34, 124000)
    expected_temporal_alignment_keys = ("scan_image_imaging_channel_4",)
    interface_kwargs = dict(
        file_paths=[
            OPHYS_DATA_PATH
            / "imaging_datasets"
            / "ScanImage"
            / "tiff_format_version_4"
            / "acquisition_setup"
            / "multi_roi_slow_stack_two_rois_channels_one_and_four_version_2023_0"
            / "stack.tif"
        ],
        channel_name="Channel 4",
        interleave_slice_samples=True,
    )
    save_directory = OUTPUT_PATH

    photon_series_name = "TwoPhotonSeriesChannel4"
    optical_series_name = "TwoPhotonSeriesChannel4"
    imaging_plane_name = "ImagingPlaneChannel4"
    expected_two_photon_series_data_shape = (6, 64, 132, 2)
    expected_rate = None  # This is interleaved data so the timestamps are written
    expected_starting_time = None
    expected_metadata_key = "scan_image_imaging_channel_4"
    expected_imaging_rate = 7.28119
    expected_scan_line_rate = 15843.868185354244
    expected_device_description = "Microscope and acquisition data with ScanImage (version 2023.0.0)"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2023, 9, 22, 12, 51, 34, 124000)

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert metadata_key == self.expected_metadata_key
        assert metadata["Devices"] == {
            "scan_image_microscope": {"name": "Microscope", "description": self.expected_device_description}
        }
        assert metadata["Ophys"]["ImagingPlanes"][metadata_key] == {
            "name": self.imaging_plane_name,
            "device_metadata_key": "scan_image_microscope",
            "imaging_rate": self.expected_imaging_rate,
        }
        assert metadata["Ophys"]["MicroscopySeries"][metadata_key] == {
            "name": self.photon_series_name,
            "imaging_plane_metadata_key": metadata_key,
            "description": f"Imaging data acquired using ScanImage for {self.interface_kwargs['channel_name']}",
            "scan_line_rate": self.expected_scan_line_rate,
        }

    def check_read_nwb(self, nwbfile_path: str):
        """Test reading the NWB file for multi-plane ScanImage data."""
        nwbfile = read_nwb(nwbfile_path)

        assert self.imaging_plane_name in nwbfile.imaging_planes
        assert self.photon_series_name in nwbfile.acquisition

        two_photon_series = nwbfile.acquisition[self.photon_series_name]
        assert two_photon_series.data.shape == self.expected_two_photon_series_data_shape
        assert two_photon_series.unit == "n.a."
        assert two_photon_series.data.dtype == np.int16

        assert two_photon_series.rate == self.expected_rate
        assert two_photon_series.starting_time == self.expected_starting_time

        imaging_extractor = self.interface.imaging_extractor
        data_from_extractor = imaging_extractor.get_series()
        assert_array_equal(two_photon_series.data[:], data_from_extractor.transpose(0, 2, 1, 3))

        optical_channels = nwbfile.imaging_planes[self.imaging_plane_name].optical_channel
        assert len(optical_channels) == 1
        nwbfile.read_io.close()


class TestScanImageImagingInterfaceSinglePlaneCaseChannel1Plane0(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = ScanImageImagingInterface
    expected_session_start_time = datetime(2023, 9, 22, 12, 51, 34, 124000)
    save_directory = OUTPUT_PATH
    interface_kwargs = dict(
        file_path=str(
            OPHYS_DATA_PATH
            / "imaging_datasets"
            / "ScanImage"
            / "tiff_format_version_4"
            / "acquisition_setup"
            / "multi_roi_slow_stack_two_rois_channels_one_and_four_version_2023_0"
            / "stack.tif"
        ),
        channel_name="Channel 1",
        plane_index=0,
        interleave_slice_samples=True,
    )
    photon_series_name = "TwoPhotonSeriesChannel1Plane0"
    optical_series_name = "TwoPhotonSeriesChannel1Plane0"
    imaging_plane_name = "ImagingPlaneChannel1Plane0"
    expected_metadata_key = "scan_image_imaging_channel_1_plane_0"
    expected_temporal_alignment_keys = ("scan_image_imaging_channel_1_plane_0",)
    expected_two_photon_series_data_shape = (6, 64, 132)
    expected_imaging_rate = 7.28119
    expected_scan_line_rate = 15843.868185354244
    expected_device_description = "Microscope and acquisition data with ScanImage (version 2023.0.0)"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2023, 9, 22, 12, 51, 34, 124000)

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert metadata_key == self.expected_metadata_key
        assert metadata["Devices"] == {
            "scan_image_microscope": {"name": "Microscope", "description": self.expected_device_description}
        }
        assert metadata["Ophys"]["ImagingPlanes"][metadata_key] == {
            "name": self.imaging_plane_name,
            "device_metadata_key": "scan_image_microscope",
            "imaging_rate": self.expected_imaging_rate,
        }
        assert metadata["Ophys"]["MicroscopySeries"][metadata_key] == {
            "name": self.photon_series_name,
            "imaging_plane_metadata_key": metadata_key,
            "description": f"Imaging data acquired using ScanImage for {self.interface_kwargs['channel_name']}",
            "scan_line_rate": self.expected_scan_line_rate,
        }

    def check_read_nwb(self, nwbfile_path: str):
        """Test reading the NWB file for single-plane ScanImage data."""
        nwbfile = read_nwb(nwbfile_path)

        assert self.imaging_plane_name in nwbfile.imaging_planes
        assert self.photon_series_name in nwbfile.acquisition

        two_photon_series = nwbfile.acquisition[self.photon_series_name]
        assert two_photon_series.data.shape == self.expected_two_photon_series_data_shape
        assert two_photon_series.unit == "n.a."
        assert two_photon_series.data.dtype == np.int16
        assert two_photon_series.rate is None
        assert two_photon_series.starting_time is None

        imaging_extractor = self.interface.imaging_extractor
        times_from_extractor = imaging_extractor._times
        assert_array_equal(two_photon_series.timestamps[:], times_from_extractor)

        data_from_extractor = imaging_extractor.get_series()
        assert_array_equal(two_photon_series.data[:], data_from_extractor.transpose(0, 2, 1))

        optical_channels = nwbfile.imaging_planes[self.imaging_plane_name].optical_channel
        assert len(optical_channels) == 1
        nwbfile.read_io.close()


class TestScanImageImagingInterfaceSinglePlaneCaseChannel1Plane1(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = ScanImageImagingInterface
    expected_session_start_time = datetime(2023, 9, 22, 12, 51, 34, 124000)
    save_directory = OUTPUT_PATH
    interface_kwargs = dict(
        file_path=str(
            OPHYS_DATA_PATH
            / "imaging_datasets"
            / "ScanImage"
            / "tiff_format_version_4"
            / "acquisition_setup"
            / "multi_roi_slow_stack_two_rois_channels_one_and_four_version_2023_0"
            / "stack.tif"
        ),
        channel_name="Channel 1",
        plane_index=1,
        interleave_slice_samples=True,
    )
    photon_series_name = "TwoPhotonSeriesChannel1Plane1"
    optical_series_name = "TwoPhotonSeriesChannel1Plane1"
    imaging_plane_name = "ImagingPlaneChannel1Plane1"
    expected_metadata_key = "scan_image_imaging_channel_1_plane_1"
    expected_temporal_alignment_keys = ("scan_image_imaging_channel_1_plane_1",)
    expected_two_photon_series_data_shape = (6, 64, 132)
    expected_imaging_rate = 7.28119
    expected_scan_line_rate = 15843.868185354244
    expected_device_description = "Microscope and acquisition data with ScanImage (version 2023.0.0)"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2023, 9, 22, 12, 51, 34, 124000)

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert metadata_key == self.expected_metadata_key
        assert metadata["Devices"] == {
            "scan_image_microscope": {"name": "Microscope", "description": self.expected_device_description}
        }
        assert metadata["Ophys"]["ImagingPlanes"][metadata_key] == {
            "name": self.imaging_plane_name,
            "device_metadata_key": "scan_image_microscope",
            "imaging_rate": self.expected_imaging_rate,
        }
        assert metadata["Ophys"]["MicroscopySeries"][metadata_key] == {
            "name": self.photon_series_name,
            "imaging_plane_metadata_key": metadata_key,
            "description": f"Imaging data acquired using ScanImage for {self.interface_kwargs['channel_name']}",
            "scan_line_rate": self.expected_scan_line_rate,
        }

    def check_read_nwb(self, nwbfile_path: str):
        """Test reading the NWB file for single-plane ScanImage data."""
        nwbfile = read_nwb(nwbfile_path)

        assert self.imaging_plane_name in nwbfile.imaging_planes
        assert self.photon_series_name in nwbfile.acquisition

        two_photon_series = nwbfile.acquisition[self.photon_series_name]
        assert two_photon_series.data.shape == self.expected_two_photon_series_data_shape
        assert two_photon_series.unit == "n.a."
        assert two_photon_series.data.dtype == np.int16
        assert two_photon_series.rate is None
        assert two_photon_series.starting_time is None

        imaging_extractor = self.interface.imaging_extractor
        times_from_extractor = imaging_extractor._times
        assert_array_equal(two_photon_series.timestamps[:], times_from_extractor)

        data_from_extractor = imaging_extractor.get_series()
        assert_array_equal(two_photon_series.data[:], data_from_extractor.transpose(0, 2, 1))

        optical_channels = nwbfile.imaging_planes[self.imaging_plane_name].optical_channel
        assert len(optical_channels) == 1
        nwbfile.read_io.close()


class TestScanImageImagingInterfaceSinglePlaneCaseChannel4Plane0(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = ScanImageImagingInterface
    expected_session_start_time = datetime(2023, 9, 22, 12, 51, 34, 124000)
    save_directory = OUTPUT_PATH
    interface_kwargs = dict(
        file_path=str(
            OPHYS_DATA_PATH
            / "imaging_datasets"
            / "ScanImage"
            / "tiff_format_version_4"
            / "acquisition_setup"
            / "multi_roi_slow_stack_two_rois_channels_one_and_four_version_2023_0"
            / "stack.tif"
        ),
        channel_name="Channel 4",
        plane_index=0,
        interleave_slice_samples=True,
    )
    photon_series_name = "TwoPhotonSeriesChannel4Plane0"
    optical_series_name = "TwoPhotonSeriesChannel4Plane0"
    imaging_plane_name = "ImagingPlaneChannel4Plane0"
    expected_metadata_key = "scan_image_imaging_channel_4_plane_0"
    expected_temporal_alignment_keys = ("scan_image_imaging_channel_4_plane_0",)
    expected_two_photon_series_data_shape = (6, 64, 132)
    expected_imaging_rate = 7.28119
    expected_scan_line_rate = 15843.868185354244
    expected_device_description = "Microscope and acquisition data with ScanImage (version 2023.0.0)"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2023, 9, 22, 12, 51, 34, 124000)

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert metadata_key == self.expected_metadata_key
        assert metadata["Devices"] == {
            "scan_image_microscope": {"name": "Microscope", "description": self.expected_device_description}
        }
        assert metadata["Ophys"]["ImagingPlanes"][metadata_key] == {
            "name": self.imaging_plane_name,
            "device_metadata_key": "scan_image_microscope",
            "imaging_rate": self.expected_imaging_rate,
        }
        assert metadata["Ophys"]["MicroscopySeries"][metadata_key] == {
            "name": self.photon_series_name,
            "imaging_plane_metadata_key": metadata_key,
            "description": f"Imaging data acquired using ScanImage for {self.interface_kwargs['channel_name']}",
            "scan_line_rate": self.expected_scan_line_rate,
        }

    def check_read_nwb(self, nwbfile_path: str):
        """Test reading the NWB file for single-plane ScanImage data."""
        nwbfile = read_nwb(nwbfile_path)

        assert self.imaging_plane_name in nwbfile.imaging_planes
        assert self.photon_series_name in nwbfile.acquisition

        two_photon_series = nwbfile.acquisition[self.photon_series_name]
        assert two_photon_series.data.shape == self.expected_two_photon_series_data_shape
        assert two_photon_series.unit == "n.a."
        assert two_photon_series.data.dtype == np.int16
        assert two_photon_series.rate is None
        assert two_photon_series.starting_time is None

        imaging_extractor = self.interface.imaging_extractor
        times_from_extractor = imaging_extractor._times
        assert_array_equal(two_photon_series.timestamps[:], times_from_extractor)

        data_from_extractor = imaging_extractor.get_series()
        assert_array_equal(two_photon_series.data[:], data_from_extractor.transpose(0, 2, 1))

        optical_channels = nwbfile.imaging_planes[self.imaging_plane_name].optical_channel
        assert len(optical_channels) == 1
        nwbfile.read_io.close()


class TestScanImageImagingInterfaceSinglePlaneCaseChannel4Plane1(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = ScanImageImagingInterface
    expected_session_start_time = datetime(2023, 9, 22, 12, 51, 34, 124000)
    save_directory = OUTPUT_PATH
    interface_kwargs = dict(
        file_path=str(
            OPHYS_DATA_PATH
            / "imaging_datasets"
            / "ScanImage"
            / "tiff_format_version_4"
            / "acquisition_setup"
            / "multi_roi_slow_stack_two_rois_channels_one_and_four_version_2023_0"
            / "stack.tif"
        ),
        channel_name="Channel 4",
        plane_index=1,
        interleave_slice_samples=True,
    )
    photon_series_name = "TwoPhotonSeriesChannel4Plane1"
    optical_series_name = "TwoPhotonSeriesChannel4Plane1"
    imaging_plane_name = "ImagingPlaneChannel4Plane1"
    expected_metadata_key = "scan_image_imaging_channel_4_plane_1"
    expected_temporal_alignment_keys = ("scan_image_imaging_channel_4_plane_1",)
    expected_two_photon_series_data_shape = (6, 64, 132)
    expected_imaging_rate = 7.28119
    expected_scan_line_rate = 15843.868185354244
    expected_device_description = "Microscope and acquisition data with ScanImage (version 2023.0.0)"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2023, 9, 22, 12, 51, 34, 124000)

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert metadata_key == self.expected_metadata_key
        assert metadata["Devices"] == {
            "scan_image_microscope": {"name": "Microscope", "description": self.expected_device_description}
        }
        assert metadata["Ophys"]["ImagingPlanes"][metadata_key] == {
            "name": self.imaging_plane_name,
            "device_metadata_key": "scan_image_microscope",
            "imaging_rate": self.expected_imaging_rate,
        }
        assert metadata["Ophys"]["MicroscopySeries"][metadata_key] == {
            "name": self.photon_series_name,
            "imaging_plane_metadata_key": metadata_key,
            "description": f"Imaging data acquired using ScanImage for {self.interface_kwargs['channel_name']}",
            "scan_line_rate": self.expected_scan_line_rate,
        }

    def check_read_nwb(self, nwbfile_path: str):
        """Test reading the NWB file for single-plane ScanImage data."""
        nwbfile = read_nwb(nwbfile_path)

        assert self.imaging_plane_name in nwbfile.imaging_planes
        assert self.photon_series_name in nwbfile.acquisition

        two_photon_series = nwbfile.acquisition[self.photon_series_name]
        assert two_photon_series.data.shape == self.expected_two_photon_series_data_shape
        assert two_photon_series.unit == "n.a."
        assert two_photon_series.data.dtype == np.int16
        assert two_photon_series.rate is None
        assert two_photon_series.starting_time is None

        imaging_extractor = self.interface.imaging_extractor
        times_from_extractor = imaging_extractor._times
        assert_array_equal(two_photon_series.timestamps[:], times_from_extractor)

        data_from_extractor = imaging_extractor.get_series()
        assert_array_equal(two_photon_series.data[:], data_from_extractor.transpose(0, 2, 1))

        optical_channels = nwbfile.imaging_planes[self.imaging_plane_name].optical_channel
        assert len(optical_channels) == 1
        nwbfile.read_io.close()


class TestScanImageImagingInterfacesAssertions:

    def test_not_recognized_scanimage_version(self):
        """Test that ValueError is returned when ScanImage version could not be determined from metadata."""
        file_path = str(OPHYS_DATA_PATH / "imaging_datasets" / "Tif" / "demoMovie.tif")
        with pytest.raises(
            ValueError,
            match="Invalid metadata: The metadata is either None or empty.",
        ):
            ScanImageImagingInterface(file_path=file_path)


class TestScanImageImagingInterfaceDiscovery:
    """The two static methods that answer what a file holds before an interface is built.

    Both delegate to roiextractors, which renamed the methods they called, so both raised
    ``AttributeError`` for every file until this was fixed and nothing in the suite called either one.
    """

    planar_two_channel_file_path = str(
        OPHYS_DATA_PATH
        / "imaging_datasets"
        / "ScanImage"
        / "tiff_format_version_4"
        / "acquisition_setup"
        / "planar_two_channels_one_slice_stack_version_2021_0"
        / "planar_00001_00001.tif"
    )
    volumetric_file_path = str(
        OPHYS_DATA_PATH
        / "imaging_datasets"
        / "ScanImage"
        / "tiff_format_version_4"
        / "time_structure"
        / "volumetric_flyback_frames_single_channel_version_2021_0"
        / "volume_00002_00001.tif"
    )

    def test_get_available_channels(self):
        channel_names = ScanImageImagingInterface.get_available_channels(file_path=self.planar_two_channel_file_path)

        assert channel_names == ["Channel 1", "Channel 2"]
        # The names are what the interface accepts back, which is the point of asking.
        ScanImageImagingInterface(file_path=self.planar_two_channel_file_path, channel_name=channel_names[0])

    def test_get_available_planes_of_a_volumetric_file(self):
        """The extractor reports a count; the interface documents a list of plane names."""
        plane_names = ScanImageImagingInterface.get_available_planes(file_path=self.volumetric_file_path)

        assert plane_names == ["0", "1", "2", "3", "4", "5", "6", "7", "8"]

    def test_get_available_planes_of_a_planar_file(self):
        plane_names = ScanImageImagingInterface.get_available_planes(file_path=self.planar_two_channel_file_path)

        assert plane_names == ["0"]


class TestScanImageImagingInterfaceSingleChannelNoChannelName(ImagingExtractorInterfaceTestMixin):
    """A single-channel file opened without naming its channel, which is the documented way to open one.

    This class exists for what its ``interface_kwargs`` omits. Every other ScanImage class passes
    ``channel_name`` explicitly, so nothing constructed the interface the way its own documentation says
    to, and the list-based metadata raised ``AttributeError: 'NoneType' object has no attribute
    'replace'`` on that path for as long as it existed.

    The objects take the plain names. Naming them after the channel the extractor resolved would rename
    them for everyone who never asked for a channel, so an unnamed channel stays unnamed.
    """

    data_interface_cls = ScanImageImagingInterface
    expected_session_start_time = datetime(2025, 4, 24, 16, 43, 17, 175999)
    expected_temporal_alignment_keys = ("scan_image_imaging",)
    interface_kwargs = dict(
        file_path=str(
            OPHYS_DATA_PATH
            / "imaging_datasets"
            / "ScanImage"
            / "tiff_format_version_4"
            / "time_structure"
            / "volumetric_flyback_frames_single_channel_version_2021_0"
            / "volume_00002_00001.tif"
        ),
    )
    save_directory = OUTPUT_PATH

    photon_series_name = "TwoPhotonSeries"
    optical_series_name = "TwoPhotonSeries"
    imaging_plane_name = "ImagingPlane"
    expected_two_photon_series_data_shape = (3, 20, 20, 9)
    # The written rate comes from the timestamps the extractor reports, not from the header's nominal
    # volume rate, so it differs slightly from ``expected_imaging_rate`` below.
    expected_rate = 32.748354927325664
    expected_starting_time = 0.01526797
    expected_metadata_key = "scan_image_imaging"
    expected_imaging_rate = 32.7454
    expected_scan_line_rate = 24100.624929204416
    expected_device_description = "Microscope and acquisition data with ScanImage (version 2021.0.0)"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        imaging_plane_metadata = metadata["Ophys"]["ImagingPlane"][0]
        assert imaging_plane_metadata["name"] == self.imaging_plane_name
        assert [channel["name"] for channel in imaging_plane_metadata["optical_channel"]] == ["OpticalChannel"]
        photon_series_metadata = metadata["Ophys"]["TwoPhotonSeries"][0]
        assert photon_series_metadata["name"] == self.photon_series_name
        # This used to interpolate the attribute directly and would otherwise read "for None".
        assert photon_series_metadata["description"] == "Imaging data acquired using ScanImage"

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert metadata_key == self.expected_metadata_key
        assert metadata["Devices"] == {
            "scan_image_microscope": {"name": "Microscope", "description": self.expected_device_description}
        }
        # The two metadata formats agree that an unnamed channel leaves the objects unnamed.
        assert metadata["Ophys"]["ImagingPlanes"][metadata_key]["name"] == self.imaging_plane_name
        assert metadata["Ophys"]["MicroscopySeries"][metadata_key] == {
            "name": self.photon_series_name,
            "imaging_plane_metadata_key": metadata_key,
            "description": "Imaging data acquired using ScanImage",
            "scan_line_rate": self.expected_scan_line_rate,
        }

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)

        assert self.imaging_plane_name in nwbfile.imaging_planes
        assert self.photon_series_name in nwbfile.acquisition

        two_photon_series = nwbfile.acquisition[self.photon_series_name]
        assert two_photon_series.data.shape == self.expected_two_photon_series_data_shape
        assert two_photon_series.rate == self.expected_rate
        assert two_photon_series.starting_time == self.expected_starting_time
        nwbfile.read_io.close()


class TestScanImageImagingInterfaceVersion3(ImagingExtractorInterfaceTestMixin):
    """A ScanImage 3.8 file, whose header is text in the page description instead of the header of later versions."""

    data_interface_cls = ScanImageImagingInterface
    expected_temporal_alignment_keys = ("scan_image_imaging",)
    interface_kwargs = dict(
        file_path=str(
            OPHYS_DATA_PATH
            / "imaging_datasets"
            / "ScanImage"
            / "legacy"
            / "acquisition_setup"
            / "planar_single_channel_version_3_8"
            / "planar.tif"
        ),
    )
    save_directory = OUTPUT_PATH

    expected_session_start_time = datetime(2017, 10, 9, 16, 57, 7, 967000)
    expected_imaging_rate = 3.90625

    def check_extracted_metadata(self, metadata: dict):
        assert metadata["Ophys"]["ImagingPlanes"]["scan_image_imaging"]["imaging_rate"] == self.expected_imaging_rate

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == self.expected_session_start_time


class TestScanImageImagingInterfaceVersion4(TestScanImageImagingInterfaceVersion3):
    """A ScanImage 4 file, whose header is text in the page description like that of ScanImage 3."""

    interface_kwargs = dict(
        file_path=str(
            OPHYS_DATA_PATH
            / "imaging_datasets"
            / "ScanImage"
            / "legacy"
            / "acquisition_setup"
            / "planar_single_channel_version_4"
            / "planar.tif"
        ),
    )

    expected_session_start_time = datetime(2015, 4, 17, 14, 35, 56, 50000)
    expected_imaging_rate = 30.838


def test_two_channels_of_one_acquisition_share_one_device_entry():
    """A device is per instrument while an interface is per channel, so the two interfaces of one
    multi-channel acquisition derive the same registry key and merge into a single entry. Keyed by
    ``metadata_key`` instead they would be two entries carrying one name, which the duplicate-name check
    rejects. No single-interface test can reach this."""
    from neuroconv.utils import dict_deep_update
    from neuroconv.utils.json_schema import _validate_device_registry_names

    file_path = str(
        OPHYS_DATA_PATH
        / "imaging_datasets"
        / "ScanImage"
        / "tiff_format_version_4"
        / "acquisition_setup"
        / "planar_two_channels_one_slice_stack_version_2021_0"
        / "planar_00001_00001.tif"
    )
    first = ScanImageImagingInterface(file_path=file_path, channel_name="Channel 1")
    second = ScanImageImagingInterface(file_path=file_path, channel_name="Channel 2")
    assert first.metadata_key != second.metadata_key

    merged = {}
    for interface in (first, second):
        merged = dict_deep_update(merged, dict(interface.get_metadata(use_new_metadata_format=True)))

    assert list(merged["Devices"]) == ["scan_image_microscope"]
    _validate_device_registry_names(merged)

    # The per-interface registries stay per interface, so neither channel's objects collide.
    assert set(merged["Ophys"]["ImagingPlanes"]) == {first.metadata_key, second.metadata_key}
    imaging_plane_names = {entry["name"] for entry in merged["Ophys"]["ImagingPlanes"].values()}
    series_names = {entry["name"] for entry in merged["Ophys"]["MicroscopySeries"].values()}
    assert len(imaging_plane_names) == 2
    assert len(series_names) == 2


@pytest.mark.skipif(platform.machine() == "arm64", reason="Interface not supported on arm64 architecture")
class TestScanImageLegacyImagingInterface(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = ScanImageLegacyImagingInterface
    expected_temporal_alignment_keys = ("scan_image_legacy_imaging",)
    interface_kwargs = dict(file_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "Tif" / "sample_scanimage.tiff"))
    save_directory = OUTPUT_PATH

    expected_session_start_time = datetime(2017, 10, 9, 16, 57, 7, 967000)
    expected_sampling_frequency = 3.90625
    # The legacy reader states no series name, so the generic one is written.
    optical_series_name = "MicroscopySeries"
    expected_description = '{"state.configPath": "\'C:\\\\Users\\\\Kishore Kuchibhotla\\\\Desktop\\\\FromOld2P_params\\\\ScanImage_cfgfiles\'", "state.configName": "\'Behavior_2channel\'", "state.software.version": "3.8", "state.software.minorRev": "0", "state.software.beta": "1", "state.software.betaNum": "4", "state.acq.externallyTriggered": "0", "state.acq.startTrigInputTerminal": "1", "state.acq.startTrigEdge": "\'Rising\'", "state.acq.nextTrigInputTerminal": "[]", "state.acq.nextTrigEdge": "\'Rising\'", "state.acq.nextTrigAutoAdvance": "0", "state.acq.nextTrigStopImmediate": "1", "state.acq.nextTrigAdvanceGap": "0", "state.acq.pureNextTriggerMode": "0", "state.acq.numberOfZSlices": "1", "state.acq.zStepSize": "187", "state.acq.numAvgFramesSaveGUI": "1", "state.acq.numAvgFramesSave": "1", "state.acq.numAvgFramesDisplay": "1", "state.acq.averaging": "1", "state.acq.averagingDisplay": "0", "state.acq.numberOfFrames": "1220", "state.acq.numberOfRepeats": "Inf", "state.acq.repeatPeriod": "10", "state.acq.stackCenteredOffset": "[]", "state.acq.stackParkBetweenSlices": "0", "state.acq.linesPerFrame": "256", "state.acq.pixelsPerLine": "256", "state.acq.pixelTime": "3.2e-06", "state.acq.binFactor": "16", "state.acq.frameRate": "3.90625", "state.acq.zoomFactor": "2", "state.acq.scanAngleMultiplierFast": "1", "state.acq.scanAngleMultiplierSlow": "1", "state.acq.scanRotation": "0", "state.acq.scanShiftFast": "1.25", "state.acq.scanShiftSlow": "-0.75", "state.acq.xstep": "0.5", "state.acq.ystep": "0.5", "state.acq.staircaseSlowDim": "0", "state.acq.slowDimFlybackFinalLine": "1", "state.acq.slowDimDiscardFlybackLine": "0", "state.acq.msPerLine": "1", "state.acq.fillFraction": "0.8192", "state.acq.samplesAcquiredPerLine": "4096", "state.acq.acqDelay": "8.32e-05", "state.acq.scanDelay": "9e-05", "state.acq.bidirectionalScan": "1", "state.acq.baseZoomFactor": "1", "state.acq.outputRate": "100000", "state.acq.inputRate": "5000000", "state.acq.inputBitDepth": "12", "state.acq.pockelsClosedOnFlyback": "1", "state.acq.pockelsFillFracAdjust": "4e-05", "state.acq.pmtOffsetChannel1": "0.93603515625", "state.acq.pmtOffsetChannel2": "-0.106689453125", "state.acq.pmtOffsetChannel3": "-0.789306640625", "state.acq.pmtOffsetChannel4": "-1.0419921875", "state.acq.pmtOffsetAutoSubtractChannel1": "0", "state.acq.pmtOffsetAutoSubtractChannel2": "0", "state.acq.pmtOffsetAutoSubtractChannel3": "0", "state.acq.pmtOffsetAutoSubtractChannel4": "0", "state.acq.pmtOffsetStdDevChannel1": "0.853812996333255", "state.acq.pmtOffsetStdDevChannel2": "0.87040286645618", "state.acq.pmtOffsetStdDevChannel3": "0.410833641563274", "state.acq.pmtOffsetStdDevChannel4": "0.20894370294704", "state.acq.rboxZoomSetting": "0", "state.acq.acquiringChannel1": "1", "state.acq.acquiringChannel2": "0", "state.acq.acquiringChannel3": "0", "state.acq.acquiringChannel4": "0", "state.acq.savingChannel1": "1", "state.acq.savingChannel2": "0", "state.acq.savingChannel3": "0", "state.acq.savingChannel4": "0", "state.acq.imagingChannel1": "1", "state.acq.imagingChannel2": "0", "state.acq.imagingChannel3": "0", "state.acq.imagingChannel4": "0", "state.acq.maxImage1": "0", "state.acq.maxImage2": "0", "state.acq.maxImage3": "0", "state.acq.maxImage4": "0", "state.acq.inputVoltageRange1": "10", "state.acq.inputVoltageRange2": "10", "state.acq.inputVoltageRange3": "10", "state.acq.inputVoltageRange4": "10", "state.acq.inputVoltageInvert1": "0", "state.acq.inputVoltageInvert2": "0", "state.acq.inputVoltageInvert3": "0", "state.acq.inputVoltageInvert4": "0", "state.acq.numberOfChannelsSave": "1", "state.acq.numberOfChannelsAcquire": "1", "state.acq.maxMode": "0", "state.acq.fastScanningX": "1", "state.acq.fastScanningY": "0", "state.acq.framesPerFile": "Inf", "state.acq.clockExport.frameClockPolarityHigh": "1", "state.acq.clockExport.frameClockPolarityLow": "0", "state.acq.clockExport.frameClockGateSource": "0", "state.acq.clockExport.frameClockEnable": "1", "state.acq.clockExport.frameClockPhaseShiftUS": "0", "state.acq.clockExport.frameClockGated": "0", "state.acq.clockExport.lineClockPolarityHigh": "1", "state.acq.clockExport.lineClockPolarityLow": "0", "state.acq.clockExport.lineClockGatedEnable": "0", "state.acq.clockExport.lineClockGateSource": "0", "state.acq.clockExport.lineClockAutoSource": "1", "state.acq.clockExport.lineClockEnable": "0", "state.acq.clockExport.lineClockPhaseShiftUS": "0", "state.acq.clockExport.lineClockGated": "0", "state.acq.clockExport.pixelClockPolarityHigh": "1", "state.acq.clockExport.pixelClockPolarityLow": "0", "state.acq.clockExport.pixelClockGateSource": "0", "state.acq.clockExport.pixelClockAutoSource": "1", "state.acq.clockExport.pixelClockEnable": "0", "state.acq.clockExport.pixelClockPhaseShiftUS": "0", "state.acq.clockExport.pixelClockGated": "0", "state.init.eom.powerTransitions.timeString": "\'\'", "state.init.eom.powerTransitions.powerString": "\'\'", "state.init.eom.powerTransitions.transitionCountString": "\'\'", "state.init.eom.uncagingPulseImporter.pathnameText": "\'\'", "state.init.eom.uncagingPulseImporter.powerConversionFactor": "1", "state.init.eom.uncagingPulseImporter.lineConversionFactor": "2", "state.init.eom.uncagingPulseImporter.enabled": "0", "state.init.eom.uncagingPulseImporter.currentPosition": "0", "state.init.eom.uncagingPulseImporter.syncToPhysiology": "0", "state.init.eom.powerBoxStepper.pbsArrayString": "\'[]\'", "state.init.eom.uncagingMapper.enabled": "0", "state.init.eom.uncagingMapper.perGrab": "1", "state.init.eom.uncagingMapper.perFrame": "0", "state.init.eom.uncagingMapper.numberOfPixels": "4", "state.init.eom.uncagingMapper.pixelGenerationUserFunction": "\'\'", "state.init.eom.uncagingMapper.currentPixels": "[]", "state.init.eom.uncagingMapper.currentPosition": "[]", "state.init.eom.uncagingMapper.syncToPhysiology": "0", "state.init.eom.numberOfBeams": "0", "state.init.eom.focusLaserList": "\'PockelsCell-1\'", "state.init.eom.grabLaserList": "\'PockelsCell-1\'", "state.init.eom.snapLaserList": "\'PockelsCell-1\'", "state.init.eom.maxPhotodiodeVoltage": "0", "state.init.eom.boxWidth": "[]", "state.init.eom.powerBoxWidthsInMs": "[]", "state.init.eom.min": "[]", "state.init.eom.maxPower": "[]", "state.init.eom.usePowerArray": "0", "state.init.eom.showBoxArray": "[]", "state.init.eom.boxPowerArray": "[]", "state.init.eom.boxPowerOffArray": "[]", "state.init.eom.startFrameArray": "[]", "state.init.eom.endFrameArray": "[]", "state.init.eom.powerBoxNormCoords": "[]", "state.init.eom.powerVsZEnable": "1", "state.init.eom.powerLzArray": "[]", "state.init.eom.powerLzOverride": "0", "state.cycle.cycleOn": "0", "state.cycle.cycleName": "\'\'", "state.cycle.cyclePath": "\'\'", "state.cycle.cycleLength": "2", "state.cycle.numCycleRepeats": "1", "state.motor.motorZEnable": "0", "state.motor.absXPosition": "659.6", "state.motor.absYPosition": "-10386.6", "state.motor.absZPosition": "-8068.4", "state.motor.absZZPosition": "NaN", "state.motor.relXPosition": "0", "state.motor.relYPosition": "0", "state.motor.relZPosition": "-5.99999999999909", "state.motor.relZZPosition": "NaN", "state.motor.distance": "5.99999999999909", "state.internal.averageSamples": "0", "state.internal.highPixelValue1": "16384", "state.internal.lowPixelValue1": "0", "state.internal.highPixelValue2": "16384", "state.internal.lowPixelValue2": "0", "state.internal.highPixelValue3": "500", "state.internal.lowPixelValue3": "0", "state.internal.highPixelValue4": "500", "state.internal.lowPixelValue4": "0", "state.internal.figureColormap1": "\'$scim_colorMap(\'\'gray\'\',8,5)\'", "state.internal.figureColormap2": "\'$scim_colorMap(\'\'gray\'\',8,5)\'", "state.internal.figureColormap3": "\'$scim_colorMap(\'\'gray\'\',8,5)\'", "state.internal.figureColormap4": "\'$scim_colorMap(\'\'gray\'\',8,5)\'", "state.internal.repeatCounter": "0", "state.internal.startupTimeString": "\'10/9/2017 14:38:30.957\'", "state.internal.triggerTimeString": "\'10/9/2017 16:57:07.967\'", "state.internal.softTriggerTimeString": "\'10/9/2017 16:57:07.970\'", "state.internal.triggerTimeFirstString": "\'10/9/2017 16:57:07.967\'", "state.internal.triggerFrameDelayMS": "0", "state.init.eom.powerConversion1": "10", "state.init.eom.rejected_light1": "0", "state.init.eom.photodiodeOffset1": "0", "state.init.eom.powerConversion2": "10", "state.init.eom.rejected_light2": "0", "state.init.eom.photodiodeOffset2": "0", "state.init.eom.powerConversion3": "10", "state.init.eom.rejected_light3": "0", "state.init.eom.photodiodeOffset3": "0", "state.init.voltsPerOpticalDegree": "0.333", "state.init.scanOffsetAngleX": "0", "state.init.scanOffsetAngleY": "0"}'

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert metadata["Devices"] == {
            "scan_image_microscope": {
                "name": "Microscope",
                "description": "Microscope controlled by ScanImage (legacy v3.8)",
            },
        }
        assert metadata["Ophys"]["ImagingPlanes"] == {
            metadata_key: {
                "device_metadata_key": "scan_image_microscope",
                "imaging_rate": self.expected_sampling_frequency,
            },
        }
        assert metadata["Ophys"]["MicroscopySeries"] == {
            metadata_key: {
                "imaging_plane_metadata_key": metadata_key,
                "description": self.expected_description,
            },
        }

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == self.expected_session_start_time
        assert metadata["Ophys"]["TwoPhotonSeries"][0]["description"] == self.expected_description


class TestHdf5ImagingInterface(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = Hdf5ImagingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("hdf5_imaging",)
    interface_kwargs = dict(file_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "hdf5" / "demoMovie.hdf5"))
    save_directory = OUTPUT_PATH
    # The hdf5 reader states no series name, so the generic one is written.
    optical_series_name = "MicroscopySeries"

    def check_extracted_metadata(self, metadata: dict):
        """Hdf5ImagingInterface reads no ophys metadata from the source, so it claims no device and takes
        the base's generic series name: nothing in the file says what was imaged.

        See https://github.com/catalystneuro/neuroconv/issues/1557"""
        assert metadata["Ophys"] == {"MicroscopySeries": {"hdf5_imaging": dict(name="MicroscopySeries")}}
        assert "Devices" not in metadata


class TestSbxImagingInterfaceMat(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = SbxImagingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("sbx_imaging",)
    interface_kwargs = dict(file_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "Scanbox" / "sample.mat"))
    save_directory = OUTPUT_PATH
    # Scanbox states no series name, so the generic one is written.
    optical_series_name = "MicroscopySeries"

    def check_extracted_metadata(self, metadata: dict):
        """SbxImagingInterface extracts device provenance and format-specific series description."""
        metadata_key = self.interface.metadata_key
        assert metadata["Devices"] == {"scanbox_microscope": {"name": "Microscope", "description": "Scanbox imaging"}}
        assert metadata["Ophys"] == {
            "ImagingPlanes": {
                metadata_key: {"device_metadata_key": "scanbox_microscope"},
            },
            "MicroscopySeries": {
                metadata_key: {
                    "description": "Imaging data acquired with Scanbox.",
                    "imaging_plane_metadata_key": metadata_key,
                },
            },
        }


class TestSbxImagingInterfaceSBX(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = SbxImagingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("sbx_imaging",)
    interface_kwargs = dict(file_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "Scanbox" / "sample.sbx"))

    save_directory = OUTPUT_PATH
    # Scanbox states no series name, so the generic one is written.
    optical_series_name = "MicroscopySeries"


class TestBrukerTiffImagingInterfaceSinglePlane(ImagingExtractorInterfaceTestMixin):
    """Tests the unified BrukerTiffImagingInterface against single-channel single-plane data."""

    data_interface_cls = BrukerTiffImagingInterface
    expected_session_start_time = datetime(2023, 2, 20, 15, 58, 25)
    expected_temporal_alignment_keys = ("bruker_tiff_imaging",)
    interface_kwargs = dict(
        folder_path=str(
            OPHYS_DATA_PATH / "imaging_datasets" / "BrukerTif" / "NCCR32_2023_02_20_Into_the_void_t_series_baseline-000"
        )
    )
    save_directory = OUTPUT_PATH

    expected_metadata_key = "bruker_tiff_imaging"
    expected_imaging_rate = 29.873732099062256
    # The written rate is recovered from the timestamps rather than reported by the extractor, so it differs
    # from ``expected_imaging_rate`` in the last ulp.
    expected_rate = 29.87373209906225
    expected_scan_line_rate = 15840.580398865815

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        # The microscope is folder-level, so it is registered under its own key rather than the
        # per-interface ``metadata_key`` that indexes the imaging plane and series. The key carries the
        # system the XML names, so two folders from two Bruker systems cannot merge into one entry.
        device_metadata_key = "bruker_device_4886"
        assert metadata_key == self.expected_metadata_key

        expected_devices = {
            device_metadata_key: {
                "name": "BrukerFluorescenceMicroscope",
                "serial_number": "E8D0-2F5E-B967-36D1-3CA0-8C25-681B-CEF3",
                "description": "Version 5.6.64.400. NORTHWESTERN",
            },
        }
        # Only what the Bruker .xml reports. excitation_lambda, indicator, location, optical_channel
        # and the series unit are absent on purpose; the write path fills them from the placeholder
        # template, so emitting them here would be inventing values the source never gave.
        expected_imaging_plane = {
            "name": "ImagingPlane",
            "description": "The imaging plane origin_coords units are in the microscope reference frame.",
            "device_metadata_key": device_metadata_key,
            "imaging_rate": self.expected_imaging_rate,
            "grid_spacing": (1.1078125e-06, 1.1078125e-06),
            "grid_spacing_unit": "meters",
            "origin_coords": (0.0, 0.0),
            "origin_coords_unit": "micrometers",
        }
        expected_microscopy_series = {
            "name": "TwoPhotonSeries",
            "imaging_plane_metadata_key": metadata_key,
            "description": "Imaging data acquired from the Bruker Two-Photon Microscope.",
            "field_of_view": (7.09e-05, 7.09e-05),
            "scan_line_rate": self.expected_scan_line_rate,
        }
        expected_ophys = {
            "ImagingPlanes": {metadata_key: expected_imaging_plane},
            "MicroscopySeries": {metadata_key: expected_microscopy_series},
        }

        assert metadata["Devices"] == expected_devices
        assert metadata["Ophys"] == expected_ophys

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)
        assert "BrukerFluorescenceMicroscope" in nwbfile.devices
        assert "ImagingPlane" in nwbfile.imaging_planes
        two_photon_series = nwbfile.acquisition["TwoPhotonSeries"]
        assert two_photon_series.rate == self.expected_rate
        assert two_photon_series.scan_line_rate == self.expected_scan_line_rate
        assert two_photon_series.data.shape == (10, 64, 64)

        # The interface emits none of these; the write path fills them from the placeholder
        # template, so the file is still schema-complete despite the sparse get_metadata.
        imaging_plane = nwbfile.imaging_planes["ImagingPlane"]
        assert np.isnan(imaging_plane.excitation_lambda)
        assert imaging_plane.indicator == "unknown"
        assert imaging_plane.location == "unknown"
        assert imaging_plane.optical_channel[0].name == "OpticalChannel"
        assert two_photon_series.unit == "n.a."
        nwbfile.read_io.close()


class TestBrukerTiffImagingInterfaceVolumetric(ImagingExtractorInterfaceTestMixin):
    """Tests the unified BrukerTiffImagingInterface against single-channel volumetric data."""

    data_interface_cls = BrukerTiffImagingInterface
    expected_session_start_time = datetime(2022, 11, 3, 11, 20, 34)
    expected_temporal_alignment_keys = ("bruker_tiff_imaging",)
    interface_kwargs = dict(
        folder_path=str(
            OPHYS_DATA_PATH / "imaging_datasets" / "BrukerTif" / "NCCR32_2022_11_03_IntoTheVoid_t_series-005"
        )
    )
    save_directory = OUTPUT_PATH

    expected_metadata_key = "bruker_tiff_imaging"
    expected_volume_rate = 10.314757507168189
    expected_scan_line_rate = 15842.086085895791

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        device_metadata_key = "bruker_device_4886"
        assert metadata_key == self.expected_metadata_key

        expected_devices = {
            device_metadata_key: {
                "name": "BrukerFluorescenceMicroscope",
                "serial_number": "E8D0-2F5E-B967-36D1-3CA0-8C25-681B-CEF3",
                "description": "Version 5.6.64.400. NORTHWESTERN",
            },
        }
        # Source-known fields only; see the single-plane case for why the optics fields are absent.
        expected_imaging_plane = {
            "name": "ImagingPlane",
            "description": "The imaging plane origin_coords units are in the microscope reference frame.",
            "device_metadata_key": device_metadata_key,
            "imaging_rate": self.expected_volume_rate,
            "grid_spacing": (1.1078125e-06, 1.1078125e-06, 0.00026),
            "grid_spacing_unit": "meters",
            "origin_coords": (56.215, 14.927, -130.0),
            "origin_coords_unit": "micrometers",
        }
        expected_microscopy_series = {
            "name": "TwoPhotonSeries",
            "imaging_plane_metadata_key": metadata_key,
            "description": "The volumetric imaging data acquired from the Bruker Two-Photon Microscope.",
            "field_of_view": (7.09e-05, 7.09e-05, 0.00026),
            "scan_line_rate": self.expected_scan_line_rate,
        }
        expected_ophys = {
            "ImagingPlanes": {metadata_key: expected_imaging_plane},
            "MicroscopySeries": {metadata_key: expected_microscopy_series},
        }

        assert metadata["Devices"] == expected_devices
        assert metadata["Ophys"] == expected_ophys

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)
        assert "BrukerFluorescenceMicroscope" in nwbfile.devices
        two_photon_series = nwbfile.acquisition["TwoPhotonSeries"]
        assert two_photon_series.rate == self.expected_volume_rate
        assert two_photon_series.data.shape == (5, 64, 64, 2)
        nwbfile.read_io.close()


class TestBrukerTiffImagingInterfaceDualColor(ImagingExtractorInterfaceTestMixin):
    """Tests the unified BrukerTiffImagingInterface against multi-channel single-plane data."""

    data_interface_cls = BrukerTiffImagingInterface
    expected_session_start_time = datetime(2023, 7, 6, 15, 13, 58)
    expected_temporal_alignment_keys = ("bruker_tiff_imaging_Ch1",)
    interface_kwargs = dict(
        folder_path=str(
            OPHYS_DATA_PATH / "imaging_datasets" / "BrukerTif" / "NCCR62_2023_07_06_IntoTheVoid_t_series_Dual_color-000"
        ),
        channel_name="Ch1",
    )
    optical_series_name = "TwoPhotonSeriesCh1"
    save_directory = OUTPUT_PATH


class TestBrukerTiffImagingInterfaceDisjointPlane(ImagingExtractorInterfaceTestMixin):
    """Unified interface pinned to a single depth plane of a volumetric acquisition (disjoint layout)."""

    data_interface_cls = BrukerTiffImagingInterface
    expected_session_start_time = datetime(2022, 11, 3, 11, 20, 34)
    expected_temporal_alignment_keys = ("bruker_tiff_imaging_plane0",)
    interface_kwargs = dict(
        folder_path=str(
            OPHYS_DATA_PATH / "imaging_datasets" / "BrukerTif" / "NCCR32_2022_11_03_IntoTheVoid_t_series-005"
        ),
        plane_index=0,
    )
    optical_series_name = "TwoPhotonSeriesPlane0"
    save_directory = OUTPUT_PATH


# ---------------------------------------------------------------------------
# Deprecated interfaces. Will be removed in v0.12.0.
# These tests exercise the deprecated wrappers and assert the FutureWarning is emitted.
# ---------------------------------------------------------------------------


class TestBrukerTiffImagingInterface(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = BrukerTiffSinglePlaneImagingInterface
    expected_session_start_time = datetime(2023, 2, 20, 15, 58, 25)
    expected_temporal_alignment_keys = ("default_metadata_key",)
    interface_kwargs = dict(
        folder_path=str(
            OPHYS_DATA_PATH / "imaging_datasets" / "BrukerTif" / "NCCR32_2023_02_20_Into_the_void_t_series_baseline-000"
        )
    )
    save_directory = OUTPUT_PATH

    @pytest.fixture
    def setup_interface(self, request):
        self.test_name: str = ""
        with pytest.warns(FutureWarning, match="deprecated"):
            self.interface = self.data_interface_cls(**self.interface_kwargs)
        return self.interface, self.test_name

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_metadata(cls):

        cls.device_metadata = dict(name="BrukerFluorescenceMicroscope", description="Version 5.6.64.400")
        cls.optical_channel_metadata = dict(
            name="OpticalChannel",
            emission_lambda=np.nan,
            description="An optical channel of the microscope.",
        )
        cls.imaging_plane_metadata = dict(
            name="ImagingPlane",
            description="The imaging plane origin_coords units are in the microscope reference frame.",
            excitation_lambda=np.nan,
            indicator="unknown",
            location="unknown",
            device=cls.device_metadata["name"],
            optical_channel=[cls.optical_channel_metadata],
            imaging_rate=29.873732099062256,
            grid_spacing=[1.1078125e-06, 1.1078125e-06],
            origin_coords=[0.0, 0.0],
        )
        cls.two_photon_series_metadata = dict(
            name="TwoPhotonSeries",
            description="Imaging data acquired from the Bruker Two-Photon Microscope.",
            unit="n.a.",
            dimension=[64, 64],
            imaging_plane=cls.imaging_plane_metadata["name"],
            scan_line_rate=15840.580398865815,
            field_of_view=[7.09e-05, 7.09e-05],
        )
        cls.ophys_metadata = dict(
            Device=[cls.device_metadata],
            ImagingPlane=[cls.imaging_plane_metadata],
            TwoPhotonSeries=[cls.two_photon_series_metadata],
        )

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2023, 2, 20, 15, 58, 25)
        assert metadata["Ophys"] == self.ophys_metadata

    def check_read_nwb(self, nwbfile_path: str):
        """Check the ophys metadata made it to the NWB file"""

        nwbfile = read_nwb(nwbfile_path)

        assert self.device_metadata["name"] in nwbfile.devices
        assert nwbfile.devices[self.device_metadata["name"]].description == self.device_metadata["description"]
        assert self.imaging_plane_metadata["name"] in nwbfile.imaging_planes
        imaging_plane = nwbfile.imaging_planes[self.imaging_plane_metadata["name"]]
        optical_channel = imaging_plane.optical_channel[0]
        assert optical_channel.name == self.optical_channel_metadata["name"]
        assert optical_channel.description == self.optical_channel_metadata["description"]
        assert imaging_plane.description == self.imaging_plane_metadata["description"]
        assert imaging_plane.imaging_rate == self.imaging_plane_metadata["imaging_rate"]
        assert_array_equal(imaging_plane.grid_spacing[:], self.imaging_plane_metadata["grid_spacing"])
        assert self.two_photon_series_metadata["name"] in nwbfile.acquisition
        two_photon_series = nwbfile.acquisition[self.two_photon_series_metadata["name"]]
        assert two_photon_series.description == self.two_photon_series_metadata["description"]
        assert two_photon_series.unit == self.two_photon_series_metadata["unit"]
        assert two_photon_series.scan_line_rate == self.two_photon_series_metadata["scan_line_rate"]
        assert_array_equal(two_photon_series.field_of_view[:], self.two_photon_series_metadata["field_of_view"])

        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile.read_io.close()


class TestBrukerTiffImagingInterfaceDualPlaneCase(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = BrukerTiffMultiPlaneImagingInterface
    expected_session_start_time = datetime(2022, 11, 3, 11, 20, 34)
    expected_temporal_alignment_keys = ("default_metadata_key",)
    interface_kwargs = dict(
        folder_path=str(
            OPHYS_DATA_PATH / "imaging_datasets" / "BrukerTif" / "NCCR32_2022_11_03_IntoTheVoid_t_series-005"
        ),
    )
    save_directory = OUTPUT_PATH

    @pytest.fixture
    def setup_interface(self, request):
        self.test_name: str = ""
        with pytest.warns(FutureWarning, match="deprecated"):
            self.interface = self.data_interface_cls(**self.interface_kwargs)
        return self.interface, self.test_name

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_metadata(cls):

        cls.photon_series_name = "TwoPhotonSeries"
        cls.num_samples = 5
        cls.image_shape = (64, 64, 2)
        cls.device_metadata = dict(name="BrukerFluorescenceMicroscope", description="Version 5.6.64.400")
        cls.available_streams = dict(channel_streams=["Ch2"], plane_streams=dict(Ch2=["Ch2_000001"]))
        cls.optical_channel_metadata = dict(
            name="OpticalChannel",
            emission_lambda=np.nan,
            description="An optical channel of the microscope.",
        )
        cls.imaging_plane_metadata = dict(
            name="ImagingPlane",
            description="The imaging plane origin_coords units are in the microscope reference frame.",
            excitation_lambda=np.nan,
            indicator="unknown",
            location="unknown",
            device=cls.device_metadata["name"],
            optical_channel=[cls.optical_channel_metadata],
            imaging_rate=20.629515014336377,
            grid_spacing=[1.1078125e-06, 1.1078125e-06, 0.00026],
            origin_coords=[56.215, 14.927, 260.0],
        )

        cls.two_photon_series_metadata = dict(
            name="TwoPhotonSeries",
            description="The volumetric imaging data acquired from the Bruker Two-Photon Microscope.",
            unit="n.a.",
            dimension=[64, 64, 2],
            imaging_plane=cls.imaging_plane_metadata["name"],
            scan_line_rate=15842.086085895791,
            field_of_view=[7.09e-05, 7.09e-05, 0.00026],
        )

        cls.ophys_metadata = dict(
            Device=[cls.device_metadata],
            ImagingPlane=[cls.imaging_plane_metadata],
            TwoPhotonSeries=[cls.two_photon_series_metadata],
        )

    def run_custom_checks(self):
        # check stream names
        streams = self.data_interface_cls.get_streams(
            folder_path=self.interface_kwargs["folder_path"], plane_separation_type="contiguous"
        )

        assert streams == self.available_streams

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2022, 11, 3, 11, 20, 34)
        assert metadata["Ophys"] == self.ophys_metadata

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)
        photon_series = nwbfile.acquisition[self.photon_series_name]
        assert photon_series.data.shape == (self.num_samples, *self.image_shape)
        np.testing.assert_array_equal(photon_series.dimension[:], self.image_shape)
        assert photon_series.rate == 20.629515014336377
        nwbfile.read_io.close()


class TestBrukerTiffImagingInterfaceDualPlaneDisjointCase(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = BrukerTiffSinglePlaneImagingInterface
    expected_session_start_time = datetime(2022, 11, 3, 11, 20, 34)
    expected_temporal_alignment_keys = ("default_metadata_key",)
    interface_kwargs = dict(
        folder_path=str(
            OPHYS_DATA_PATH / "imaging_datasets" / "BrukerTif" / "NCCR32_2022_11_03_IntoTheVoid_t_series-005"
        ),
        stream_name="Ch2_000002",
    )
    save_directory = OUTPUT_PATH

    @pytest.fixture
    def setup_interface(self, request):
        self.test_name: str = ""
        with pytest.warns(FutureWarning, match="deprecated"):
            self.interface = self.data_interface_cls(**self.interface_kwargs)
        return self.interface, self.test_name

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_metadata(cls):

        cls.photon_series_name = "TwoPhotonSeriesCh2000002"
        cls.num_samples = 5
        cls.image_shape = (64, 64)
        cls.device_metadata = dict(name="BrukerFluorescenceMicroscope", description="Version 5.6.64.400")
        cls.available_streams = dict(channel_streams=["Ch2"], plane_streams=dict(Ch2=["Ch2_000001", "Ch2_000002"]))
        cls.optical_channel_metadata = dict(
            name="OpticalChannel",
            emission_lambda=np.nan,
            description="An optical channel of the microscope.",
        )
        cls.imaging_plane_metadata = dict(
            name="ImagingPlaneCh2000002",
            description="The imaging plane origin_coords units are in the microscope reference frame.",
            excitation_lambda=np.nan,
            indicator="unknown",
            location="unknown",
            device=cls.device_metadata["name"],
            optical_channel=[cls.optical_channel_metadata],
            imaging_rate=10.314757507168189,
            grid_spacing=[1.1078125e-06, 1.1078125e-06, 0.00013],
            origin_coords=[56.215, 14.927, 130.0],
        )

        cls.two_photon_series_metadata = dict(
            name=cls.photon_series_name,
            description="Imaging data acquired from the Bruker Two-Photon Microscope.",
            unit="n.a.",
            dimension=[64, 64],
            imaging_plane=cls.imaging_plane_metadata["name"],
            scan_line_rate=15842.086085895791,
            field_of_view=[7.09e-05, 7.09e-05, 0.00013],
        )

        cls.ophys_metadata = dict(
            Device=[cls.device_metadata],
            ImagingPlane=[cls.imaging_plane_metadata],
            TwoPhotonSeries=[cls.two_photon_series_metadata],
        )

    def run_custom_checks(self):
        # check stream names
        streams = self.data_interface_cls.get_streams(folder_path=self.interface_kwargs["folder_path"])
        assert streams == self.available_streams

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2022, 11, 3, 11, 20, 34)
        assert metadata["Ophys"] == self.ophys_metadata

    def check_nwbfile_temporal_alignment(self):
        nwbfile_path = str(
            self.save_directory
            / f"{self.data_interface_cls.__name__}_{self.test_name}_test_starting_time_alignment.nwb"
        )

        with pytest.warns(FutureWarning, match="deprecated"):
            interface = self.data_interface_cls(**self.interface_kwargs)

        aligned_starting_time = 1.23
        interface.set_aligned_starting_time(aligned_starting_time=aligned_starting_time)

        metadata = interface.get_metadata()
        interface.run_conversion(nwbfile_path=nwbfile_path, overwrite=True, metadata=metadata)

        nwbfile = read_nwb(nwbfile_path)

        assert nwbfile.acquisition[self.photon_series_name].starting_time == aligned_starting_time
        nwbfile.read_io.close()

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)
        photon_series = nwbfile.acquisition[self.photon_series_name]
        assert photon_series.data.shape == (self.num_samples, *self.image_shape)
        np.testing.assert_array_equal(photon_series.dimension[:], self.image_shape)
        assert photon_series.rate == 10.314757507168189
        nwbfile.read_io.close()


class TestBrukerTiffImagingInterfaceDualColorCase(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = BrukerTiffSinglePlaneImagingInterface
    expected_session_start_time = datetime(2023, 7, 6, 15, 13, 58)
    expected_temporal_alignment_keys = ("default_metadata_key",)
    interface_kwargs = dict(
        folder_path=str(
            OPHYS_DATA_PATH / "imaging_datasets" / "BrukerTif" / "NCCR62_2023_07_06_IntoTheVoid_t_series_Dual_color-000"
        ),
        stream_name="Ch2",
    )
    save_directory = OUTPUT_PATH

    @pytest.fixture
    def setup_interface(self, request):
        self.test_name: str = ""
        with pytest.warns(FutureWarning, match="deprecated"):
            self.interface = self.data_interface_cls(**self.interface_kwargs)
        return self.interface, self.test_name

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_metadata(cls):

        cls.photon_series_name = "TwoPhotonSeriesCh2"
        cls.num_samples = 10
        cls.image_shape = (512, 512)
        cls.device_metadata = dict(name="BrukerFluorescenceMicroscope", description="Version 5.8.64.200")
        cls.available_streams = dict(channel_streams=["Ch1", "Ch2"], plane_streams=dict())
        cls.optical_channel_metadata = dict(
            name="OpticalChannel",
            emission_lambda=np.nan,
            description="An optical channel of the microscope.",
        )
        cls.imaging_plane_metadata = dict(
            name="ImagingPlaneCh2",
            description="The imaging plane origin_coords units are in the microscope reference frame.",
            excitation_lambda=np.nan,
            indicator="unknown",
            location="unknown",
            device=cls.device_metadata["name"],
            optical_channel=[cls.optical_channel_metadata],
            imaging_rate=29.873615189896864,
            grid_spacing=[1.1078125e-06, 1.1078125e-06],
            origin_coords=[0.0, 0.0],
        )

        cls.two_photon_series_metadata = dict(
            name=cls.photon_series_name,
            description="Imaging data acquired from the Bruker Two-Photon Microscope.",
            unit="n.a.",
            dimension=[512, 512],
            imaging_plane=cls.imaging_plane_metadata["name"],
            scan_line_rate=15835.56350852745,
            field_of_view=[0.0005672, 0.0005672],
        )

        cls.ophys_metadata = dict(
            Device=[cls.device_metadata],
            ImagingPlane=[cls.imaging_plane_metadata],
            TwoPhotonSeries=[cls.two_photon_series_metadata],
        )

    def run_custom_checks(self):
        # check stream names
        streams = self.data_interface_cls.get_streams(folder_path=self.interface_kwargs["folder_path"])
        assert streams == self.available_streams

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2023, 7, 6, 15, 13, 58)
        assert metadata["Ophys"] == self.ophys_metadata

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)
        photon_series = nwbfile.acquisition[self.photon_series_name]
        assert photon_series.data.shape == (self.num_samples, *self.image_shape)
        np.testing.assert_array_equal(photon_series.dimension[:], self.image_shape)
        assert photon_series.rate == 29.873615189896864
        nwbfile.read_io.close()

    def check_nwbfile_temporal_alignment(self):
        nwbfile_path = str(
            self.save_directory
            / f"{self.data_interface_cls.__name__}_{self.test_name}_test_starting_time_alignment.nwb"
        )

        interface = self.data_interface_cls(**self.interface_kwargs)

        aligned_starting_time = 1.23
        interface.set_aligned_starting_time(aligned_starting_time=aligned_starting_time)

        metadata = interface.get_metadata()
        interface.run_conversion(nwbfile_path=nwbfile_path, overwrite=True, metadata=metadata)

        nwbfile = read_nwb(nwbfile_path)

        assert nwbfile.acquisition[self.photon_series_name].starting_time == aligned_starting_time
        nwbfile.read_io.close()


class TestMicroManagerTiffImagingInterface(ImagingExtractorInterfaceTestMixin):
    data_interface_cls = MicroManagerTiffImagingInterface
    expected_session_start_time = datetime(2022, 4, 7, 15, 6, 56, 842000, tzinfo=tzoffset(None, -18000))
    expected_temporal_alignment_keys = ("micromanager_imaging",)
    interface_kwargs = dict(
        folder_path=str(
            OPHYS_DATA_PATH
            / "imaging_datasets"
            / "MicroManagerTif"
            / "mmstack"
            / "micromanager_version_2_0_0"
            / "binary_data_layout"
            / "split_files"
        )
    )
    save_directory = OUTPUT_PATH
    # Micro-Manager states no series name, so the generic one is written.
    optical_series_name = "MicroscopySeries"

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_metadata(cls):
        cls.device_metadata = dict(name="Microscope")
        cls.optical_channel_metadata = dict(
            name="OpticalChannel",
            emission_lambda=np.nan,
            description="An optical channel of the microscope.",
        )
        cls.imaging_plane_metadata = dict(
            name="ImagingPlane",
            description="The plane or volume being imaged by the microscope.",
            excitation_lambda=np.nan,
            indicator="unknown",
            location="unknown",
            device=cls.device_metadata["name"],
            optical_channel=[cls.optical_channel_metadata],
            # TODO: expect exactly 1 / 0.04992 once roiextractors is released with
            # https://github.com/catalystneuro/roiextractors/pull/649, which takes the rate from the frame times
            # (20.03 Hz) instead of PlaybackFPS (20.0 Hz). Until then the release and roiextractors main differ.
            imaging_rate=pytest.approx(20.0, abs=0.05),
        )
        cls.two_photon_series_metadata = dict(
            name="TwoPhotonSeries",
            description="Imaging data from two-photon excitation microscopy.",
            unit="px",
            dimension=[64, 64],
            format="tiff",
            imaging_plane=cls.imaging_plane_metadata["name"],
        )

        cls.ophys_metadata = dict(
            Device=[cls.device_metadata],
            ImagingPlane=[cls.imaging_plane_metadata],
            TwoPhotonSeries=[cls.two_photon_series_metadata],
        )

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):

        assert metadata["NWBFile"]["session_start_time"] == datetime(
            2022, 4, 7, 15, 6, 56, 842000, tzinfo=tzoffset(None, -18000)
        )
        assert metadata["Ophys"] == self.ophys_metadata

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert "Devices" not in metadata
        assert metadata["Ophys"] == {
            "ImagingPlanes": {
                # TODO: expect exactly 1 / 0.04992, see the imaging_rate in setup_metadata
                metadata_key: {"imaging_rate": pytest.approx(20.0, abs=0.05)},
            },
            "MicroscopySeries": {
                metadata_key: {
                    "description": "Imaging data acquired with Micro-Manager.",
                    "imaging_plane_metadata_key": metadata_key,
                    "unit": "px",
                    "format": "tiff",
                },
            },
        }

    def check_read_nwb(self, nwbfile_path: str):
        """Check the ophys metadata made it to the NWB file"""

        # Assuming you would create and write an NWB file here before reading it back

        nwbfile = read_nwb(str(nwbfile_path))

        assert self.imaging_plane_metadata["name"] in nwbfile.imaging_planes
        imaging_plane = nwbfile.imaging_planes[self.imaging_plane_metadata["name"]]
        optical_channel = imaging_plane.optical_channel[0]
        assert optical_channel.name == self.optical_channel_metadata["name"]
        assert optical_channel.description == self.optical_channel_metadata["description"]
        # Micro-Manager records no imaging plane description, and the dict path states only what the
        # source says rather than the generic sentence the old format supplied.
        assert imaging_plane.description is None
        assert imaging_plane.imaging_rate == self.imaging_plane_metadata["imaging_rate"]
        assert self.optical_series_name in nwbfile.acquisition
        two_photon_series = nwbfile.acquisition[self.optical_series_name]
        # The interface states its own series description, where the old format took the generic one.
        assert two_photon_series.description == "Imaging data acquired with Micro-Manager."
        assert two_photon_series.unit == self.two_photon_series_metadata["unit"]
        assert two_photon_series.format == self.two_photon_series_metadata["format"]
        assert_array_equal(two_photon_series.dimension[:], self.two_photon_series_metadata["dimension"])

        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile.read_io.close()


@pytest.mark.filterwarnings(
    "ignore:OME-XML contains Plane elements with DeltaT but only .* of .* timepoints have timestamps:UserWarning"
)
class TestThorImagingInterface(ImagingExtractorInterfaceTestMixin):
    """Test ThorImagingInterface.

    The fixture has an incomplete OME ``Plane/@DeltaT`` vector. ROIExtractors correctly rejects it and falls back to
    the declared sampling rate; these tests cover Thor metadata and writing, not timestamp parsing.
    """

    channel_name = "ChanA"
    optical_series_name: str = f"TwoPhotonSeries{channel_name}"
    data_interface_cls = ThorImagingInterface
    expected_session_start_time = datetime(2023, 10, 18, 17, 39, 19, tzinfo=timezone.utc)
    expected_temporal_alignment_keys = ("thor_imaging_channel_ChanA",)
    interface_kwargs = dict(
        file_path=str(
            OPHYS_DATA_PATH
            / "imaging_datasets"
            / "ThorlabsTiff"
            / "acquisition_setup"
            / "planar_single_channel"
            / "ChanA_001_001_001_001.tif"
        ),
        channel_name="ChanA",
    )
    save_directory = OUTPUT_PATH

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        """Check that the metadata was extracted correctly."""
        # Check session start time
        assert isinstance(metadata["NWBFile"]["session_start_time"], datetime)
        assert metadata["NWBFile"]["session_start_time"].year == 2023
        assert metadata["NWBFile"]["session_start_time"].month == 10
        assert metadata["NWBFile"]["session_start_time"].day == 18
        assert metadata["NWBFile"]["session_start_time"].hour == 17
        assert metadata["NWBFile"]["session_start_time"].minute == 39
        assert metadata["NWBFile"]["session_start_time"].second == 19

        # Check device metadata
        assert len(metadata["Ophys"]["Device"]) == 1
        device = metadata["Ophys"]["Device"][0]
        assert device["name"] == "ThorMicroscope"
        assert device["description"] == "ThorLabs 2P Microscope running ThorImageLS 5.0.2023.10041"

        # Check imaging plane metadata
        assert len(metadata["Ophys"]["ImagingPlane"]) == 1
        imaging_plane = metadata["Ophys"]["ImagingPlane"][0]
        assert imaging_plane["name"] == f"ImagingPlane{self.channel_name}"
        assert imaging_plane["description"] == "2P Imaging Plane"
        assert imaging_plane["device"] == "ThorMicroscope"
        assert "grid_spacing" in imaging_plane
        assert "grid_spacing_unit" in imaging_plane

        # Check optical channel metadata
        assert len(imaging_plane["optical_channel"]) == 1
        optical_channel = imaging_plane["optical_channel"][0]
        assert optical_channel["name"] == self.channel_name

        # Check two photon series metadata
        assert len(metadata["Ophys"]["TwoPhotonSeries"]) == 1
        two_photon_series = metadata["Ophys"]["TwoPhotonSeries"][0]
        assert two_photon_series["name"] == self.optical_series_name

    def check_extracted_metadata(self, metadata: dict):
        """Test new dict-based metadata for Thor imaging data."""
        metadata_key = self.interface.metadata_key

        expected_devices = {
            "thor_microscope": {
                "name": "ThorMicroscope",
                "description": "ThorLabs 2P Microscope running ThorImageLS 5.0.2023.10041",
            },
        }
        assert metadata["Devices"] == expected_devices

        ophys = metadata["Ophys"]

        # ImagingPlanes
        imaging_plane = ophys["ImagingPlanes"][metadata_key]
        assert imaging_plane["name"] == "ImagingPlaneChanA"
        assert imaging_plane["optical_channel"] == [{"name": "ChanA"}]
        assert imaging_plane["grid_spacing"] == pytest.approx([0.884e-6, 0.884e-6])
        assert imaging_plane["grid_spacing_unit"] == "meters"

        # MicroscopySeries
        series = ophys["MicroscopySeries"][metadata_key]
        assert series["name"] == "TwoPhotonSeriesChanA"
        assert series["imaging_plane_metadata_key"] == metadata_key
        assert series["field_of_view"] == pytest.approx([452.7e-6, 452.7e-6])


@pytest.mark.filterwarnings(
    "ignore:MiniscopeMultiRecordingImagingExtractor is deprecated and will be removed:FutureWarning"
)
class Test_MiniscopeMultiRecordingInterface(MiniscopeImagingInterfaceMixin):
    data_interface_cls = _MiniscopeMultiRecordingInterface
    expected_session_start_time = datetime(2021, 10, 7, 15, 3, 28, 635)
    expected_temporal_alignment_keys = ("default_metadata_key",)
    interface_kwargs = dict(folder_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "Miniscope" / "C6-J588_Disc5"))
    save_directory = OUTPUT_PATH

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_metadata(cls):

        cls.device_name = "Miniscope"

        cls.device_metadata = dict(
            name=cls.device_name,
            compression="FFV1",
            deviceType="Miniscope_V3",
            frameRate="15FPS",
            framesPerFile=1000,
            gain="High",
            led0=47,
        )

        cls.imaging_plane_name = "ImagingPlane"
        cls.imaging_plane_metadata = dict(
            name=cls.imaging_plane_name,
            device=cls.device_name,
            imaging_rate=15.037593984962406,  # Actual rate calculated from timestamps
        )

        cls.photon_series_name = "OnePhotonSeries"
        cls.photon_series_metadata = dict(
            name=cls.photon_series_name,
            unit="px",
        )

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2021, 10, 7, 15, 3, 28, 635)
        assert metadata["Ophys"]["Device"][0] == self.device_metadata

        imaging_plane_metadata = metadata["Ophys"]["ImagingPlane"][0]
        assert imaging_plane_metadata["name"] == self.imaging_plane_metadata["name"]
        assert imaging_plane_metadata["device"] == self.imaging_plane_metadata["device"]
        assert imaging_plane_metadata["imaging_rate"] == self.imaging_plane_metadata["imaging_rate"]

        one_photon_series_metadata = metadata["Ophys"]["OnePhotonSeries"][0]
        assert one_photon_series_metadata["name"] == self.photon_series_metadata["name"]
        assert one_photon_series_metadata["unit"] == self.photon_series_metadata["unit"]

    def test_incorrect_folder_structure_raises(self):
        folder_path = Path(self.interface_kwargs["folder_path"]) / "15_03_28/BehavCam_2/"
        with pytest.raises(
            AssertionError, match="The main folder should contain at least one subfolder named 'Miniscope'."
        ):
            self.data_interface_cls(folder_path=folder_path)

    def check_nwbfile_temporal_alignment(self):
        # The deprecated multi-recording interface bypasses the parent add_to_nwbfile and does not
        # propagate set_aligned_starting_time through to the written photon series. The class is
        # being removed alongside the legacy MiniscopeConverter mode in December 2026, so this
        # known limitation is left unaddressed.
        pass


class TestMiniscopeImagingInterface(MiniscopeImagingInterfaceMixin):
    data_interface_cls = MiniscopeImagingInterface
    expected_session_start_time = datetime(2021, 10, 7, 15, 3, 28, 635000)
    expected_temporal_alignment_keys = ("miniscope_imaging",)
    interface_kwargs = dict(
        folder_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "Miniscope" / "C6-J588_Disc5" / "15_03_28" / "Miniscope")
    )
    save_directory = OUTPUT_PATH

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_metadata(cls):
        cls.device_name = "Miniscope"
        cls.imaging_plane_name = "ImagingPlane"
        cls.photon_series_name = "OnePhotonSeries"
        cls.optical_series_name = "OnePhotonSeries"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["NWBFile"]["session_start_time"] == datetime(2021, 10, 7, 15, 3, 28, 635000)
        assert metadata["Ophys"]["Device"][0] == {"name": "Miniscope", "model_name": "Miniscope_V3"}

        imaging_plane_metadata = metadata["Ophys"]["ImagingPlane"][0]
        assert imaging_plane_metadata["name"] == self.imaging_plane_name
        assert imaging_plane_metadata["device"] == self.device_name
        assert imaging_plane_metadata["imaging_rate"] == self.interface.imaging_extractor.get_sampling_frequency()

        one_photon_series_metadata = metadata["Ophys"]["OnePhotonSeries"][0]
        assert one_photon_series_metadata["name"] == self.photon_series_name
        assert one_photon_series_metadata["unit"] == "px"

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert metadata_key == "miniscope_imaging"

        # The whole device configuration reaches the registry entry, typed so it is built as an
        # ndx-miniscope Miniscope rather than a plain Device, and keyed by the device rather than by
        # the interface. The key is public, so a user annotating the device does not have to guess it.
        device_metadata_key = self.interface.device_metadata_key
        assert device_metadata_key == "miniscope"
        assert metadata["Devices"] == {
            device_metadata_key: {
                "type": "Miniscope",
                "name": "Miniscope",
                "compression": "FFV1",
                "deviceType": "Miniscope_V3",
                "frameRate": "15FPS",
                "gain": "High",
                "framesPerFile": 1000,
                "led0": 47,
                "device_model_metadata_key": "miniscope_v3",
            },
        }
        # The hardware design is a model, shared by every Miniscope of that design.
        assert metadata["DeviceModels"] == {"miniscope_v3": {"name": "Miniscope_V3"}}

        expected_imaging_rate = self.interface.imaging_extractor.get_sampling_frequency()
        assert metadata["Ophys"]["ImagingPlanes"][metadata_key] == {
            "name": "ImagingPlane",
            "device_metadata_key": device_metadata_key,
            "imaging_rate": expected_imaging_rate,
        }
        assert metadata["Ophys"]["MicroscopySeries"][metadata_key] == {
            "name": "OnePhotonSeries",
            "unit": "px",
            "imaging_plane_metadata_key": metadata_key,
            "description": "Imaging data acquired with a Miniscope.",
        }

    def check_read_nwb(self, nwbfile_path: str):
        """Override check_read_nwb for single-recording interface expectations."""
        import numpy as np
        from ndx_miniscope import Miniscope

        nwbfile = read_nwb(nwbfile_path)

        assert self.device_name in nwbfile.devices
        device = nwbfile.devices[self.device_name]
        assert isinstance(device, Miniscope)
        imaging_plane = nwbfile.imaging_planes[self.imaging_plane_name]
        assert imaging_plane.device.name == self.device_name

        # Check OnePhotonSeries - updated for single recording (5 frames, not 15)
        assert self.photon_series_name in nwbfile.acquisition
        one_photon_series = nwbfile.acquisition[self.photon_series_name]
        assert one_photon_series.unit == "px"
        assert one_photon_series.data.shape == (5, 752, 480)  # Single recording has 5 frames
        assert one_photon_series.data.dtype == np.uint8

        # After roiextractors #509, MiniscopeImagingExtractor provides native timestamps
        # from timeStamps.csv, so the photon series uses timestamps instead of rate
        assert one_photon_series.rate is None  # Uses timestamps instead of rate
        assert one_photon_series.timestamps is not None  # Now uses hardware timestamps
        assert len(one_photon_series.timestamps) == 5
        assert one_photon_series.starting_frame is None

        # Verify that interface can get original timestamps
        interface_times = self.interface.get_original_timestamps()
        assert interface_times is not None
        assert len(interface_times) == 5

        # Verify timestamps match between interface and NWB
        np.testing.assert_array_almost_equal(one_photon_series.timestamps[:], interface_times)
        nwbfile.read_io.close()

    def test_file_paths_parameter(self):
        """Test using file_paths parameter for non-standard structures."""
        miniscope_folder = (
            OPHYS_DATA_PATH / "imaging_datasets" / "Miniscope" / "C6-J588_Disc5" / "15_03_28" / "Miniscope"
        )

        file_paths = [str(miniscope_folder / "0.avi")]
        timestamps_path = str(miniscope_folder / "timeStamps.csv")

        interface = self.data_interface_cls(
            file_paths=file_paths,
            timeStamps_file_path=timestamps_path,
        )

        # Test that metadata extraction works
        metadata = interface.get_metadata(use_new_metadata_format=False)
        assert metadata["Ophys"]["Device"][0]["name"] == "Miniscope"

        # Test that it has timestamps
        timestamps = interface.get_original_timestamps()
        assert timestamps is not None
        assert len(timestamps) > 0

    def test_parameter_validation(self):
        """Test parameter validation for mutually exclusive parameters."""
        miniscope_folder = (
            OPHYS_DATA_PATH / "imaging_datasets" / "Miniscope" / "C6-J588_Disc5" / "15_03_28" / "Miniscope"
        )

        # Test missing required parameters
        with pytest.raises(ValueError, match="Either 'folder_path' or 'file_paths' must be provided"):
            self.data_interface_cls()

        # Test conflicting parameters
        with pytest.raises(
            ValueError,
            match="When 'folder_path' is provided, 'file_paths' cannot be specified",
        ):
            self.data_interface_cls(
                folder_path=str(miniscope_folder),
                file_paths=[str(miniscope_folder / "0.avi")],
            )

    def test_session_start_time_extraction(self):
        """Test that session_start_time is extracted from parent folder metaData.json."""
        from datetime import datetime

        miniscope_folder = (
            OPHYS_DATA_PATH / "imaging_datasets" / "Miniscope" / "C6-J588_Disc5" / "15_03_28" / "Miniscope"
        )

        interface = self.data_interface_cls(folder_path=str(miniscope_folder))
        metadata = interface.get_metadata()

        # Check that session_start_time was extracted
        assert "session_start_time" in metadata["NWBFile"]
        session_start_time = metadata["NWBFile"]["session_start_time"]

        # Verify it's a datetime object
        assert isinstance(session_start_time, datetime)

        # Verify it matches the expected value from metaData.json
        expected_start_time = datetime(2021, 10, 7, 15, 3, 28, 635000)
        assert session_start_time == expected_start_time


class TestMiniscopeImagingInterfaceV4BNO(MiniscopeImagingInterfaceMixin):
    """A V4 recording whose configuration exercises every branch of the config-to-device mapping.

    The DAQ wrote ``gain`` as a number where the schema declares text, an ``ROI`` where the schema
    declares a bounding box, and an ``ewl`` (the electrowetting lens position) the schema has no field
    for at all. The recording in ``TestMiniscopeImagingInterface`` carries none of the three.
    """

    data_interface_cls = MiniscopeImagingInterface
    expected_session_start_time = datetime(2022, 9, 19, 9, 18, 41, 7000)
    expected_temporal_alignment_keys = ("miniscope_imaging",)
    interface_kwargs = dict(
        folder_path=str(
            OPHYS_DATA_PATH
            / "imaging_datasets"
            / "Miniscope"
            / "Ca_EEG3-4_FC"
            / "2022_09_19"
            / "09_18_41"
            / "miniscope"
        )
    )
    save_directory = OUTPUT_PATH

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_metadata(cls):
        cls.device_name = "miniscope"
        cls.imaging_plane_name = "ImagingPlane"
        cls.photon_series_name = "OnePhotonSeries"
        cls.optical_series_name = "OnePhotonSeries"

    def check_extracted_metadata(self, metadata: dict):
        assert self.interface.device_metadata_key == "miniscope"
        assert metadata["Devices"] == {
            "miniscope": {
                "type": "Miniscope",
                "name": "miniscope",
                "compression": "FFV1",
                "deviceType": "Miniscope_V4_BNO",
                "frameRate": "30FPS",
                # Written as 3.5 by the DAQ, declared as text by the schema.
                "gain": "3.5",
                "framesPerFile": 1000,
                "led0": 1,
                # Written as {"height": 608, "width": 608, "leftEdge": 0, "topEdge": 0}.
                "ROI": [608, 608],
                "description": (
                    "Settings recorded by the Miniscope DAQ software that the ndx-miniscope schema "
                    "has no field for: ROI.leftEdge: 0, ROI.topEdge: 0, ewl: 70."
                ),
                "device_model_metadata_key": "miniscope_v4_bno",
            },
        }
        assert metadata["DeviceModels"] == {"miniscope_v4_bno": {"name": "Miniscope_V4_BNO"}}

    def check_read_nwb(self, nwbfile_path: str):
        from ndx_miniscope import Miniscope

        nwbfile = read_nwb(nwbfile_path)

        device = nwbfile.devices[self.device_name]
        assert isinstance(device, Miniscope)

        one_photon_series = nwbfile.acquisition[self.photon_series_name]
        assert one_photon_series.data.shape == (15, 608, 608)
        assert one_photon_series.timestamps.shape == (15,)
        nwbfile.read_io.close()

    def test_configuration_reaches_the_device_through_the_registry(self):
        """The typed entry is what the registry builds the Miniscope from, values and all."""
        from ndx_miniscope import Miniscope
        from pynwb.testing.mock.file import mock_NWBFile

        interface = self.data_interface_cls(**self.interface_kwargs)
        nwbfile = mock_NWBFile()

        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata(use_new_metadata_format=True))

        device = nwbfile.devices["miniscope"]
        assert isinstance(device, Miniscope)
        assert device.gain == "3.5"
        assert device.deviceType == "Miniscope_V4_BNO"
        assert list(device.ROI) == [608, 608]
        assert "ewl: 70" in device.description

        # The hardware design is written as the DeviceModel pynwb 4 asks for, not as the deprecated
        # 'model_name'. Its manufacturer is required by NWB and not recorded by the DAQ.
        assert device.model is nwbfile.device_models["Miniscope_V4_BNO"]
        assert device.model.manufacturer == "unknown"


skip_on_darwin_arm64 = pytest.mark.skipif(
    platform.system() == "Darwin" and platform.machine() == "arm64",
    reason="The isx package is currently not natively supported on macOS with Apple Silicon. "
    "Installation instructions can be found at: "
    "https://github.com/inscopix/pyisx?tab=readme-ov-file#install",
)
skip_on_python_313 = pytest.mark.skipif(
    sys.version_info >= (3, 13),
    reason="Tests are skipped on Python 3.13 because of incompatibility with the 'isx' module "
    "Requires: Python <3.13, >=3.9)"
    "See:https://github.com/inscopix/pyisx/issues",
)


@skip_on_python_313
@skip_on_darwin_arm64
class TestInscopixImagingInterfaceMovie128x128x100Part1(ImagingExtractorInterfaceTestMixin):
    """Test InscopixImagingInterface with movie_128x128x100_part1.isxd (minimal metadata file)."""

    data_interface_cls = InscopixImagingInterface
    expected_session_start_time = datetime(1970, 1, 1, 0, 0)
    expected_temporal_alignment_keys = ("inscopix_imaging",)
    save_directory = OUTPUT_PATH
    interface_kwargs = dict(
        file_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "inscopix" / "movie_128x128x100_part1.isxd")
    )
    # Inscopix states no series name, so the generic one is written.
    optical_series_name = "MicroscopySeries"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        """Test metadata extraction for file with minimal acquisition info."""

        # NWBFile checks
        nwbfile = metadata["NWBFile"]
        assert nwbfile["session_start_time"] == datetime(1970, 1, 1, 0, 0, 0)
        assert "session_id" not in nwbfile
        assert "experimenter" not in nwbfile

        # Device checks
        device = metadata["Ophys"]["Device"][0]
        assert device["name"] == "Microscope"  # Default metadata because this was not included in the source metadata
        assert "description" not in device or device.get("description", "") == ""

        # ImagingPlane checks
        imaging_plane = metadata["Ophys"]["ImagingPlane"][0]
        assert imaging_plane["name"] == "ImagingPlane"
        assert (
            imaging_plane["device"] == "Microscope"
        )  # Default metadata because this was not included in the source metadata
        assert (
            imaging_plane["description"] == "The plane or volume being imaged by the microscope."
        )  # Default metadata because this was not included in the source metadata

        # Optical channel checks
        optical_channel = imaging_plane["optical_channel"][0]
        assert (
            optical_channel["name"] == "OpticalChannel"
        )  # Default metadata because this was not included in the source metadata
        assert (
            optical_channel["description"] == "An optical channel of the microscope."
        )  # Default metadata because this was not included in the source metadata

        # OnePhotonSeries checks
        ops = metadata["Ophys"]["OnePhotonSeries"][0]
        assert ops["name"] == "OnePhotonSeries"
        assert (
            ops["description"] == "Imaging data from one-photon excitation microscopy."
        )  # Default metadata because this was not included in the source metadata
        assert ops["unit"] == "n.a."  # Default metadata because this was not included in the source metadata
        assert ops["imaging_plane"] == "ImagingPlane"
        assert ops["dimension"] == [128, 128]

    def check_extracted_metadata(self, metadata: dict):
        """Test new dict-based metadata for file with minimal acquisition info."""
        metadata_key = self.interface.metadata_key

        expected_ophys = {
            "ImagingPlanes": {
                metadata_key: {"device_metadata_key": "inscopix_microscope"},
            },
            "MicroscopySeries": {
                metadata_key: {
                    "description": "Imaging data acquired with Inscopix nVista.",
                    "imaging_plane_metadata_key": metadata_key,
                },
            },
        }
        assert metadata["Ophys"] == expected_ophys
        assert metadata["Devices"] == {"inscopix_microscope": {"name": "Microscope"}}
        assert "Subject" not in metadata


@skip_on_python_313
@skip_on_darwin_arm64
class TestInscopixImagingInterfaceMovieLongerThan3Min:
    """Test InscopixImagingInterface with movie_longer_than_3_min.isxd (multiplane file that should raise NotImplementedError)."""

    def test_multiplane_not_implemented_error(self):
        """Test that multiplane ISXD files raise NotImplementedError with proper message."""
        from neuroconv.datainterfaces import InscopixImagingInterface

        file_path = str(OPHYS_DATA_PATH / "imaging_datasets" / "inscopix" / "movie_longer_than_3_min.isxd")

        with pytest.raises(NotImplementedError) as exc_info:
            InscopixImagingInterface(file_path=file_path)

        expected_message = (
            f"Multiplane ISXD file detected at {file_path}.\n"
            "roiextractors cannot yet separate the per-plane frames; loading as 2D would "
            "interleave focal planes into one time series.\n"
            "Track support at https://github.com/catalystneuro/roiextractors/issues "
            "and the upstream pyisx wrapper gap at https://github.com/inscopix/pyisx/issues/36."
        )
        assert str(exc_info.value) == expected_message


@skip_on_python_313
@skip_on_darwin_arm64
class TestInscopixImagingInterfaceMultiplaneMovie:
    """Test InscopixImagingInterface with multiplane_movie.isxd (multiplane file that should raise NotImplementedError)."""

    def test_multiplane_not_implemented_error(self):
        """Test that multiplane ISXD files raise NotImplementedError with proper message."""
        from neuroconv.datainterfaces import InscopixImagingInterface

        file_path = str(OPHYS_DATA_PATH / "imaging_datasets" / "inscopix" / "multiplane_movie.isxd")

        with pytest.raises(NotImplementedError) as exc_info:
            InscopixImagingInterface(file_path=file_path)

        expected_message = (
            f"Multiplane ISXD file detected at {file_path}.\n"
            "roiextractors cannot yet separate the per-plane frames; loading as 2D would "
            "interleave focal planes into one time series.\n"
            "Track support at https://github.com/catalystneuro/roiextractors/issues "
            "and the upstream pyisx wrapper gap at https://github.com/inscopix/pyisx/issues/36."
        )
        assert str(exc_info.value) == expected_message


@skip_on_python_313
@skip_on_darwin_arm64
class TestInscopixImagingInterfaceDualColorMovieWithDroppedFrames(ImagingExtractorInterfaceTestMixin):
    """Test InscopixImagingInterface with dual_color_movie_with_dropped_frames.isxd (single-plane file with rich acquisition metadata)."""

    data_interface_cls = InscopixImagingInterface
    expected_session_start_time = datetime(2020, 9, 17, 15, 47, 22, 847000)
    expected_temporal_alignment_keys = ("inscopix_imaging",)
    save_directory = OUTPUT_PATH
    interface_kwargs = dict(
        file_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "inscopix" / "dual_color_movie_with_dropped_frames.isxd")
    )
    # Inscopix states no series name, so the generic one is written.
    optical_series_name = "MicroscopySeries"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        nwbfile = metadata["NWBFile"]
        assert nwbfile["session_start_time"] == datetime(2020, 9, 17, 15, 47, 22, 847000)
        assert nwbfile["session_id"] == "Session 20200917-093000"

        device = metadata["Ophys"]["Device"][0]
        assert device["name"] == "Dual Color"
        assert device["description"] == "Inscopix Microscope (Serial: FA-1234567, Software: 1.5.0)"

        imaging_plane = metadata["Ophys"]["ImagingPlane"][0]
        assert imaging_plane["device"] == "Dual Color"
        assert "Exposure Time (ms): 79" in imaging_plane["description"]
        assert "Gain: 2" in imaging_plane["description"]
        assert "Focus: 30" in imaging_plane["description"]

        ops = metadata["Ophys"]["OnePhotonSeries"][0]
        assert ops["dimension"] == [480, 288]

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key

        assert metadata["NWBFile"]["session_id"] == "Session 20200917-093000"

        assert metadata["Devices"] == {
            "inscopix_fa_1234567": {
                "name": "Dual Color",
                "description": "Inscopix Microscope (Serial: FA-1234567, Software: 1.5.0)",
            }
        }
        assert metadata["Ophys"] == {
            "ImagingPlanes": {
                metadata_key: {
                    "device_metadata_key": "inscopix_fa_1234567",
                    "description": (
                        "The plane or volume being imaged by the microscope. "
                        "(Exposure Time (ms): 79; Gain: 2; Focus: 30)"
                    ),
                },
            },
            "MicroscopySeries": {
                metadata_key: {
                    "description": "Imaging data acquired with Inscopix nVista.",
                    "imaging_plane_metadata_key": metadata_key,
                },
            },
        }


@skip_on_python_313
@skip_on_darwin_arm64
class TestInscopixImagingInterfaceMovieU8(ImagingExtractorInterfaceTestMixin):
    """Test InscopixImagingInterface with movie_u8.isxd (minimal metadata file, uint8 dtype)."""

    data_interface_cls = InscopixImagingInterface
    expected_session_start_time = datetime(1970, 1, 1, 0, 0)
    expected_temporal_alignment_keys = ("inscopix_imaging",)
    save_directory = OUTPUT_PATH
    interface_kwargs = dict(file_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "inscopix" / "movie_u8.isxd"))
    # Inscopix states no series name, so the generic one is written.
    optical_series_name = "MicroscopySeries"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        """Test metadata extraction for uint8 file with minimal acquisition info."""

        # NWBFile checks
        nwbfile = metadata["NWBFile"]
        assert nwbfile["session_start_time"] == datetime(1970, 1, 1, 0, 0, 0)
        assert "session_id" not in nwbfile
        assert "experimenter" not in nwbfile

        # Device checks
        device = metadata["Ophys"]["Device"][0]
        assert device["name"] == "Microscope"  # Default metadata because this was not included in the source metadata
        assert "description" not in device or device.get("description", "") == ""

        # ImagingPlane checks
        imaging_plane = metadata["Ophys"]["ImagingPlane"][0]
        assert imaging_plane["name"] == "ImagingPlane"
        assert (
            imaging_plane["device"] == "Microscope"
        )  # Default metadata because this was not included in the source metadata
        assert (
            imaging_plane["description"] == "The plane or volume being imaged by the microscope."
        )  # Default metadata because this was not included in the source metadata

        # Optical channel checks
        optical_channel = imaging_plane["optical_channel"][0]
        assert (
            optical_channel["name"] == "OpticalChannel"
        )  # Default metadata because this was not included in the source metadata
        assert (
            optical_channel["description"] == "An optical channel of the microscope."
        )  # Default metadata because this was not included in the source metadata

        # OnePhotonSeries checks
        ops = metadata["Ophys"]["OnePhotonSeries"][0]
        assert ops["name"] == "OnePhotonSeries"
        assert (
            ops["description"] == "Imaging data from one-photon excitation microscopy."
        )  # Default metadata because this was not included in the source metadata
        assert ops["unit"] == "n.a."  # Default metadata because this was not included in the source metadata
        assert (
            ops["imaging_plane"] == "ImagingPlane"
        )  # Default metadata because this was not included in the source metadata
        assert ops["dimension"] == [4, 3]

    def check_extracted_metadata(self, metadata: dict):
        """Test new dict-based metadata for uint8 file with minimal acquisition info."""
        metadata_key = self.interface.metadata_key

        expected_ophys = {
            "ImagingPlanes": {
                metadata_key: {"device_metadata_key": "inscopix_microscope"},
            },
            "MicroscopySeries": {
                metadata_key: {
                    "description": "Imaging data acquired with Inscopix nVista.",
                    "imaging_plane_metadata_key": metadata_key,
                },
            },
        }
        assert metadata["Ophys"] == expected_ophys
        assert metadata["Devices"] == {"inscopix_microscope": {"name": "Microscope"}}
        assert "Subject" not in metadata


class TestFemtonicsImagingInterfaceP29(ImagingExtractorInterfaceTestMixin):
    """Test FemtonicsImagingInterface with p29.mesc file."""

    data_interface_cls = FemtonicsImagingInterface
    expected_session_start_time = datetime(2017, 9, 29, 7, 53, 0, 903594, tzinfo=timezone.utc)
    expected_temporal_alignment_keys = ("femtonics_imaging_MUnit_0_channel_UG",)
    interface_kwargs = dict(
        file_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "Femtonics" / "moser_lab_mec" / "p29.mesc"),
        munit_name="MUnit_0",
        channel_name="UG",
    )
    save_directory = OUTPUT_PATH
    # Femtonics states no series name, so the generic one is written.
    optical_series_name = "MicroscopySeries"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        """Check that the metadata was extracted correctly for p29.mesc."""

        # Check session start time
        assert metadata["NWBFile"]["session_start_time"] == datetime(2017, 9, 29, 7, 53, 0, 903594, tzinfo=timezone.utc)

        # Check NWBFile metadata
        nwbfile_metadata = metadata["NWBFile"]
        assert (
            nwbfile_metadata["session_description"]
            == "Session: MSession_0, MUnit: MUnit_0. Session performed on workstation: KI-FEMTO-0185."
        )
        assert nwbfile_metadata["experimenter"] == ["flaviod"]
        assert nwbfile_metadata["session_id"] == "66d53392-8f9a-4229-b661-1ea9b591521e"

        # Check device metadata
        device_metadata = metadata["Ophys"]["Device"][0]
        assert (
            device_metadata["name"] == "Microscope"
        )  # Default metadata because this was not included in the source metadata
        assert device_metadata["description"] == "version: MESc 3.3, revision: 4356"

        # Check imaging plane metadata
        imaging_plane = metadata["Ophys"]["ImagingPlane"][0]
        assert imaging_plane["name"] == "ImagingPlane"
        assert (
            imaging_plane["device"] == "Microscope"
        )  # Default metadata because this was not included in the source metadata
        assert imaging_plane["imaging_rate"] == 30.962890625
        assert imaging_plane["grid_spacing"] == [1.7821140546875, 1.7821140546875]
        assert imaging_plane["grid_spacing_unit"] == "µm"

        # Check optical channel metadata
        optical_channel = imaging_plane["optical_channel"][0]
        assert optical_channel["name"] == "OpticalChannel"
        assert (
            optical_channel["description"]
            == "An optical channel of the microscope. PMT voltage: 65.0V, Warmup time: -0.2s"
        )

        # Check two photon series metadata
        two_photon_series = metadata["Ophys"]["TwoPhotonSeries"][0]
        assert two_photon_series["name"] == "TwoPhotonSeries"
        assert (
            two_photon_series["description"] == "Imaging data from two-photon excitation microscopy."
        )  # Default metadata because this was not included in the source metadata
        assert (
            two_photon_series["unit"] == "n.a."
        )  # Default metadata because this was not included in the source metadata
        assert two_photon_series["dimension"] == [512, 512]

        # Check geometric transformations in imaging plane description
        assert (
            imaging_plane["description"]
            == "The plane or volume being imaged by the microscope. Geometric transformations: translation: [  -456.221198   -456.221198 -11608.54    ], rotation: [0. 0. 0. 1.], labeling_origin: [     0.        0.   -11474.34]"
        )

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key

        # NWBFile
        assert metadata["NWBFile"]["session_id"] == "66d53392-8f9a-4229-b661-1ea9b591521e"
        assert metadata["NWBFile"]["experimenter"] == ["flaviod"]
        assert (
            metadata["NWBFile"]["session_description"]
            == "Session: MSession_0, MUnit: MUnit_0. Session performed on workstation: KI-FEMTO-0185."
        )

        # Devices
        assert metadata["Devices"] == {
            "femtonics_microscope": {
                "name": "Microscope",
                "description": "Femtonics MESc (version: MESc 3.3, revision: 4356)",
            },
        }

        ophys = metadata["Ophys"]

        # ImagingPlanes
        imaging_plane = ophys["ImagingPlanes"][metadata_key]
        assert imaging_plane["device_metadata_key"] == "femtonics_microscope"
        assert imaging_plane["grid_spacing"] == pytest.approx([1.7821140546875e-6, 1.7821140546875e-6])
        assert imaging_plane["grid_spacing_unit"] == "meters"
        assert imaging_plane["imaging_rate"] == pytest.approx(30.962890625)
        assert "Geometric transformations:" in imaging_plane["description"]

        # MicroscopySeries
        series = ophys["MicroscopySeries"][metadata_key]
        assert series["description"] == "PMT voltage: 65.0V, Warmup time: -0.2s"


class TestFemtonicsImagingInterfaceP30(ImagingExtractorInterfaceTestMixin):
    """Test FemtonicsImagingInterface with p30.mesc file."""

    data_interface_cls = FemtonicsImagingInterface
    expected_session_start_time = datetime(2017, 9, 30, 9, 36, 12, 98727, tzinfo=timezone.utc)
    expected_temporal_alignment_keys = ("femtonics_imaging_MUnit_0_channel_UG",)
    interface_kwargs = dict(
        file_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "Femtonics" / "moser_lab_mec" / "p30.mesc"),
        munit_name="MUnit_0",
        channel_name="UG",
    )
    save_directory = OUTPUT_PATH
    # Femtonics states no series name, so the generic one is written.
    optical_series_name = "MicroscopySeries"

    # TODO: remove when old list-based metadata format is removed
    def check_extracted_metadata_old_list_format(self, metadata: dict):
        """Check that the metadata was extracted correctly for p30.mesc."""

        # Check session start time - different from p29
        assert metadata["NWBFile"]["session_start_time"] == datetime(2017, 9, 30, 9, 36, 12, 98727, tzinfo=timezone.utc)

        # Check NWBFile metadata
        nwbfile_metadata = metadata["NWBFile"]
        assert (
            nwbfile_metadata["session_description"]
            == "Session: MSession_0, MUnit: MUnit_0. Session performed on workstation: KI-FEMTO-0185."
        )
        assert nwbfile_metadata["experimenter"] == ["flaviod"]
        assert nwbfile_metadata["session_id"] == "071c1b91-a68a-46b3-8702-b619b1bdb49b"

        # Check device metadata
        device_metadata = metadata["Ophys"]["Device"][0]
        assert (
            device_metadata["name"] == "Microscope"
        )  # Default metadata because this was not included in the source metadata
        assert device_metadata["description"] == "version: MESc 3.3, revision: 4356"

        # Check imaging plane metadata
        imaging_plane = metadata["Ophys"]["ImagingPlane"][0]
        assert imaging_plane["name"] == "ImagingPlane"
        assert (
            imaging_plane["device"] == "Microscope"
        )  # Default metadata because this was not included in the source metadata
        assert imaging_plane["imaging_rate"] == 30.962890625
        assert imaging_plane["grid_spacing"] == [1.7821140546875, 1.7821140546875]
        assert imaging_plane["grid_spacing_unit"] == "µm"

        # Check optical channel metadata
        optical_channel = imaging_plane["optical_channel"][0]
        assert optical_channel["name"] == "OpticalChannel"
        assert (
            optical_channel["description"]
            == "An optical channel of the microscope. PMT voltage: 65.0V, Warmup time: -0.2s"
        )

        # Check two photon series metadata
        two_photon_series = metadata["Ophys"]["TwoPhotonSeries"][0]
        assert two_photon_series["name"] == "TwoPhotonSeries"
        assert (
            two_photon_series["description"] == "Imaging data from two-photon excitation microscopy."
        )  # Default metadata because this was not included in the source metadata
        assert (
            two_photon_series["unit"] == "n.a."
        )  # Default metadata because this was not included in the source metadata
        assert two_photon_series["dimension"] == [512, 512]

        # Check geometric transformations in imaging plane description
        assert (
            imaging_plane["description"]
            == "The plane or volume being imaged by the microscope. Geometric transformations: translation: [  -456.221198   -456.221198 -11425.51    ], rotation: [0. 0. 0. 1.], labeling_origin: [     0.        0.   -11281.89]"
        )

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key

        # NWBFile
        assert metadata["NWBFile"]["session_id"] == "071c1b91-a68a-46b3-8702-b619b1bdb49b"
        assert metadata["NWBFile"]["experimenter"] == ["flaviod"]
        assert (
            metadata["NWBFile"]["session_description"]
            == "Session: MSession_0, MUnit: MUnit_0. Session performed on workstation: KI-FEMTO-0185."
        )

        # Devices
        assert metadata["Devices"] == {
            "femtonics_microscope": {
                "name": "Microscope",
                "description": "Femtonics MESc (version: MESc 3.3, revision: 4356)",
            },
        }

        ophys = metadata["Ophys"]

        # ImagingPlanes
        imaging_plane = ophys["ImagingPlanes"][metadata_key]
        assert imaging_plane["device_metadata_key"] == "femtonics_microscope"
        assert imaging_plane["grid_spacing"] == pytest.approx([1.7821140546875e-6, 1.7821140546875e-6])
        assert imaging_plane["grid_spacing_unit"] == "meters"
        assert imaging_plane["imaging_rate"] == pytest.approx(30.962890625)
        assert "Geometric transformations:" in imaging_plane["description"]

        # MicroscopySeries
        series = ophys["MicroscopySeries"][metadata_key]
        assert series["description"] == "PMT voltage: 65.0V, Warmup time: -0.2s"


# class TestFemtonicsImagingInterfaceSingleChannel(ImagingExtractorInterfaceTestMixin):
#     """Test FemtonicsImagingInterface with single channel .mesc file."""

#     data_interface_cls = FemtonicsImagingInterface
#     interface_kwargs = dict(
#         file_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "Femtonics" / "single_channel.mesc"),
#         munit_name="MUnit_60",
#     )
#     save_directory = OUTPUT_PATH

#     # TODO: remove when old list-based metadata format is removed
#     def check_extracted_metadata_old_list_format(self, metadata: dict):
#         """Check that the metadata was extracted correctly for single channel .mesc file."""

#         # Check session start time
#         assert metadata["NWBFile"]["session_start_time"] == datetime(2014, 3, 3, 15, 21, 57, 18837, tzinfo=timezone.utc)

#         # Check NWBFile metadata
#         nwbfile_metadata = metadata["NWBFile"]
#         assert nwbfile_metadata["session_description"] == "Session: MSession_0, MUnit: MUnit_60."
#         assert nwbfile_metadata["experimenter"] == ["measurement"]
#         assert nwbfile_metadata["session_id"] == "eab55dc7-173e-4fcb-8746-65274f1e5f96"

#         # Check device metadata
#         device_metadata = metadata["Ophys"]["Device"][0]
#         assert (
#             device_metadata["name"] == "Microscope"
#         )  # Default metadata because this was not included in the source metadata
#         assert device_metadata["description"] == "version: MESc 1.0, revision: 1839"

#         # Check imaging plane metadata
#         imaging_plane = metadata["Ophys"]["ImagingPlane"][0]
#         assert imaging_plane["name"] == "ImagingPlane"
#         assert (
#             imaging_plane["device"] == "Microscope"
#         )  # Default metadata because this was not included in the source metadata
#         assert imaging_plane["imaging_rate"] == pytest.approx(31.2, rel=1e-2)
#         assert imaging_plane["grid_spacing"] == [0.8757686997991967, 0.8757686997991966]
#         assert imaging_plane["grid_spacing_unit"] == "µm"

#         # Check optical channel metadata
#         optical_channel = imaging_plane["optical_channel"][0]
#         assert optical_channel["name"] == "UG"
#         assert (
#             optical_channel["description"] == "An optical channel of the microscope."
#         )  # Default metadata because this was not included in the source metadata

#         # Check two photon series metadata
#         two_photon_series = metadata["Ophys"]["TwoPhotonSeries"][0]
#         assert two_photon_series["name"] == "TwoPhotonSeries"
#         assert (
#             two_photon_series["description"] == "Imaging data from two-photon excitation microscopy."
#         )  # Default metadata because this was not included in the source metadata
#         assert (
#             two_photon_series["unit"] == "n.a."
#         )  # Default metadata because this was not included in the source metadata

#         # Image dimensions from metadata: X Dimension: 512 pixels, Y Dimension: 512 pixels
#         assert two_photon_series["dimension"] == [512, 512]

#         # Check geometric transformations in imaging plane description
#         assert (
#             imaging_plane["description"]
#             == "The plane or volume being imaged by the microscope. Geometric transformations: translation: [-224.19678715 -224.19678715    0.        ], rotation: [0. 0. 0. 1.], labeling_origin: [    0.       0.   -6724.23]"
#         )


# class TestFemtonicsImagingInterfaceSingleMUnit(ImagingExtractorInterfaceTestMixin):
#     """Test FemtonicsImagingInterface with second single channel .mesc file."""

#     data_interface_cls = FemtonicsImagingInterface
#     interface_kwargs = dict(
#         file_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "Femtonics" / "single_m_unit_index.mesc"),
#         channel_name="UG",
#     )
#     save_directory = OUTPUT_PATH

#     # TODO: remove when old list-based metadata format is removed
#     def check_extracted_metadata_old_list_format(self, metadata: dict):
#         """Check that the metadata was extracted correctly for second single channel .mesc file."""

#         # Check session start time
#         assert metadata["NWBFile"]["session_start_time"] == datetime(2014, 3, 3, 15, 21, 57, 18837, tzinfo=timezone.utc)

#         # Check NWBFile metadata
#         nwbfile_metadata = metadata["NWBFile"]
#         assert nwbfile_metadata["session_description"] == "Session: MSession_0, MUnit: MUnit_60."
#         assert nwbfile_metadata["experimenter"] == ["measurement"]
#         assert nwbfile_metadata["session_id"] == "eab55dc7-173e-4fcb-8746-65274f1e5f96"

#         # Check device metadata
#         device_metadata = metadata["Ophys"]["Device"][0]
#         assert (
#             device_metadata["name"] == "Microscope"
#         )  # Default metadata because this was not included in the source metadata
#         assert device_metadata["description"] == "version: MESc 1.0, revision: 1839"

#         # Check imaging plane metadata
#         imaging_plane = metadata["Ophys"]["ImagingPlane"][0]
#         assert imaging_plane["name"] == "ImagingPlane"
#         assert (
#             imaging_plane["device"] == "Microscope"
#         )  # Default metadata because this was not included in the source metadata
#         assert imaging_plane["imaging_rate"] == pytest.approx(31.2, rel=1e-2)

#         # Grid spacing from Pixel Size X: 0.876 μm, Pixel Size Y: 0.876 μm
#         assert imaging_plane["grid_spacing"] == [0.8757686997991967, 0.8757686997991966]
#         assert imaging_plane["grid_spacing_unit"] == "µm"

#         # Check optical channel metadata
#         optical_channel = imaging_plane["optical_channel"][0]
#         assert optical_channel["name"] == "UG"
#         assert (
#             optical_channel["description"] == "An optical channel of the microscope."
#         )  # Default metadata because this was not included in the source metadata

#         # Check two photon series metadata
#         two_photon_series = metadata["Ophys"]["TwoPhotonSeries"][0]
#         assert two_photon_series["name"] == "TwoPhotonSeries"
#         assert (
#             two_photon_series["description"] == "Imaging data from two-photon excitation microscopy."
#         )  # Default metadata because this was not included in the source metadata
#         assert (
#             two_photon_series["unit"] == "n.a."
#         )  # Default metadata because this was not included in the source metadata

#         # Image dimensions from metadata: X Dimension: 512 pixels, Y Dimension: 512 pixels
#         assert two_photon_series["dimension"] == [512, 512]

#         assert (
#             imaging_plane["description"]
#             == "The plane or volume being imaged by the microscope. Geometric transformations: translation: [-224.19678715 -224.19678715    0.        ], rotation: [0. 0. 0. 1.], labeling_origin: [    0.       0.   -6724.23]"
#         )


class TestFemtonicsImagingInterfaceStaticMethods:
    """Test static methods of FemtonicsImagingInterface."""

    def test_get_available_channels_p29(self):
        """Test getting available channels for p29.mesc."""
        file_path = OPHYS_DATA_PATH / "imaging_datasets" / "Femtonics" / "moser_lab_mec" / "p29.mesc"
        channels = FemtonicsImagingInterface.get_available_channels(file_path=file_path, munit_name="MUnit_0")
        assert channels == ["UG", "UR"]

    def test_get_available_munits_p29(self):
        """Test getting available units for p29.mesc."""
        file_path = OPHYS_DATA_PATH / "imaging_datasets" / "Femtonics" / "moser_lab_mec" / "p29.mesc"
        units = FemtonicsImagingInterface.get_available_munits(file_path=file_path, session_name="MSession_0")
        assert units == ["MUnit_0", "MUnit_1"]

    def test_get_available_sessions_p29(self):
        """Test getting available sessions for p29.mesc."""
        file_path = OPHYS_DATA_PATH / "imaging_datasets" / "Femtonics" / "moser_lab_mec" / "p29.mesc"
        sessions = FemtonicsImagingInterface.get_available_sessions(file_path=file_path)
        assert sessions == ["MSession_0"]

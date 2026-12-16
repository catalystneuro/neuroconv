import platform
import sys
from datetime import datetime

import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.datainterfaces import (
    CaimanSegmentationInterface,
    CnmfeSegmentationInterface,
    ExtractSegmentationInterface,
    InscopixSegmentationInterface,
    MinianSegmentationInterface,
    Suite2pSegmentationInterface,
)
from neuroconv.tools.testing.data_interface_mixins import (
    SegmentationExtractorInterfaceTestMixin,
)

try:
    from ..setup_paths import OPHYS_DATA_PATH, OUTPUT_PATH
except ImportError:
    from ..setup_paths import OPHYS_DATA_PATH, OUTPUT_PATH


class TestCaimanSegmentationInterface(SegmentationExtractorInterfaceTestMixin):
    data_interface_cls = CaimanSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("caiman_segmentation",)
    interface_kwargs = dict(
        file_path=str(OPHYS_DATA_PATH / "segmentation_datasets" / "caiman" / "caiman_analysis.hdf5")
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        assert "Devices" not in metadata
        metadata_key = self.interface.metadata_key
        assert metadata["Ophys"] == {
            "PlaneSegmentations": {
                metadata_key: {"description": "Segmentation data acquired with CaImAn."},
            },
        }


class TestCaimanSegmentationInterfaceExcludeRoiAcceptance(SegmentationExtractorInterfaceTestMixin):
    data_interface_cls = CaimanSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("caiman_segmentation",)
    interface_kwargs = dict(
        file_path=str(OPHYS_DATA_PATH / "segmentation_datasets" / "caiman" / "caiman_analysis.hdf5")
    )
    save_directory = OUTPUT_PATH
    conversion_options = dict(include_roi_acceptance=False)

    def check_extracted_metadata(self, metadata: dict):
        assert "Devices" not in metadata
        metadata_key = self.interface.metadata_key
        assert metadata["Ophys"] == {
            "PlaneSegmentations": {
                metadata_key: {"description": "Segmentation data acquired with CaImAn."},
            },
        }


class TestCaimanSegmentationInterface450(SegmentationExtractorInterfaceTestMixin):
    """Test class for CaImAn interface with a file containing quality metrics."""

    data_interface_cls = CaimanSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("caiman_segmentation",)
    interface_kwargs = dict(
        file_path=(
            OPHYS_DATA_PATH
            / "segmentation_datasets"
            / "caiman"
            / "multi_plane_with_imaging_data"
            / "mini_450_caiman_stubbed_10units_5frames.hdf5"
        )
    )
    save_directory = OUTPUT_PATH

    def test_segmentation_extractor_properties_propagated(self, setup_interface):
        """Test that quality metrics are automatically propagated to the NWB file."""
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile)

        ophys_module = nwbfile.processing["ophys"]
        image_segmentation = ophys_module["ImageSegmentation"]
        plane_segmentation = image_segmentation["PlaneSegmentation"]

        # Check that quality metrics columns exist in the plane segmentation table
        assert "snr" in plane_segmentation.colnames
        assert "r_values" in plane_segmentation.colnames

        # Check that the descriptions are correct
        expected_descriptions = {
            "snr": "Signal-to-noise ratio for each component",
            "r_values": "Spatial correlation values for each component",
            "cnn_preds": "CNN classifier predictions for component quality",
        }

        assert plane_segmentation["snr"].description == expected_descriptions["snr"]
        assert plane_segmentation["r_values"].description == expected_descriptions["r_values"]

        # Verify the quality metrics data matches expected values
        expected_snr = np.array(
            [
                0.82003892,
                1.46365421,
                2.37001396,
                1.26491304,
                0.88042214,
                0.57378107,
                1.91813623,
                1.51477906,
                1.34824757,
                4.61553793,
            ]
        )

        expected_r_values = np.array(
            [
                -0.09622008,
                0.75080916,
                0.46274736,
                0.14843417,
                -0.01086164,
                0.32011244,
                -0.06491879,
                -0.12745297,
                -0.10657519,
                -0.37634573,
            ]
        )

        # Check that the data in the NWB table matches expected values
        assert_array_almost_equal(plane_segmentation["snr"][:], expected_snr, decimal=6)
        assert_array_almost_equal(plane_segmentation["r_values"][:], expected_r_values, decimal=6)

        # CNN predictions should not be present in this test file
        assert "cnn_preds" not in plane_segmentation.colnames


class TestCaimanSegmentationInterface750(SegmentationExtractorInterfaceTestMixin):
    """Test class for CaImAn interface with a file containing quality metrics."""

    data_interface_cls = CaimanSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("caiman_segmentation",)
    interface_kwargs = dict(
        file_path=(
            OPHYS_DATA_PATH
            / "segmentation_datasets"
            / "caiman"
            / "multi_plane_with_imaging_data"
            / "mini_750_caiman_stubbed_10units_5frames.hdf5"
        )
    )
    save_directory = OUTPUT_PATH

    def test_segmentation_extractor_properties_propagated(self, setup_interface):
        """Test that quality metrics are automatically propagated to the NWB file."""
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile)

        ophys_module = nwbfile.processing["ophys"]
        image_segmentation = ophys_module["ImageSegmentation"]
        plane_segmentation = image_segmentation["PlaneSegmentation"]

        # Check that quality metrics columns exist in the plane segmentation table
        assert "snr" in plane_segmentation.colnames
        assert "r_values" in plane_segmentation.colnames

        # Check that the descriptions are correct
        expected_descriptions = {
            "snr": "Signal-to-noise ratio for each component",
            "r_values": "Spatial correlation values for each component",
            "cnn_preds": "CNN classifier predictions for component quality",
        }

        assert plane_segmentation["snr"].description == expected_descriptions["snr"]
        assert plane_segmentation["r_values"].description == expected_descriptions["r_values"]

        # Verify the quality metrics data matches expected values
        expected_snr = np.array(
            [
                3.83573586,
                0.99122825,
                1.42381208,
                2.2360468,
                5.05530997,
                2.82601472,
                3.39339375,
                1.27190148,
                4.47956692,
                2.43551304,
            ]
        )

        expected_r_values = np.array(
            [
                0.1108782,
                -0.2044603,
                -0.30995306,
                0.13629865,
                0.39358738,
                0.33849331,
                -0.31045486,
                -0.64353179,
                0.31970047,
                0.58292105,
            ]
        )

        # Check that the data in the NWB table matches expected values
        assert_array_almost_equal(plane_segmentation["snr"][:], expected_snr, decimal=6)
        assert_array_almost_equal(plane_segmentation["r_values"][:], expected_r_values, decimal=6)

        # CNN predictions should not be present in this test file
        assert "cnn_preds" not in plane_segmentation.colnames


class TestCaimanSegmentationInterface1000(SegmentationExtractorInterfaceTestMixin):
    """Test class for CaImAn interface with a file containing quality metrics."""

    data_interface_cls = CaimanSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("caiman_segmentation",)
    interface_kwargs = dict(
        file_path=(
            OPHYS_DATA_PATH
            / "segmentation_datasets"
            / "caiman"
            / "multi_plane_with_imaging_data"
            / "mini_1000_caiman_stubbed_10units_5frames.hdf5"
        )
    )
    save_directory = OUTPUT_PATH

    def test_segmentation_extractor_properties_propagated(self, setup_interface):
        """Test that quality metrics are automatically propagated to the NWB file."""
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile)

        ophys_module = nwbfile.processing["ophys"]
        image_segmentation = ophys_module["ImageSegmentation"]
        plane_segmentation = image_segmentation["PlaneSegmentation"]

        # Check that quality metrics columns exist in the plane segmentation table
        assert "snr" in plane_segmentation.colnames
        assert "r_values" in plane_segmentation.colnames

        # Check that the descriptions are correct
        expected_descriptions = {
            "snr": "Signal-to-noise ratio for each component",
            "r_values": "Spatial correlation values for each component",
            "cnn_preds": "CNN classifier predictions for component quality",
        }

        assert plane_segmentation["snr"].description == expected_descriptions["snr"]
        assert plane_segmentation["r_values"].description == expected_descriptions["r_values"]

        # Verify the quality metrics data matches expected values
        expected_snr = np.array(
            [
                2.91673987,
                1.05541609,
                1.59315755,
                4.66348506,
                2.97824475,
                2.98275578,
                2.9776668,
                2.94389109,
                1.19369399,
                1.76922279,
            ]
        )

        expected_r_values = np.array(
            [
                0.35878084,
                0.182326,
                0.34179541,
                0.45524581,
                0.13731668,
                0.58202635,
                0.26673053,
                0.29431159,
                0.3361319,
                0.34527933,
            ]
        )

        # Check that the data in the NWB table matches expected values
        assert_array_almost_equal(plane_segmentation["snr"][:], expected_snr, decimal=6)
        assert_array_almost_equal(plane_segmentation["r_values"][:], expected_r_values, decimal=6)

        # CNN predictions should not be present in this test file
        assert "cnn_preds" not in plane_segmentation.colnames


class TestCnmfeSegmentationInterface(SegmentationExtractorInterfaceTestMixin):
    data_interface_cls = CnmfeSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("cnmfe_segmentation",)
    interface_kwargs = dict(
        file_path=str(
            OPHYS_DATA_PATH / "segmentation_datasets" / "cnmfe" / "2014_04_01_p203_m19_check01_cnmfeAnalysis.mat"
        )
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        assert "Devices" not in metadata
        metadata_key = self.interface.metadata_key
        assert metadata["Ophys"] == {
            "PlaneSegmentations": {
                metadata_key: {"description": "Segmentation data acquired with CNMF-E."},
            },
        }


class TestExtractSegmentationInterfaceExtractAnalysis(SegmentationExtractorInterfaceTestMixin):
    data_interface_cls = ExtractSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("extract_segmentation",)
    interface_kwargs = dict(
        file_path=str(
            OPHYS_DATA_PATH / "segmentation_datasets" / "extract" / "2014_04_01_p203_m19_check01_extractAnalysis.mat"
        ),
        sampling_frequency=15.0,  # typically provided by user
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        assert "Devices" not in metadata
        metadata_key = self.interface.metadata_key
        assert metadata["Ophys"] == {
            "PlaneSegmentations": {
                metadata_key: {"description": "Segmentation data acquired with EXTRACT."},
            },
        }


class TestExtractSegmentationInterfacePublicOutput(SegmentationExtractorInterfaceTestMixin):
    data_interface_cls = ExtractSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("extract_segmentation",)
    interface_kwargs = dict(
        file_path=str(OPHYS_DATA_PATH / "segmentation_datasets" / "extract" / "extract_public_output.mat"),
        sampling_frequency=15.0,  # typically provided by user
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        assert "Devices" not in metadata
        metadata_key = self.interface.metadata_key
        assert metadata["Ophys"] == {
            "PlaneSegmentations": {
                metadata_key: {"description": "Segmentation data acquired with EXTRACT."},
            },
        }


def test_extract_segmentation_interface_non_default_output_struct_name():
    """Test that the value for 'output_struct_name' is propagated to the extractor level
    where an error is raised."""
    file_path = OPHYS_DATA_PATH / "segmentation_datasets" / "extract" / "extract_public_output.mat"

    with pytest.raises(AssertionError, match="Output struct name 'not_output' not found in file."):
        ExtractSegmentationInterface(
            file_path=str(file_path),
            sampling_frequency=15.0,
            output_struct_name="not_output",
        )


class TestSuite2pSegmentationInterfaceChan1Plane0(SegmentationExtractorInterfaceTestMixin):
    data_interface_cls = Suite2pSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("suite2p_segmentation_chan1_plane0",)
    save_directory = OUTPUT_PATH
    interface_kwargs = dict(
        folder_path=str(OPHYS_DATA_PATH / "segmentation_datasets" / "suite2p"),
        channel_name="chan1",
        plane_name="plane0",
    )

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_metadata(cls):
        plane_suffix = "Chan1Plane0"
        cls.imaging_plane_names = "ImagingPlane" + plane_suffix
        cls.plane_segmentation_names = "PlaneSegmentation" + plane_suffix
        cls.mean_image_names = "MeanImage" + plane_suffix
        cls.correlation_image_names = "CorrelationImage" + plane_suffix
        cls.raw_traces_names = "RoiResponseSeries" + plane_suffix
        cls.neuropil_traces_names = "Neuropil" + plane_suffix
        cls.deconvolved_trace_name = "Deconvolved" + plane_suffix

    def test_check_extracted_metadata_old_list_format(self):
        self.interface = self.data_interface_cls(**self.interface_kwargs)

        metadata = self.interface.get_metadata(use_new_metadata_format=False)

        assert metadata["Ophys"]["ImagingPlane"][0]["name"] == self.imaging_plane_names
        plane_segmentation_metadata = metadata["Ophys"]["ImageSegmentation"]["plane_segmentations"][0]
        plane_segmentation_name = self.plane_segmentation_names
        assert plane_segmentation_metadata["name"] == plane_segmentation_name
        summary_images_metadata = metadata["Ophys"]["SegmentationImages"][plane_segmentation_name]
        assert summary_images_metadata["correlation"]["name"] == self.correlation_image_names
        assert summary_images_metadata["mean"]["name"] == self.mean_image_names

        raw_traces_metadata = metadata["Ophys"]["Fluorescence"][plane_segmentation_name]["raw"]
        assert raw_traces_metadata["name"] == self.raw_traces_names
        neuropil_traces_metadata = metadata["Ophys"]["Fluorescence"][plane_segmentation_name]["neuropil"]
        assert neuropil_traces_metadata["name"] == self.neuropil_traces_names

        deconvolved_trace_metadata = metadata["Ophys"]["Fluorescence"][plane_segmentation_name]["deconvolved"]
        assert deconvolved_trace_metadata["name"] == self.deconvolved_trace_name

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert metadata_key == "suite2p_segmentation_chan1_plane0"
        assert "Devices" not in metadata
        assert metadata["Ophys"] == {
            "ImagingPlanes": {
                metadata_key: {
                    "name": "ImagingPlaneChan1Plane0",
                    "imaging_rate": 10.0,
                },
            },
            "PlaneSegmentations": {
                metadata_key: {
                    "name": "PlaneSegmentationChan1Plane0",
                    "description": "Segmentation data from Suite2p.",
                    "imaging_plane_metadata_key": metadata_key,
                },
            },
            "RoiResponses": {
                metadata_key: {
                    "raw": {"name": "RoiResponseSeriesChan1Plane0"},
                    "neuropil": {"name": "NeuropilChan1Plane0"},
                    "deconvolved": {"name": "DeconvolvedChan1Plane0"},
                },
            },
            "SegmentationImages": {
                metadata_key: {
                    "correlation": {"name": "CorrelationImageChan1Plane0"},
                    "mean": {"name": "MeanImageChan1Plane0"},
                },
            },
        }


class TestSuite2pSegmentationInterfaceChan2Plane0(SegmentationExtractorInterfaceTestMixin):
    data_interface_cls = Suite2pSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("suite2p_segmentation_chan2_plane0",)
    save_directory = OUTPUT_PATH
    interface_kwargs = dict(
        folder_path=str(OPHYS_DATA_PATH / "segmentation_datasets" / "suite2p"),
        channel_name="chan2",
        plane_name="plane0",
    )

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_metadata(cls):

        plane_suffix = "Chan2Plane0"
        cls.imaging_plane_names = "ImagingPlane" + plane_suffix
        cls.plane_segmentation_names = "PlaneSegmentation" + plane_suffix
        cls.mean_image_names = "MeanImage" + plane_suffix
        cls.correlation_image_names = "CorrelationImage" + plane_suffix
        cls.raw_traces_names = "RoiResponseSeries" + plane_suffix
        cls.neuropil_traces_names = "Neuropil" + plane_suffix
        cls.deconvolved_trace_name = None

    def test_check_extracted_metadata_old_list_format(self):
        self.interface = self.data_interface_cls(**self.interface_kwargs)

        metadata = self.interface.get_metadata(use_new_metadata_format=False)

        assert metadata["Ophys"]["ImagingPlane"][0]["name"] == self.imaging_plane_names
        plane_segmentation_metadata = metadata["Ophys"]["ImageSegmentation"]["plane_segmentations"][0]
        plane_segmentation_name = self.plane_segmentation_names
        assert plane_segmentation_metadata["name"] == plane_segmentation_name
        summary_images_metadata = metadata["Ophys"]["SegmentationImages"][plane_segmentation_name]
        assert summary_images_metadata["correlation"]["name"] == self.correlation_image_names
        assert summary_images_metadata["mean"]["name"] == self.mean_image_names

        raw_traces_metadata = metadata["Ophys"]["Fluorescence"][plane_segmentation_name]["raw"]
        assert raw_traces_metadata["name"] == self.raw_traces_names
        neuropil_traces_metadata = metadata["Ophys"]["Fluorescence"][plane_segmentation_name]["neuropil"]
        assert neuropil_traces_metadata["name"] == self.neuropil_traces_names

        if self.deconvolved_trace_name:
            deconvolved_trace_metadata = metadata["Ophys"]["Fluorescence"][plane_segmentation_name]["deconvolved"]
            assert deconvolved_trace_metadata["name"] == self.deconvolved_trace_name

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert metadata_key == "suite2p_segmentation_chan2_plane0"
        assert "Devices" not in metadata
        assert metadata["Ophys"] == {
            "ImagingPlanes": {
                metadata_key: {
                    "name": "ImagingPlaneChan2Plane0",
                    "imaging_rate": 10.0,
                },
            },
            "PlaneSegmentations": {
                metadata_key: {
                    "name": "PlaneSegmentationChan2Plane0",
                    "description": "Segmentation data from Suite2p.",
                    "imaging_plane_metadata_key": metadata_key,
                },
            },
            "RoiResponses": {
                metadata_key: {
                    "raw": {"name": "RoiResponseSeriesChan2Plane0"},
                    "neuropil": {"name": "NeuropilChan2Plane0"},
                },
            },
            "SegmentationImages": {
                metadata_key: {
                    "correlation": {"name": "CorrelationImageChan2Plane0"},
                    "mean": {"name": "MeanImageChan2Plane0"},
                },
            },
        }


class TestSuite2pSegmentationInterfaceWithStubTest(SegmentationExtractorInterfaceTestMixin):
    data_interface_cls = Suite2pSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("suite2p_segmentation_chan1_plane0",)
    interface_kwargs = dict(
        folder_path=str(OPHYS_DATA_PATH / "segmentation_datasets" / "suite2p"),
        channel_name="chan1",
        plane_name="plane0",
    )
    save_directory = OUTPUT_PATH
    conversion_options = dict(stub_test=True)

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert metadata_key == "suite2p_segmentation_chan1_plane0"
        assert "Devices" not in metadata
        assert metadata["Ophys"] == {
            "ImagingPlanes": {
                metadata_key: {
                    "name": "ImagingPlaneChan1Plane0",
                    "imaging_rate": 10.0,
                },
            },
            "PlaneSegmentations": {
                metadata_key: {
                    "name": "PlaneSegmentationChan1Plane0",
                    "description": "Segmentation data from Suite2p.",
                    "imaging_plane_metadata_key": metadata_key,
                },
            },
            "RoiResponses": {
                metadata_key: {
                    "raw": {"name": "RoiResponseSeriesChan1Plane0"},
                    "neuropil": {"name": "NeuropilChan1Plane0"},
                    "deconvolved": {"name": "DeconvolvedChan1Plane0"},
                },
            },
            "SegmentationImages": {
                metadata_key: {
                    "correlation": {"name": "CorrelationImageChan1Plane0"},
                    "mean": {"name": "MeanImageChan1Plane0"},
                },
            },
        }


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


@skip_on_darwin_arm64
@skip_on_python_313
def test_inscopix_empty_cellset_raises():
    """An Inscopix cellset holding no cells has no segmentation to write."""
    interface = InscopixSegmentationInterface(
        file_path=str(OPHYS_DATA_PATH / "segmentation_datasets" / "inscopix" / "empty_cellset.isxd")
    )

    with pytest.raises(ValueError, match="contains no segmentation data"):
        interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=interface.get_metadata())


@skip_on_darwin_arm64
@skip_on_python_313
class TestInscopixSegmentationInterfaceCellSet(SegmentationExtractorInterfaceTestMixin):
    """Tests for InscopixSegmentationInterface."""

    data_interface_cls = InscopixSegmentationInterface
    expected_session_start_time = datetime(2021, 4, 1, 12, 3, 53, 290011)
    expected_temporal_alignment_keys = ("inscopix_segmentation",)
    interface_kwargs = dict(file_path=str(OPHYS_DATA_PATH / "segmentation_datasets" / "inscopix" / "cellset.isxd"))
    save_directory = OUTPUT_PATH

    # TODO: remove these four skips once a roiextractors release includes
    # https://github.com/catalystneuro/roiextractors/pull/639 or an equivalent fix.
    def test_temporal_alignment_move_earliest_observation_to_reaches_the_nwbfile(self):
        pytest.skip(
            "roiextractors' InscopixSegmentationExtractor does not fill get_traces_dict(), so no traces are written "
            "and nothing carries a time: https://github.com/catalystneuro/roiextractors/pull/639"
        )

    def test_temporal_alignment_shift_times_reaches_the_nwbfile(self):
        pytest.skip(
            "roiextractors' InscopixSegmentationExtractor does not fill get_traces_dict(), so no traces are written "
            "and nothing carries a time: https://github.com/catalystneuro/roiextractors/pull/639"
        )

    def test_temporal_alignment_set_times_reaches_the_nwbfile(self):
        pytest.skip(
            "roiextractors' InscopixSegmentationExtractor does not fill get_traces_dict(), so no traces are written "
            "and nothing carries a time: https://github.com/catalystneuro/roiextractors/pull/639"
        )

    def test_temporal_alignment_remap_times_reaches_the_nwbfile(self):
        pytest.skip(
            "roiextractors' InscopixSegmentationExtractor does not fill get_traces_dict(), so no traces are written "
            "and nothing carries a time: https://github.com/catalystneuro/roiextractors/pull/639"
        )

    def check_extracted_metadata(self, metadata):
        """Check the new dict-based metadata format."""
        metadata_key = "inscopix_segmentation"

        assert metadata["NWBFile"]["session_id"] == "FV4581_Ret"
        assert metadata["NWBFile"]["experimenter"] == ["Bei-Xuan"]

        expected_device = {
            "name": "NVista3",
            "description": "Inscopix Microscope (Serial: 11132301, Software: 1.5.2)",
        }
        assert metadata["Devices"] == {"inscopix_11132301": expected_device}

        expected_plane_segmentation = {
            "description": "Inscopix cell segmentation using cnmfe with traces in dF over noise",
            "imaging_plane_metadata_key": metadata_key,
        }
        assert metadata["Ophys"]["PlaneSegmentations"][metadata_key] == expected_plane_segmentation
        assert metadata["Ophys"]["ImagingPlanes"][metadata_key] == {"device_metadata_key": "inscopix_11132301"}

        assert metadata["Subject"]["subject_id"] == "FV4581"
        assert "species" not in metadata["Subject"]  # the file does not state it, so it is not reported
        assert metadata["Subject"]["strain"] == "CaMKIICre"
        assert metadata["Subject"]["sex"] == "M"

    def check_extracted_metadata_old_list_format(self, metadata):
        """Check that the extracted metadata contains expected Inscopix-specific items."""
        # Check session start time extraction
        assert "session_start_time" in metadata["NWBFile"]
        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == datetime(2021, 4, 1, 12, 3, 53, 290011)

        # Check session description exact match
        assert "session_description" in metadata["NWBFile"]
        session_desc = metadata["NWBFile"]["session_description"]
        assert session_desc == "Session: FV4581_Ret; Retrieval day"

        # Check experimenter information
        assert "experimenter" in metadata["NWBFile"]
        experimenter = metadata["NWBFile"]["experimenter"]
        assert experimenter == ["Bei-Xuan"]

        # Check device information extraction
        device_list = metadata["Ophys"]["Device"]
        device_metadata = device_list[0]
        assert device_metadata["name"] == "NVista3"
        assert "description" in device_metadata
        expected_device_desc = "Inscopix NVista3; SerialNumber: 11132301; Software version 1.5.2"
        assert device_metadata["description"] == expected_device_desc

        # Check subject information extraction
        assert "Subject" in metadata
        subject = metadata["Subject"]
        assert subject["subject_id"] == "FV4581"
        assert "species" not in subject  # the file does not state it, so it is not reported
        assert "strain" in subject
        assert subject["strain"] == "CaMKIICre"
        assert subject["sex"] == "M"

        # Check imaging plane metadata
        assert "ImagingPlane" in metadata["Ophys"]
        assert len(metadata["Ophys"]["ImagingPlane"]) == 1
        imaging_plane = metadata["Ophys"]["ImagingPlane"][0]
        assert imaging_plane["name"] == "ImagingPlane"
        assert "optical_channel" in imaging_plane
        assert "device" in imaging_plane
        assert imaging_plane["device"] == "NVista3"

        # Check imaging rate extraction
        assert "imaging_rate" in imaging_plane
        np.testing.assert_allclose(imaging_plane["imaging_rate"], 9.998700168978033, rtol=1e-3)

        # Check field of view description exact match
        expected_plane_desc = (
            "Inscopix imaging plane with field of view 398x366 pixels; Focus: 1000 µm; Exposure: 33 ms; Gain: 6"
        )
        assert imaging_plane["description"] == expected_plane_desc

        # Check optical channel information
        optical_channels = imaging_plane["optical_channel"]
        assert len(optical_channels) == 1
        optical_channel = optical_channels[0]
        assert optical_channel["name"] == "OpticalChannelGreen"
        expected_optical_desc = "Inscopix green channel (LED power: 1.3 mW/mm²)"
        assert optical_channel["description"] == expected_optical_desc

        # Check plane segmentation naming
        assert "plane_segmentations" in metadata["Ophys"]["ImageSegmentation"]
        plane_segmentation_metadata = metadata["Ophys"]["ImageSegmentation"]["plane_segmentations"][0]
        assert plane_segmentation_metadata["name"] == "PlaneSegmentation"

        # Check segmentation description exact match
        segmentation_desc = metadata["Ophys"]["ImageSegmentation"]["description"]
        expected_seg_desc = "Inscopix cell segmentation using cnmfe with traces in dF over noise"
        assert segmentation_desc == expected_seg_desc

        # Check fluorescence metadata
        assert "Fluorescence" in metadata["Ophys"]
        assert "PlaneSegmentation" in metadata["Ophys"]["Fluorescence"]
        assert "raw" in metadata["Ophys"]["Fluorescence"]["PlaneSegmentation"]
        raw_traces_metadata = metadata["Ophys"]["Fluorescence"]["PlaneSegmentation"]["raw"]
        assert raw_traces_metadata["name"] == "RoiResponseSeries"


@skip_on_darwin_arm64
@skip_on_python_313
class TestInscopixSegmentationInterfaceCellSetPart1(SegmentationExtractorInterfaceTestMixin):
    """Tests for InscopixSegmentationInterface with the cellset_series_part1 dataset."""

    data_interface_cls = InscopixSegmentationInterface
    expected_session_start_time = datetime(1970, 1, 1, 0, 0)
    expected_temporal_alignment_keys = ("inscopix_segmentation",)
    interface_kwargs = dict(
        file_path=str(OPHYS_DATA_PATH / "segmentation_datasets" / "inscopix" / "cellset_series_part1.isxd")
    )
    save_directory = OUTPUT_PATH

    # TODO: remove these four skips once a roiextractors release includes
    # https://github.com/catalystneuro/roiextractors/pull/639 or an equivalent fix.
    def test_temporal_alignment_move_earliest_observation_to_reaches_the_nwbfile(self):
        pytest.skip(
            "roiextractors' InscopixSegmentationExtractor does not fill get_traces_dict(), so no traces are written "
            "and nothing carries a time: https://github.com/catalystneuro/roiextractors/pull/639"
        )

    def test_temporal_alignment_shift_times_reaches_the_nwbfile(self):
        pytest.skip(
            "roiextractors' InscopixSegmentationExtractor does not fill get_traces_dict(), so no traces are written "
            "and nothing carries a time: https://github.com/catalystneuro/roiextractors/pull/639"
        )

    def test_temporal_alignment_set_times_reaches_the_nwbfile(self):
        pytest.skip(
            "roiextractors' InscopixSegmentationExtractor does not fill get_traces_dict(), so no traces are written "
            "and nothing carries a time: https://github.com/catalystneuro/roiextractors/pull/639"
        )

    def test_temporal_alignment_remap_times_reaches_the_nwbfile(self):
        pytest.skip(
            "roiextractors' InscopixSegmentationExtractor does not fill get_traces_dict(), so no traces are written "
            "and nothing carries a time: https://github.com/catalystneuro/roiextractors/pull/639"
        )

    def check_extracted_metadata(self, metadata):
        """Check the new dict-based metadata format on a fixture without rich device metadata."""
        metadata_key = "inscopix_segmentation"

        # The fixture records no device name, serial or software, so the entry carries only the generic
        # name the file is written with, under the generic microscope key.
        assert metadata["Devices"] == {"inscopix_microscope": {"name": "Microscope"}}

        expected_plane_segmentation = {
            "description": "Inscopix cell segmentation using cnmfe with traces in dF over noise",
            "imaging_plane_metadata_key": metadata_key,
        }
        assert metadata["Ophys"]["PlaneSegmentations"][metadata_key] == expected_plane_segmentation
        assert metadata["Ophys"]["ImagingPlanes"][metadata_key] == {"device_metadata_key": "inscopix_microscope"}

        # No subject info in this fixture
        assert "Subject" not in metadata

    def check_extracted_metadata_old_list_format(self, metadata):
        """Check that the extracted metadata contains expected items."""
        # Check device has proper default name
        device_list = metadata["Ophys"]["Device"]
        device_metadata = device_list[0]
        assert device_metadata["name"] == "Microscope"

        # Check subject has defaults (should not be present if no subject data)
        assert "Subject" not in metadata

        # Check imaging plane metadata
        assert "ImagingPlane" in metadata["Ophys"]
        assert len(metadata["Ophys"]["ImagingPlane"]) == 1
        imaging_plane = metadata["Ophys"]["ImagingPlane"][0]
        assert imaging_plane["name"] == "ImagingPlane"
        assert imaging_plane["device"] == "Microscope"

        # Check field of view description exact match
        expected_plane_desc = "Inscopix imaging plane with field of view 21x21 pixels"
        assert imaging_plane["description"] == expected_plane_desc

        # Check sampling rate extraction
        assert "imaging_rate" in imaging_plane
        np.testing.assert_allclose(imaging_plane["imaging_rate"], 10.0, rtol=1e-3)

        # Check optical channel has default name
        optical_channels = imaging_plane["optical_channel"]
        optical_channel = optical_channels[0]
        assert optical_channel["name"] == "OpticalChannelDefault"
        assert optical_channel["description"] == "Inscopix optical channel"

        # Check plane segmentation naming
        assert "plane_segmentations" in metadata["Ophys"]["ImageSegmentation"]
        plane_segmentation_metadata = metadata["Ophys"]["ImageSegmentation"]["plane_segmentations"][0]
        assert plane_segmentation_metadata["name"] == "PlaneSegmentation"

        # Check segmentation description exact match (default case)
        segmentation_desc = metadata["Ophys"]["ImageSegmentation"]["description"]
        assert segmentation_desc == "Inscopix cell segmentation using cnmfe with traces in dF over noise"

        # Check fluorescence metadata
        assert "Fluorescence" in metadata["Ophys"]
        assert "PlaneSegmentation" in metadata["Ophys"]["Fluorescence"]
        assert "raw" in metadata["Ophys"]["Fluorescence"]["PlaneSegmentation"]
        raw_traces_metadata = metadata["Ophys"]["Fluorescence"]["PlaneSegmentation"]["raw"]
        assert raw_traces_metadata["name"] == "RoiResponseSeries"


class TestMinianSegmentationInterface(SegmentationExtractorInterfaceTestMixin):
    data_interface_cls = MinianSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("minian_segmentation",)
    interface_kwargs = dict(
        folder_path=OPHYS_DATA_PATH / "segmentation_datasets" / "minian" / "segmented_data_3units_100frames"
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert "Devices" not in metadata
        assert metadata["Ophys"] == {
            "PlaneSegmentations": {
                metadata_key: {"description": "Segmentation data acquired with Minian."},
            },
        }
        assert metadata["NWBFile"]["session_id"] == "Ca_EEG3-4"


class TestMinianSegmentationInterfaceExcludeRoiAcceptance(SegmentationExtractorInterfaceTestMixin):
    data_interface_cls = MinianSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("minian_segmentation",)
    interface_kwargs = dict(
        folder_path=OPHYS_DATA_PATH / "segmentation_datasets" / "minian" / "segmented_data_3units_100frames"
    )
    save_directory = OUTPUT_PATH
    conversion_options = dict(include_roi_acceptance=False)

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert "Devices" not in metadata
        assert metadata["Ophys"] == {
            "PlaneSegmentations": {
                metadata_key: {"description": "Segmentation data acquired with Minian."},
            },
        }
        assert metadata["NWBFile"]["session_id"] == "Ca_EEG3-4"


class TestMinianSegmentationInterfaceWithStubTest(SegmentationExtractorInterfaceTestMixin):
    data_interface_cls = MinianSegmentationInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("minian_segmentation",)
    interface_kwargs = dict(
        folder_path=OPHYS_DATA_PATH / "segmentation_datasets" / "minian" / "segmented_data_3units_100frames",
    )
    save_directory = OUTPUT_PATH
    conversion_options = dict(stub_test=True)

    def check_extracted_metadata(self, metadata: dict):
        metadata_key = self.interface.metadata_key
        assert "Devices" not in metadata
        assert metadata["Ophys"] == {
            "PlaneSegmentations": {
                metadata_key: {"description": "Segmentation data acquired with Minian."},
            },
        }
        assert metadata["NWBFile"]["session_id"] == "Ca_EEG3-4"

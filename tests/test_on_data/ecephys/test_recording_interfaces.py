from datetime import date, datetime, timezone
from platform import machine, python_version
from sys import platform

import numpy as np
import pytest
from hdmf.testing import TestCase
from numpy.testing import assert_array_equal
from packaging import version
from pynwb import read_nwb
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv import ConverterPipe
from neuroconv.datainterfaces import (
    AlphaOmegaRecordingInterface,
    AxonaLFPDataInterface,
    AxonaRecordingInterface,
    AxonRecordingInterface,
    BiocamRecordingInterface,
    BlackrockRecordingInterface,
    CellExplorerLFPInterface,
    CellExplorerRecordingInterface,
    EDFRecordingInterface,
    IntanRecordingInterface,
    MaxOneRecordingInterface,
    MCSRawRecordingInterface,
    MEArecRecordingInterface,
    NeuralynxRecordingInterface,
    NeuroScopeLFPInterface,
    NeuroScopeRecordingInterface,
    OpenEphysBinaryRecordingInterface,
    OpenEphysLegacyRecordingInterface,
    OpenEphysRecordingInterface,
    Plexon2RecordingInterface,
    PlexonLFPInterface,
    PlexonRecordingInterface,
    Spike2RecordingInterface,
    SpikeGadgetsRecordingInterface,
    SpikeGLXRecordingInterface,
    TdtRecordingInterface,
    WhiteMatterRecordingInterface,
)
from neuroconv.tools.testing.data_interface_mixins import (
    RecordingExtractorInterfaceTestMixin,
)

try:
    from ..setup_paths import ECEPHY_DATA_PATH, OUTPUT_PATH
except ImportError:
    from ..setup_paths import ECEPHY_DATA_PATH, OUTPUT_PATH


this_python_version = version.parse(python_version())


class TestAlphaOmegaRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = AlphaOmegaRecordingInterface
    expected_session_start_time = datetime(2021, 11, 19, 15, 23, 15)
    expected_temporal_alignment_keys = ("alpha_omega_recording_0", "alpha_omega_recording_1", "alpha_omega_recording_2")
    interface_kwargs = dict(folder_path=str(ECEPHY_DATA_PATH / "alphaomega" / "mpx_map_version4"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "alpha_omega_recording"
        expected_electrical_series = {"alpha_omega_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


class TestAxonRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = AxonRecordingInterface
    expected_session_start_time = datetime(2008, 4, 28, 14, 47, 33)
    expected_temporal_alignment_keys = ("axon_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "axon" / "File_axon_1.abf"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "axon_recording"
        expected_devices = {
            "axon_device": dict(
                name="Axon Instruments",
                description="Axon Instruments (now Molecular Devices) data acquisition system (pCLAMP/AxoScope)",
            )
        }
        # The series keeps the description the old format gives it.
        expected_electrical_series = {
            "axon_recording": dict(
                name="ElectricalSeries", description="Raw acquisition traces from Axon Binary Format file."
            )
        }

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Devices"] == expected_devices
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series
        assert all(
            electrode_group["device_metadata_key"] == "axon_device"
            for electrode_group in metadata["Ecephys"]["ElectrodeGroups"].values()
        )

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        # Check that session_start_time is extracted from ABF file
        assert "session_start_time" in metadata["NWBFile"]

        # Check device information for Axon Instruments
        devices = metadata["Ecephys"]["Device"]
        assert len(devices) >= 1
        axon_device = devices[0]
        assert axon_device["name"] == "Axon Instruments"
        assert (
            axon_device["description"]
            == "Axon Instruments (now Molecular Devices) data acquisition system (pCLAMP/AxoScope)"
        )

        # Check electrode groups have device assigned
        electrode_groups = metadata["Ecephys"]["ElectrodeGroup"]
        for electrode_group in electrode_groups:
            assert electrode_group["device"] == "Axon Instruments"

        # Check ElectricalSeriesRaw metadata
        assert "ElectricalSeriesRaw" in metadata["Ecephys"]
        electrical_series_raw = metadata["Ecephys"]["ElectricalSeriesRaw"]
        assert electrical_series_raw["name"] == "ElectricalSeriesRaw"
        assert electrical_series_raw["description"] == "Raw acquisition traces from Axon Binary Format file."


class TestAxonRecordingInterfaceExtracellular(RecordingExtractorInterfaceTestMixin):
    """Four lumbar ventral-root channels, the extracellular case the interface is for."""

    data_interface_cls = AxonRecordingInterface
    expected_session_start_time = datetime(2024, 6, 6, 13, 34, 28)
    expected_temporal_alignment_keys = ("axon_recording_0",)
    interface_kwargs = dict(
        file_path=str(ECEPHY_DATA_PATH / "axon" / "extracellular_data" / "four_electrodes" / "24606005_SampleData.abf")
    )
    save_directory = OUTPUT_PATH


class TestAxonaRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = AxonaRecordingInterface
    expected_session_start_time = datetime(2020, 10, 4, 11, 7, 7)
    expected_temporal_alignment_keys = ("axona_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "axona" / "axona_raw.bin"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "axona_recording"
        expected_devices = {
            "axona_device": dict(
                name="Axona",
                description="Axona DacqUSB, sw_version=1.2.2.16",
                device_model_metadata_key="axona_dacqusb_model",
            )
        }
        expected_device_models = {"axona_dacqusb_model": dict(name="DacqUSB", manufacturer="Axona")}
        # One group per tetrode, each linked to the single Axona device.
        expected_electrode_groups = {
            group_name: dict(name=group_name, device_metadata_key="axona_device") for group_name in ("1", "2", "3", "4")
        }

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Devices"] == expected_devices
        assert metadata["DeviceModels"] == expected_device_models
        assert metadata["Ecephys"]["ElectrodeGroups"] == expected_electrode_groups

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        # Old list-based format: the Axona device lives in the Ecephys.Device list and every electrode
        # group points at it by name.
        assert metadata["Ecephys"]["Device"] == [dict(name="Axona", description="Axona DacqUSB, sw_version=1.2.2.16")]
        for electrode_group in metadata["Ecephys"]["ElectrodeGroup"]:
            assert electrode_group["device"] == "Axona"


class TestAxonaLFPDataInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = AxonaLFPDataInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("ElectricalSeriesLFP_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "axona" / "dataset_unit_spikes" / "20140815-180secs.eeg"))
    save_directory = OUTPUT_PATH
    is_lfp_interface = True

    def check_extracted_metadata(self, metadata: dict):
        expected_electrical_series = {"ElectricalSeriesLFP": dict(name="ElectricalSeriesLFP")}

        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)

        # The mixin skips the trace comparison for a single channel, which is what this file has.
        nwbfile = read_nwb(nwbfile_path)
        written_traces = nwbfile.processing["ecephys"]["LFP"]["ElectricalSeriesLFP"].data[:]
        assert_array_equal(written_traces, self.interface.recording_extractor.get_traces(return_in_uV=False))


class TestBiocamRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = BiocamRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("biocam_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "biocam" / "biocam_hw3.0_fw1.6.brw"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        # This interface claims no device and no electrode groups, so the ElectricalSeries entry keyed
        # by metadata_key is all it emits.
        expected_metadata_key = "biocam_recording"
        expected_electrical_series = {"biocam_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


class TestBlackrockRecordingInterfaceNs5(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = BlackrockRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("blackrock_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "blackrock" / "blackrock_2_1" / "l101210-001.ns5"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "blackrock_recording"
        expected_electrical_series = {"blackrock_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


class TestBlackrockRecordingInterfaceFileSpec2_3(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = BlackrockRecordingInterface
    expected_session_start_time = datetime(2014, 1, 6, 20, 23, 5, 559000, tzinfo=timezone.utc)
    expected_temporal_alignment_keys = ("blackrock_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "blackrock" / "FileSpec2.3001.ns5"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "blackrock_recording"
        expected_electrical_series = {"blackrock_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


class TestBlackrockRecordingInterfaceNs2(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = BlackrockRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("blackrock_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "blackrock" / "blackrock_2_1" / "l101210-001.ns2"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "blackrock_recording"
        expected_electrical_series = {"blackrock_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


@pytest.mark.skipif(
    platform != "win32" and (this_python_version < version.parse("3.14") or machine() != "x86_64"),
    reason="Outside Windows, sonpy has usable wheels only on x86_64 with Python 3.14",
)
class TestSpike2RecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = Spike2RecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("spike2_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "spike2" / "m365_1sec.smrx"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "spike2_recording"
        expected_electrical_series = {"spike2_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


class TestCellExplorerRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = CellExplorerRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("cell_explorer_recording_0",)
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "cell_explorer_recording"
        expected_electrical_series = {"cell_explorer_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series

    @pytest.fixture(
        params=[
            dict(
                folder_path=str(
                    ECEPHY_DATA_PATH / "cellexplorer" / "dataset_4" / "Peter_MS22_180629_110319_concat_stubbed"
                )
            ),
            dict(
                folder_path=str(
                    ECEPHY_DATA_PATH / "cellexplorer" / "dataset_4" / "Peter_MS22_180629_110319_concat_stubbed_hdf5"
                )
            ),
        ],
        ids=["matlab", "hdf5"],
    )
    def setup_interface(self, request):
        test_id = request.node.callspec.id
        self.test_name = test_id
        self.interface_kwargs = request.param
        self.interface = self.data_interface_cls(**self.interface_kwargs)

        return self.interface, self.test_name

    def test_add_channel_metadata_to_nwb(self, setup_interface):
        channel_id = "1"
        expected_channel_properties_recorder = {
            "location": np.array([791.5, -160.0]),
            "brain_area": "CA1 - Field CA1",
            "group": "Group 5",
        }
        expected_channel_properties_electrodes = {
            "rel_x": 791.5,
            "rel_y": -160.0,
            "location": "CA1 - Field CA1",
            "group_name": "Group 5",
        }

        self.nwbfile_path = str(
            self.save_directory / f"{self.data_interface_cls.__name__}_{self.test_name}_channel.nwb"
        )

        metadata = self.interface.get_metadata()
        metadata["NWBFile"].update(session_start_time=datetime.now().astimezone())
        self.interface.run_conversion(
            nwbfile_path=self.nwbfile_path,
            overwrite=True,
            metadata=metadata,
        )

        # Test addition to recording extractor
        recording_extractor = self.interface.recording_extractor
        for key, expected_value in expected_channel_properties_recorder.items():
            extracted_value = recording_extractor.get_channel_property(channel_id=channel_id, key=key)
            if key == "location":
                assert np.allclose(expected_value, extracted_value)
            else:
                assert expected_value == extracted_value

        # Test addition to electrodes table!~
        nwbfile = read_nwb(self.nwbfile_path)
        electrode_table = nwbfile.electrodes.to_dataframe()
        electrode_table_row = electrode_table.query(f"channel_name=='{channel_id}'").iloc[0]
        for key, value in expected_channel_properties_electrodes.items():
            assert electrode_table_row[key] == value
        nwbfile.read_io.close()


# The file holds two electrode channels next to a current, a temperature and an unitless channel, so
# SpikeInterface warns about the mix while building the recording.
@pytest.mark.filterwarnings("ignore:Found a mix of voltage and non-voltage units:UserWarning")
class TestEDFRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = EDFRecordingInterface
    expected_session_start_time = datetime(2022, 3, 2, 10, 42, 19)
    expected_temporal_alignment_keys = ("edf_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "edf" / "edf+C.edf"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "edf_recording"
        expected_electrical_series = {"edf_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series
        # The patient field of this file states a sex and nothing else.
        assert metadata["Subject"] == dict(sex="F")

    def test_get_stream_names(self):
        stream_names = EDFRecordingInterface.get_stream_names(file_path=self.interface_kwargs["file_path"])

        assert stream_names == ["stream ((256.0,) Hz)"]


class TestEDFRecordingInterfaceFullMetadata(RecordingExtractorInterfaceTestMixin):
    """This file states every header field the format defines."""

    data_interface_cls = EDFRecordingInterface
    expected_session_start_time = datetime(2024, 5, 2, 9, 30)
    expected_temporal_alignment_keys = ("edf_recording_0",)
    interface_kwargs = dict(
        file_path=str(ECEPHY_DATA_PATH / "edf" / "metadata_annotations" / "full_metadata.edf"),
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        assert metadata["NWBFile"]["experimenter"] == ["Tech 01"]
        assert metadata["Subject"] == dict(subject_id="SYNTH-001", sex="F", date_of_birth="1985-03-17")

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)

        assert nwbfile.subject.subject_id == "SYNTH-001"
        assert nwbfile.subject.sex == "F"
        assert nwbfile.subject.date_of_birth.date() == date(1985, 3, 17)

        nwbfile.read_io.close()
        return super().check_read_nwb(nwbfile_path=nwbfile_path)


class TestEDFRecordingInterfaceSubsecondStart(RecordingExtractorInterfaceTestMixin):
    """This recording starts at a fraction of a second past the whole second its header states."""

    data_interface_cls = EDFRecordingInterface
    # The header's 04.05.56 plus the +0.3945312 s of the file's first timekeeping annotation.
    expected_session_start_time = datetime(2020, 1, 24, 4, 5, 56, 394531)
    expected_temporal_alignment_keys = ("edf_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "edf" / "events" / "test_subsecond.edf"))
    save_directory = OUTPUT_PATH


class TestEDFRecordingInterfaceMultiStream(RecordingExtractorInterfaceTestMixin):
    """This file sampled part of its signals at 100 Hz and the rest at 1 Hz, so it holds two streams."""

    data_interface_cls = EDFRecordingInterface
    expected_session_start_time = datetime(1989, 4, 24, 16, 13)
    expected_temporal_alignment_keys = ("edf_recording_0",)
    interface_kwargs = dict(
        file_path=str(ECEPHY_DATA_PATH / "edf" / "heterogeneous_offsets" / "same_unit_offsets_multirate.edf"),
        stream_name="stream ((100.0,) Hz)",
    )
    # This stream is three electrode channels that all state uV and carry a per-channel offset, which a
    # single ElectricalSeries can hold only in physical units. The 1 Hz stream is not the case to use
    # here: its offsets differ because a respiration, a temperature and a marker channel each bring
    # their own physical range, so it asks to have those channels excluded instead.
    conversion_options = dict(data_representation="physical_units")
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        # The patient field of this file states nothing, so no Subject is reported for it.
        assert "Subject" not in metadata

    def test_get_stream_names(self):
        stream_names = EDFRecordingInterface.get_stream_names(file_path=self.interface_kwargs["file_path"])

        assert stream_names == ["stream ((100.0,) Hz)", "stream ((1.0,) Hz)"]

    def test_stream_name_is_required_for_a_multi_stream_file(self):
        with pytest.raises(ValueError, match="several streams"):
            EDFRecordingInterface(file_path=self.interface_kwargs["file_path"])

    def test_stream_name_selects_the_channels_of_its_stream(self, setup_interface):
        assert list(self.interface.channel_ids) == ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]
        assert self.interface.recording_extractor.get_sampling_frequency() == 100.0

    def test_channels_to_skip_applies_within_the_selected_stream(self):
        interface = EDFRecordingInterface(
            file_path=self.interface_kwargs["file_path"],
            stream_name="stream ((100.0,) Hz)",
            channels_to_skip=["EOG horizontal"],
        )

        assert list(interface.channel_ids) == ["EEG Fpz-Cz", "EEG Pz-Oz"]

    def test_get_available_channel_ids_spans_every_stream(self):
        """The channel names come from the header, so a file with several streams still answers."""
        channel_ids = EDFRecordingInterface.get_available_channel_ids(file_path=self.interface_kwargs["file_path"])

        assert channel_ids == [
            "EEG Fpz-Cz",
            "EEG Pz-Oz",
            "EOG horizontal",
            "Resp oro-nasal",
            "EMG submental",
            "Temp rectal",
            "Event marker",
        ]

    def check_read_nwb(self, nwbfile_path: str):
        """The traces were written in physical units, so they are read back and compared as such."""
        from spikeinterface.core.testing import check_recordings_equal
        from spikeinterface.extractors.extractor_classes import NwbRecordingExtractor

        recording = self.interface.recording_extractor
        channel_name = recording.get_property("channel_name")
        if channel_name is None:
            channel_name = recording.get_channel_ids()
        recording = recording.rename_channels(new_channel_ids=channel_name.astype("str", copy=False))

        nwb_recording = NwbRecordingExtractor(
            file_path=nwbfile_path, electrical_series_path="acquisition/ElectricalSeries", use_pynwb=True
        )

        check_recordings_equal(RX1=recording, RX2=nwb_recording, return_in_uV=True)


class TestIntanRecordingInterfaceRHS(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = IntanRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("intan_recording_0",)
    interface_kwargs = dict(file_path=ECEPHY_DATA_PATH / "intan" / "intan_rhs_test_1.rhs")

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "intan_recording"
        expected_devices = {
            "intan_device": dict(
                name="Intan",
                description="RHS Stim/Recording System",
                device_model_metadata_key="intan_rhs2000_model",
            )
        }
        expected_electrode_groups = {
            "B": dict(
                name="B",
                device_metadata_key="intan_device",
                description="Amplifier channels recorded on Intan headstage port B.",
            )
        }
        expected_electrical_series = {"intan_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Devices"] == expected_devices
        assert metadata["Ecephys"]["ElectrodeGroups"] == expected_electrode_groups
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        # Old list-based format: the Intan device lives in the Ecephys.Device list and every
        # electrode group points at it by name.
        devices = metadata["Ecephys"]["Device"]
        assert dict(name="Intan", description="RHS Stim/Recording System") in devices
        for electrode_group in metadata["Ecephys"]["ElectrodeGroup"]:
            assert electrode_group["device"] == "Intan"

    def test_metadata_key_does_not_rename_series(self):
        # A custom metadata_key re-keys the ElectricalSeries entry but must not rename the written series;
        # the name stays the fixed interface-owned "ElectricalSeries".
        interface = IntanRecordingInterface(**self.interface_kwargs, metadata_key="custom_key")
        electrical_series = interface.get_metadata(use_new_metadata_format=True)["Ecephys"]["ElectricalSeries"]
        assert list(electrical_series) == ["custom_key"]
        assert electrical_series["custom_key"]["name"] == "ElectricalSeries"


class TestIntanRecordingInterfaceRHD(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = IntanRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("intan_recording_0",)
    interface_kwargs = dict(file_path=ECEPHY_DATA_PATH / "intan" / "intan_rhd_test_1.rhd")
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "intan_recording"
        expected_devices = {
            "intan_device": dict(
                name="Intan",
                description="RHD Recording System",
                device_model_metadata_key="intan_rhd2000_model",
            )
        }
        expected_electrical_series = {"intan_recording": dict(name="ElectricalSeries")}
        expected_electrode_groups = {
            port: dict(
                name=port,
                device_metadata_key="intan_device",
                description=f"Amplifier channels recorded on Intan headstage port {port}.",
            )
            for port in ("A", "B", "C")
        }

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Devices"] == expected_devices
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series
        assert metadata["Ecephys"]["ElectrodeGroups"] == expected_electrode_groups

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        # Old list-based format: the Intan device lives in the Ecephys.Device list and every
        # electrode group points at it by name.
        devices = metadata["Ecephys"]["Device"]
        assert dict(name="Intan", description="RHD Recording System") in devices
        for electrode_group in metadata["Ecephys"]["ElectrodeGroup"]:
            assert electrode_group["device"] == "Intan"

    def test_headstage_port_is_written_as_group_name_and_column(self, setup_interface):
        # The port names the electrode group and is also written per channel, because the two survive
        # different things: attaching a probe regroups the channels and overwrites the group name, while
        # the port stays true of every channel afterwards.
        expected_ports = ["A", "B", "C"]

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile)

        assert sorted(nwbfile.electrode_groups) == expected_ports
        assert sorted(set(nwbfile.electrodes["port"].data[:])) == expected_ports
        # SpikeInterface's ``group_names`` is restated as ``port``, so it must not also reach the table
        # under a name one character from the ``group_name`` column beside it.
        assert "group_names" not in nwbfile.electrodes.colnames

    def test_devices_written_correctly(self, setup_interface):

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile)

        nwbfile.devices["Intan"].name == "Intan"
        len(nwbfile.devices) == 1

        nwbfile.devices["Intan"].description == "RHD Recording System"

    def test_not_adding_extra_devices_when_recording_has_groups(self, setup_interface):
        # Test that no extra-devices are added when the recording has groups

        nwbfile = mock_NWBFile()
        recording = self.interface.recording_extractor
        num_channels = recording.get_num_channels()
        channel_groups = np.full(shape=num_channels, fill_value=0, dtype=int)
        channel_groups[::2] = 1  # Every other channel is in group 1, the rest are in group 0
        recording.set_channel_groups(groups=channel_groups)
        # The interface named the groups after the headstage port, so that name is stale once the channels
        # are re-grouped and has to be restated alongside the new groups.
        recording.set_property(key="group_name", values=[str(group) for group in channel_groups])

        self.interface.add_to_nwbfile(nwbfile=nwbfile)
        assert len(nwbfile.devices) == 1

        nwbfile = mock_NWBFile()
        recording = self.interface.recording_extractor
        num_channels = recording.get_num_channels()
        group_names = np.full(shape=num_channels, fill_value="A", dtype="str")
        group_names[::2] = "B"  # Every other channel group is named B, the rest are named A
        recording.set_property("group_name", group_names)

        self.interface.add_to_nwbfile(nwbfile=nwbfile)
        assert len(nwbfile.devices) == 1


class TestIntanRecordingInterfaceRHDOneFilePerChannel(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = IntanRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("intan_recording_0",)
    interface_kwargs = dict(file_path=ECEPHY_DATA_PATH / "intan" / "intan_fpc_test_231117_052630/info.rhd")
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "intan_recording"
        expected_devices = {
            "intan_device": dict(
                name="Intan",
                description="RHD Recording System",
                device_model_metadata_key="intan_rhd2000_model",
            )
        }
        expected_electrical_series = {"intan_recording": dict(name="ElectricalSeries")}
        expected_electrode_groups = {
            port: dict(
                name=port,
                device_metadata_key="intan_device",
                description=f"Amplifier channels recorded on Intan headstage port {port}.",
            )
            for port in ("A", "B")
        }

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Devices"] == expected_devices
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series
        assert metadata["Ecephys"]["ElectrodeGroups"] == expected_electrode_groups

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        # Old list-based format: the Intan device lives in the Ecephys.Device list and every
        # electrode group points at it by name.
        devices = metadata["Ecephys"]["Device"]
        assert dict(name="Intan", description="RHD Recording System") in devices
        for electrode_group in metadata["Ecephys"]["ElectrodeGroup"]:
            assert electrode_group["device"] == "Intan"

    def test_headstage_port_is_written_as_group_name_and_column(self, setup_interface):
        # The port names the electrode group and is also written per channel, because the two survive
        # different things: attaching a probe regroups the channels and overwrites the group name, while
        # the port stays true of every channel afterwards.
        expected_ports = ["A", "B"]

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile)

        assert sorted(nwbfile.electrode_groups) == expected_ports
        assert sorted(set(nwbfile.electrodes["port"].data[:])) == expected_ports
        # SpikeInterface's ``group_names`` is restated as ``port``, so it must not also reach the table
        # under a name one character from the ``group_name`` column beside it.
        assert "group_names" not in nwbfile.electrodes.colnames

    def test_devices_written_correctly(self, setup_interface):

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile)

        nwbfile.devices["Intan"].name == "Intan"
        len(nwbfile.devices) == 1

        nwbfile.devices["Intan"].description == "RHD Recording System"

    def test_not_adding_extra_devices_when_recording_has_groups(self, setup_interface):
        # Test that no extra-devices are added when the recording has groups

        nwbfile = mock_NWBFile()
        recording = self.interface.recording_extractor
        num_channels = recording.get_num_channels()
        channel_groups = np.full(shape=num_channels, fill_value=0, dtype=int)
        channel_groups[::2] = 1  # Every other channel is in group 1, the rest are in group 0
        recording.set_channel_groups(groups=channel_groups)
        # The interface named the groups after the headstage port, so that name is stale once the channels
        # are re-grouped and has to be restated alongside the new groups.
        recording.set_property(key="group_name", values=[str(group) for group in channel_groups])

        self.interface.add_to_nwbfile(nwbfile=nwbfile)
        assert len(nwbfile.devices) == 1

        nwbfile = mock_NWBFile()
        recording = self.interface.recording_extractor
        num_channels = recording.get_num_channels()
        group_names = np.full(shape=num_channels, fill_value="A", dtype="str")
        group_names[::2] = "B"  # Every other channel group is named B, the rest are named A
        recording.set_property("group_name", group_names)

        self.interface.add_to_nwbfile(nwbfile=nwbfile)
        assert len(nwbfile.devices) == 1


class TestIntanRecordingInterfaceRHDOneFilePerSignal(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = IntanRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("intan_recording_0",)
    interface_kwargs = dict(file_path=ECEPHY_DATA_PATH / "intan" / "intan_fps_test_231117_052500/info.rhd")
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "intan_recording"
        expected_devices = {
            "intan_device": dict(
                name="Intan",
                description="RHD Recording System",
                device_model_metadata_key="intan_rhd2000_model",
            )
        }
        expected_electrical_series = {"intan_recording": dict(name="ElectricalSeries")}
        expected_electrode_groups = {
            port: dict(
                name=port,
                device_metadata_key="intan_device",
                description=f"Amplifier channels recorded on Intan headstage port {port}.",
            )
            for port in ("A", "B")
        }

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Devices"] == expected_devices
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series
        assert metadata["Ecephys"]["ElectrodeGroups"] == expected_electrode_groups

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        # Old list-based format: the Intan device lives in the Ecephys.Device list and every
        # electrode group points at it by name.
        devices = metadata["Ecephys"]["Device"]
        assert dict(name="Intan", description="RHD Recording System") in devices
        for electrode_group in metadata["Ecephys"]["ElectrodeGroup"]:
            assert electrode_group["device"] == "Intan"

    def test_headstage_port_is_written_as_group_name_and_column(self, setup_interface):
        # The port names the electrode group and is also written per channel, because the two survive
        # different things: attaching a probe regroups the channels and overwrites the group name, while
        # the port stays true of every channel afterwards.
        expected_ports = ["A", "B"]

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile)

        assert sorted(nwbfile.electrode_groups) == expected_ports
        assert sorted(set(nwbfile.electrodes["port"].data[:])) == expected_ports
        # SpikeInterface's ``group_names`` is restated as ``port``, so it must not also reach the table
        # under a name one character from the ``group_name`` column beside it.
        assert "group_names" not in nwbfile.electrodes.colnames

    def test_devices_written_correctly(self, setup_interface):

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile)

        nwbfile.devices["Intan"].name == "Intan"
        len(nwbfile.devices) == 1

        nwbfile.devices["Intan"].description == "RHD Recording System"

    def test_not_adding_extra_devices_when_recording_has_groups(self, setup_interface):
        # Test that no extra-devices are added when the recording has groups

        nwbfile = mock_NWBFile()
        recording = self.interface.recording_extractor
        num_channels = recording.get_num_channels()
        channel_groups = np.full(shape=num_channels, fill_value=0, dtype=int)
        channel_groups[::2] = 1  # Every other channel is in group 1, the rest are in group 0
        recording.set_channel_groups(groups=channel_groups)
        # The interface named the groups after the headstage port, so that name is stale once the channels
        # are re-grouped and has to be restated alongside the new groups.
        recording.set_property(key="group_name", values=[str(group) for group in channel_groups])

        self.interface.add_to_nwbfile(nwbfile=nwbfile)
        assert len(nwbfile.devices) == 1

        nwbfile = mock_NWBFile()
        recording = self.interface.recording_extractor
        num_channels = recording.get_num_channels()
        group_names = np.full(shape=num_channels, fill_value="A", dtype="str")
        group_names[::2] = "B"  # Every other channel group is named B, the rest are named A
        recording.set_property("group_name", group_names)

        self.interface.add_to_nwbfile(nwbfile=nwbfile)
        assert len(nwbfile.devices) == 1


@pytest.mark.skip(reason="This interface fails to load the necessary plugin sometimes.")
class TestMaxOneRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = MaxOneRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("maxone_recording_0",)
    interface_kwargs = dict(
        file_path=str(ECEPHY_DATA_PATH / "maxwell" / "MaxOne_data" / "Record" / "000011" / "data.raw.h5")
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "maxone_recording"
        # The old format leaves the pipeline's placeholder device named "DeviceEcephys" and only rewrites
        # its description; here the recording system is named.
        expected_devices = {
            "maxone_device": dict(
                name="MaxOne",
                description="Recorded using Maxwell version '20190530'.",
                device_model_metadata_key="maxone_model",
            )
        }
        expected_device_models = {"maxone_model": dict(name="MaxOne", manufacturer="MaxWell Biosystems")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Devices"] == expected_devices
        assert metadata["DeviceModels"] == expected_device_models
        assert all(
            electrode_group["device_metadata_key"] == "maxone_device"
            for electrode_group in metadata["Ecephys"]["ElectrodeGroups"].values()
        )

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert len(metadata["Ecephys"]["Device"]) == 1
        assert metadata["Ecephys"]["Device"][0]["name"] == "DeviceEcephys"
        assert metadata["Ecephys"]["Device"][0]["description"] == "Recorded using Maxwell version '20190530'."


class TestMCSRawRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = MCSRawRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("mcs_raw_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "rawmcs" / "raw_mcs_with_header_1.raw"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "mcs_raw_recording"
        expected_electrical_series = {"mcs_raw_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


class TestMEArecRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = MEArecRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("mearec_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "mearec" / "mearec_test_10s.h5"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "mearec_recording"
        # The name is the electrode template the simulation used, which the file records; the old
        # format's invented device description is gone.
        expected_devices = {"mearec_device": dict(name="Neuronexus-32")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Devices"] == expected_devices
        assert all(
            electrode_group["device_metadata_key"] == "mearec_device"
            for electrode_group in metadata["Ecephys"]["ElectrodeGroups"].values()
        )
        # The simulation parameters stay the series description, as in the old format.
        series_metadata = metadata["Ecephys"]["ElectricalSeries"][expected_metadata_key]
        assert '"duration": 10.0' in series_metadata["description"]

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert len(metadata["Ecephys"]["Device"]) == 1
        assert metadata["Ecephys"]["Device"][0]["name"] == "Neuronexus-32"
        assert metadata["Ecephys"]["Device"][0]["description"] == "The ecephys device for the MEArec recording."
        # assert len(metadata["Ecephys"]["ElectrodeGroup"]) == 1
        # do not test this condition because in the test we are setting a mock probe
        assert metadata["Ecephys"]["ElectrodeGroup"][0]["device"] == "Neuronexus-32"
        assert metadata["Ecephys"]["ElectricalSeries"]["description"] == (
            '{"angle_tol": 15, "bursting": false, "chunk_duration": 0, "color_noise_floor": 1, '
            '"color_peak": 300, "color_q": 2, "drift_mode": "slow", "drifting": false, '
            '"duration": 10.0, "exp_decay": 0.2, "extract_waveforms": false, '
            '"far_neurons_exc_inh_ratio": 0.8, "far_neurons_max_amp": 10, "far_neurons_n": 300, '
            '"far_neurons_noise_floor": 0.5, "fast_drift_max_jump": 20, "fast_drift_min_jump": 5, '
            '"fast_drift_period": 10, "filter": true, "filter_cutoff": [300, 6000], "filter_order": 3, '
            '"max_burst_duration": 100, "modulation": "electrode", "mrand": 1, '
            '"n_burst_spikes": 10, "n_bursting": null, "n_drifting": null, "n_neurons": 10, '
            '"noise_color": false, "noise_half_distance": 30, "noise_level": 10, '
            '"noise_mode": "uncorrelated", "overlap": false, "preferred_dir": [0, 0, 1], '
            '"sdrand": 0.05, "shape_mod": false, "shape_stretch": 30.0, "slow_drift_velocity": 5, '
            '"sync_jitt": 1, "sync_rate": null, "t_start_drift": 0}'
        )


class TestNeuralynxRecordingInterfaceV574(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = NeuralynxRecordingInterface
    expected_session_start_time = datetime(2017, 2, 16, 17, 56, 4)
    expected_temporal_alignment_keys = (
        "neuralynx_recording_0",
        "neuralynx_recording_1",
        "neuralynx_recording_2",
        "neuralynx_recording_3",
    )
    interface_kwargs = dict(
        folder_path=str(ECEPHY_DATA_PATH / "neuralynx" / "Cheetah_v5.7.4" / "original_data"), gap_tolerance_ms=1.0
    )

    save_directory = OUTPUT_PATH

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        file_metadata = metadata["NWBFile"]
        assert metadata["NWBFile"]["session_id"] == "d8ba8eef-8d11-4cdc-86dc-05f50d4ba13d"
        assert '"FileType": "NCS"' in file_metadata["notes"]
        assert '"recording_closed": "2017-02-16 18:01:18"' in file_metadata["notes"]
        assert '"ADMaxValue": "32767"' in file_metadata["notes"]
        assert '"sampling_rate": "32000.0"' in file_metadata["notes"]
        assert metadata["Ecephys"]["Device"][-1] == {
            "name": "AcqSystem1 DigitalLynxSX",
            "description": "Cheetah 5.7.4",
        }

    def check_read_nwb(self, nwbfile_path):
        super().check_read_nwb(nwbfile_path)
        expected_single_channel_props = {
            "DSPLowCutFilterEnabled": "True",
            "DspLowCutFrequency": 10,
            "DspLowCutNumTaps": 0,
            "DspLowCutFilterType": "DCO",
            "DSPHighCutFilterEnabled": "True",
            "DspHighCutFrequency": 9000,
            "DspHighCutNumTaps": 64,
            "DspHighCutFilterType": "FIR",
            "DspDelayCompensation": "True",
        }

        n_channels = self.interface.recording_extractor.get_num_channels()

        for key, exp_value in expected_single_channel_props.items():
            extracted_value = self.interface.recording_extractor.get_property(key)
            assert len(extracted_value) == n_channels
            assert exp_value == extracted_value[0]


class TestNeuralynxRecordingInterfaceV563(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = NeuralynxRecordingInterface
    expected_session_start_time = datetime(2016, 11, 28, 21, 50, 33, 322000)
    expected_temporal_alignment_keys = ("neuralynx_recording_0", "neuralynx_recording_1")
    interface_kwargs = dict(
        folder_path=str(ECEPHY_DATA_PATH / "neuralynx" / "Cheetah_v5.6.3" / "original_data"), gap_tolerance_ms=1.0
    )

    save_directory = OUTPUT_PATH

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        file_metadata = metadata["NWBFile"]
        assert '"FileType": "CSC"' in file_metadata["notes"]
        assert '"recording_closed": "2016-11-28 22:44:41.145000"' in file_metadata["notes"]
        assert '"ADMaxValue": "32767"' in file_metadata["notes"]
        assert '"sampling_rate": "2000.0"' in file_metadata["notes"]
        assert metadata["Ecephys"]["Device"][-1] == {"name": "DigitalLynxSX", "description": "Cheetah 5.6.3"}


class TestNeuralynxRecordingInterfaceV540(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = NeuralynxRecordingInterface
    expected_session_start_time = datetime(2001, 1, 1, 0, 0)
    expected_temporal_alignment_keys = ("neuralynx_recording_0",)
    interface_kwargs = dict(folder_path=str(ECEPHY_DATA_PATH / "neuralynx" / "Cheetah_v5.4.0" / "original_data"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        file_metadata = metadata["NWBFile"]
        assert '"recording_closed": "2001-01-01 00:00:00"' in file_metadata["notes"]
        assert '"ADMaxValue": "32767"' in file_metadata["notes"]
        assert '"sampling_rate": "1017.375"' in file_metadata["notes"]
        assert metadata["Ecephys"]["Device"][-1] == {"name": "DigitalLynx", "description": "Cheetah 5.4.0"}


class TestMultiStreamNeuralynxRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = NeuralynxRecordingInterface
    expected_session_start_time = datetime(2021, 2, 26, 15, 46, 52)
    expected_temporal_alignment_keys = ("neuralynx_recording_0",)
    interface_kwargs = dict(
        folder_path=str(ECEPHY_DATA_PATH / "neuralynx" / "Cheetah_v6.4.1dev" / "original_data"),
        stream_name="stream0_32000Hz_2mVRange_DSPFilter2",
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        file_metadata = metadata["NWBFile"]

        assert metadata["NWBFile"]["session_id"] == "f58d55bb-22f6-4682-b3a2-aa116fabb78e"
        assert '"FileType": "NCS"' in file_metadata["notes"]
        assert '"recording_closed": "2021-10-12 09:07:58"' in file_metadata["notes"]
        assert '"ADMaxValue": "32767"' in file_metadata["notes"]
        assert metadata["Ecephys"]["Device"][-1] == {
            "name": "AcqSystem1 DigitalLynxSX",
            "description": "Cheetah 6.4.1.dev0",
        }

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "neuralynx_recording"
        # The acquisition system and the Cheetah version come from the header; the description is the
        # application name and version the file was written with.
        expected_devices = {"neuralynx_device": dict(name="AcqSystem1 DigitalLynxSX", description="Cheetah 6.4.1.dev0")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Devices"] == expected_devices
        assert all(
            electrode_group["device_metadata_key"] == "neuralynx_device"
            for electrode_group in metadata["Ecephys"]["ElectrodeGroups"].values()
        )
        assert metadata["NWBFile"]["session_id"] == "f58d55bb-22f6-4682-b3a2-aa116fabb78e"


class TestNeuralynxRecordingInterfaceStreamWithGaps(RecordingExtractorInterfaceTestMixin):
    # 2 kHz with three gaps next to 32 kHz without, which neo cannot open as one folder
    data_interface_cls = NeuralynxRecordingInterface
    expected_session_start_time = datetime(2023, 11, 2, 13, 39, 27)
    expected_temporal_alignment_keys = (
        "neuralynx_recording_0",
        "neuralynx_recording_1",
        "neuralynx_recording_2",
        "neuralynx_recording_3",
    )
    interface_kwargs = dict(
        folder_path=str(
            ECEPHY_DATA_PATH / "neuralynx" / "pegasus" / "version_2_1_3" / "time_structure" / "gaps_in_one_of_two_rates"
        ),
        stream_name="stream1_2000Hz_10mVRange_DSPFilter0",
        gap_tolerance_ms=1.0,
    )
    save_directory = OUTPUT_PATH


class TestNeuralynxRecordingInterfaceStreamWithoutGaps(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = NeuralynxRecordingInterface
    expected_session_start_time = datetime(2023, 11, 2, 13, 39, 27)
    expected_temporal_alignment_keys = ("neuralynx_recording_0",)
    interface_kwargs = dict(
        folder_path=str(
            ECEPHY_DATA_PATH / "neuralynx" / "pegasus" / "version_2_1_3" / "time_structure" / "gaps_in_one_of_two_rates"
        ),
        stream_name="stream0_32000Hz_1mVRange_DSPFilter1",
        gap_tolerance_ms=1.0,
    )
    save_directory = OUTPUT_PATH


class TestNeuralynxRecordingInterfaceStreamsWithDifferentGaps(RecordingExtractorInterfaceTestMixin):
    # two 32 kHz streams with different filters that lost data at different times
    data_interface_cls = NeuralynxRecordingInterface
    expected_session_start_time = datetime(2019, 12, 13, 15, 14, 8, 907000)
    expected_temporal_alignment_keys = ("neuralynx_recording_0", "neuralynx_recording_1", "neuralynx_recording_2")
    interface_kwargs = dict(
        folder_path=str(
            ECEPHY_DATA_PATH
            / "neuralynx"
            / "files_with_errors"
            / "cheetah"
            / "version_5_5_1"
            / "file_not_closed_properly"
        ),
        stream_name="stream0_32000Hz_2mVRange_DSPFilter0",
        gap_tolerance_ms=1.0,
    )
    save_directory = OUTPUT_PATH


class TestNeuroScopeRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = NeuroScopeRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("neuroscope_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "neuroscope" / "test1" / "test1.dat"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "neuroscope_recording"
        # The .xml gives the shank structure and no device, so the groups are keyed by name and link to
        # nothing; the old format's empty location and placeholder device link are not carried over.
        expected_electrode_groups = {"Group1": dict(name="Group1"), "Group2": dict(name="Group2")}
        expected_electrode_column_names = ["shank_electrode_number", "group_name"]

        assert self.interface.metadata_key == expected_metadata_key
        assert "Devices" not in metadata
        assert metadata["Ecephys"]["ElectrodeGroups"] == expected_electrode_groups
        # Electrode-table columns keep their list shape; the dict migration is a follow-up.
        assert [column["name"] for column in metadata["Ecephys"]["Electrodes"]] == expected_electrode_column_names


class TestNeuroScopeLFPInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = NeuroScopeLFPInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("neuroscope_lfp_0",)
    interface_kwargs = dict(
        file_path=str(ECEPHY_DATA_PATH / "neuroscope" / "dataset_1" / "YutaMouse42-151117.eeg"),
        xml_file_path=str(ECEPHY_DATA_PATH / "neuroscope" / "dataset_1" / "YutaMouse42-151117.xml"),
    )
    save_directory = OUTPUT_PATH
    is_lfp_interface = True

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "neuroscope_lfp"
        expected_electrical_series = {"neuroscope_lfp": dict(name="ElectricalSeriesLFP")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


class TestOpenEphysBinaryRecordingInterfaceClassMethodsAndAssertions:

    data_interface_cls = OpenEphysBinaryRecordingInterface

    def test_get_stream_names(self):

        stream_names = self.data_interface_cls.get_stream_names(
            folder_path=str(ECEPHY_DATA_PATH / "openephysbinary" / "v0.5.3_two_neuropixels_stream" / "Record_Node_107")
        )

        assert stream_names == ["Record_Node_107#Neuropix-PXI-116.0", "Record_Node_107#Neuropix-PXI-116.1"]

    def test_folder_structure_assertion(self):
        with pytest.raises(
            ValueError,
            match=r"Unable to identify the OpenEphys folder structure! Please check that your `folder_path` contains a settings.xml file and sub-folders of the following form: 'experiment<index>' -> 'recording<index>' -> 'continuous'.",
        ):
            OpenEphysBinaryRecordingInterface(folder_path=str(ECEPHY_DATA_PATH / "openephysbinary"))

    def test_stream_name_missing_assertion(self):
        with pytest.raises(
            ValueError,
            match=r"More than one stream is detected! Please specify which stream you wish to load with the `stream_name` argument. To see what streams are available, call\s+`OpenEphysRecordingInterface.get_stream_names\(folder_path=\.\.\.\)`.",
        ):
            OpenEphysBinaryRecordingInterface(
                folder_path=str(
                    ECEPHY_DATA_PATH / "openephysbinary" / "v0.5.3_two_neuropixels_stream" / "Record_Node_107"
                )
            )

    def test_stream_name_not_available_assertion(self):
        with pytest.raises(
            ValueError,
            match=r"The selected stream 'not_a_stream' is not in the available streams '\['Record_Node_107#Neuropix-PXI-116.0', 'Record_Node_107#Neuropix-PXI-116.1'\]'!",
        ):
            OpenEphysBinaryRecordingInterface(
                folder_path=str(
                    ECEPHY_DATA_PATH / "openephysbinary" / "v0.5.3_two_neuropixels_stream" / "Record_Node_107"
                ),
                stream_name="not_a_stream",
            )


class TestOpenEphysBinaryRecordingInterfaceVersion0_4_4(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = OpenEphysBinaryRecordingInterface
    expected_session_start_time = datetime(2021, 2, 15, 17, 20, 4)
    expected_temporal_alignment_keys = ("open_ephys_recording_0",)
    interface_kwargs = dict(folder_path=str(ECEPHY_DATA_PATH / "openephysbinary" / "v0.4.4.1_with_video_tracking"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        # Shape-only migration: the interface claims no device and no electrode groups, so the whole
        # Ecephys block is the single ElectricalSeries entry keyed by metadata_key.
        expected_ecephys_metadata = {"ElectricalSeries": {"open_ephys_recording": dict(name="ElectricalSeries")}}
        assert metadata["Ecephys"] == expected_ecephys_metadata
        assert "Devices" not in metadata

    def test_metadata_key_does_not_rename_series(self):
        # A custom metadata_key re-keys the ElectricalSeries entry but must not rename the written series;
        # the name stays the fixed interface-owned "ElectricalSeries".
        interface = OpenEphysBinaryRecordingInterface(**self.interface_kwargs, metadata_key="custom_key")
        electrical_series = interface.get_metadata(use_new_metadata_format=True)["Ecephys"]["ElectricalSeries"]
        assert list(electrical_series) == ["custom_key"]
        assert electrical_series["custom_key"]["name"] == "ElectricalSeries"


class TestOpenEphysBinaryRecordingInterfaceVersion0_5_3_Stream1(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = OpenEphysBinaryRecordingInterface
    expected_session_start_time = datetime(2020, 11, 24, 15, 46, 56)
    expected_temporal_alignment_keys = ("open_ephys_recording_0",)
    interface_kwargs = dict(
        folder_path=str(ECEPHY_DATA_PATH / "openephysbinary" / "v0.5.3_two_neuropixels_stream" / "Record_Node_107"),
        stream_name="Record_Node_107#Neuropix-PXI-116.0",
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_ecephys_metadata = {"ElectricalSeries": {"open_ephys_recording": dict(name="ElectricalSeries")}}
        assert metadata["Ecephys"] == expected_ecephys_metadata
        assert "Devices" not in metadata


class TestOpenEphysBinaryRecordingInterfaceVersion0_5_3_Stream2(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = OpenEphysBinaryRecordingInterface
    expected_session_start_time = datetime(2020, 11, 24, 15, 46, 56)
    expected_temporal_alignment_keys = ("open_ephys_recording_0",)
    interface_kwargs = dict(
        folder_path=str(ECEPHY_DATA_PATH / "openephysbinary" / "v0.5.3_two_neuropixels_stream" / "Record_Node_107"),
        stream_name="Record_Node_107#Neuropix-PXI-116.1",
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_ecephys_metadata = {"ElectricalSeries": {"open_ephys_recording": dict(name="ElectricalSeries")}}
        assert metadata["Ecephys"] == expected_ecephys_metadata
        assert "Devices" not in metadata


class TestOpenEphysBinaryRecordingInterfaceWithBlocks_version_0_6_block_1_stream_1(
    RecordingExtractorInterfaceTestMixin
):
    """From Issue #695, exposed `block_index` argument and added tests on data that include multiple blocks."""

    data_interface_cls = OpenEphysBinaryRecordingInterface
    expected_session_start_time = datetime(2022, 5, 3, 10, 52, 24)
    expected_temporal_alignment_keys = ("open_ephys_recording_0",)
    interface_kwargs = dict(
        folder_path=str(
            ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_multiexp_multistream" / "Record Node 101"
        ),
        stream_name="Record Node 101#NI-DAQmx-103.PXIe-6341",
        block_index=1,
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_ecephys_metadata = {"ElectricalSeries": {"open_ephys_recording": dict(name="ElectricalSeries")}}
        assert metadata["Ecephys"] == expected_ecephys_metadata
        assert "Devices" not in metadata


class TestOpenEphysBinaryRecordingInterfaceNeuropixelsProbe(RecordingExtractorInterfaceTestMixin):
    """A probe whose `settings.xml` names both a part number and a serial number.

    The v0.5.3 fixtures carry a serial number and no part number, so probeinterface cannot build a
    catalogue probe from them and spikeinterface attaches none at all."""

    data_interface_cls = OpenEphysBinaryRecordingInterface
    expected_session_start_time = datetime(2023, 8, 30, 23, 41, 36)
    expected_temporal_alignment_keys = ("open_ephys_recording_0",)
    interface_kwargs = dict(
        folder_path=str(ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_with_sync" / "Record Node 104"),
        stream_name="Record Node 104#Neuropix-PXI-100.ProbeA-AP",
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_devices = {
            "neuropixels_22112107161": dict(
                name="NeuropixelsProbeA",
                serial_number="22112107161",
                device_model_metadata_key="imec_NP1300",
            )
        }
        expected_device_models = {
            "imec_NP1300": dict(
                name="NP1300",
                model_number="NP1300",
                manufacturer="imec",
                description="Optopix phase1",
            )
        }
        expected_ecephys_metadata = {
            "ElectricalSeries": {"open_ephys_recording": dict(name="ElectricalSeries")},
            "ElectrodeGroups": {
                "NeuropixelsProbeA": dict(name="NeuropixelsProbeA", device_metadata_key="neuropixels_22112107161")
            },
        }

        assert metadata["Devices"] == expected_devices
        assert metadata["DeviceModels"] == expected_device_models
        assert metadata["Ecephys"] == expected_ecephys_metadata


class TestOpenEphysBinaryRecordingInterfaceProbeWithoutSerialNumber(RecordingExtractorInterfaceTestMixin):
    """A probe whose `settings.xml` reports `probe_serial_number="0"`, which names no unit.

    The device key then falls back to the interface-scoped shape, since a key built from the model
    number would merge two probes of the same model into one device. The four keys are the shanks of
    the NP2014, all linking to the single probe."""

    data_interface_cls = OpenEphysBinaryRecordingInterface
    expected_session_start_time = datetime(2025, 11, 17, 10, 48, 37)
    expected_temporal_alignment_keys = ("my_probe_0",)
    interface_kwargs = dict(
        folder_path=str(
            ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_onebox_neuropixels_nontrivial_wiring" / "Record Node 101"
        ),
        stream_name="Record Node 101#OneBox-111.ProbeA",
        metadata_key="my_probe",
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_devices = {"my_probe_probe": dict(name="NeuropixelsProbeA", device_model_metadata_key="imec_NP2014")}
        expected_device_models = {
            "imec_NP2014": dict(
                name="NP2014",
                model_number="NP2014",
                manufacturer="imec",
                description="Neuropixels 2.0 multishank probe with cap",
            )
        }
        expected_electrode_groups = {
            shank: dict(name=shank, device_metadata_key="my_probe_probe")
            for shank in (
                "NeuropixelsProbeAShank0",
                "NeuropixelsProbeAShank1",
                "NeuropixelsProbeAShank2",
                "NeuropixelsProbeAShank3",
            )
        }

        assert metadata["Devices"] == expected_devices
        assert metadata["DeviceModels"] == expected_device_models
        assert metadata["Ecephys"]["ElectrodeGroups"] == expected_electrode_groups

    def test_no_serial_number_is_written(self, setup_interface):
        """``"0"`` is what the plugin writes when it cannot read a serial off the probe, so the field is
        left unset instead of stating it."""
        interface, test_name = setup_interface

        nwbfile = interface.create_nwbfile(metadata=interface.get_metadata(use_new_metadata_format=True))

        assert nwbfile.devices["NeuropixelsProbeA"].serial_number is None


def test_open_ephys_binary_two_probes_keep_their_own_electrodes():
    """Two probes from one session each write their own electrode group, device and electrodes.

    SpikeInterface numbers the groups within each stream, so both probes used to arrive as group "0" and
    the second probe's channels were written against the first probe's electrode rows."""
    folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_multiexp_multistream" / "Record Node 101"
    probe_b = OpenEphysBinaryRecordingInterface(
        folder_path=folder_path,
        stream_name="Record Node 101#Neuropix-PXI-100.ProbeB",
        block_index=0,
        metadata_key="probe_b",
    )
    probe_c = OpenEphysBinaryRecordingInterface(
        folder_path=folder_path,
        stream_name="Record Node 101#Neuropix-PXI-100.ProbeC",
        block_index=0,
        metadata_key="probe_c",
    )
    converter = ConverterPipe(data_interfaces={"ProbeB": probe_b, "ProbeC": probe_c})
    metadata = converter.get_metadata()
    metadata["Ecephys"]["ElectricalSeries"]["probe_b"]["name"] = "ElectricalSeriesProbeB"
    metadata["Ecephys"]["ElectricalSeries"]["probe_c"]["name"] = "ElectricalSeriesProbeC"

    nwbfile = converter.create_nwbfile(
        metadata=metadata, conversion_options={"ProbeB": dict(stub_test=True), "ProbeC": dict(stub_test=True)}
    )

    assert {name: group.device.name for name, group in nwbfile.electrode_groups.items()} == {
        "NeuropixelsProbeB": "NeuropixelsProbeB",
        "NeuropixelsProbeC": "NeuropixelsProbeC",
    }
    assert len(nwbfile.electrodes) == 768
    assert list(nwbfile.acquisition["ElectricalSeriesProbeB"].electrodes.data[:]) == list(range(384))
    assert list(nwbfile.acquisition["ElectricalSeriesProbeC"].electrodes.data[:]) == list(range(384, 768))


class TestOpenEphysBinaryRecordingInterfaceNonNeuralDataExcluded(RecordingExtractorInterfaceTestMixin):
    """Test that non-neural channels are not written as ElectricalSeries"""

    data_interface_cls = OpenEphysBinaryRecordingInterface
    expected_session_start_time = datetime(2022, 7, 25, 15, 30)
    expected_temporal_alignment_keys = ("open_ephys_recording_0",)
    interface_kwargs = dict(
        folder_path=str(ECEPHY_DATA_PATH / "openephysbinary" / "neural_and_non_neural_data_mixed"),
        stream_name="Rhythm_FPGA-100.0",
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_ecephys_metadata = {"ElectricalSeries": {"open_ephys_recording": dict(name="ElectricalSeries")}}
        assert metadata["Ecephys"] == expected_ecephys_metadata
        assert "Devices" not in metadata

    def test_non_neural_channels_not_added(self, setup_interface):
        interface, test_name = setup_interface
        nwbfile = interface.create_nwbfile()

        written_channels = nwbfile.acquisition["ElectricalSeries"].electrodes["channel_name"].data
        # Note the absence of "ADC1" and "ADC2"
        assert all("ADC" not in channel for channel in written_channels)
        assert np.array_equal(written_channels, np.asarray(["CH1", "CH2", "CH3", "CH4"]))


class TestOpenEphysLegacyRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = OpenEphysLegacyRecordingInterface
    expected_session_start_time = datetime(2018, 10, 3, 13, 16, 50)
    expected_temporal_alignment_keys = ("open_ephys_recording_0",)
    interface_kwargs = dict(folder_path=str(ECEPHY_DATA_PATH / "openephys" / "OpenEphys_SampleData_1"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_ecephys_metadata = {"ElectricalSeries": {"open_ephys_recording": dict(name="ElectricalSeries")}}
        assert metadata["Ecephys"] == expected_ecephys_metadata
        assert "Devices" not in metadata

    def test_metadata_key_does_not_rename_series(self):
        interface = OpenEphysLegacyRecordingInterface(**self.interface_kwargs, metadata_key="custom_key")
        electrical_series = interface.get_metadata(use_new_metadata_format=True)["Ecephys"]["ElectricalSeries"]
        assert list(electrical_series) == ["custom_key"]
        assert electrical_series["custom_key"]["name"] == "ElectricalSeries"


class TestOpenEphysRecordingInterfaceRouterLegacy(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = OpenEphysRecordingInterface
    expected_session_start_time = datetime(2018, 10, 3, 13, 16, 50)
    expected_temporal_alignment_keys = ("open_ephys_recording_0",)
    interface_kwargs = dict(folder_path=str(ECEPHY_DATA_PATH / "openephys" / "OpenEphys_SampleData_1"))
    save_directory = OUTPUT_PATH

    def test_interface_extracted_metadata(self, setup_interface):
        interface, _ = setup_interface
        metadata = interface.get_metadata()
        assert "NWBFile" in metadata  # Example assertion
        # Additional assertions specific to the metadata can be added here


class TestOpenEphysRecordingInterfaceRouterBinaryVersion0_4_4(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = OpenEphysRecordingInterface
    expected_session_start_time = datetime(2021, 2, 15, 17, 20, 4)
    expected_temporal_alignment_keys = ("open_ephys_recording_0",)
    interface_kwargs = dict(folder_path=str(ECEPHY_DATA_PATH / "openephysbinary" / "v0.4.4.1_with_video_tracking"))
    save_directory = OUTPUT_PATH

    def test_interface_extracted_metadata(self, setup_interface):
        interface, _ = setup_interface
        metadata = interface.get_metadata()
        assert "NWBFile" in metadata  # Example assertion
        # Additional assertions specific to the metadata can be added here


class TestOpenEphysRecordingInterfaceRouterBinaryVersion0_5_3_Stream1(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = OpenEphysRecordingInterface
    expected_session_start_time = datetime(2020, 11, 24, 15, 46, 56)
    expected_temporal_alignment_keys = ("open_ephys_recording_0",)
    interface_kwargs = dict(
        folder_path=str(ECEPHY_DATA_PATH / "openephysbinary" / "v0.5.3_two_neuropixels_stream" / "Record_Node_107"),
        stream_name="Record_Node_107#Neuropix-PXI-116.0",
    )
    save_directory = OUTPUT_PATH

    def test_interface_extracted_metadata(self, setup_interface):
        interface, _ = setup_interface
        metadata = interface.get_metadata()
        assert "NWBFile" in metadata  # Example assertion
        # Additional assertions specific to the metadata can be added here


class TestOpenEphysRecordingInterfaceRouterBinaryVersion0_5_3_Stream2(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = OpenEphysRecordingInterface
    expected_session_start_time = datetime(2020, 11, 24, 15, 46, 56)
    expected_temporal_alignment_keys = ("open_ephys_recording_0",)
    interface_kwargs = dict(
        folder_path=str(ECEPHY_DATA_PATH / "openephysbinary" / "v0.5.3_two_neuropixels_stream" / "Record_Node_107"),
        stream_name="Record_Node_107#Neuropix-PXI-116.1",
    )
    save_directory = OUTPUT_PATH

    def test_interface_extracted_metadata(self, setup_interface):
        interface, _ = setup_interface
        metadata = interface.get_metadata()
        assert "NWBFile" in metadata  # Example assertion
        # Additional assertions specific to the metadata can be added here


class TestOpenEphysRecordingInterfaceRedirects(TestCase):
    def test_legacy_format(self):
        folder_path = ECEPHY_DATA_PATH / "openephys" / "OpenEphys_SampleData_1"

        interface = OpenEphysRecordingInterface(folder_path=folder_path)
        self.assertIsInstance(interface, OpenEphysLegacyRecordingInterface)

    def test_propagate_stream_name(self):
        folder_path = ECEPHY_DATA_PATH / "openephys" / "OpenEphys_SampleData_1"
        exc_msg = "The selected stream 'AUX' is not in the available streams '['Signals CH']'!"
        with self.assertRaisesWith(ValueError, exc_msg=exc_msg):
            OpenEphysRecordingInterface(folder_path=folder_path, stream_name="AUX")

    def test_binary_format(self):
        folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.4.4.1_with_video_tracking"
        interface = OpenEphysRecordingInterface(folder_path=folder_path)
        self.assertIsInstance(interface, OpenEphysBinaryRecordingInterface)

    def test_propagate_metadata_key(self):
        # This class dispatches through its own signature, so metadata_key has to be forwarded explicitly
        # to whichever interface it builds.
        legacy_folder_path = ECEPHY_DATA_PATH / "openephys" / "OpenEphys_SampleData_1"
        legacy_interface = OpenEphysRecordingInterface(folder_path=legacy_folder_path, metadata_key="custom_key")
        assert legacy_interface.metadata_key == "custom_key"

        binary_folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.4.4.1_with_video_tracking"
        binary_interface = OpenEphysRecordingInterface(folder_path=binary_folder_path, metadata_key="custom_key")
        assert binary_interface.metadata_key == "custom_key"

    def test_unrecognized_format(self):
        folder_path = ECEPHY_DATA_PATH / "plexon"
        exc_msg = "The Open Ephys data must be in 'legacy' (.continuous) or in 'binary' (.dat) format."
        with self.assertRaisesWith(AssertionError, exc_msg=exc_msg):
            OpenEphysRecordingInterface(folder_path=folder_path)


class TestSpikeGadgetsRecordingInterfaceMinirec2(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = SpikeGadgetsRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("spikegadgets_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "spikegadgets" / "20210225_em8_minirec2_ac.rec"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "spikegadgets_recording"
        expected_electrical_series = {"spikegadgets_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series

    def test_extracted_metadata(self, setup_interface):
        interface, _ = setup_interface
        metadata = interface.get_metadata()
        # Example assertion
        assert "NWBFile" in metadata
        # Additional assertions specific to the metadata can be added here


class TestSpikeGadgetsRecordingInterfaceMinirec2SingleGain(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = SpikeGadgetsRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("spikegadgets_recording_0",)
    interface_kwargs = dict(
        file_path=str(ECEPHY_DATA_PATH / "spikegadgets" / "20210225_em8_minirec2_ac.rec"), gains=[0.195]
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "spikegadgets_recording"
        expected_electrical_series = {"spikegadgets_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series

    def test_extracted_metadata(self, setup_interface):
        interface, _ = setup_interface
        metadata = interface.get_metadata()
        # Example assertion
        assert "NWBFile" in metadata
        # Additional assertions specific to the metadata can be added here


class TestSpikeGadgetsRecordingInterfaceMinirec2GainPerChannel(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = SpikeGadgetsRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("spikegadgets_recording_0",)
    interface_kwargs = dict(
        file_path=str(ECEPHY_DATA_PATH / "spikegadgets" / "20210225_em8_minirec2_ac.rec"), gains=[0.385] * 512
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "spikegadgets_recording"
        expected_electrical_series = {"spikegadgets_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series

    def test_extracted_metadata(self, setup_interface):
        interface, _ = setup_interface
        metadata = interface.get_metadata()
        # Example assertion
        assert "NWBFile" in metadata
        # Additional assertions specific to the metadata can be added here


class TestSpikeGadgetsRecordingInterfaceFromSD(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = SpikeGadgetsRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("spikegadgets_recording_0",)
    interface_kwargs = dict(file_path=str(ECEPHY_DATA_PATH / "spikegadgets" / "W122_06_09_2019_1_fromSD.rec"))
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "spikegadgets_recording"
        expected_electrical_series = {"spikegadgets_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series

    def test_extracted_metadata(self, setup_interface):
        interface, _ = setup_interface
        metadata = interface.get_metadata()
        # Example assertion
        assert "NWBFile" in metadata
        # Additional assertions specific to the metadata can be added here


class TestSpikeGadgetsRecordingInterfaceFromSDSingleGain(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = SpikeGadgetsRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("spikegadgets_recording_0",)
    interface_kwargs = dict(
        file_path=str(ECEPHY_DATA_PATH / "spikegadgets" / "W122_06_09_2019_1_fromSD.rec"), gains=[0.195]
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "spikegadgets_recording"
        expected_electrical_series = {"spikegadgets_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series

    def test_extracted_metadata(self, setup_interface):
        interface, _ = setup_interface
        metadata = interface.get_metadata()
        # Example assertion
        assert "NWBFile" in metadata
        # Additional assertions specific to the metadata can be added here


class TestSpikeGadgetsRecordingInterfaceFromSDGainPerChannel(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = SpikeGadgetsRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("spikegadgets_recording_0",)
    interface_kwargs = dict(
        file_path=str(ECEPHY_DATA_PATH / "spikegadgets" / "W122_06_09_2019_1_fromSD.rec"), gains=[0.385] * 128
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "spikegadgets_recording"
        expected_electrical_series = {"spikegadgets_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series

    def test_extracted_metadata(self, setup_interface):
        interface, _ = setup_interface
        metadata = interface.get_metadata()
        # Example assertion
        assert "NWBFile" in metadata
        # Additional assertions specific to the metadata can be added here


class TestSpikeGLXRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = SpikeGLXRecordingInterface
    expected_session_start_time = datetime(2020, 11, 3, 10, 35, 10)
    expected_temporal_alignment_keys = ("spikeglx_imec0_ap_0",)
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "spikeglx" / "Noise4Sam_g0" / "Noise4Sam_g0_imec0", stream_id="imec0.ap"
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "spikeglx_imec0_ap"
        expected_devices = {
            "neuropixels_18194809281": dict(
                name="NeuropixelsImec0",
                serial_number="18194809281",
                device_model_metadata_key="imec_PRB_1_4_0480_1",
            )
        }
        expected_device_models = {
            "imec_PRB_1_4_0480_1": dict(
                name="PRB_1_4_0480_1",
                model_number="PRB_1_4_0480_1",
                manufacturer="imec",
                description="Neuropixels 1.0 probe",
            )
        }
        expected_electrode_groups = {
            "NeuropixelsImec0": dict(
                name="NeuropixelsImec0",
                description="A group representing probe/shank 'NeuropixelsImec0'.",
                location="unknown",
                device_metadata_key="neuropixels_18194809281",
            )
        }
        expected_electrical_series = {"spikeglx_imec0_ap": dict(name="ElectricalSeriesImec0AP")}
        expected_electrode_column_names = [
            "group_name",
            "electrode_name",
            "contact_shapes",
            "adc_group",
            "adc_sample_order",
        ]

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Devices"] == expected_devices
        assert metadata["DeviceModels"] == expected_device_models
        assert metadata["Ecephys"]["ElectrodeGroups"] == expected_electrode_groups
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series
        # Electrode-table column descriptions are carried over in list shape; the dict migration is a follow-up.
        assert [column["name"] for column in metadata["Ecephys"]["Electrodes"]] == expected_electrode_column_names

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["Ecephys"]["Device"][-1] == dict(
            name="NeuropixelsImec0",
            description='Neuropixels 1.0 probe. Additional metadata: {"part_number": "PRB_1_4_0480_1", "port": "2", "slot": "2", "model_name": "PRB_1_4_0480_1", "manufacturer": "imec"}',
            serial_number="18194809281",
        )


class TestSpikeGLXRecordingInterfaceLF(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = SpikeGLXRecordingInterface
    expected_session_start_time = datetime(2020, 11, 3, 10, 35, 10)
    expected_temporal_alignment_keys = ("spikeglx_imec0_lf_0",)
    interface_kwargs = dict(
        folder_path=ECEPHY_DATA_PATH / "spikeglx" / "Noise4Sam_g0" / "Noise4Sam_g0_imec0", stream_id="imec0.lf"
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        # The LF stream is written to acquisition like the AP stream, not to processing/ecephys/LFP.
        expected_metadata_key = "spikeglx_imec0_lf"
        expected_electrical_series = {"spikeglx_imec0_lf": dict(name="ElectricalSeriesImec0LF")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


class TestSpikeGLXRecordingInterfaceLongNHP(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = SpikeGLXRecordingInterface
    expected_session_start_time = datetime(2024, 1, 3, 11, 51, 51)
    expected_temporal_alignment_keys = ("spikeglx_imec0_ap_0",)
    interface_kwargs = dict(
        folder_path=str(ECEPHY_DATA_PATH / "spikeglx" / "long_nhp_stubbed" / "snippet_g0" / "snippet_g0_imec0"),
        stream_id="imec0.ap",
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "spikeglx_imec0_ap"
        expected_devices = {
            "neuropixels_22327214192": dict(
                name="NeuropixelsImec0",
                serial_number="22327214192",
                device_model_metadata_key="imec_NP1032",
            )
        }
        expected_device_models = {
            "imec_NP1032": dict(
                name="NP1032",
                model_number="NP1032",
                manufacturer="imec",
                description="Neuropixels 1.0 NHP long linear probe with cap",
            )
        }
        expected_electrode_groups = {
            "NeuropixelsImec0": dict(
                name="NeuropixelsImec0",
                description="A group representing probe/shank 'NeuropixelsImec0'.",
                location="unknown",
                device_metadata_key="neuropixels_22327214192",
            )
        }
        expected_electrical_series = {"spikeglx_imec0_ap": dict(name="ElectricalSeriesImec0AP")}
        expected_electrode_column_names = [
            "group_name",
            "electrode_name",
            "contact_shapes",
            "adc_group",
            "adc_sample_order",
        ]

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Devices"] == expected_devices
        assert metadata["DeviceModels"] == expected_device_models
        assert metadata["Ecephys"]["ElectrodeGroups"] == expected_electrode_groups
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series
        # Electrode-table column descriptions are carried over in list shape; the dict migration is a follow-up.
        assert [column["name"] for column in metadata["Ecephys"]["Electrodes"]] == expected_electrode_column_names

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        assert metadata["Ecephys"]["Device"][-1] == dict(
            name="NeuropixelsImec0",
            description='Neuropixels 1.0 NHP long linear probe with cap. Additional metadata: {"part_number": "NP1032", "port": "2", "slot": "2", "model_name": "NP1032", "manufacturer": "imec"}',
            serial_number="22327214192",
        )


class TestTdtRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = TdtRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("tdt_recording_0", "tdt_recording_1")
    test_gain_value = 0.195  # arbitrary value to test gain
    interface_kwargs = dict(folder_path=str(ECEPHY_DATA_PATH / "tdt" / "aep_05"), gain=test_gain_value)
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "tdt_recording"
        expected_electrical_series = {"tdt_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series

    def run_custom_checks(self):
        # Check that the gain is applied
        recording_extractor = self.interface.recording_extractor
        gains = recording_extractor.get_channel_gains()
        expected_channel_gains = [self.test_gain_value] * recording_extractor.get_num_channels()
        assert_array_equal(gains, expected_channel_gains)

    def check_read_nwb(self, nwbfile_path: str):

        expected_conversion_factor = self.test_gain_value * 1e-6
        nwbfile = read_nwb(nwbfile_path)
        for _, electrical_series in nwbfile.acquisition.items():
            assert np.isclose(electrical_series.conversion, expected_conversion_factor)

        nwbfile.read_io.close()
        return super().check_read_nwb(nwbfile_path=nwbfile_path)


class TestTdtRecordingInterfaceStreamName(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = TdtRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("tdt_recording_0", "tdt_recording_1")
    test_gain_value = 0.195  # arbitrary value to test gain
    interface_kwargs = dict(
        folder_path=str(ECEPHY_DATA_PATH / "tdt" / "aep_05"), gain=test_gain_value, stream_name="LFPs"
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "tdt_recording"
        expected_electrical_series = {"tdt_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series

    def run_custom_checks(self):
        # Check that the gain is applied
        recording_extractor = self.interface.recording_extractor
        gains = recording_extractor.get_channel_gains()
        expected_channel_gains = [self.test_gain_value] * recording_extractor.get_num_channels()
        assert_array_equal(gains, expected_channel_gains)

    def check_read_nwb(self, nwbfile_path: str):

        expected_conversion_factor = self.test_gain_value * 1e-6
        nwbfile = read_nwb(nwbfile_path)
        for _, electrical_series in nwbfile.acquisition.items():
            assert np.isclose(electrical_series.conversion, expected_conversion_factor)

        nwbfile.read_io.close()
        return super().check_read_nwb(nwbfile_path=nwbfile_path)


class TestPlexonRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = PlexonRecordingInterface
    expected_session_start_time = datetime(2013, 11, 19, 13, 48, 13)
    expected_temporal_alignment_keys = ("plexon_recording_0",)
    interface_kwargs = dict(
        file_path=str(ECEPHY_DATA_PATH / "plexon" / "4chDemoPLX.plx"),
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "plexon_recording"
        expected_electrical_series = {"plexon_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


class TestCellExplorerLFPInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = CellExplorerLFPInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("cell_explorer_lfp_0",)
    interface_kwargs = dict(
        folder_path=str(ECEPHY_DATA_PATH / "cellexplorer" / "dataset_4" / "Peter_MS22_180629_110319_concat_stubbed"),
    )
    save_directory = OUTPUT_PATH
    is_lfp_interface = True

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "cell_explorer_lfp"
        expected_electrical_series = {"cell_explorer_lfp": dict(name="ElectricalSeriesLFP")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


class TestPlexonLFPInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = PlexonLFPInterface
    expected_session_start_time = datetime(2013, 11, 19, 13, 48, 13)
    expected_temporal_alignment_keys = ("plexon_lfp_0",)
    interface_kwargs = dict(
        file_path=str(ECEPHY_DATA_PATH / "plexon" / "4chDemoPLX.plx"),
    )
    save_directory = OUTPUT_PATH
    is_lfp_interface = True

    def check_extracted_metadata(self, metadata: dict):
        # An LFP interface names its own series; the base would emit the plain 'ElectricalSeries'.
        expected_metadata_key = "plexon_lfp"
        expected_electrical_series = {"plexon_lfp": dict(name="ElectricalSeriesLFP")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


@pytest.mark.skipif(
    platform != "win32",
    reason="Plexon2 tests only run on Windows because Wine-based testing is no longer maintained.",
)
class TestPlexon2RecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = Plexon2RecordingInterface
    expected_session_start_time = datetime(2013, 11, 20, 15, 59, 39)
    expected_temporal_alignment_keys = ("plexon2_recording_0",)
    interface_kwargs = dict(
        file_path=str(ECEPHY_DATA_PATH / "plexon" / "4chDemoPL2.pl2"),
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "plexon2_recording"
        expected_electrical_series = {"plexon2_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


class TestWhiteMatterRecordingInterface(RecordingExtractorInterfaceTestMixin):
    data_interface_cls = WhiteMatterRecordingInterface
    expected_session_start_time = None
    expected_temporal_alignment_keys = ("white_matter_recording_0",)
    interface_kwargs = dict(
        file_path=str(
            ECEPHY_DATA_PATH / "whitematter" / "HSW_2024_12_12__10_28_23__70min_17sec__hsamp_64ch_25000sps_stub.bin"
        ),
        sampling_frequency=25_000.0,
        num_channels=64,
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        expected_metadata_key = "white_matter_recording"
        expected_electrical_series = {"white_matter_recording": dict(name="ElectricalSeries")}

        assert self.interface.metadata_key == expected_metadata_key
        assert metadata["Ecephys"]["ElectricalSeries"] == expected_electrical_series


@pytest.mark.parametrize(
    "interface_class, interface_kwargs, default_metadata_key",
    [
        (
            BiocamRecordingInterface,
            dict(file_path=str(ECEPHY_DATA_PATH / "biocam" / "biocam_hw3.0_fw1.6.brw")),
            "biocam_recording",
        ),
        (
            MCSRawRecordingInterface,
            dict(file_path=str(ECEPHY_DATA_PATH / "rawmcs" / "raw_mcs_with_header_1.raw")),
            "mcs_raw_recording",
        ),
        (
            SpikeGadgetsRecordingInterface,
            dict(file_path=str(ECEPHY_DATA_PATH / "spikegadgets" / "20210225_em8_minirec2_ac.rec")),
            "spikegadgets_recording",
        ),
        (
            TdtRecordingInterface,
            dict(folder_path=str(ECEPHY_DATA_PATH / "tdt" / "aep_05"), gain=0.195),
            "tdt_recording",
        ),
        (
            WhiteMatterRecordingInterface,
            dict(
                file_path=str(
                    ECEPHY_DATA_PATH
                    / "whitematter"
                    / "HSW_2024_12_12__10_28_23__70min_17sec__hsamp_64ch_25000sps_stub.bin"
                ),
                sampling_frequency=25_000.0,
                num_channels=64,
            ),
            "white_matter_recording",
        ),
        (
            AlphaOmegaRecordingInterface,
            dict(folder_path=str(ECEPHY_DATA_PATH / "alphaomega" / "mpx_map_version4")),
            "alpha_omega_recording",
        ),
        (
            BlackrockRecordingInterface,
            dict(file_path=str(ECEPHY_DATA_PATH / "blackrock" / "FileSpec2.3001.ns5")),
            "blackrock_recording",
        ),
        (
            CellExplorerRecordingInterface,
            dict(
                folder_path=str(
                    ECEPHY_DATA_PATH / "cellexplorer" / "dataset_4" / "Peter_MS22_180629_110319_concat_stubbed"
                )
            ),
            "cell_explorer_recording",
        ),
        (
            PlexonRecordingInterface,
            dict(file_path=str(ECEPHY_DATA_PATH / "plexon" / "4chDemoPLX.plx")),
            "plexon_recording",
        ),
        pytest.param(
            Spike2RecordingInterface,
            dict(file_path=str(ECEPHY_DATA_PATH / "spike2" / "m365_1sec.smrx")),
            "spike2_recording",
            marks=pytest.mark.skipif(
                platform != "win32" and (this_python_version < version.parse("3.14") or machine() != "x86_64"),
                reason="Outside Windows, sonpy has usable wheels only on x86_64 with Python 3.14",
            ),
        ),
    ],
    ids=[
        "biocam",
        "mcsraw",
        "spikegadgets",
        "tdt",
        "whitematter",
        "alphaomega",
        "blackrock",
        "cellexplorer",
        "plexon",
        "spike2",
    ],
)
def test_metadata_key_is_accepted_and_forwarded(interface_class, interface_kwargs, default_metadata_key):
    # These interfaces define their own __init__ and used to forward es_key only, so passing metadata_key
    # raised TypeError. They add nothing to the base dict shape, so the argument and its snake_case default
    # are the whole migration for them.
    interface = interface_class(**interface_kwargs)
    assert interface.metadata_key == default_metadata_key

    interface = interface_class(**interface_kwargs, metadata_key="custom_key")
    electrical_series = interface.get_metadata(use_new_metadata_format=True)["Ecephys"]["ElectricalSeries"]
    assert list(electrical_series) == ["custom_key"]
    assert electrical_series["custom_key"]["name"] == "ElectricalSeries"


@pytest.mark.parametrize(
    "interface_class, interface_kwargs, default_metadata_key, expected_series_name",
    [
        (
            PlexonLFPInterface,
            dict(file_path=str(ECEPHY_DATA_PATH / "plexon" / "4chDemoPLX.plx")),
            "plexon_lfp",
            "ElectricalSeriesLFP",
        ),
        (
            CellExplorerLFPInterface,
            dict(
                folder_path=str(
                    ECEPHY_DATA_PATH / "cellexplorer" / "dataset_4" / "Peter_MS22_180629_110319_concat_stubbed"
                )
            ),
            "cell_explorer_lfp",
            "ElectricalSeriesLFP",
        ),
    ],
    ids=["plexon_lfp", "cell_explorer_lfp"],
)
def test_lfp_interfaces_name_their_own_series(
    interface_class, interface_kwargs, default_metadata_key, expected_series_name
):
    # The base emits the plain "ElectricalSeries" name, which is wrong for data written to processing/LFP,
    # so each LFP interface states its own name.
    interface = interface_class(**interface_kwargs)
    assert interface.metadata_key == default_metadata_key

    interface = interface_class(**interface_kwargs, metadata_key="custom_key")
    electrical_series = interface.get_metadata(use_new_metadata_format=True)["Ecephys"]["ElectricalSeries"]
    assert list(electrical_series) == ["custom_key"]
    assert electrical_series["custom_key"]["name"] == expected_series_name

"""Tests for :class:`~neuroconv.datainterfaces.icephys.wavesurfer.WaveSurferIntracellularInterface` and its converter.

The real fixtures live in the gin ``ephy_testing_data`` repo under ``wavesurfer``: whole-cell runs written by
WaveSurfer 0.933 to 1.0.6, cut to their first sweeps, with their headers unchanged. See that folder's README.

The other tests run on small WaveSurfer files written here with h5py, laid out as WaveSurfer lays out its header and
sweeps: the nested header of 0.945 by default, and the flat header of 1.0.6 on request. They cover the
configurations the real fixtures do not: several electrodes, inactive channels, every stimulus type the interface
rebuilds, sequences, and the errors. The rates are 10 Hz so a 2 s sweep is 20
samples and the expected arrays can be written by hand. The stimulus time grid is WaveSurfer's, ``t = dt/2 + k*dt``,
so at 10 Hz the samples sit at 0.05, 0.15, ..., 1.95 s.
"""

from datetime import datetime

import h5py
import numpy as np
import pytest
from pynwb.icephys import CurrentClampSeries, IZeroClampSeries, VoltageClampSeries

from neuroconv.converters import WaveSurferIntracellularConverter
from neuroconv.datainterfaces import WaveSurferIntracellularInterface
from neuroconv.tools.testing.data_interface_mixins import DataInterfaceTestMixin

from ..setup_paths import ECEPHY_DATA_PATH, OUTPUT_PATH

WAVESURFER_DATA_PATH = ECEPHY_DATA_PATH / "wavesurfer"

SAMPLING_RATE = 10.0
SWEEP_DURATION = 2.0
SAMPLES_PER_SWEEP = 20

# Counts -> volts is c0 + c1 * counts, and volts -> mV divides by the 0.01 V/mV scale: 0.1 mV per count, 50 mV offset.
LINEAR_COEFFICIENTS = [0.5, 0.001, 0.0, 0.0]

# The header WaveSurfer 1.0.6 writes, with no electrodes.
FLAT_HEADER = dict(version="1.0.6", flat_header=True)


def square_pulse(name: str, amplitude: str, delay: str = "0.5", duration: str = "1", dc_offset: str = "0") -> dict:
    return dict(
        Name=name,
        TypeString="SquarePulse",
        Amplitude=amplitude,
        Delay=delay,
        Duration=duration,
        DCOffset=dc_offset,
        Delegate={},
    )


def stimulus_map(name: str, bindings: list) -> dict:
    """A map from ``(channel name, 1-based stimulus index or 0 for empty, multiplier)`` bindings."""
    return dict(Name=name, Bindings=bindings)


def electrode(
    name: str = "Electrode 1",
    mode: str = "cc",
    monitor: str = "Electrode 1 Voltage",
    command: str = "Command 1",
    electrode_type: str = "Axon Multiclamp",
) -> dict:
    return dict(Name=name, Type=electrode_type, Mode=mode, MonitorChannelName=monitor, CommandChannelName=command)


@pytest.fixture
def write_wavesurfer_file(tmp_path):
    """Return a function writing a WaveSurfer file with the header fields and sweeps the interface reads.

    By default the header is nested, as WaveSurfer 0.945 writes it. With ``flat_header=True`` it is flat and records
    no electrodes, and the stimulus parameters sit in each stimulus's delegate, as WaveSurfer 1.0.6 writes it.
    """

    def strings(values: list) -> np.ndarray:
        return np.array([value.encode() for value in values])

    def number(value: float) -> np.ndarray:
        return np.array([[float(value)]])

    def write(
        file_name: str = "cell_0001-0002.h5",
        *,
        version: str | None = "0.945",
        flat_header: bool = False,
        has_scaling_coefficients: bool = True,
        clock_at_run_start: tuple = (2025, 3, 10, 13, 17, 39.5),
        protocol_file: str = r"R:\protocols\FI steps.cfg",
        electrodes: list | None = None,
        input_channels: list | None = None,
        output_channels: list | None = None,
        stimuli: list | None = None,
        maps: list | None = None,
        sequences: list | None = None,
        selected_outputable: tuple = ("ws.StimulusMap", 1),
        stimulation_enabled: bool = True,
        stimulation_rate: float = SAMPLING_RATE,
        do_repeat_sequence: bool = True,
        stimulation_uses_acquisition_trigger: bool = True,
        sweep_timestamps: tuple = (0.0, 5.0),
        first_sweep_number: int = 1,
    ):
        electrodes = electrodes or [electrode()]
        # (name, unit, scale in V per unit, active, calibration coefficients, counts of every sweep end to end)
        input_channels = input_channels or [
            ("Electrode 1 Voltage", "mV", 0.01, True, LINEAR_COEFFICIENTS, np.arange(40)),
            ("Current Injection", "pA", 0.0025, True, LINEAR_COEFFICIENTS, np.arange(100, 140)),
        ]
        output_channels = output_channels or [("Command 1", "pA")]
        stimuli = stimuli or [square_pulse("Step", amplitude="10*i")]
        maps = maps or [stimulus_map("Steps", [("Command 1", 1, 1.0)])]
        sequences = sequences or []

        file_path = tmp_path / file_name
        with h5py.File(file_path, "w") as file:
            header = file.create_group("header")
            if version is not None:
                header["VersionString"] = strings([version])
            header["ClockAtRunStart"] = np.array(clock_at_run_start, dtype=float).reshape(-1, 1)
            header["AbsoluteProtocolFileName"] = strings([protocol_file])
            header["AreSweepsFiniteDuration"] = number(1)
            header["SweepDuration"] = number(SWEEP_DURATION)
            active_channels = [channel for channel in input_channels if channel[3]]
            # The header fields each layout names, as (nested path, flat name, value).
            fields = [
                ("Acquisition/SampleRate", "AcquisitionSampleRate", number(SAMPLING_RATE)),
                (
                    "Acquisition/AnalogChannelNames",
                    "AIChannelNames",
                    strings([channel[0] for channel in input_channels]),
                ),
                (
                    "Acquisition/AnalogChannelUnits",
                    "AIChannelUnits",
                    strings([channel[1] for channel in input_channels]),
                ),
                (
                    "Acquisition/AnalogChannelScales",
                    "AIChannelScales",
                    np.array([[channel[2]] for channel in input_channels]),
                ),
                (
                    "Acquisition/IsAnalogChannelActive",
                    "IsAIChannelActive",
                    np.array([[float(channel[3])] for channel in input_channels]),
                ),
                ("Stimulation/IsEnabled", "IsStimulationEnabled", number(stimulation_enabled)),
                ("Stimulation/SampleRate", "StimulationSampleRate", number(stimulation_rate)),
                (
                    "Stimulation/AnalogChannelNames",
                    "AOChannelNames",
                    strings([channel[0] for channel in output_channels]),
                ),
                (
                    "Stimulation/AnalogChannelUnits",
                    "AOChannelUnits",
                    strings([channel[1] for channel in output_channels]),
                ),
                ("Stimulation/DoRepeatSequence", "DoRepeatStimulusSequence", number(do_repeat_sequence)),
                (
                    "Triggering/StimulationUsesAcquisitionTriggerScheme",
                    "StimulationUsesAcquisitionTrigger",
                    number(stimulation_uses_acquisition_trigger),
                ),
            ]
            if has_scaling_coefficients:
                fields.append(
                    (
                        "Acquisition/AnalogScalingCoefficients",
                        "AIScalingCoefficients",
                        np.array([channel[4] for channel in active_channels]),
                    )
                )
            for nested_path, flat_name, value in fields:
                header[flat_name if flat_header else nested_path] = value
            if not flat_header:
                for index, electrode_fields in enumerate(electrodes, start=1):
                    group = header.create_group(f"Ephys/ElectrodeManager/Electrodes/element{index}")
                    for field, value in electrode_fields.items():
                        group[field] = strings([value])

            library = header.create_group("StimulusLibrary" if flat_header else "Stimulation/StimulusLibrary")
            library["SelectedOutputableClassName"] = strings([selected_outputable[0]])
            library["SelectedOutputableIndex"] = number(selected_outputable[1])
            for index, stimulus in enumerate(stimuli, start=1):
                group = library.create_group(f"Stimuli/element{index}")
                group["Name"] = strings([stimulus["Name"]])
                group["TypeString"] = strings([stimulus["TypeString"]])
                delegate = group.create_group("Delegate")
                delegate["TypeString"] = strings([stimulus["TypeString"]])
                parameters = delegate if flat_header else group
                for field in ("Amplitude", "Delay", "Duration", "DCOffset"):
                    if field in stimulus:
                        parameters[field] = strings([stimulus[field]])
                for field, value in stimulus["Delegate"].items():
                    delegate[field] = strings([value])
            for index, map_fields in enumerate(maps, start=1):
                group = library.create_group(f"Maps/element{index}")
                group["Name"] = strings([map_fields["Name"]])
                group["Duration"] = number(1.0)
                group["ChannelName"] = strings([binding[0] for binding in map_fields["Bindings"]])
                group["Multiplier"] = np.array([[binding[2]] for binding in map_fields["Bindings"]])
                for binding_index, binding in enumerate(map_fields["Bindings"], start=1):
                    group[f"IndexOfEachStimulusInLibrary/element{binding_index}"] = number(binding[1])
            for index, map_indices in enumerate(sequences, start=1):
                group = library.create_group(f"Sequences/element{index}")
                group["NBindings"] = number(len(map_indices))
                for binding_index, map_index in enumerate(map_indices, start=1):
                    group[f"IndexOfEachMapInLibrary/element{binding_index}"] = number(map_index)

            for sweep_index, timestamp in enumerate(sweep_timestamps):
                sweep = file.create_group(f"sweep_{first_sweep_number + sweep_index:04d}")
                sweep["timestamp"] = number(timestamp)
                window = slice(sweep_index * SAMPLES_PER_SWEEP, (sweep_index + 1) * SAMPLES_PER_SWEEP)
                sweep["analogScans"] = np.array([channel[5][window] for channel in active_channels], dtype="int16")
        return file_path

    return write


class TestWaveSurferIntracellularInterface:
    def test_file_without_version_raises(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(version=None)

        with pytest.raises(ValueError, match="has no VersionString, so it was written by a WaveSurfer release before"):
            WaveSurferIntracellularInterface(file_path=file_path)

    def test_file_without_scaling_coefficients_raises(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(has_scaling_coefficients=False)

        with pytest.raises(ValueError, match="ws.addScalingToHDF5FilesRecursively adds them"):
            WaveSurferIntracellularInterface(file_path=file_path)

    def test_current_clamp_response(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file()
        interface = WaveSurferIntracellularInterface(file_path=file_path)
        nwbfile = interface.create_nwbfile()

        response = nwbfile.acquisition["CurrentClampSeriesCell0001-0002Electrode1Voltage"]
        assert isinstance(response, CurrentClampSeries)
        np.testing.assert_array_equal(response.data, np.arange(40, dtype="int16"))
        # 0.001 V per count / 0.01 V per mV = 0.1 mV per count, and 0.5 V / 0.01 V per mV = 50 mV.
        assert response.conversion == pytest.approx(1e-4)
        assert response.offset == pytest.approx(0.05)
        # The second sweep starts at its recorded timestamp, 5 s into the run.
        np.testing.assert_allclose(response.get_timestamps()[[0, 19, 20, 39]], [0.0, 1.9, 5.0, 6.9])
        responses = nwbfile.intracellular_recordings["responses"]["response"]
        assert [(responses[row].idx_start, responses[row].count) for row in range(2)] == [(0, 20), (20, 20)]

    def test_voltage_clamp_response(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(
            electrodes=[electrode(mode="vc", monitor="Electrode 1 Current", command="Command 1")],
            input_channels=[("Electrode 1 Current", "pA", 0.0005, True, LINEAR_COEFFICIENTS, np.arange(40))],
            output_channels=[("Command 1", "mV")],
        )
        interface = WaveSurferIntracellularInterface(file_path=file_path)
        nwbfile = interface.create_nwbfile()

        response = nwbfile.acquisition["VoltageClampSeriesCell0001-0002Electrode1Current"]
        assert isinstance(response, VoltageClampSeries)
        # 0.001 V per count / 0.0005 V per pA = 2 pA per count, and 0.5 V / 0.0005 V per pA = 1000 pA.
        assert response.conversion == pytest.approx(2e-12)
        assert response.offset == pytest.approx(1e-9)

    def test_izero_response_and_no_stimulus(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(electrodes=[electrode(mode="i_equals_zero")])
        interface = WaveSurferIntracellularInterface(file_path=file_path)
        nwbfile = interface.create_nwbfile()

        assert isinstance(nwbfile.acquisition["IZeroClampSeriesCell0001-0002Electrode1Voltage"], IZeroClampSeries)
        with pytest.raises(ValueError, match="I=0 mode, which has no stimulus"):
            WaveSurferIntracellularInterface(file_path=file_path, reconstruct_stimulus=True)

    def test_inactive_channel_is_not_a_row(self, write_wavesurfer_file):
        # The monitor is the third channel, but the second is inactive, so the monitor is the second analogScans row.
        file_path = write_wavesurfer_file(
            input_channels=[
                ("Current Injection", "pA", 0.0025, True, LINEAR_COEFFICIENTS, np.arange(100, 140)),
                ("Unused", "V", 1.0, False, LINEAR_COEFFICIENTS, np.arange(40)),
                ("Electrode 1 Voltage", "mV", 0.01, True, LINEAR_COEFFICIENTS, np.arange(200, 240)),
            ]
        )
        interface = WaveSurferIntracellularInterface(file_path=file_path)
        nwbfile = interface.create_nwbfile()

        response = nwbfile.acquisition["CurrentClampSeriesCell0001-0002Electrode1Voltage"]
        np.testing.assert_array_equal(response.data, np.arange(200, 240, dtype="int16"))

    def test_nonlinear_calibration_raises(self, write_wavesurfer_file):
        # c2 * 32768^2 = 1e-11 * 1.07e9 = 0.0107 V, more than ten 0.001 V counts.
        file_path = write_wavesurfer_file(
            input_channels=[("Electrode 1 Voltage", "mV", 0.01, True, [0.5, 0.001, 1e-11, 0.0], np.arange(40))]
        )

        with pytest.raises(ValueError, match="quadratic and cubic terms that change values by up to 10.74 counts"):
            WaveSurferIntracellularInterface(file_path=file_path)

    def test_monitor_unit_that_does_not_match_the_mode_raises(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(
            input_channels=[("Electrode 1 Voltage", "pA", 0.01, True, LINEAR_COEFFICIENTS, np.arange(40))]
        )

        with pytest.raises(ValueError, match="is in 'pA', which is not a unit of the quantity monitored"):
            WaveSurferIntracellularInterface(file_path=file_path)

    def test_recorded_stimulus(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file()
        interface = WaveSurferIntracellularInterface(file_path=file_path, stimulus_channel_name="Current Injection")
        nwbfile = interface.create_nwbfile()

        stimulus = nwbfile.stimulus["CurrentClampStimulusSeriesCell0001-0002Electrode1Voltage"]
        np.testing.assert_array_equal(stimulus.data, np.arange(100, 140, dtype="int16"))
        # 0.001 V per count / 0.0025 V per pA = 0.4 pA per count, and 0.5 V / 0.0025 V per pA = 200 pA.
        assert stimulus.conversion == pytest.approx(4e-13)
        assert stimulus.offset == pytest.approx(2e-10)

    def test_stimulus_channel_in_the_wrong_unit_raises(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file()

        with pytest.raises(ValueError, match="'Electrode 1 Voltage' is in 'mV', which is not a unit of the quantity"):
            WaveSurferIntracellularInterface(file_path=file_path, stimulus_channel_name="Electrode 1 Voltage")

    def test_channel_names_and_clamp_mode_before_construction(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(electrodes=[electrode(mode="i_equals_zero")])

        assert WaveSurferIntracellularInterface.get_channel_names(file_path) == [
            "Electrode 1 Voltage",
            "Current Injection",
        ]
        assert WaveSurferIntracellularInterface.get_clamp_mode(file_path) == "izero"

    def test_stimulus_type_is_the_protocol_file_name(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(protocol_file=r"R:\Lab\protocols\CC excitability 20 pA steps.cfg")
        interface = WaveSurferIntracellularInterface(file_path=file_path)
        nwbfile = interface.create_nwbfile()

        assert list(nwbfile.intracellular_recordings["stimulus_type"][:]) == ["CC excitability 20 pA steps"] * 2

    def test_session_start_time_is_the_run_start(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(clock_at_run_start=(2025, 3, 10, 13, 17, 39.5))
        interface = WaveSurferIntracellularInterface(file_path=file_path)

        assert interface.get_metadata()["NWBFile"]["session_start_time"] == datetime(2025, 3, 10, 13, 17, 39, 500000)

    def test_device_from_the_electrode_type(self, write_wavesurfer_file):
        interface = WaveSurferIntracellularInterface(file_path=write_wavesurfer_file())
        manual_interface = WaveSurferIntracellularInterface(
            file_path=write_wavesurfer_file(file_name="manual.h5", electrodes=[electrode(electrode_type="Manual")]),
        )

        assert interface.get_metadata()["Devices"] == {
            "axon_multiclamp": {
                "name": "AxonMulticlamp",
                "description": "Axon Multiclamp amplifier, as set for the electrode in WaveSurfer.",
            }
        }
        # The file records no electrode identity, so the electrode entry only links the amplifier.
        metadata = interface.get_metadata()
        assert metadata["Icephys"]["IntracellularElectrodes"] == {
            "axon_multiclamp": {"device_metadata_key": "axon_multiclamp"}
        }
        assert metadata["Icephys"]["PatchClampSeries"]["cell_0001-0002_Electrode_1_Voltage"][
            "electrode_metadata_key"
        ] == ("axon_multiclamp")
        manual_metadata = manual_interface.get_metadata()
        assert "Devices" not in manual_metadata
        assert "IntracellularElectrodes" not in manual_metadata["Icephys"]
        assert (
            "electrode_metadata_key" not in manual_metadata["Icephys"]["PatchClampSeries"]["manual_Electrode_1_Voltage"]
        )

    def test_two_electrodes_need_a_response_channel(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(
            electrodes=[
                electrode(name="Electrode 1", monitor="Electrode 1 Voltage"),
                electrode(name="Electrode 2", monitor="Electrode 2 Voltage"),
            ],
            input_channels=[
                ("Electrode 1 Voltage", "mV", 0.01, True, LINEAR_COEFFICIENTS, np.arange(40)),
                ("Electrode 2 Voltage", "mV", 0.01, True, LINEAR_COEFFICIENTS, np.arange(300, 340)),
            ],
        )

        with pytest.raises(
            ValueError, match=r"'response_channel_name': \['Electrode 1 Voltage', 'Electrode 2 Voltage'\]"
        ):
            WaveSurferIntracellularInterface(file_path=file_path)
        interface = WaveSurferIntracellularInterface(file_path=file_path, response_channel_name="Electrode 2 Voltage")
        nwbfile = interface.create_nwbfile()
        response = nwbfile.acquisition["CurrentClampSeriesCell0001-0002Electrode2Voltage"]
        np.testing.assert_array_equal(response.data, np.arange(300, 340, dtype="int16"))

    def test_response_channel_that_no_electrode_monitors_raises(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file()

        with pytest.raises(ValueError, match="'Current Injection' is not the monitor channel of an electrode"):
            WaveSurferIntracellularInterface(file_path=file_path, response_channel_name="Current Injection")

    def test_clamp_mode_that_contradicts_the_electrode_raises(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file()

        with pytest.raises(ValueError, match="'clamp_mode' is 'voltage_clamp', but electrode 'Electrode 1' recorded"):
            WaveSurferIntracellularInterface(file_path=file_path, clamp_mode="voltage_clamp")

    def test_command_channel_that_contradicts_the_electrode_raises(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file()

        with pytest.raises(ValueError, match="but electrode 'Electrode 1' recorded 'Command 1' as its command channel"):
            WaveSurferIntracellularInterface(file_path=file_path, command_channel_name="Command 2")


class TestWaveSurferFlatHeader:
    """Files written by WaveSurfer 0.95 and later, whose header records no electrodes."""

    def test_clamp_mode_is_required(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(**FLAT_HEADER)

        with pytest.raises(ValueError, match="records no electrodes, so pass the clamp mode as 'clamp_mode'"):
            WaveSurferIntracellularInterface(file_path=file_path, response_channel_name="Electrode 1 Voltage")
        with pytest.raises(ValueError, match="records no electrodes, so it does not record a clamp mode"):
            WaveSurferIntracellularInterface.get_clamp_mode(file_path)

    def test_several_active_inputs_need_a_response_channel(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(**FLAT_HEADER)

        with pytest.raises(
            ValueError,
            match=r"several active inputs, so pass the one that holds the response as 'response_channel_name'",
        ):
            WaveSurferIntracellularInterface(file_path=file_path, clamp_mode="current_clamp")

    def test_response_defaults_to_the_only_active_input(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(
            input_channels=[("AI0", "mV", 0.01, True, LINEAR_COEFFICIENTS, np.arange(40))], **FLAT_HEADER
        )
        interface = WaveSurferIntracellularInterface(file_path=file_path, clamp_mode="current_clamp")
        nwbfile = interface.create_nwbfile()

        response = nwbfile.acquisition["CurrentClampSeriesCell0001-0002AI0"]
        assert isinstance(response, CurrentClampSeries)
        np.testing.assert_array_equal(response.data, np.arange(40, dtype="int16"))
        assert response.conversion == pytest.approx(1e-4)
        assert response.offset == pytest.approx(0.05)
        # A file that records no electrodes names no amplifier.
        assert "Devices" not in interface.get_metadata()

    def test_command_defaults_to_the_only_output_played(self, write_wavesurfer_file):
        # 'Command 2' has no stimulus bound, so the command is 'Command 1': 10*i pA from 0.5 s to 1.5 s.
        file_path = write_wavesurfer_file(
            output_channels=[("Command 1", "pA"), ("Command 2", "pA")],
            maps=[stimulus_map("Steps", [("Command 1", 1, 1.0), ("Command 2", 0, 1.0)])],
            **FLAT_HEADER,
        )
        interface = WaveSurferIntracellularInterface(
            file_path=file_path,
            response_channel_name="Electrode 1 Voltage",
            clamp_mode="current_clamp",
            reconstruct_stimulus=True,
        )
        nwbfile = interface.create_nwbfile()

        template = nwbfile.stimulus_template[
            "CurrentClampStimulusSeriesTemplateCell0001-0002Electrode1VoltageWaveform0"
        ]
        np.testing.assert_array_equal(np.asarray(template.data), [0.0] * 5 + [10.0] * 10 + [0.0] * 5)

    def test_several_outputs_played_need_a_command_channel(self, write_wavesurfer_file):
        # 'Command 1' plays 10*i pA and 'Command 2' plays 1000 pA, both from 0.5 s to 1.5 s.
        file_path = write_wavesurfer_file(
            output_channels=[("Command 1", "pA"), ("Command 2", "pA")],
            stimuli=[square_pulse("Step", amplitude="10*i"), square_pulse("Other", amplitude="1000")],
            maps=[stimulus_map("Steps", [("Command 1", 1, 1.0), ("Command 2", 2, 1.0)])],
            **FLAT_HEADER,
        )
        options = dict(
            file_path=file_path,
            response_channel_name="Electrode 1 Voltage",
            clamp_mode="current_clamp",
            reconstruct_stimulus=True,
        )

        with pytest.raises(ValueError, match=r"plays stimuli on the outputs \['Command 1', 'Command 2'\]"):
            WaveSurferIntracellularInterface(**options)
        interface = WaveSurferIntracellularInterface(command_channel_name="Command 2", **options)
        nwbfile = interface.create_nwbfile()
        template = nwbfile.stimulus_template["CurrentClampStimulusSeriesTemplateCell0001-0002Electrode1Voltage"]
        np.testing.assert_array_equal(np.asarray(template.data), [0.0] * 5 + [1000.0] * 10 + [0.0] * 5)


class TestWaveSurferStimulusReconstruction:
    """The command rebuilt from the stimulus library, written as the stimulus template."""

    @staticmethod
    def get_template(file_path) -> np.ndarray:
        """The distinct commands, joined in the order the sweeps first play them."""
        interface = WaveSurferIntracellularInterface(file_path=file_path, reconstruct_stimulus=True)
        nwbfile = interface.create_nwbfile()
        templates = nwbfile.intracellular_recordings["stimuli"]["stimulus_template"]
        distinct_series = list(dict.fromkeys(templates[row].timeseries for row in range(len(templates))))
        return np.concatenate([np.asarray(series.data) for series in distinct_series])

    def test_square_pulse_amplitude_follows_the_episode(self, write_wavesurfer_file):
        # Delay 0.5 s and duration 1 s cover the samples at 0.55 ... 1.45 s, indices 5 to 14; amplitude 10*i.
        file_path = write_wavesurfer_file()
        interface = WaveSurferIntracellularInterface(file_path=file_path, reconstruct_stimulus=True)
        nwbfile = interface.create_nwbfile()

        first_template = nwbfile.stimulus_template[
            "CurrentClampStimulusSeriesTemplateCell0001-0002Electrode1VoltageWaveform0"
        ]
        second_template = nwbfile.stimulus_template[
            "CurrentClampStimulusSeriesTemplateCell0001-0002Electrode1VoltageWaveform1"
        ]
        np.testing.assert_array_equal(first_template.data, [0.0] * 5 + [10.0] * 10 + [0.0] * 5)
        np.testing.assert_array_equal(second_template.data, [0.0] * 5 + [20.0] * 10 + [0.0] * 5)
        assert first_template.conversion == 1e-12
        templates = nwbfile.intracellular_recordings["stimuli"]["stimulus_template"]
        assert [(templates[row].timeseries, templates[row].idx_start, templates[row].count) for row in range(2)] == [
            (first_template, 0, 20),
            (second_template, 0, 20),
        ]

    def test_dc_offset_is_zero_outside_the_pulse(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(stimuli=[square_pulse("Step", amplitude="10", dc_offset="1")])

        template = self.get_template(file_path)

        np.testing.assert_array_equal(template[:20], [0.0] * 5 + [11.0] * 10 + [0.0] * 5)

    def test_square_pulse_train(self, write_wavesurfer_file):
        # Period 0.4 s, pulses 0.2 s long: two samples on, two off. The last sample is always 0.
        stimulus = dict(
            Name="Train",
            TypeString="SquarePulseTrain",
            Amplitude="1",
            Delay="0",
            Duration="2",
            DCOffset="0",
            Delegate=dict(Period="0.4", PulseDuration="0.2"),
        )
        file_path = write_wavesurfer_file(stimuli=[stimulus])

        template = self.get_template(file_path)

        np.testing.assert_array_equal(template[:20], [1.0, 1.0, 0.0, 0.0] * 4 + [1.0, 1.0, 0.0, 0.0])

    def test_two_square_pulses(self, write_wavesurfer_file):
        # After a 0.2 s delay: 3 for 0.3 s (0.25, 0.35, 0.45 s), 0.2 s apart from -2 for 0.3 s (0.75, 0.85, 0.95 s).
        stimulus = dict(
            Name="Pair",
            TypeString="TwoSquarePulses",
            Amplitude="1",
            Delay="0.2",
            Duration="1.5",
            DCOffset="0",
            Delegate=dict(
                FirstPulseAmplitude="3",
                FirstPulseDuration="0.3",
                DelayBetweenPulses="0.2",
                SecondPulseAmplitude="-2",
                SecondPulseDuration="0.3",
            ),
        )
        file_path = write_wavesurfer_file(stimuli=[stimulus])

        template = self.get_template(file_path)

        expected = [0.0, 0.0, 3.0, 3.0, 3.0, 0.0, 0.0, -2.0, -2.0, -2.0] + [0.0] * 10
        np.testing.assert_array_equal(template[:20], expected)

    def test_two_square_pulses_with_delegate_parameters(self, write_wavesurfer_file):
        # From 0.97 the delegate holds the delay and no amplitude, offset or duration: the same pulses as above.
        stimulus = dict(
            Name="Pair",
            TypeString="TwoSquarePulses",
            Delay="0.2",
            Delegate=dict(
                FirstPulseAmplitude="3",
                FirstPulseDuration="0.3",
                DelayBetweenPulses="0.2",
                SecondPulseAmplitude="-2",
                SecondPulseDuration="0.3",
            ),
        )
        file_path = write_wavesurfer_file(stimuli=[stimulus], **FLAT_HEADER)
        interface = WaveSurferIntracellularInterface(
            file_path=file_path,
            response_channel_name="Electrode 1 Voltage",
            clamp_mode="current_clamp",
            reconstruct_stimulus=True,
        )
        nwbfile = interface.create_nwbfile()

        template = nwbfile.stimulus_template["CurrentClampStimulusSeriesTemplateCell0001-0002Electrode1Voltage"]
        expected = [0.0, 0.0, 3.0, 3.0, 3.0, 0.0, 0.0, -2.0, -2.0, -2.0] + [0.0] * 10
        np.testing.assert_array_equal(np.asarray(template.data), expected)

    def test_square_pulse_ladder(self, write_wavesurfer_file):
        # After a 0.2 s delay, three 0.2 s pulses 0.1 s apart, at 0.25-0.35, 0.55-0.65 and 0.85-0.95 s, of i, i+2 and
        # i+4 for episode i.
        stimulus = dict(
            Name="Ladder",
            TypeString="SquarePulseLadder",
            Delay="0.2",
            Delegate=dict(
                FirstPulseAmplitude="i",
                PulseDuration="0.2",
                DelayBetweenPulses="0.1",
                AmplitudeChangePerPulse="2",
                PulseCount="3",
            ),
        )
        file_path = write_wavesurfer_file(stimuli=[stimulus], **FLAT_HEADER)
        interface = WaveSurferIntracellularInterface(
            file_path=file_path,
            response_channel_name="Electrode 1 Voltage",
            clamp_mode="current_clamp",
            reconstruct_stimulus=True,
        )
        nwbfile = interface.create_nwbfile()

        templates = [
            np.asarray(
                nwbfile.stimulus_template[
                    f"CurrentClampStimulusSeriesTemplateCell0001-0002Electrode1VoltageWaveform{index}"
                ].data
            )
            for index in range(2)
        ]
        np.testing.assert_array_equal(templates[0], [0.0, 0.0, 1.0, 1.0, 0.0, 3.0, 3.0, 0.0, 5.0, 5.0] + [0.0] * 10)
        np.testing.assert_array_equal(templates[1], [0.0, 0.0, 2.0, 2.0, 0.0, 4.0, 4.0, 0.0, 6.0, 6.0] + [0.0] * 10)

    def test_ramp(self, write_wavesurfer_file):
        # 10 * t / 1 s over the first second: 0.5, 1.5, ..., 9.5.
        stimulus = dict(
            Name="Ramp", TypeString="Ramp", Amplitude="10", Delay="0", Duration="1", DCOffset="0", Delegate={}
        )
        file_path = write_wavesurfer_file(stimuli=[stimulus])

        template = self.get_template(file_path)

        np.testing.assert_allclose(template[:20], [0.5 + index for index in range(10)] + [0.0] * 10, atol=1e-6)

    def test_sine(self, write_wavesurfer_file):
        # sin(2*pi*2.5*t) at t = 0.05 + 0.1*k is sin(pi/4 + k*pi/2).
        stimulus = dict(
            Name="Sine",
            TypeString="Sine",
            Amplitude="1",
            Delay="0",
            Duration="2",
            DCOffset="0",
            Delegate=dict(Frequency="2.5"),
        )
        file_path = write_wavesurfer_file(stimuli=[stimulus])

        template = self.get_template(file_path)

        np.testing.assert_allclose(template[:4], [0.70710678, 0.70710678, -0.70710678, -0.70710678], atol=1e-6)

    def test_chirp(self, write_wavesurfer_file):
        # From 0 to 10 Hz over 1 s, the phase is 2*pi*t*(5*t): sin(0.025*pi), sin(0.625*pi), sin(2.025*pi) at k=0, 2, 4.
        stimulus = dict(
            Name="Chirp",
            TypeString="Chirp",
            Amplitude="1",
            Delay="0",
            Duration="1",
            DCOffset="0",
            Delegate=dict(InitialFrequency="0", FinalFrequency="10"),
        )
        file_path = write_wavesurfer_file(stimuli=[stimulus])

        template = self.get_template(file_path)

        np.testing.assert_allclose(template[[0, 2, 4]], [0.07845910, 0.92387953, 0.07845910], atol=1e-6)

    def test_map_multiplier_and_first_binding(self, write_wavesurfer_file):
        # The command channel is bound twice: WaveSurfer plays only the first binding, scaled by its multiplier.
        file_path = write_wavesurfer_file(
            stimuli=[square_pulse("Step", amplitude="10"), square_pulse("Other", amplitude="1000")],
            maps=[stimulus_map("Steps", [("Command 1", 1, 2.0), ("Command 1", 2, 1.0)])],
        )

        template = self.get_template(file_path)

        np.testing.assert_array_equal(template[:20], [0.0] * 5 + [20.0] * 10 + [0.0] * 5)

    def test_unbound_and_empty_bindings_are_zero(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(
            output_channels=[("Command 1", "pA"), ("Command 2", "pA")],
            maps=[
                stimulus_map("Other channel", [("Command 2", 1, 1.0)]),
                stimulus_map("Empty", [("Command 1", 0, 1.0)]),
            ],
        )
        empty_file_path = write_wavesurfer_file(
            file_name="cell_0003-0004.h5",
            output_channels=[("Command 1", "pA"), ("Command 2", "pA")],
            maps=[
                stimulus_map("Other channel", [("Command 2", 1, 1.0)]),
                stimulus_map("Empty", [("Command 1", 0, 1.0)]),
            ],
            selected_outputable=("ws.StimulusMap", 2),
        )

        # Both sweeps play the same silent command, so the template holds it once.
        np.testing.assert_array_equal(self.get_template(file_path), np.zeros(20))
        interface = WaveSurferIntracellularInterface(file_path=empty_file_path, reconstruct_stimulus=True)
        nwbfile = interface.create_nwbfile()
        template = nwbfile.stimulus_template["CurrentClampStimulusSeriesTemplateCell0003-0004Electrode1Voltage"]
        np.testing.assert_array_equal(template.data, np.zeros(20))

    def test_sequence_cycles_its_maps(self, write_wavesurfer_file):
        # Three sweeps through a two-map sequence play maps 1, 2, 1; without repeating, the third plays nothing.
        options = dict(
            stimuli=[square_pulse("Small", amplitude="1"), square_pulse("Large", amplitude="5")],
            maps=[stimulus_map("Small", [("Command 1", 1, 1.0)]), stimulus_map("Large", [("Command 1", 2, 1.0)])],
            sequences=[[1, 2]],
            selected_outputable=("ws.StimulusSequence", 1),
            sweep_timestamps=(0.0, 5.0, 10.0),
            input_channels=[("Electrode 1 Voltage", "mV", 0.01, True, LINEAR_COEFFICIENTS, np.arange(60))],
        )
        interface = WaveSurferIntracellularInterface(
            file_path=write_wavesurfer_file(**options), reconstruct_stimulus=True
        )
        nwbfile = interface.create_nwbfile()
        not_repeating = self.get_template(write_wavesurfer_file(do_repeat_sequence=False, **options))

        # Repeating, the third sweep plays the first sweep's command, so there are two templates.
        first_template = nwbfile.stimulus_template[
            "CurrentClampStimulusSeriesTemplateCell0001-0002Electrode1VoltageWaveform0"
        ]
        second_template = nwbfile.stimulus_template[
            "CurrentClampStimulusSeriesTemplateCell0001-0002Electrode1VoltageWaveform1"
        ]
        assert len(nwbfile.stimulus_template) == 2
        np.testing.assert_array_equal(np.asarray(first_template.data)[5], 1.0)
        np.testing.assert_array_equal(np.asarray(second_template.data)[5], 5.0)
        templates = nwbfile.intracellular_recordings["stimuli"]["stimulus_template"]
        assert [templates[row].timeseries for row in range(3)] == [first_template, second_template, first_template]
        np.testing.assert_array_equal(not_repeating[[5, 25, 45]], [1.0, 5.0, 0.0])

    def test_stimulation_rate_gives_the_template_its_own_sweeps(self, write_wavesurfer_file):
        # At 20 Hz a 2 s sweep is 40 template samples against 20 response samples. Each template's times start at
        # 0.0 and run on at the stimulation rate.
        file_path = write_wavesurfer_file(stimulation_rate=20.0)
        interface = WaveSurferIntracellularInterface(file_path=file_path, reconstruct_stimulus=True)
        nwbfile = interface.create_nwbfile()

        templates = nwbfile.intracellular_recordings["stimuli"]["stimulus_template"]
        assert [(templates[row].idx_start, templates[row].count) for row in range(2)] == [(0, 40), (0, 40)]
        template = nwbfile.stimulus_template[
            "CurrentClampStimulusSeriesTemplateCell0001-0002Electrode1VoltageWaveform1"
        ]
        np.testing.assert_allclose(template.get_timestamps()[[0, 39]], [0.0, 1.95])

    def test_expression_stimulus_raises(self, write_wavesurfer_file):
        stimulus = dict(
            Name="Expression",
            TypeString="Expression",
            Amplitude="1",
            Delay="0",
            Duration="1",
            DCOffset="0",
            Delegate=dict(Expression="sin(t)"),
        )
        file_path = write_wavesurfer_file(stimuli=[stimulus])
        interface = WaveSurferIntracellularInterface(file_path=file_path, reconstruct_stimulus=True)

        with pytest.raises(NotImplementedError, match="WaveSurfer stimulus type 'Expression' is not supported"):
            interface.create_nwbfile()

    def test_disabled_stimulation_raises(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(stimulation_enabled=False)

        with pytest.raises(ValueError, match="Stimulation was disabled for this run"):
            WaveSurferIntracellularInterface(file_path=file_path, reconstruct_stimulus=True)

    def test_separate_stimulation_trigger_raises(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(stimulation_uses_acquisition_trigger=False)

        with pytest.raises(ValueError, match="whose stimulation uses the acquisition trigger"):
            WaveSurferIntracellularInterface(file_path=file_path, reconstruct_stimulus=True)


class TestWaveSurferIntracellularConverter:
    def test_runs_on_one_timeline(self, write_wavesurfer_file):
        # The second run starts 60.5 s after the first, which is the session start.
        first_run = write_wavesurfer_file("cell_0001-0002.h5", clock_at_run_start=(2025, 3, 10, 13, 17, 39.5))
        second_run = write_wavesurfer_file(
            "cell_0003-0004.h5",
            clock_at_run_start=(2025, 3, 10, 13, 18, 40.0),
            protocol_file=r"R:\protocols\Spontaneous.cfg",
            first_sweep_number=3,
        )
        converter = WaveSurferIntracellularConverter(
            data_interfaces=[
                WaveSurferIntracellularInterface(file_path=first_run),
                WaveSurferIntracellularInterface(file_path=second_run),
            ]
        )
        metadata = converter.get_metadata()
        nwbfile = converter.create_nwbfile(metadata=metadata)

        assert metadata["NWBFile"]["session_start_time"] == datetime(2025, 3, 10, 13, 17, 39, 500000)
        second_response = nwbfile.acquisition["CurrentClampSeriesCell0003-0004Electrode1Voltage"]
        np.testing.assert_allclose(second_response.get_timestamps()[[0, 20]], [60.5, 65.5])
        sequential = nwbfile.icephys_sequential_recordings
        assert list(sequential["stimulus_type"][:]) == ["FI steps", "Spontaneous"]
        assert len(nwbfile.intervals["sweeps"]) == 4
        # The runs name no electrode, so both are written on the placeholder.
        assert list(nwbfile.icephys_electrodes) == ["PlaceholderIntracellularElectrode"]
        assert second_response.electrode.device.name == "AxonMulticlamp"

    def test_repetitions_and_conditions(self, write_wavesurfer_file):
        run_specifications = [
            ("cell_0001-0002.h5", 39.5, "first", "baseline"),
            ("cell_0003-0004.h5", 50.0, "second", "baseline"),
            ("cell_0005-0006.h5", 59.0, "third", "drug"),
        ]
        interfaces = [
            WaveSurferIntracellularInterface(
                file_path=write_wavesurfer_file(file_name, clock_at_run_start=(2025, 3, 10, 13, 17, seconds)),
                repetition=repetition,
                condition=condition,
            )
            for file_name, seconds, repetition, condition in run_specifications
        ]
        converter = WaveSurferIntracellularConverter(data_interfaces=interfaces)
        nwbfile = converter.create_nwbfile()

        assert len(nwbfile.icephys_repetitions) == 3
        assert len(nwbfile.icephys_experimental_conditions) == 2

    def test_two_electrodes_in_one_file_are_simultaneous(self, write_wavesurfer_file):
        file_path = write_wavesurfer_file(
            electrodes=[
                electrode(name="Electrode 1", monitor="Electrode 1 Voltage"),
                electrode(name="Electrode 2", monitor="Electrode 2 Voltage"),
            ],
            input_channels=[
                ("Electrode 1 Voltage", "mV", 0.01, True, LINEAR_COEFFICIENTS, np.arange(40)),
                ("Electrode 2 Voltage", "mV", 0.01, True, LINEAR_COEFFICIENTS, np.arange(300, 340)),
            ],
        )
        converter = WaveSurferIntracellularConverter(
            data_interfaces=[
                WaveSurferIntracellularInterface(file_path=file_path, response_channel_name="Electrode 1 Voltage"),
                WaveSurferIntracellularInterface(file_path=file_path, response_channel_name="Electrode 2 Voltage"),
            ]
        )
        # The user states the two electrodes and points each series at its own.
        metadata = converter.get_metadata()
        metadata["Icephys"]["IntracellularElectrodes"] = {
            electrode_key: dict(name=electrode_name, description="Whole-cell patch electrode.")
            for electrode_key, electrode_name in [("first", "ElectrodeA"), ("second", "ElectrodeB")]
        }
        metadata["Icephys"]["PatchClampSeries"]["cell_0001-0002_Electrode_1_Voltage"][
            "electrode_metadata_key"
        ] = "first"
        metadata["Icephys"]["PatchClampSeries"]["cell_0001-0002_Electrode_2_Voltage"][
            "electrode_metadata_key"
        ] = "second"
        nwbfile = converter.create_nwbfile(metadata=metadata)

        assert len(nwbfile.intracellular_recordings) == 4
        assert len(nwbfile.icephys_simultaneous_recordings) == 2
        assert len(nwbfile.icephys_sequential_recordings) == 1
        assert nwbfile.acquisition["CurrentClampSeriesCell0001-0002Electrode1Voltage"].electrode.name == "ElectrodeA"
        assert nwbfile.acquisition["CurrentClampSeriesCell0001-0002Electrode2Voltage"].electrode.name == "ElectrodeB"


class TestWaveSurferCurrentClampSteps(DataInterfaceTestMixin):
    """Current-clamp steps of 20*(i-1) pA from 0.5 s to 1 s, with the delivered command recorded on a second input."""

    data_interface_cls = WaveSurferIntracellularInterface
    expected_session_start_time = datetime(2025, 3, 10, 13, 9, 43, 49000)
    file_path = (
        WAVESURFER_DATA_PATH
        / "version_0_945"
        / "stimulus"
        / "amplitude_expression_of_sweep_index"
        / "m114_0279-0281.h5"
    )
    interface_kwargs = dict(file_path=file_path, stimulus_channel_name="Current Injection", reconstruct_stimulus=True)
    expected_temporal_alignment_keys = (
        "m114_0279-0281_Electrode_1_Voltage",
        "m114_0279-0281_Electrode_1_Voltage_stimulus",
    )
    save_directory = OUTPUT_PATH

    def check_extracted_metadata(self, metadata: dict):
        assert metadata["Devices"]["axon_multiclamp"]["name"] == "AxonMulticlamp"

    def test_template_steps(self):
        interface = WaveSurferIntracellularInterface(**self.interface_kwargs)
        nwbfile = interface.create_nwbfile()

        templates = [
            np.asarray(
                nwbfile.stimulus_template[
                    f"CurrentClampStimulusSeriesTemplateM1140279-0281Electrode1VoltageWaveform{index}"
                ].data
            )
            for index in range(3)
        ]
        # At 10 kHz the samples at 0.50005 ... 0.99995 s, indices 5000 to 9999 of each 20000-sample sweep, are on.
        np.testing.assert_array_equal(templates[0][[4999, 5000, 9999, 10000]], [0.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(templates[1][[4999, 5000, 9999, 10000]], [0.0, 20.0, 20.0, 0.0])
        np.testing.assert_array_equal(templates[2][[4999, 5000, 9999, 10000]], [0.0, 40.0, 40.0, 0.0])
        assert (
            list(nwbfile.intracellular_recordings["stimulus_type"][:])
            == ["PA_Ch1_CC excitability 20 pA steps to 200 pA"] * 3
        )


class TestWaveSurferVoltageClampTestPulse(DataInterfaceTestMixin):
    """A -5 mV test pulse with stimulation at 20 kHz and acquisition at 10 kHz."""

    data_interface_cls = WaveSurferIntracellularInterface
    expected_session_start_time = datetime(2025, 3, 10, 13, 8, 52, 489000)
    file_path = (
        WAVESURFER_DATA_PATH
        / "version_0_945"
        / "time_structure"
        / "stimulation_20_khz_acquisition_10_khz"
        / "m114_0275-0277.h5"
    )
    interface_kwargs = dict(file_path=file_path, stimulus_channel_name="Voltage Cmd", reconstruct_stimulus=True)
    expected_temporal_alignment_keys = (
        "m114_0275-0277_Electrode_1_Current",
        "m114_0275-0277_Electrode_1_Current_stimulus",
    )
    save_directory = OUTPUT_PATH

    def test_template_has_its_own_sweeps(self):
        interface = WaveSurferIntracellularInterface(**self.interface_kwargs)
        nwbfile = interface.create_nwbfile()

        # A 0.3 s sweep is 3000 response samples and 6000 template samples; the pulse covers 0.1 s to 0.2 s. Every
        # sweep plays the same pulse, so the template holds it once.
        templates = nwbfile.intracellular_recordings["stimuli"]["stimulus_template"]
        assert [(templates[row].idx_start, templates[row].count) for row in range(3)] == [(0, 6000)] * 3
        template = np.asarray(
            nwbfile.stimulus_template["VoltageClampStimulusSeriesTemplateM1140275-0277Electrode1Current"].data
        )
        assert len(template) == 6000
        np.testing.assert_array_equal(template[[1999, 2000, 3999, 4000]], [0.0, -5.0, -5.0, 0.0])


class TestWaveSurferRealFileConfigurations:
    def test_file_without_scaling_coefficients_raises(self):
        file_path = (
            WAVESURFER_DATA_PATH
            / "version_0_913"
            / "binary_data_layout"
            / "without_scaling_coefficients"
            / "acquired_without_scaling_coeffs_0001.h5"
        )

        with pytest.raises(ValueError, match="ws.addScalingToHDF5FilesRecursively adds them"):
            WaveSurferIntracellularInterface(file_path=file_path, clamp_mode="current_clamp")

    def test_coefficient_row_for_every_terminal_raises(self):
        # The coefficients were added after acquisition, one row for each of the 7 terminals, but 2 are inactive.
        file_path = (
            WAVESURFER_DATA_PATH
            / "version_0_913"
            / "binary_data_layout"
            / "scaling_coefficients_added_after_acquisition"
            / "this_one_already_has_scaling_coeffs.h5"
        )

        with pytest.raises(ValueError, match="has 7 rows of calibration coefficients for 5 active analog inputs"):
            WaveSurferIntracellularInterface(
                file_path=file_path, response_channel_name="AI0", clamp_mode="current_clamp"
            )

    def test_second_input_in_voltage_units_is_not_a_current_clamp_stimulus(self):
        file_path = (
            WAVESURFER_DATA_PATH
            / "version_0_945"
            / "acquisition_setup"
            / "voltage_clamp_protocol_recorded_in_current_clamp"
            / "m114_0433-0435.h5"
        )

        with pytest.raises(ValueError, match="'Voltage Cmd' is in 'mV', which is not a unit of the quantity commanded"):
            WaveSurferIntracellularInterface(file_path=file_path, stimulus_channel_name="Voltage Cmd")

    def test_only_the_first_stimulus_bound_to_a_channel_plays(self):
        # The map binds a 30 mV / -50 mV pulse pair (from 0.5 s, 1.5 s each) and then a -0.005 mV pulse at 0.1 s to
        # the same channel. WaveSurfer plays only the first binding, so the samples at 0.1 s stay 0.
        file_path = (
            WAVESURFER_DATA_PATH
            / "version_0_945"
            / "stimulus"
            / "two_stimuli_bound_to_one_channel"
            / "m114_0435-0436.h5"
        )
        interface = WaveSurferIntracellularInterface(file_path=file_path, reconstruct_stimulus=True)
        nwbfile = interface.create_nwbfile()

        template = np.asarray(
            nwbfile.stimulus_template["VoltageClampStimulusSeriesTemplateM1140435-0436Electrode1Current"].data
        )
        np.testing.assert_array_equal(
            template[[1000, 4999, 5000, 19999, 20000, 34999, 35000]], [0, 0, 30, 30, -50, -50, 0]
        )


def get_sweep_templates(nwbfile) -> list[np.ndarray]:
    """The stimulus template each sweep played, in sweep order."""
    templates = nwbfile.intracellular_recordings["stimuli"]["stimulus_template"]
    return [
        np.asarray(templates[row].timeseries.data)[
            templates[row].idx_start : templates[row].idx_start + templates[row].count
        ]
        for row in range(len(templates))
    ]


class TestWaveSurfer0933FlatHeader(DataInterfaceTestMixin):
    """Current-clamp steps of 20*i pA from 1 s to 2 s, in the flat header that some 0.933 files have."""

    data_interface_cls = WaveSurferIntracellularInterface
    expected_session_start_time = datetime(2019, 7, 26, 9, 28, 55, 566000)
    file_path = WAVESURFER_DATA_PATH / "version_0_933" / "binary_data_layout" / "flat_header" / "cell1_0003-0005.h5"
    interface_kwargs = dict(file_path=file_path, clamp_mode="current_clamp", reconstruct_stimulus=True)
    expected_temporal_alignment_keys = ("cell1_0003-0005_AI0",)
    save_directory = OUTPUT_PATH

    def test_template_steps(self):
        interface = WaveSurferIntracellularInterface(**self.interface_kwargs)
        nwbfile = interface.create_nwbfile()

        # The command is AO0, the only output the run plays. At 10 kHz the samples at 1.00005 ... 1.99995 s are on.
        sweep_templates = get_sweep_templates(nwbfile)
        assert [len(template) for template in sweep_templates] == [40000] * 3
        np.testing.assert_array_equal(sweep_templates[0][[9999, 10000, 19999, 20000]], [0.0, 20.0, 20.0, 0.0])
        np.testing.assert_array_equal(sweep_templates[1][[9999, 10000, 19999, 20000]], [0.0, 40.0, 40.0, 0.0])
        np.testing.assert_array_equal(sweep_templates[2][[9999, 10000, 19999, 20000]], [0.0, 60.0, 60.0, 0.0])


class TestWaveSurfer097SweepsNumberedFrom30(DataInterfaceTestMixin):
    """Current-clamp steps of 20*i pA from 1 s to 2 s, in a run whose first sweep is sweep_0030."""

    data_interface_cls = WaveSurferIntracellularInterface
    expected_session_start_time = datetime(2020, 7, 27, 12, 47, 5, 188000)
    file_path = (
        WAVESURFER_DATA_PATH / "version_0_97" / "time_structure" / "sweeps_numbered_from_30" / "cell1_0030-0032.h5"
    )
    interface_kwargs = dict(
        file_path=file_path, clamp_mode="current_clamp", command_channel_name="AO0", reconstruct_stimulus=True
    )
    expected_temporal_alignment_keys = ("cell1_0030-0032_AI0",)
    save_directory = OUTPUT_PATH

    def test_several_outputs_played_need_a_command_channel(self):
        with pytest.raises(ValueError, match=r"plays stimuli on the outputs \['AO0', 'AO1'\]"):
            WaveSurferIntracellularInterface(
                file_path=self.file_path, clamp_mode="current_clamp", reconstruct_stimulus=True
            )

    def test_episode_index_restarts_with_the_run(self):
        interface = WaveSurferIntracellularInterface(**self.interface_kwargs)
        nwbfile = interface.create_nwbfile()

        # Episode i counts from 1 in the run, so sweep_0030 plays 20 pA, not 600 pA.
        sweep_templates = get_sweep_templates(nwbfile)
        np.testing.assert_array_equal(sweep_templates[0][[9999, 10000, 19999, 20000]], [0.0, 20.0, 20.0, 0.0])
        np.testing.assert_array_equal(sweep_templates[1][[9999, 10000, 19999, 20000]], [0.0, 40.0, 40.0, 0.0])
        np.testing.assert_array_equal(sweep_templates[2][[9999, 10000, 19999, 20000]], [0.0, 60.0, 60.0, 0.0])


class TestWaveSurfer0982ContinuousRun(DataInterfaceTestMixin):
    """A continuous run of one 10 s sweep with two active inputs, with stimulation disabled."""

    data_interface_cls = WaveSurferIntracellularInterface
    expected_session_start_time = datetime(2022, 10, 17, 17, 8, 8, 705000)
    file_path = (
        WAVESURFER_DATA_PATH
        / "version_0_982"
        / "stimulus"
        / "selected_sequence_with_square_pulse_ladders"
        / "p8_0005.h5"
    )
    interface_kwargs = dict(file_path=file_path, response_channel_name="Voltage", clamp_mode="current_clamp")
    expected_temporal_alignment_keys = ("p8_0005_Voltage",)
    save_directory = OUTPUT_PATH

    def test_response(self):
        interface = WaveSurferIntracellularInterface(**self.interface_kwargs)
        nwbfile = interface.create_nwbfile()

        response = nwbfile.acquisition["CurrentClampSeriesP80005Voltage"]
        np.testing.assert_array_equal(response.data[:3], [-1500, -1501, -1507])
        assert response.conversion == pytest.approx(3.1229853645574172e-05)
        assert len(nwbfile.intracellular_recordings) == 1

    def test_disabled_stimulation_raises(self):
        with pytest.raises(ValueError, match="Stimulation was disabled for this run"):
            WaveSurferIntracellularInterface(reconstruct_stimulus=True, **self.interface_kwargs)


class TestWaveSurfer102SweepsNumberedFrom15(DataInterfaceTestMixin):
    """Current-clamp steps of 25*(i-2) pA from 0.5 s to 1.5 s, with a light pulse bound to a second output."""

    data_interface_cls = WaveSurferIntracellularInterface
    expected_session_start_time = datetime(2019, 10, 29, 19, 13, 15, 472000)
    file_path = (
        WAVESURFER_DATA_PATH
        / "version_1_0_2"
        / "time_structure"
        / "sweeps_numbered_from_15"
        / "WholeCell1_2019-10-29_0015-0017.h5"
    )
    interface_kwargs = dict(
        file_path=file_path,
        response_channel_name="Primary",
        clamp_mode="current_clamp",
        command_channel_name="Command",
        reconstruct_stimulus=True,
    )
    expected_temporal_alignment_keys = ("WholeCell1_2019-10-29_0015-0017_Primary",)
    save_directory = OUTPUT_PATH

    def test_template_steps(self):
        interface = WaveSurferIntracellularInterface(**self.interface_kwargs)
        nwbfile = interface.create_nwbfile()

        # At 20 kHz the samples at 0.500025 ... 1.499975 s are on.
        sweep_templates = get_sweep_templates(nwbfile)
        assert [len(template) for template in sweep_templates] == [40000] * 3
        np.testing.assert_array_equal(sweep_templates[0][[9999, 10000, 29999, 30000]], [0.0, -25.0, -25.0, 0.0])
        np.testing.assert_array_equal(sweep_templates[1][[9999, 10000, 29999, 30000]], [0.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(sweep_templates[2][[9999, 10000, 29999, 30000]], [0.0, 25.0, 25.0, 0.0])


class TestWaveSurfer105SelectedSequence(DataInterfaceTestMixin):
    """A sequence alternating a -50 pA seal test and steps of 20*(i/2) pA, across four sweeps."""

    data_interface_cls = WaveSurferIntracellularInterface
    expected_session_start_time = datetime(2022, 7, 19, 16, 57, 3, 981000)
    file_path = WAVESURFER_DATA_PATH / "version_1_0_5" / "stimulus" / "selected_sequence" / "cell4_0055-0058.h5"
    interface_kwargs = dict(file_path=file_path, clamp_mode="current_clamp", reconstruct_stimulus=True)
    expected_temporal_alignment_keys = ("cell4_0055-0058_AI0",)
    save_directory = OUTPUT_PATH

    def test_template_alternates_maps(self):
        interface = WaveSurferIntracellularInterface(**self.interface_kwargs)
        nwbfile = interface.create_nwbfile()

        # Odd episodes play the seal test from 0.5 s to 1 s; even episodes play the step from 1 s to 1.5 s.
        sweep_templates = get_sweep_templates(nwbfile)
        np.testing.assert_array_equal(sweep_templates[0][[4999, 5000, 9999, 10000]], [0.0, -50.0, -50.0, 0.0])
        np.testing.assert_array_equal(sweep_templates[1][[9999, 10000, 14999, 15000]], [0.0, 20.0, 20.0, 0.0])
        np.testing.assert_array_equal(sweep_templates[2][[4999, 5000, 9999, 10000]], [0.0, -50.0, -50.0, 0.0])
        np.testing.assert_array_equal(sweep_templates[3][[9999, 10000, 14999, 15000]], [0.0, 40.0, 40.0, 0.0])
        assert len(nwbfile.stimulus_template) == 3


class TestWaveSurfer106SelectedSequence(DataInterfaceTestMixin):
    """A sequence alternating a -50 pA seal test and steps of 20*i/2 pA, across four 5 s sweeps."""

    data_interface_cls = WaveSurferIntracellularInterface
    expected_session_start_time = datetime(2023, 8, 28, 13, 26, 6, 861000)
    file_path = WAVESURFER_DATA_PATH / "version_1_0_6" / "stimulus" / "selected_sequence" / "cell11_0003-0006.h5"
    interface_kwargs = dict(
        file_path=file_path, clamp_mode="current_clamp", command_channel_name="AO0", reconstruct_stimulus=True
    )
    expected_temporal_alignment_keys = ("cell11_0003-0006_AI0",)
    save_directory = OUTPUT_PATH

    def test_template_alternates_maps(self):
        interface = WaveSurferIntracellularInterface(**self.interface_kwargs)
        nwbfile = interface.create_nwbfile()

        # Odd episodes play the seal test from 0.5 s to 1 s; even episodes play the step from 0.5 s to 1.5 s.
        sweep_templates = get_sweep_templates(nwbfile)
        assert [len(template) for template in sweep_templates] == [50000] * 4
        np.testing.assert_array_equal(sweep_templates[0][[4999, 5000, 9999, 10000]], [0.0, -50.0, -50.0, 0.0])
        np.testing.assert_array_equal(sweep_templates[1][[4999, 5000, 14999, 15000]], [0.0, 20.0, 20.0, 0.0])
        np.testing.assert_array_equal(sweep_templates[2][[4999, 5000, 9999, 10000]], [0.0, -50.0, -50.0, 0.0])
        np.testing.assert_array_equal(sweep_templates[3][[4999, 5000, 14999, 15000]], [0.0, 40.0, 40.0, 0.0])


class TestWaveSurfer106ContinuousVoltageClamp(DataInterfaceTestMixin):
    """A continuous voltage-clamp run of one 32 s sweep."""

    data_interface_cls = WaveSurferIntracellularInterface
    expected_session_start_time = datetime(2023, 11, 17, 9, 37, 23, 658000)
    file_path = WAVESURFER_DATA_PATH / "version_1_0_6" / "time_structure" / "continuous_recording" / "cell1_0001.h5"
    interface_kwargs = dict(file_path=file_path, clamp_mode="voltage_clamp")
    expected_temporal_alignment_keys = ("cell1_0001_AI0",)
    save_directory = OUTPUT_PATH

    def test_response(self):
        interface = WaveSurferIntracellularInterface(**self.interface_kwargs)
        nwbfile = interface.create_nwbfile()

        response = nwbfile.acquisition["VoltageClampSeriesCell10001AI0"]
        assert isinstance(response, VoltageClampSeries)
        np.testing.assert_array_equal(response.data[:3], [-258, -265, -271])
        assert response.conversion == pytest.approx(6.574714149598753e-13)
        assert len(nwbfile.intracellular_recordings) == 1

    def test_continuous_run_cannot_rebuild_the_stimulus(self):
        with pytest.raises(ValueError, match="for runs with finite sweeps whose stimulation uses the acquisition"):
            WaveSurferIntracellularInterface(
                command_channel_name="AO0", reconstruct_stimulus=True, **self.interface_kwargs
            )

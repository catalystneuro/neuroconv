"""Read WaveSurfer HDF5 files: the header, the sweeps, and the commands built from the stimulus library.

WaveSurfer (https://wavesurfer.janelia.org) is a MATLAB program that writes one HDF5 file per run. The ``/header``
group is the program's settings at the start of the run, written by MATLAB, so numbers are float64, text is
space-padded fixed-length strings, and a cell array that is not text is a group of ``element1``, ``element2``, ...
Each ``/sweep_NNNN`` group holds ``analogScans`` (int16 counts, one row per active analog input), ``digitalScans``
and ``timestamp`` (seconds from the run start to the sweep's first sample).

The header comes in two layouts. Up to 0.947 it is nested: the settings sit in groups such as ``Acquisition``,
``Stimulation`` and ``Ephys``, and each electrode records its clamp mode and its monitor and command channels. From
0.95 it is flat: the same settings are fields of ``header`` with other names, and the electrodes are not recorded.
Files written before 0.9 have no ``VersionString`` and are not read.

The stimulus formulas follow the WaveSurfer source: ``+ws/Stimulus.m``, ``+ws/*StimulusDelegate.m`` and
``+ws/StimulusLibrary.m``. Up to 0.953, ``ws.Stimulus.calculateSignal`` applies the delay, amplitude, DC offset and
duration of the stimulus to every type. From 0.97 those parameters move to the stimulus's ``Delegate``, which
computes the whole signal; the ``TwoSquarePulses`` and ``SquarePulseLadder`` delegates apply only the delay.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path, PureWindowsPath

import h5py
import numpy as np

# WaveSurfer electrode mode -> NeuroConv clamp mode.
_MODE_FROM_WAVESURFER_MODE = {"vc": "voltage_clamp", "cc": "current_clamp", "i_equals_zero": "izero"}

# Units WaveSurfer uses for each clamp mode's monitored and commanded quantity.
_VOLTAGE_UNITS = ("V", "mV", "uV")
_CURRENT_UNITS = ("A", "mA", "uA", "nA", "pA")
_MONITOR_UNITS = {"voltage_clamp": _CURRENT_UNITS, "current_clamp": _VOLTAGE_UNITS, "izero": _VOLTAGE_UNITS}
_COMMAND_UNITS = {"voltage_clamp": _VOLTAGE_UNITS, "current_clamp": _CURRENT_UNITS}

# The largest magnitude of an int16 count, where the nonlinear calibration terms are largest.
_LARGEST_COUNT = 32768.0

# Where each setting sits in the two header layouts, relative to ``/header``.
_NESTED_HEADER_PATHS = dict(
    sampling_rate="Acquisition/SampleRate",
    is_input_channel_active="Acquisition/IsAnalogChannelActive",
    input_channel_names="Acquisition/AnalogChannelNames",
    input_channel_units="Acquisition/AnalogChannelUnits",
    input_channel_scales="Acquisition/AnalogChannelScales",
    input_scaling_coefficients="Acquisition/AnalogScalingCoefficients",
    is_stimulation_enabled="Stimulation/IsEnabled",
    stimulation_sampling_rate="Stimulation/SampleRate",
    output_channel_names="Stimulation/AnalogChannelNames",
    output_channel_units="Stimulation/AnalogChannelUnits",
    does_repeat_sequence="Stimulation/DoRepeatSequence",
    does_stimulation_use_acquisition_trigger="Triggering/StimulationUsesAcquisitionTriggerScheme",
    stimulus_library="Stimulation/StimulusLibrary",
)
_FLAT_HEADER_PATHS = dict(
    sampling_rate="AcquisitionSampleRate",
    is_input_channel_active="IsAIChannelActive",
    input_channel_names="AIChannelNames",
    input_channel_units="AIChannelUnits",
    input_channel_scales="AIChannelScales",
    input_scaling_coefficients="AIScalingCoefficients",
    is_stimulation_enabled="IsStimulationEnabled",
    stimulation_sampling_rate="StimulationSampleRate",
    output_channel_names="AOChannelNames",
    output_channel_units="AOChannelUnits",
    does_repeat_sequence="DoRepeatStimulusSequence",
    does_stimulation_use_acquisition_trigger="StimulationUsesAcquisitionTrigger",
    stimulus_library="StimulusLibrary",
)


@dataclass(frozen=True)
class _Electrode:
    """The channels and clamp mode of the electrode an interface converts."""

    clamp_mode: str
    response_channel_name: str
    command_channel_name: str | None
    amplifier_type: str | None


def _read_strings(dataset: h5py.Dataset) -> list[str]:
    """Decode a MATLAB character array or cell array of strings as a list of strings."""
    return [
        value.decode().rstrip() if isinstance(value, bytes) else str(value).rstrip()
        for value in np.asarray(dataset).ravel().tolist()
    ]


def _read_string(dataset: h5py.Dataset) -> str:
    return _read_strings(dataset)[0]


def _read_number(dataset: h5py.Dataset) -> float:
    return float(np.asarray(dataset).ravel()[0])


def _evaluate_sweep_expression(expression: str, episode_index: int) -> float:
    """Evaluate a WaveSurfer parameter string, a MATLAB expression in ``i``, the 1-based episode index in the run.

    WaveSurfer builds ``@(i)(expression)`` and calls it, so a parameter such as ``'20*(i-1)'`` changes from sweep to
    sweep. Python evaluates the common arithmetic subset after translating MATLAB's power operator.
    """
    try:
        value = eval(expression.replace("^", "**"), {"__builtins__": {}}, {"i": episode_index})
    except Exception as exception:
        raise ValueError(
            f"Could not evaluate the WaveSurfer stimulus parameter '{expression}' for i={episode_index}. "
            "Only arithmetic in `i` is supported."
        ) from exception
    return float(value)


def _calculate_core_signal(
    stimulus: h5py.Group, parameters: h5py.Group, times: np.ndarray, episode_index: int
) -> np.ndarray:
    """The unscaled shape of a stimulus, by type, on times measured from the end of its delay.

    ``parameters`` is the group holding the stimulus's ``Duration``: the stimulus up to 0.953, its delegate from 0.97.
    """
    type_string = _read_string(stimulus["TypeString"])
    delegate = stimulus["Delegate"]

    def parameter(name: str) -> float:
        return _evaluate_sweep_expression(_read_string(delegate[name]), episode_index)

    if type_string == "SquarePulse":
        return np.ones_like(times)
    if type_string == "SquarePulseTrain":
        period = parameter("Period")
        pulse_duration = parameter("PulseDuration")
        if not (np.isfinite(period) and period > 0 and np.isfinite(pulse_duration) and pulse_duration > 0):
            return np.zeros_like(times)
        return (np.mod(times, period) < pulse_duration).astype("float64")
    if type_string == "TwoSquarePulses":
        first_amplitude = parameter("FirstPulseAmplitude")
        first_duration = parameter("FirstPulseDuration")
        delay_between_pulses = parameter("DelayBetweenPulses")
        second_amplitude = parameter("SecondPulseAmplitude")
        second_duration = parameter("SecondPulseDuration")
        values = (first_amplitude, first_duration, delay_between_pulses, second_amplitude, second_duration)
        if not (all(np.isfinite(values)) and first_duration >= 0 and second_duration >= 0):
            return np.zeros_like(times)
        second_start = first_duration + delay_between_pulses
        second_end = second_start + second_duration
        return first_amplitude * ((0 <= times) & (times < first_duration)) + second_amplitude * (
            (second_start <= times) & (times < second_end)
        )
    if type_string == "SquarePulseLadder":
        first_amplitude = parameter("FirstPulseAmplitude")
        pulse_duration = parameter("PulseDuration")
        delay_between_pulses = parameter("DelayBetweenPulses")
        amplitude_change_per_pulse = parameter("AmplitudeChangePerPulse")
        pulse_count = parameter("PulseCount")
        values = (first_amplitude, pulse_duration, delay_between_pulses, amplitude_change_per_pulse, pulse_count)
        if not (all(np.isfinite(values)) and pulse_duration >= 0 and pulse_count >= 0):
            return np.zeros_like(times)
        period = pulse_duration + delay_between_pulses
        data = np.zeros_like(times)
        for pulse_index in range(int(pulse_count)):
            pulse_start = period * pulse_index
            pulse_amplitude = first_amplitude + pulse_index * amplitude_change_per_pulse
            data += pulse_amplitude * ((pulse_start <= times) & (times < pulse_start + pulse_duration))
        return data
    if type_string == "Ramp":
        duration = _evaluate_sweep_expression(_read_string(parameters["Duration"]), episode_index)
        if not np.isfinite(duration) or duration <= 0:
            return np.zeros_like(times)
        return times / duration
    if type_string == "Sine":
        frequency = parameter("Frequency")
        if not (np.isfinite(frequency) and frequency > 0):
            return np.zeros_like(times)
        return np.sin(2 * np.pi * frequency * times)
    if type_string == "Chirp":
        duration = _evaluate_sweep_expression(_read_string(parameters["Duration"]), episode_index)
        initial_frequency = parameter("InitialFrequency")
        final_frequency = parameter("FinalFrequency")
        values = (duration, initial_frequency, final_frequency)
        if not (all(np.isfinite(values)) and duration >= 0 and initial_frequency >= 0 and final_frequency >= 0):
            return np.zeros_like(times)
        frequency_slope = (final_frequency - initial_frequency) / duration
        return np.sin(2 * np.pi * times * (initial_frequency + frequency_slope / 2 * times))
    raise NotImplementedError(
        f"WaveSurfer stimulus type '{type_string}' is not supported. 'Expression' stimuli are arbitrary MATLAB code "
        "and 'File' stimuli read an external audio file, so neither can be rebuilt from the header."
    )


def _calculate_stimulus_signal(stimulus: h5py.Group, times: np.ndarray, episode_index: int) -> np.ndarray:
    """One stimulus on the map's time grid, as ``ws.Stimulus.calculateSignal`` computes it."""
    # Up to 0.953 the delay, amplitude, DC offset and duration are fields of the stimulus; from 0.97 of its delegate.
    parameters = stimulus if "Delay" in stimulus else stimulus["Delegate"]
    delay = _evaluate_sweep_expression(_read_string(parameters["Delay"]), episode_index)
    if not np.isfinite(delay) or delay < 0:
        return np.zeros_like(times)
    times_after_delay = times - delay
    data = _calculate_core_signal(
        stimulus=stimulus, parameters=parameters, times=times_after_delay, episode_index=episode_index
    )
    # The TwoSquarePulses and SquarePulseLadder delegates of 0.97 and later have no amplitude, offset or duration.
    if "Amplitude" in parameters:
        amplitude = _evaluate_sweep_expression(_read_string(parameters["Amplitude"]), episode_index)
        dc_offset = _evaluate_sweep_expression(_read_string(parameters["DCOffset"]), episode_index)
        duration = _evaluate_sweep_expression(_read_string(parameters["Duration"]), episode_index)
        if not (np.isfinite(amplitude) and np.isfinite(dc_offset) and np.isfinite(duration)) or duration < 0:
            return np.zeros_like(times)
        data = amplitude * data + dc_offset
        # The DC offset is zeroed outside the support too.
        data[~((0 <= times_after_delay) & (times_after_delay < duration))] = 0.0
    # The last sample is zeroed so the output ends at 0.
    if data.size > 0:
        data[-1] = 0.0
    return data


class WaveSurferFile:
    """The header and sweeps of one WaveSurfer run."""

    def __init__(self, file_path: Path):
        self.file_path = Path(file_path)
        with h5py.File(self.file_path, "r") as file:
            header = file["header"]
            if "VersionString" not in header:
                raise ValueError(
                    f"'{self.file_path}' has no VersionString, so it was written by a WaveSurfer release before 0.9, "
                    "which is not supported."
                )
            self.version = _read_string(header["VersionString"])
            self.is_header_nested = "Acquisition" in header
            paths = _NESTED_HEADER_PATHS if self.is_header_nested else _FLAT_HEADER_PATHS
            if paths["input_scaling_coefficients"] not in header:
                raise ValueError(
                    f"'{self.file_path}' has no calibration coefficients for its analog inputs, so its counts cannot "
                    "be converted to physical units. WaveSurfer's ws.addScalingToHDF5FilesRecursively adds them from "
                    "the acquisition card."
                )
            self.electrodes = self._read_electrodes(header)

            clock_at_run_start = np.asarray(header["ClockAtRunStart"]).ravel()
            year, month, day, hour, minute = (int(value) for value in clock_at_run_start[:5])
            self.run_start_time = datetime(year, month, day, hour, minute) + timedelta(
                seconds=float(clock_at_run_start[5])
            )
            self.protocol_name = PureWindowsPath(_read_string(header["AbsoluteProtocolFileName"])).stem or None

            self.sampling_rate = _read_number(header[paths["sampling_rate"]])
            is_active = np.asarray(header[paths["is_input_channel_active"]]).ravel().astype(bool)
            self.input_channel_names = [
                name for name, active in zip(_read_strings(header[paths["input_channel_names"]]), is_active) if active
            ]
            self.input_channel_units = [
                unit for unit, active in zip(_read_strings(header[paths["input_channel_units"]]), is_active) if active
            ]
            self.input_channel_scales = np.asarray(header[paths["input_channel_scales"]]).ravel()[is_active]
            # One row of calibration coefficients per active input, lowest order first.
            self.input_scaling_coefficients = np.asarray(header[paths["input_scaling_coefficients"]])
            if len(self.input_scaling_coefficients) != len(self.input_channel_names):
                raise ValueError(
                    f"'{self.file_path}' has {len(self.input_scaling_coefficients)} rows of calibration coefficients "
                    f"for {len(self.input_channel_names)} active analog inputs, so which row calibrates which input "
                    "is ambiguous."
                )

            self.sweep_names = sorted(name for name in file if name.startswith("sweep_"))
            self.sweep_start_times = [_read_number(file[name]["timestamp"]) for name in self.sweep_names]
            self.sweep_sample_counts = [int(file[name]["analogScans"].shape[1]) for name in self.sweep_names]

            self.is_stimulation_enabled = bool(_read_number(header[paths["is_stimulation_enabled"]]))
            self.stimulation_sampling_rate = _read_number(header[paths["stimulation_sampling_rate"]])
            self.output_channel_names = _read_strings(header[paths["output_channel_names"]])
            self.output_channel_units = _read_strings(header[paths["output_channel_units"]])
            self.does_repeat_sequence = bool(_read_number(header[paths["does_repeat_sequence"]]))
            self.does_stimulation_use_acquisition_trigger = bool(
                _read_number(header[paths["does_stimulation_use_acquisition_trigger"]])
            )
            self.stimulus_library_path = f"header/{paths['stimulus_library']}"
            self.are_sweeps_finite = bool(_read_number(header["AreSweepsFiniteDuration"]))
            self.sweep_duration = _read_number(header["SweepDuration"])

        for channel_index in range(len(self.input_channel_names)):
            self._check_calibration_is_linear(channel_index)

    @staticmethod
    def _read_electrodes(header: h5py.Group) -> list[dict]:
        """The electrodes a nested header records; a flat header, or a nested one without electrodes, records none."""
        if "Ephys/ElectrodeManager/Electrodes" not in header:
            return []
        electrodes = header["Ephys/ElectrodeManager/Electrodes"]
        # MATLAB writes an empty cell array as a dataset, and a cell array of electrodes as a group.
        if not isinstance(electrodes, h5py.Group):
            return []
        fields = ("Name", "Type", "Mode", "MonitorChannelName", "CommandChannelName")
        return [{field: _read_string(electrodes[element][field]) for field in fields} for element in electrodes]

    def select_electrode(
        self,
        response_channel_name: str | None,
        command_channel_name: str | None,
        clamp_mode: str | None,
    ) -> _Electrode:
        """
        The electrode to convert, from the arguments and the electrodes the header records.

        Each argument left as ``None`` is read from the electrode whose monitor channel is the response. Where the
        header records no electrodes, the response defaults to the only active input, the command channel is left
        for ``get_command_channel_name``, and the clamp mode is required.
        """
        if self.electrodes:
            monitor_channel_names = [electrode["MonitorChannelName"] for electrode in self.electrodes]
            if response_channel_name is None:
                if len(self.electrodes) > 1:
                    raise ValueError(
                        "The file has several electrodes, so pass the monitor channel of one of them as "
                        f"'response_channel_name': {monitor_channel_names}."
                    )
                electrode = self.electrodes[0]
            else:
                if response_channel_name not in monitor_channel_names:
                    raise ValueError(
                        f"'{response_channel_name}' is not the monitor channel of an electrode in the file. The "
                        f"electrodes monitor {monitor_channel_names}."
                    )
                electrode = self.electrodes[monitor_channel_names.index(response_channel_name)]
            recorded_clamp_mode = _MODE_FROM_WAVESURFER_MODE[electrode["Mode"]]
            if clamp_mode is not None and clamp_mode != recorded_clamp_mode:
                raise ValueError(
                    f"'clamp_mode' is '{clamp_mode}', but electrode '{electrode['Name']}' recorded {recorded_clamp_mode}."
                )
            if command_channel_name is not None and command_channel_name != electrode["CommandChannelName"]:
                raise ValueError(
                    f"'command_channel_name' is '{command_channel_name}', but electrode '{electrode['Name']}' "
                    f"recorded '{electrode['CommandChannelName']}' as its command channel."
                )
            selected = _Electrode(
                clamp_mode=recorded_clamp_mode,
                response_channel_name=electrode["MonitorChannelName"],
                command_channel_name=electrode["CommandChannelName"],
                amplifier_type=None if electrode["Type"] == "Manual" else electrode["Type"],
            )
        else:
            if response_channel_name is None:
                if len(self.input_channel_names) > 1:
                    raise ValueError(
                        "The file records no electrodes and has several active inputs, so pass the one that holds "
                        f"the response as 'response_channel_name': {self.input_channel_names}."
                    )
                response_channel_name = self.input_channel_names[0]
            if clamp_mode is None:
                raise ValueError("The file records no electrodes, so pass the clamp mode as 'clamp_mode'.")
            selected = _Electrode(
                clamp_mode=clamp_mode,
                response_channel_name=response_channel_name,
                command_channel_name=command_channel_name,
                amplifier_type=None,
            )

        response_channel_index = self.get_input_channel_index(selected.response_channel_name)
        response_unit = self.input_channel_units[response_channel_index]
        if response_unit not in _MONITOR_UNITS[selected.clamp_mode]:
            raise ValueError(
                f"The response channel '{selected.response_channel_name}' is in '{response_unit}', which is not a "
                f"unit of the quantity monitored in {selected.clamp_mode} mode."
            )
        return selected

    def _check_calibration_is_linear(self, channel_index: int) -> None:
        """Raise if the nonlinear terms of a channel's ADC calibration move a value by more than one count."""
        coefficients = self.input_scaling_coefficients[channel_index]
        nonlinear_terms = sum(
            abs(coefficient) * _LARGEST_COUNT**power for power, coefficient in enumerate(coefficients) if power >= 2
        )
        deviation_in_counts = nonlinear_terms / abs(coefficients[1])
        if deviation_in_counts > 1.0:
            raise ValueError(
                f"The ADC calibration of channel '{self.input_channel_names[channel_index]}' has quadratic and cubic "
                f"terms that change values by up to {deviation_in_counts:.2f} counts, so they contribute significantly "
                "to the volt values and the linear conversion NWB stores would be inaccurate."
            )

    def get_input_channel_index(self, channel_name: str) -> int:
        """Row of an active analog input in each sweep's ``analogScans``."""
        if channel_name not in self.input_channel_names:
            raise ValueError(
                f"'{channel_name}' is not an active analog input. The active inputs are {self.input_channel_names}."
            )
        return self.input_channel_names.index(channel_name)

    def get_stimulus_channel_index(self, channel_name: str, clamp_mode: str) -> int:
        """Row of the analog input that recorded the delivered command, checked against the clamp mode."""
        channel_index = self.get_input_channel_index(channel_name)
        unit = self.input_channel_units[channel_index]
        if unit not in _COMMAND_UNITS[clamp_mode]:
            raise ValueError(
                f"The stimulus channel '{channel_name}' is in '{unit}', which is not a unit of the quantity commanded "
                f"in {clamp_mode} mode."
            )
        return channel_index

    def get_input_channel_conversion(self, channel_index: int) -> tuple[float, float, str]:
        """``(conversion, offset, unit)`` from counts to the channel's unit, using the linear calibration terms."""
        coefficients = self.input_scaling_coefficients[channel_index]
        scale = float(self.input_channel_scales[channel_index])
        return (
            float(coefficients[1]) / scale,
            float(coefficients[0]) / scale,
            self.input_channel_units[channel_index],
        )

    def read_input_channel(self, channel_index: int) -> np.ndarray:
        """All sweeps of one analog input, end to end, as int16 counts."""
        data = np.empty(sum(self.sweep_sample_counts), dtype="int16")
        cursor = 0
        with h5py.File(self.file_path, "r") as file:
            for sweep_name, count in zip(self.sweep_names, self.sweep_sample_counts):
                data[cursor : cursor + count] = file[sweep_name]["analogScans"][channel_index]
                cursor += count
        return data

    def get_sweep_sample_ranges(self, sample_counts: list[int]) -> list[tuple[int, int]]:
        starts = np.concatenate([[0], np.cumsum(sample_counts)[:-1]])
        return [(int(start), int(count)) for start, count in zip(starts, sample_counts)]

    def get_times(self, sample_counts: list[int], sampling_rate: float) -> np.ndarray:
        """Sample times from the run start, each sweep starting at its recorded timestamp."""
        return np.concatenate(
            [
                start_time + np.arange(count) / sampling_rate
                for start_time, count in zip(self.sweep_start_times, sample_counts)
            ]
        )

    def get_command_channel_name(self, electrode: _Electrode) -> str:
        """The analog output that drove the electrode: the recorded or given one, else the only one the run plays."""
        if electrode.command_channel_name is not None:
            return electrode.command_channel_name
        played_channel_names = []
        with h5py.File(self.file_path, "r") as file:
            library = file[self.stimulus_library_path]
            for episode_index in range(1, len(self.sweep_names) + 1):
                map_index = self._get_map_index(library=library, episode_index=episode_index)
                if map_index is None:
                    continue
                stimulus_map = library[f"Maps/element{map_index}"]
                for binding_index, channel_name in enumerate(_read_strings(stimulus_map["ChannelName"])):
                    stimulus_index = self._get_bound_stimulus_index(stimulus_map, binding_index)
                    if stimulus_index > 0 and channel_name not in played_channel_names:
                        played_channel_names.append(channel_name)
        if len(played_channel_names) != 1:
            raise ValueError(
                "The file records no electrodes, and the run plays stimuli on the outputs "
                f"{played_channel_names}, so pass the one that drove the electrode as 'command_channel_name'."
            )
        return played_channel_names[0]

    def get_command_unit(self, electrode: _Electrode) -> str:
        channel_name = self.get_command_channel_name(electrode)
        if channel_name not in self.output_channel_names:
            raise ValueError(
                f"The command channel '{channel_name}' is not an analog output. The outputs are "
                f"{self.output_channel_names}."
            )
        command_unit = self.output_channel_units[self.output_channel_names.index(channel_name)]
        if command_unit not in _COMMAND_UNITS[electrode.clamp_mode]:
            raise ValueError(
                f"The command channel '{channel_name}' is in '{command_unit}', which is not a unit of the quantity "
                f"commanded in {electrode.clamp_mode} mode."
            )
        return command_unit

    def check_command_can_be_rebuilt(self, electrode: _Electrode) -> None:
        """Raise if the run's command cannot be rebuilt from the stimulus library sweep by sweep."""
        if not self.is_stimulation_enabled:
            raise ValueError("Stimulation was disabled for this run, so no command was delivered.")
        if not (self.are_sweeps_finite and self.does_stimulation_use_acquisition_trigger):
            raise ValueError(
                "The stimulus can only be rebuilt for runs with finite sweeps whose stimulation uses the acquisition "
                "trigger, where every sweep is one stimulus episode."
            )
        self.get_command_unit(electrode)

    def calculate_command(self, electrode: _Electrode) -> tuple[list[np.ndarray], list[int]]:
        """The commands the stimulus library specified for the electrode's command channel.

        Returns each distinct sweep command once, in the command channel's unit at the stimulation rate and in the
        order first played, and the index of the command each sweep played. Episode ``i`` of the run is sweep ``i``
        of the file, whatever the sweep numbers in the file names: WaveSurfer counts episodes from 1 in every run.
        """
        self.check_command_can_be_rebuilt(electrode)
        # With finite sweeps on the acquisition trigger, WaveSurfer overrides every map's duration with the sweep's.
        sample_count = round(self.sweep_duration * self.stimulation_sampling_rate)
        sample_period = 1.0 / self.stimulation_sampling_rate
        times = sample_period / 2 + sample_period * np.arange(sample_count)

        channel_name = self.get_command_channel_name(electrode)
        commands = []
        command_indices = {}
        sweep_command_indices = []
        with h5py.File(self.file_path, "r") as file:
            library = file[self.stimulus_library_path]
            for episode_index in range(1, len(self.sweep_names) + 1):
                command = np.zeros(sample_count)
                map_index = self._get_map_index(library=library, episode_index=episode_index)
                if map_index is not None:
                    stimulus_map = library[f"Maps/element{map_index}"]
                    bound_channel_names = _read_strings(stimulus_map["ChannelName"])
                    if channel_name in bound_channel_names:
                        # WaveSurfer uses the first binding to a channel and ignores any later one.
                        binding_index = bound_channel_names.index(channel_name)
                        stimulus_index = self._get_bound_stimulus_index(stimulus_map, binding_index)
                        if stimulus_index > 0:
                            multiplier = float(np.asarray(stimulus_map["Multiplier"]).ravel()[binding_index])
                            stimulus = library[f"Stimuli/element{stimulus_index}"]
                            command = multiplier * _calculate_stimulus_signal(
                                stimulus=stimulus, times=times, episode_index=episode_index
                            )
                command_key = command.tobytes()
                if command_key not in command_indices:
                    command_indices[command_key] = len(commands)
                    commands.append(command)
                sweep_command_indices.append(command_indices[command_key])
        return commands, sweep_command_indices

    @staticmethod
    def _get_bound_stimulus_index(stimulus_map: h5py.Group, binding_index: int) -> int:
        """The library index of the stimulus in a map's binding, 0 for an empty binding."""
        return int(_read_number(stimulus_map[f"IndexOfEachStimulusInLibrary/element{binding_index + 1}"]))

    def _get_map_index(self, library: h5py.Group, episode_index: int) -> int | None:
        """The library index of the map played in an episode, following ``getCurrentStimulusMapIndex``."""
        class_name = _read_string(library["SelectedOutputableClassName"])
        if class_name == "":
            return None
        selected_index = int(_read_number(library["SelectedOutputableIndex"]))
        if class_name == "ws.StimulusMap":
            if episode_index > 1 and not self.does_repeat_sequence:
                return None
            return selected_index
        sequence = library[f"Sequences/element{selected_index}"]
        map_count = int(_read_number(sequence["NBindings"]))
        if episode_index <= map_count:
            binding_index = episode_index
        elif self.does_repeat_sequence and map_count > 0:
            binding_index = (episode_index - 1) % map_count + 1
        else:
            return None
        return int(_read_number(sequence[f"IndexOfEachMapInLibrary/element{binding_index}"]))

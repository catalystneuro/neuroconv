"""Interface for intracellular electrophysiology recorded with WaveSurfer."""

from typing import Literal

import numpy as np
from pydantic import FilePath, validate_call

from ._wavesurfer_reader import WaveSurferFile
from ..baseicephysinterface import BaseIcephysInterface
from ....tools.icephys import _IcephysSeriesData, _IcephysStimulusTemplateData
from ....utils import DeepDict, get_conversion_from_unit, to_camel_case


class WaveSurferIntracellularInterface(BaseIcephysInterface):
    """
    Interface for intracellular electrophysiology recorded with WaveSurfer (.h5), from version 0.9.

    One interface instance corresponds to one electrode in one WaveSurfer file, which holds one run of one protocol.
    Files written by WaveSurfer up to 0.947 record each electrode's clamp mode and its response and command
    channels, and the interface reads them from the header. Later files do not, so the clamp mode is passed, and the
    response and command channels too when the file has several to choose from.

    The response is written as a single continuous ``PatchClampSeries`` of raw int16 counts, with each sweep recorded
    through the NWB ``IntracellularRecordings`` table by ``(start_index, count)`` ranges. The conversion uses the
    constant and linear terms of the acquisition card's calibration, and a file whose quadratic and cubic terms change
    values by more than one count raises. For an electrode of type ``Manual``, WaveSurfer records the clamp mode the
    user set, not one read from the amplifier.
    """

    display_name = "WaveSurfer Intracellular"
    keywords = ("intracellular electrophysiology", "patch clamp", "icephys", "wavesurfer")
    associated_suffixes = (".h5",)
    info = "Interface for intracellular electrophysiology recorded with WaveSurfer (Janelia)."

    @validate_call
    def __init__(
        self,
        file_path: FilePath,
        *,
        response_channel_name: str | None = None,
        clamp_mode: Literal["voltage_clamp", "current_clamp", "izero"] | None = None,
        command_channel_name: str | None = None,
        stimulus_channel_name: str | None = None,
        reconstruct_stimulus: bool = False,
        repetition: str | None = None,
        condition: str | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """
        Parameters
        ----------
        file_path : FilePath
            Path to the WaveSurfer .h5 file.
        response_channel_name : str, optional
            The active analog input that holds the electrode's response, one of ``get_channel_names``. Defaults to
            the monitor channel of the file's electrode, or to the only active input of a file that records no
            electrodes. Required when the file has several electrodes, or records none and has several active inputs.
        clamp_mode : {"voltage_clamp", "current_clamp", "izero"}, optional
            The clamp mode of the electrode. Defaults to the mode the file records for the electrode. Required for a
            file that records no electrodes (WaveSurfer 0.95 and later).
        command_channel_name : str, optional
            The analog output that drove the electrode, whose stimulus the ``reconstruct_stimulus`` option rebuilds.
            Defaults to the command channel the file records for the electrode, or to the only output the run plays
            stimuli on. Required with ``reconstruct_stimulus`` when the file records no electrodes and the run plays
            stimuli on several outputs.
        stimulus_channel_name : str, optional
            An active analog input that recorded the command delivered to the electrode (the amplifier's command
            monitor, or the DAQ output wired back to an input). Written as the stimulus.
        reconstruct_stimulus : bool, default: False
            Rebuild the command the stimulus library specified for the electrode's command channel and write it as
            the stimulus template. Supported for the SquarePulse, SquarePulseTrain, TwoSquarePulses,
            SquarePulseLadder, Ramp, Sine and Chirp stimulus types, in runs with finite sweeps whose stimulation uses
            the acquisition trigger.
        repetition : str, optional
            Label grouping this run's sequential recording with others into a ``Repetitions`` entry. Used only when
            combining interfaces in a converter; if set on any interface it must be set on all of them.
        condition : str, optional
            Label grouping this run's repetition with others into an ``ExperimentalConditions`` entry. Used only
            when combining interfaces in a converter; if set on any interface it must be set on all of them.
        metadata_key : str, optional
            Identity of this interface's response ``PatchClampSeries`` in the metadata dict. Defaults to the file
            stem plus the response channel name.
        verbose : bool, default: False
        """
        super().__init__(verbose=verbose)
        self._file_path = file_path
        self.source_data = dict(
            file_path=file_path,
            response_channel_name=response_channel_name,
            clamp_mode=clamp_mode,
            command_channel_name=command_channel_name,
            stimulus_channel_name=stimulus_channel_name,
            reconstruct_stimulus=reconstruct_stimulus,
            repetition=repetition,
            condition=condition,
            metadata_key=metadata_key,
            verbose=verbose,
        )
        self._file = WaveSurferFile(file_path=file_path)
        self._electrode = self._file.select_electrode(
            response_channel_name=response_channel_name,
            command_channel_name=command_channel_name,
            clamp_mode=clamp_mode,
        )
        self._mode = self._electrode.clamp_mode
        self._response_channel_index = self._file.get_input_channel_index(self._electrode.response_channel_name)
        if self._mode == "izero" and (stimulus_channel_name is not None or reconstruct_stimulus):
            raise ValueError(
                "The electrode is in I=0 mode, which has no stimulus; remove 'stimulus_channel_name' and "
                "'reconstruct_stimulus'."
            )
        self._stimulus_channel_index = None
        if stimulus_channel_name is not None:
            self._stimulus_channel_index = self._file.get_stimulus_channel_index(
                channel_name=stimulus_channel_name, clamp_mode=self._mode
            )
        self._reconstruct_stimulus = reconstruct_stimulus
        if reconstruct_stimulus:
            self._file.check_command_can_be_rebuilt(self._electrode)
        self._repetition = repetition
        self._condition = condition
        self._metadata_key = metadata_key

        # The run identity is the file stem; a converter combining several files overrides it with a unique label.
        self._run_identity = self._file.file_path.stem
        self._recording_start_datetime = self._file.run_start_time
        self._alignment_key = self._series_metadata_key
        self.temporal_alignment._add_time_bearing_object(
            key=self._alignment_key,
            get_native_times=self._get_native_times,
            default_start_time=self._file.sweep_start_times[0],
            get_number_of_samples=lambda: sum(self._file.sweep_sample_counts),
        )
        # The recorded stimulus has the response's samples, and a key of its own like every paired stimulus.
        if self._stimulus_channel_index is not None:
            self._stimulus_alignment_key = f"{self._alignment_key}_stimulus"
            self.temporal_alignment._add_time_bearing_object(
                key=self._stimulus_alignment_key,
                get_native_times=self._get_native_times,
                default_start_time=self._file.sweep_start_times[0],
                get_number_of_samples=lambda: sum(self._file.sweep_sample_counts),
            )

    @classmethod
    def get_channel_names(cls, file_path: FilePath) -> list[str]:
        """
        Names of the active analog inputs in a WaveSurfer file: the options for ``response_channel_name`` and
        ``stimulus_channel_name``. Call this before constructing the interface to see what is available.

        Parameters
        ----------
        file_path : FilePath
            Path to the WaveSurfer .h5 file.

        Returns
        -------
        list of str
            The active analog input names, in the order of the rows of each sweep's ``analogScans``.
        """
        return WaveSurferFile(file_path=file_path).input_channel_names

    @classmethod
    def get_clamp_mode(cls, file_path: FilePath, response_channel_name: str | None = None) -> str:
        """
        The clamp mode a WaveSurfer file records for an electrode, which decides whether a stimulus can be requested.

        Parameters
        ----------
        file_path : FilePath
            Path to the WaveSurfer .h5 file. Files written by WaveSurfer 0.95 and later record no electrodes, and
            raise.
        response_channel_name : str, optional
            The monitor channel of the electrode, required when the file has more than one.

        Returns
        -------
        str
            ``"voltage_clamp"``, ``"current_clamp"`` or ``"izero"``.
        """
        file = WaveSurferFile(file_path=file_path)
        if not file.electrodes:
            raise ValueError(f"'{file_path}' records no electrodes, so it does not record a clamp mode.")
        return file.select_electrode(
            response_channel_name=response_channel_name, command_channel_name=None, clamp_mode=None
        ).clamp_mode

    @property
    def _device_metadata_key(self) -> str | None:
        # Keyed by the amplifier type, which runs share. A Manual electrode, or a file that records no electrodes,
        # names no amplifier.
        amplifier_type = self._electrode.amplifier_type
        if amplifier_type is None:
            return None
        return amplifier_type.lower().replace(" ", "_")

    @property
    def _run_electrode_label(self) -> str:
        return f"{self._run_identity}_{self._electrode.response_channel_name.replace(' ', '_')}"

    @property
    def _series_metadata_key(self) -> str:
        return self._metadata_key or self._run_electrode_label

    @property
    def _stimulus_template_metadata_key(self) -> str:
        # Keyed per run, like the response.
        return self._series_metadata_key

    def get_metadata(self) -> DeepDict:
        metadata = super().get_metadata()
        metadata["NWBFile"]["session_start_time"] = self._recording_start_datetime
        metadata["Icephys"] = {}

        device_metadata_key = self._device_metadata_key
        series_metadata_key = self._series_metadata_key
        name_suffix = to_camel_case(self._run_electrode_label)

        # The file records no electrode identity, so the electrode is the writer's placeholder. Where the electrode
        # names an amplifier, the electrode entry states only the link to it, keyed by the amplifier so every run
        # recorded on it meets at one entry. Otherwise the series names no electrode.
        series_metadata = {}
        if device_metadata_key is not None:
            amplifier_type = self._electrode.amplifier_type
            metadata["Devices"] = {
                device_metadata_key: {
                    "name": amplifier_type.replace(" ", ""),
                    "description": f"{amplifier_type} amplifier, as set for the electrode in WaveSurfer.",
                }
            }
            metadata["Icephys"]["IntracellularElectrodes"] = {
                device_metadata_key: {"device_metadata_key": device_metadata_key}
            }
            series_metadata["electrode_metadata_key"] = device_metadata_key

        response_type_name = {
            "voltage_clamp": "VoltageClampSeries",
            "current_clamp": "CurrentClampSeries",
            "izero": "IZeroClampSeries",
        }[self._mode]
        metadata["Icephys"]["PatchClampSeries"] = {
            series_metadata_key: {
                "name": f"{response_type_name}{name_suffix}",
                "description": f"Intracellular response ({self._mode}) on '{self._electrode.response_channel_name}'.",
                **series_metadata,
            }
        }
        stimulus_type_name = {
            "voltage_clamp": "VoltageClampStimulusSeries",
            "current_clamp": "CurrentClampStimulusSeries",
            "izero": None,
        }[self._mode]
        if self._stimulus_channel_index is not None:
            channel_name = self._file.input_channel_names[self._stimulus_channel_index]
            metadata["Icephys"]["PatchClampStimulusSeries"] = {
                series_metadata_key: {
                    "name": f"{stimulus_type_name}{name_suffix}",
                    "description": f"Command delivered to the electrode, recorded on '{channel_name}'.",
                }
            }
        if self._reconstruct_stimulus:
            metadata["Icephys"]["PatchClampStimulusTemplateSeries"] = {
                self._stimulus_template_metadata_key: {
                    "name": f"{stimulus_type_name}Template{name_suffix}",
                    "description": (
                        "Command the WaveSurfer stimulus library specified for "
                        f"'{self._file.get_command_channel_name(self._electrode)}'."
                    ),
                }
            }
        return metadata

    def _get_native_times(self) -> np.ndarray:
        return self._file.get_times(
            sample_counts=self._file.sweep_sample_counts, sampling_rate=self._file.sampling_rate
        )

    def _read_input_series_data(self, channel_index: int) -> _IcephysSeriesData:
        conversion, offset, unit = self._file.get_input_channel_conversion(channel_index)
        unit_conversion = get_conversion_from_unit(unit)
        return _IcephysSeriesData(
            data=self._file.read_input_channel(channel_index),
            timestamps=self._get_native_times(),
            conversion=conversion * unit_conversion,
            offset=offset * unit_conversion,
        )

    def _get_icephys_series_data(self):
        """Map the WaveSurfer response and optional recorded stimulus into the base writer representation."""
        response_data = self._read_input_series_data(self._response_channel_index)
        stimulus_data = None
        if self._stimulus_channel_index is not None:
            stimulus_data = self._read_input_series_data(self._stimulus_channel_index)
        sweep_sample_ranges = self._file.get_sweep_sample_ranges(self._file.sweep_sample_counts)
        return response_data, stimulus_data, sweep_sample_ranges

    def _get_icephys_stimulus_template_data(self) -> _IcephysStimulusTemplateData | None:
        """The distinct commands rebuilt from the stimulus library, at the stimulation rate."""
        if not self._reconstruct_stimulus:
            return None
        waveforms, sweep_waveform_indices = self._file.calculate_command(self._electrode)
        return _IcephysStimulusTemplateData(
            waveforms=[waveform.astype("float32") for waveform in waveforms],
            sweep_waveform_indices=sweep_waveform_indices,
            rate=self._file.stimulation_sampling_rate,
            conversion=get_conversion_from_unit(self._file.get_command_unit(self._electrode)),
        )

    def _get_stimulus_type(self) -> str | None:
        return self._file.protocol_name

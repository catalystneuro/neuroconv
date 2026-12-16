"""Interface for the analog channels of the SpikeGLX NIDQ board."""

import warnings
from datetime import datetime
from functools import partial

import numpy as np
from pydantic import DirectoryPath, validate_call
from pynwb import NWBFile

from .spikeglxnidqeventsinterface import _DEVICE_METADATA_KEY
from ...._temporal_alignment import _TemporalAlignment
from ....basedatainterface import BaseDataInterface
from ....tools.nwb_helpers._metadata_and_file_helpers import _add_device_to_nwbfile
from ....utils import DeepDict, to_camel_case


class SpikeGLXNIDQAnalogInterface(BaseDataInterface):
    """Data interface for converting the analog channels of the SpikeGLX NIDQ board.

    The NIDQ stream holds the analog channels (``XA`` and ``MA``) and the digital lines of the National
    Instruments board. This interface writes the analog channels as ``TimeSeries`` objects in ``acquisition``,
    all of them in one series by default or one series per group of ``analog_channel_groups``.

    The events of the board, detected on its digital lines or on its analog channels, are written by
    :py:class:`~neuroconv.datainterfaces.ecephys.spikeglx.spikeglxnidqeventsinterface.SpikeGLXNIDQEventsInterface`.
    """

    display_name = "SpikeGLX NIDQ Analog"
    keywords = ("analog", "Neuropixels", "nidq", "NIDQ", "SpikeGLX")
    associated_suffixes = (".nidq", ".meta", ".bin")
    info = "Interface for the analog channels of the SpikeGLX NIDQ board."

    @validate_call
    def __init__(
        self,
        folder_path: DirectoryPath,
        *,
        analog_channel_groups: dict[str, dict] | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """Initialize the SpikeGLXNIDQAnalogInterface.

        Parameters
        ----------
        folder_path : DirectoryPath
            Path to the folder containing the ``.nidq.bin`` file.
        analog_channel_groups : dict[str, dict], optional
            Groups of analog channels, keyed by the group. Each group is written as its own ``TimeSeries``, with
            the channels of its ``channels`` list as columns in the order listed. A channel in no group is not
            written. Channels are named as the board names them (``"XA0"``), which is what ``get_channel_names``
            returns.

            Example::

                {
                    "audio": {"channels": ["XA0"]},
                    "accelerometer": {"channels": ["XA3", "XA4", "XA5"]},
                }

            If None (default), all the analog channels are written as one ``TimeSeries``, in the group ``analog``.
        metadata_key : str, optional
            The key under ``metadata["TimeSeries"]`` that holds the entries of this interface, one per group. It
            addresses the entries. The names of the written objects are their ``name`` fields.
            Defaults to ``"spikeglx_nidq"``.
        verbose : bool, default: False
            Whether to print status messages.
        """
        from spikeinterface.extractors.extractor_classes import (
            SpikeGLXRecordingExtractor,
        )

        self.metadata_key = metadata_key or "spikeglx_nidq"
        self.recording_extractor = SpikeGLXRecordingExtractor(
            folder_path=folder_path,
            stream_id="nidq",
            all_annotations=True,
        )
        self._meta = self.recording_extractor.neo_reader.signals_info_dict[(0, "nidq")]["meta"]

        # The reader prefixes the stream to the name of the board (``nidq#XA0``). A channel is named here as the
        # board names it and the id of the reader is what selects it.
        channel_id_by_name = {
            str(channel_id).split("#")[-1]: channel_id for channel_id in self.recording_extractor.get_channel_ids()
        }
        self._analog_channel_id_by_name = {
            name: channel_id for name, channel_id in channel_id_by_name.items() if name.startswith(("XA", "MA"))
        }
        if not self._analog_channel_id_by_name:
            raise ValueError(
                f"The NIDQ stream in '{folder_path}' has no analog channels (XA or MA). Its channels are "
                f"{list(channel_id_by_name)}."
            )

        # SpikeGLX groups the channels of the board in four categories (MN, MA, XA, XD). MN is multiplexed neural data,
        # and it is not converted as no recording with one was available.
        multiplexed_neural_channel_names = [name for name in channel_id_by_name if name.startswith("MN")]
        if multiplexed_neural_channel_names:
            warnings.warn(
                f"The following NIDQ channels are not converted and will be absent from the NWB file: "
                f"{multiplexed_neural_channel_names}. Multiplexed neural channels (MN) are unsupported only "
                "because no recording containing one was available. If you have such a file, please open an issue "
                "at https://github.com/catalystneuro/neuroconv/issues and support can be added.",
                UserWarning,
                stacklevel=4,
            )

        # The group that the interface generates is told apart from a group stated with the same key
        self._default_analog_channel_groups = analog_channel_groups is None
        self._analog_channel_groups = analog_channel_groups
        if self._default_analog_channel_groups:
            self._analog_channel_groups = {"analog": {"channels": list(self._analog_channel_id_by_name)}}

        for group_key, group in self._analog_channel_groups.items():
            if "channels" not in group:
                raise ValueError(f"Analog group '{group_key}' is missing the required 'channels' field.")
            unknown_channel_names = [name for name in group["channels"] if name not in self._analog_channel_id_by_name]
            if unknown_channel_names:
                raise ValueError(
                    f"Analog group '{group_key}' names channels that the board did not record as analog: "
                    f"{unknown_channel_names}. Available analog channels: {list(self._analog_channel_id_by_name)}."
                )

        # One time-bearing object per written series, keyed ``{metadata_key}_{group_key}_{segment_index}``
        self._alignment = _TemporalAlignment()
        for group_key in self._analog_channel_groups:
            for segment_index in range(self.recording_extractor.get_num_segments()):
                self._alignment._add_time_bearing_object(
                    key=f"{self.metadata_key}_{group_key}_{segment_index}",
                    get_native_times=partial(self._get_segment_native_times, segment_index=segment_index),
                    default_start_time=partial(self._get_segment_native_start_time, segment_index=segment_index),
                    get_number_of_samples=partial(self._get_segment_number_of_samples, segment_index=segment_index),
                )

        super().__init__(
            folder_path=folder_path,
            analog_channel_groups=analog_channel_groups,
            verbose=verbose,
        )

    @property
    def temporal_alignment(self) -> _TemporalAlignment:
        return self._alignment

    def _get_segment_native_times(self, segment_index: int) -> np.ndarray:
        return self.recording_extractor.get_times(segment_index=segment_index)

    def _get_segment_native_start_time(self, segment_index: int) -> float:
        return self.recording_extractor.get_start_time(segment_index=segment_index)

    def _get_segment_number_of_samples(self, segment_index: int) -> int:
        return self.recording_extractor.get_num_samples(segment_index=segment_index)

    def get_channel_names(self) -> list[str]:
        """The analog channels of the board by their own names (``XA0``), in the order of the file."""
        return list(self._analog_channel_id_by_name)

    def get_metadata(self) -> DeepDict:
        """Seed one ``TimeSeries`` entry per group, the board as a device and the session start time."""
        metadata = super().get_metadata()
        session_start_time = self._meta.get("fileCreateTime")
        # SpikeGLX writes zeros in place of a date that was removed, as is done to anonymize human recordings.
        if session_start_time and not session_start_time.startswith("0000-00-00"):
            metadata["NWBFile"]["session_start_time"] = datetime.fromisoformat(session_start_time)

        metadata["Devices"][_DEVICE_METADATA_KEY] = dict(
            name="NidqBoard",
            description="A NIDQ board used in conjunction with SpikeGLX.",
        )

        for group_key, group in self._analog_channel_groups.items():
            channel_names = list(group["channels"])
            if self._default_analog_channel_groups:
                name = "TimeSeriesNidqAnalog"
                description = f"Analog data from the NIDQ board. Channels are {channel_names} in that order."
            else:
                name = to_camel_case(group_key)
                description = (
                    f"Analog data from the NIDQ board, group '{group_key}'. "
                    f"Channels are {channel_names} in that order."
                )
            metadata["TimeSeries"][self.metadata_key][group_key] = dict(name=name, description=description)

        return metadata

    def add_to_nwbfile(
        self,
        nwbfile: NWBFile,
        metadata: dict | None = None,
        *,
        stub_test: bool = False,
        iterator_type: str | None = "v2",
        iterator_options: dict | None = None,
        always_write_timestamps: bool = False,
    ):
        """Add the board as a device and each group of analog channels as a ``TimeSeries`` in ``acquisition``.

        Parameters
        ----------
        nwbfile : NWBFile
            The NWB file to which the analog channels will be added.
        metadata : dict, optional
            Metadata dictionary. If None, uses the default metadata. A group without an entry in
            ``metadata["TimeSeries"][metadata_key]`` is not written.
        stub_test : bool, default: False
            If True, only writes a small amount of data for testing.
        iterator_type : str, optional, default: "v2"
            Type of iterator to use for data streaming.
        iterator_options : dict, optional
            Additional options for the iterator.
        always_write_timestamps : bool, default: False
            If True, always writes timestamps instead of a starting time and a rate.
        """
        from ....tools.spikeinterface import _stub_recording
        from ....tools.spikeinterface.spikeinterface import (
            _add_recording_as_time_series_to_nwbfile,
        )

        metadata = metadata or self.get_metadata()
        time_series_metadata = metadata.get("TimeSeries", {}).get(self.metadata_key, {})

        # `SpikeGLXNIDQInterface` gave the key `nidq_analog` to the group with all the analog channels. Metadata
        # written for it has no entry for the group `analog`, and that would write no series without a message.
        if self._default_analog_channel_groups and "nidq_analog" in time_series_metadata:
            raise ValueError(
                f"metadata['TimeSeries']['{self.metadata_key}'] has the entry 'nidq_analog', the key that "
                "SpikeGLXNIDQInterface gave to the group with all the analog channels. "
                f"SpikeGLXNIDQAnalogInterface names that group 'analog', so move the entry to "
                f"metadata['TimeSeries']['{self.metadata_key}']['analog']."
            )

        if _DEVICE_METADATA_KEY in metadata.get("Devices", {}):
            _add_device_to_nwbfile(nwbfile=nwbfile, metadata=metadata, metadata_key=_DEVICE_METADATA_KEY)

        recording = self.recording_extractor
        if stub_test:
            recording = _stub_recording(recording=self.recording_extractor)

        for group_key, group in self._analog_channel_groups.items():
            if group_key not in time_series_metadata:
                continue

            channel_ids = [self._analog_channel_id_by_name[name] for name in group["channels"]]
            group_recording = recording.select_channels(channel_ids=channel_ids)

            # The aligned times are handed to the writer, never set on the recording. Timestamps when the times were
            # replaced or the segment has a time vector, otherwise the aligned start, so a shifted regular segment is
            # written as a start and a rate without building its times
            segment_timestamps, segment_starting_times = [], []
            for segment_index in range(recording.get_num_segments()):
                segment = self.temporal_alignment[f"{self.metadata_key}_{group_key}_{segment_index}"]
                if segment._times is not None or self.recording_extractor.has_time_vector(segment_index=segment_index):
                    number_of_samples = recording.get_num_samples(segment_index=segment_index)
                    segment_timestamps.append(segment.get_times()[:number_of_samples])
                    segment_starting_times.append(None)
                else:
                    segment_timestamps.append(None)
                    segment_starting_times.append(segment._get_start_time())

            _add_recording_as_time_series_to_nwbfile(
                recording=group_recording,
                nwbfile=nwbfile,
                metadata={"TimeSeries": {group_key: time_series_metadata[group_key]}},
                segment_timestamps=segment_timestamps,
                segment_starting_times=segment_starting_times,
                iterator_type=iterator_type,
                iterator_options=iterator_options,
                always_write_timestamps=always_write_timestamps,
                metadata_key=group_key,
                parent_container="acquisition",
            )

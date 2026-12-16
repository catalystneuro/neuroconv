import warnings
from pathlib import Path

from pydantic import DirectoryPath, validate_call

from .spikeglxdatainterface import SpikeGLXRecordingInterface
from .spikeglxnidqanaloginterface import SpikeGLXNIDQAnalogInterface
from .spikeglxnidqeventsinterface import SpikeGLXNIDQEventsInterface
from .spikeglxsyncchannelinterface import SpikeGLXSyncChannelInterface
from .spikeglxsynceventsinterface import SpikeGLXSyncEventsInterface
from ....nwbconverter import ConverterPipe
from ....utils import get_json_schema_from_method_signature


class SpikeGLXConverterPipe(ConverterPipe):
    """
    The simplest, easiest to use class for converting all SpikeGLX data in a folder.

    Primary conversion class for handling multiple SpikeGLX data streams.
    """

    display_name = "SpikeGLX Converter"
    keywords = (
        SpikeGLXRecordingInterface.keywords
        + SpikeGLXNIDQAnalogInterface.keywords
        + SpikeGLXNIDQEventsInterface.keywords
        + SpikeGLXSyncChannelInterface.keywords
    )
    associated_suffixes = (
        SpikeGLXRecordingInterface.associated_suffixes
        + SpikeGLXNIDQAnalogInterface.associated_suffixes
        + SpikeGLXSyncChannelInterface.associated_suffixes
    )
    info = "Converter for multi-stream SpikeGLX recording data."

    @classmethod
    def get_source_schema(cls) -> dict:
        """
        Get the schema for the source arguments.

        Returns
        -------
        dict
            The schema dictionary containing input parameters and descriptions
            for initializing the SpikeGLX converter.
        """
        source_schema = get_json_schema_from_method_signature(method=cls.__init__, exclude=["streams"])
        source_schema["properties"]["folder_path"]["description"] = "Path to the folder containing SpikeGLX streams."
        return source_schema

    @classmethod
    def get_streams(cls, folder_path: DirectoryPath) -> list[str]:
        """
        Get the stream IDs available in the folder.

        Parameters
        ----------
        folder_path : DirectoryPath
            Path to the folder containing SpikeGLX streams.

        Returns
        -------
        list of str
            The IDs of all available streams in the folder.
        """
        from spikeinterface.extractors.extractor_classes import (
            SpikeGLXRecordingExtractor,
        )

        # The first entry is the stream ids the second is the stream names
        return SpikeGLXRecordingExtractor.get_streams(folder_path=folder_path)[0]

    @validate_call
    def __init__(
        self,
        folder_path: DirectoryPath,
        streams: list[str] | None = None,
        verbose: bool = False,
    ):
        """
        Read all data from multiple streams stored in the SpikeGLX format.

        This can include...
            (a) single-probe but multi-band such as AP+LF streams
            (b) multi-probe with multi-band
            (c) with or without the NIDQ board, its analog channels as a ``TimeSeries`` and the changes of its
                digital lines as events
            (d) the sync line of each Neuropixel probe as events (one stream per probe, preferring AP over LF)

        Parameters
        ----------
        folder_path : DirectoryPath
            Path to folder containing the NIDQ stream and subfolders containing each IMEC stream.
        streams : list of strings, optional
            A specific list of streams you wish to load.
            To see which streams are available, run `SpikeGLXConverter.get_streams(folder_path="path/to/spikeglx")`.
            By default, all available streams are loaded, including the sync streams (one per probe). A sync
            stream is written twice: the changes of its sync line as events, under the key of the stream followed
            by ``_events`` (for example ``"imec0.ap-SYNC_events"``), and its SY word as a ``TimeSeries``, under
            the key of the stream. The ``TimeSeries`` is deprecated and will no longer be written in v0.13.0.
            To exclude both, explicitly pass a list of streams without the '-SYNC' streams. The ``"nidq"`` stream
            is also written by two interfaces: its analog channels under the key ``"nidq"`` and the events of its
            digital lines under the key ``"nidq_events"``.
        verbose : bool, default: False
            Whether to output verbose text.
        """
        folder_path = Path(folder_path)

        streams_ids = streams or self.get_streams(folder_path=folder_path)

        # Store stream IDs as private attribute for external access
        self._stream_ids = streams_ids

        data_interfaces = dict()

        nidq_streams = [stream_id for stream_id in streams_ids if stream_id == "nidq"]
        sync_streams = [stream_id for stream_id in streams_ids if "SYNC" in stream_id]
        stream_is_neural = lambda stream_id: stream_id not in nidq_streams and stream_id not in sync_streams
        neural_streams = [stream_id for stream_id in streams_ids if stream_is_neural(stream_id)]

        # Add neural stream interfaces
        for stream_id in neural_streams:
            data_interfaces[stream_id] = SpikeGLXRecordingInterface(folder_path=folder_path, stream_id=stream_id)

        # Add the interfaces of the NIDQ board, one for its analog channels and one for the events of its digital
        # lines. Each one is left out when the board did not record its kind of signal.
        for stream_id in nidq_streams:
            board_signal_names = SpikeGLXNIDQEventsInterface.get_available_event_sources(folder_path=folder_path)
            if any(name.startswith(("XA", "MA")) for name in board_signal_names):
                data_interfaces[stream_id] = SpikeGLXNIDQAnalogInterface(folder_path=folder_path)
            if any(name.startswith("XD") for name in board_signal_names):
                data_interfaces[f"{stream_id}_events"] = SpikeGLXNIDQEventsInterface(folder_path=folder_path)

        # Add sync channel interfaces (one per probe, preferring AP over LF)
        # Group sync streams by probe device (e.g., "imec0", "imec1")
        probe_sync_map = {}
        for stream_id in sync_streams:
            if "imec" in stream_id:
                # Extract probe device: "imec0.ap-SYNC" -> "imec0"
                probe_device = stream_id.replace("-SYNC", "").split(".")[0]
                if probe_device not in probe_sync_map:
                    probe_sync_map[probe_device] = []
                probe_sync_map[probe_device].append(stream_id)

        # For each probe, select one sync stream (prefer AP over LF via alphabetical sort)
        for probe_device, sync_stream_list in probe_sync_map.items():
            sync_stream_list.sort()  # "ap" < "lf" alphabetically, so AP comes first
            selected_sync_stream = sync_stream_list[0]

            # One sync interface per probe, so the key disambiguates by probe rather than by band: the
            # band is an arbitrary pick (AP preferred above) and naming it would suggest a choice the
            # user made. ``probe_device`` is already a snake_case-safe token (e.g. "imec0").
            with warnings.catch_warnings():
                # The deprecation of the class is announced once for the converter, below.
                warnings.simplefilter("ignore", FutureWarning)
                data_interfaces[selected_sync_stream] = SpikeGLXSyncChannelInterface(
                    folder_path=folder_path,
                    stream_id=selected_sync_stream,
                    metadata_key=f"spikeglx_sync_{probe_device}",
                )
            data_interfaces[f"{selected_sync_stream}_events"] = SpikeGLXSyncEventsInterface(
                folder_path=folder_path,
                stream_id=selected_sync_stream,
            )

        if probe_sync_map:
            warnings.warn(
                "SpikeGLXConverterPipe writes the SY word of each probe as a TimeSeries (for example "
                "'TimeSeriesImec0Sync'), and will no longer write it in v0.13.0. The changes of the sync line are "
                "now written as events (for example 'Imec0Sync'). To leave the TimeSeries out now, pass 'streams' "
                "without the '-SYNC' streams and add a SpikeGLXSyncEventsInterface for each probe.",
                FutureWarning,
                stacklevel=4,
            )

        super().__init__(data_interfaces=data_interfaces, verbose=verbose)

"""Converter that combines several :class:`AxonIntracellularInterface` instances (for example dual patch)."""

from pynwb import NWBFile

from .axonintracellularinterface import AxonIntracellularInterface
from ....nwbconverter import ConverterPipe
from ....tools.icephys import (
    _add_sweep_time_intervals_to_nwbfile,
    _build_icephys_hierarchical_tables,
    _disambiguate_run_labels,
    _validate_grouping_levels,
)


class AxonIntracellularConverter(ConverterPipe):
    """
    Combine one or more :class:`AxonIntracellularInterface` instances into a single NWB icephys table.

    Each interface writes its own electrode's continuous ``PatchClampSeries`` and one intracellular-recordings
    row per sweep, tagging each row with the run-level grouping columns (``protocol_run``, ``stimulus_type``, and the
    optional ``repetition`` / ``condition``). This converter aligns the files on one timeline, then hands off to
    :func:`~neuroconv.tools.icephys._build_icephys_hierarchical_tables`, which reads those columns back and
    builds the ``SimultaneousRecordings`` / ``SequentialRecordings`` / ``Repetitions`` / ``ExperimentalConditions``
    tables, and to :func:`~neuroconv.tools.icephys._add_sweep_time_intervals_to_nwbfile`, which writes the sweep
    start and stop times as a ``TimeIntervals`` table. Both are deliberately format-agnostic so other icephys
    interfaces can reuse them.

    Interfaces from several files are placed on one timeline by their header start times (``rec_datetime``), the
    earliest file being the session origin. That requires real start times (ABF version 2); combining version-1
    files (placeholder time only) is not yet supported.
    """

    display_name = "Axon Intracellular Converter"
    keywords = AxonIntracellularInterface.keywords
    associated_suffixes = AxonIntracellularInterface.associated_suffixes
    info = "Combines several AxonIntracellularInterface instances (dual patch, multi-file) into one icephys hierarchy."

    def __init__(
        self,
        data_interfaces: list[AxonIntracellularInterface] | dict[str, AxonIntracellularInterface],
        verbose: bool = False,
    ):
        super().__init__(data_interfaces=data_interfaces, verbose=verbose)
        # Include each interface's current start in its target to preserve adjustments made before construction.
        interfaces = list(self.data_interface_objects.values())
        if interfaces:
            _, starting_times = self._compute_alignment(interfaces)
            for interface, starting_time in starting_times.items():
                interface.temporal_alignment.move_earliest_observation_to(starting_time)

    def get_metadata(self) -> dict:
        interfaces = list(self.data_interface_objects.values())
        self._assign_run_identities(interfaces)  # before super(), which builds each interface's metadata
        metadata = super().get_metadata()
        if interfaces:
            session_start_datetime, _ = self._compute_alignment(interfaces)
            if session_start_datetime is not None:
                metadata["NWBFile"]["session_start_time"] = session_start_datetime
        return metadata

    def add_to_nwbfile(
        self,
        nwbfile: NWBFile,
        metadata: dict | None = None,
        conversion_options: dict | None = None,
    ) -> None:
        interfaces = list(self.data_interface_objects.values())
        self._assign_run_identities(interfaces)
        _validate_grouping_levels(
            repetitions=[interface._repetition for interface in interfaces],
            conditions=[interface._condition for interface in interfaces],
        )

        super().add_to_nwbfile(nwbfile=nwbfile, metadata=metadata, conversion_options=conversion_options)

        if interfaces:
            _build_icephys_hierarchical_tables(nwbfile)
            _add_sweep_time_intervals_to_nwbfile(nwbfile)

    @staticmethod
    def _assign_run_identities(interfaces: list[AxonIntracellularInterface]) -> None:
        """Give each distinct file a unique, human-readable run identity, the disambiguation a lone interface can't
        do because it can't see its siblings.

        Interfaces sharing a file path (dual patch) keep one identity; distinct files get the shortest path-suffix
        that's unique (the bare stem unless it collides across folders, which Clampex's per-folder ``0000.abf``
        naming makes common). This overrides the interface's stem default so ``protocol_run`` and the series keys
        are unique per file, no silent merge of two files into one protocol run, no duplicate-name clash.
        """
        paths = list(dict.fromkeys(interface._file_path for interface in interfaces))
        labels = _disambiguate_run_labels(paths)
        for interface in interfaces:
            interface._run_identity = labels[interface._file_path]

    @staticmethod
    def _compute_alignment(interfaces: list[AxonIntracellularInterface]):
        """
        Return ``(session_start_datetime, {interface: starting_time_seconds})`` including current alignment.

        A single file (one or more electrodes) already shares one clock, so its current starts are kept. Several files are
        placed by their ``rec_datetime``, the earliest being the origin; that needs real (ABF version 2) start
        times, so a multi-file set with any version-1 file raises rather than trusting a placeholder time.
        """
        file_paths = {str(interface._file_path) for interface in interfaces}
        if len(file_paths) == 1:
            return interfaces[0]._recording_start_datetime, {
                interface: interface.temporal_alignment[interface._alignment_key]._get_start_time()
                for interface in interfaces
            }

        # Aligning files by rec_datetime needs real header start times (ABF version 2); a version-1 file
        # carries only a placeholder time.
        all_real_start_times = all(
            interface._reader._axon_info.get("fFileVersionNumber", 0) >= 2
            and interface._recording_start_datetime is not None
            for interface in interfaces
        )
        if not all_real_start_times:
            raise NotImplementedError(
                "Combining multiple ABF files on one timeline requires real header start times (ABF version 2). "
                "At least one file is version 1, which stores only a placeholder time; pass explicit per-file "
                "offsets instead (not yet supported)."
            )

        start_datetimes = {interface: interface._recording_start_datetime for interface in interfaces}
        session_start_datetime = min(start_datetimes.values())
        starting_times = {
            interface: interface.temporal_alignment[interface._alignment_key]._get_start_time()
            + (start_datetime - session_start_datetime).total_seconds()
            for interface, start_datetime in start_datetimes.items()
        }
        return session_start_datetime, starting_times

import numpy as np
from pydantic import FilePath, validate_call

from ._ethovision_reader import _open_scoring_sheets, get_available_scorings, parse_start_time, select_scoring
from ..baseethograminterface import BaseEthogramInterface
from ...events.baseeventsinterface import BaseEventsInterface, _EventsData
from ....utils import DeepDict, to_snake_case


class EthoVisionManualScoringInterface(BaseEthogramInterface, BaseEventsInterface):
    """Interface for one subject's Manual Scoring in a Noldus EthoVision XT Excel export.

    EthoVision writes an arena's Manual Scoring to its own ``Manual Scoring-<arena>`` sheet, with or
    without the Track sheets beside it. The sheet holds the rows of every subject scored in that arena;
    ``arena_name`` and ``subject_name`` select one subject, and only that subject's rows are retained.
    Use :class:`~neuroconv.datainterfaces.behavior.ethovision.ethovisiontrackinterface.EthoVisionTrackInterface`
    for the Tracks.

    Times come from the ``Trial time`` column, which counts from the start of the run, so they match the
    ``Start time`` of the sheet's header written to ``session_start_time`` and the Track timestamps.

    The selected rows are mapped to NWB as follows:

    * Every row -> one ``ndx-ethogram`` ``EthogramEvents``, pairing ``state start`` and ``state stop`` into
      one row with a duration. A state bout that never closes keeps a ``NaN`` duration.
    * The scored behavior labels -> one ``ndx-ethogram`` ``Ethogram``.
    * The closed state bouts -> one ``EthogramBouts`` table, linked to the ``EthogramEvents``.

    Every subject and arena of one export writes into the same three objects, told apart by their ``subject``
    and ``arena`` columns. The ``Ethogram`` and ``EthogramBouts`` are written to the ``behavior`` processing
    module.
    """

    display_name = "EthoVision Manual Scoring"
    keywords = ("EthoVision", "Noldus", "behavior", "events", "ethogram")
    associated_suffixes = (".xlsx",)
    info = "Interface for Noldus EthoVision XT Manual Scoring exports."

    labeling_method = "manual"
    source_software = "Noldus EthoVision XT"
    # No bout_concurrency: the export does not record which behaviors the scheme made exclusive.
    _extend_bouts = True

    @staticmethod
    def get_available_scorings(file_path: FilePath) -> list[dict[str, str]]:
        """Return the complete selector arguments for every arena and subject with Manual Scoring rows.

        The arena comes from each Manual Scoring sheet's ``Arena name`` header field and the subjects from
        its ``Subject`` column, so a sheet without rows lists nothing. Text exports raise, as in ``__init__``.
        """
        return get_available_scorings(file_path=file_path)

    @classmethod
    def get_available_event_sources(cls, file_path: FilePath) -> list[str]:
        """List the workbook's Manual Scoring sheets, including sheets with no scoring rows."""
        with _open_scoring_sheets(file_path) as sheets:
            return list(sheets)

    @validate_call
    def __init__(
        self,
        file_path: FilePath,
        *,
        arena_name: str | None = None,
        subject_name: str | None = None,
        metadata_key: str | None = None,
        verbose: bool = False,
    ):
        """Initialize an interface for one subject's EthoVision Manual Scoring.

        Parameters
        ----------
        file_path : FilePath
            Path to an EthoVision ``.xlsx`` workbook holding a Manual Scoring sheet. Text Manual Scoring
            logs are not supported yet.
        arena_name : str, optional
            Arena to select. Inferred when the workbook scores only one arena.
        subject_name : str, optional
            Subject to select, matching the sheet's ``Subject`` column. Inferred when the selected arena
            scores only one subject.
        metadata_key : str, optional
            The key for this subject's events block. By default it is derived from the arena and subject
            so several interfaces can share an NWB file.
        verbose : bool, default: False
            Whether to print progress.
        """
        self._scoring_sheet, self._subject = select_scoring(
            file_path=file_path,
            arena_name=arena_name,
            subject_name=subject_name,
        )
        self._arena = self._scoring_sheet.arena
        self.metadata_key = metadata_key or f"ethovision_{to_snake_case(f'{self._arena}_{self._subject}')}"
        self._manual_scoring_metadata_key = "ethovision_manual_scoring"
        self._scoring_events = [event for event in self._scoring_sheet.events if event.subject == self._subject]
        super().__init__(
            file_path=file_path,
            arena_name=self._arena,
            subject_name=self._subject,
            metadata_key=self.metadata_key,
            verbose=verbose,
        )

    def get_metadata(self) -> DeepDict:
        metadata = super().get_metadata()
        start_time = self._scoring_sheet.header.get("Start time")
        if start_time:
            metadata["NWBFile"]["session_start_time"] = parse_start_time(start_time=start_time)

        metadata["Behavior"]["Ethograms"][self._manual_scoring_metadata_key] = {
            "name": "EthoVisionEthogram",
            "description": "Behavior catalogue inferred from EthoVision manual-scoring rows.",
        }
        metadata["Behavior"]["EthogramBouts"][self.metadata_key] = {
            "name": "EthoVisionEthogramBouts",
            "description": "Closed state bouts from EthoVision manual scoring.",
            "labeling_method": self.labeling_method,
            "ethogram_metadata_key": self._manual_scoring_metadata_key,
        }
        metadata["Events"]["EventTables"][self._manual_scoring_metadata_key] = {
            "type": "EthogramEvents",
            "table_name": "EthoVisionManualScoring",
            "description": "Manual-scoring events from an EthoVision export.",
            "ethogram_metadata_key": self._manual_scoring_metadata_key,
            "labeling_method": self.labeling_method,
            "source_software": self.source_software,
        }
        event_types = metadata["Events"][self.metadata_key]["event_types"]
        for source_id in self._get_events_data_dict():
            event_types[source_id] = {
                "event_name": source_id,
                "table_metadata_key": self._manual_scoring_metadata_key,
                "columns": {
                    "subject": {
                        "column_name": "subject",
                        "description": "The subject the event was scored on.",
                    },
                    "arena": {
                        "column_name": "arena",
                        "description": "The EthoVision arena in which the event was scored.",
                    },
                },
            }
        return metadata

    def _get_events_data_dict(self) -> dict[str, _EventsData]:
        if self._events_data_dict is not None:
            return self._events_data_dict

        events_by_behavior: dict[str, list] = {}
        for event in self._scoring_events:
            events_by_behavior.setdefault(event.behavior, []).append(event)

        events_data_dict = {}
        for behavior, events in events_by_behavior.items():
            is_point = [event.duration is None for event in events]
            if any(is_point) and not all(is_point):
                raise ValueError(f"EthoVision behavior '{behavior}' appears as both a point and state behavior.")
            events_data_dict[behavior] = _EventsData(
                event_type_source_id=behavior,
                timestamps=np.asarray([event.onset for event in events], dtype=float),
                durations=None if all(is_point) else np.asarray([event.duration for event in events], dtype=float),
                payload={
                    "subject": np.asarray([event.subject for event in events], dtype=object),
                    "arena": np.asarray([self._arena] * len(events), dtype=object),
                },
            )
        self._events_data_dict = events_data_dict
        return self._events_data_dict

    def _get_behaviors(self) -> list[dict]:
        return [
            dict(
                behavior=behavior,
                definition="",
                behavior_type="point" if events_data.durations is None else "state",
                category="",
            )
            for behavior, events_data in self._get_events_data_dict().items()
        ]

    def _get_ethogram_events(self) -> dict[str, _EventsData]:
        return self._get_aligned_events_data_dict()

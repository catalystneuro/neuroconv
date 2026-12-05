import numpy as np
from pynwb.file import NWBFile

from .baseethograminterface import BaseEthogramInterface
from ..events.baseeventsinterface import BaseEventsInterface

__all__ = ["BaseEthogramEventsInterface"]


class BaseEthogramEventsInterface(BaseEthogramInterface, BaseEventsInterface):
    """Base class for interfaces of a list of scored behaviors: point events and states, which may overlap and leave
    gaps, as a manual scorer writes them.

    The scored occurrences are the interface's events, written as an ``ndx-ethogram`` ``EthogramEvents`` described
    by a typed ``EventTables`` entry. The bouts are derived from their closed states and linked to the record
    through ``source_events``, beside the catalogue of :class:`BaseEthogramInterface`. A subclass supplies the
    events as an events interface does and the catalogue rows, and fills the entries in ``get_metadata``.
    """

    # Each closed state is written twice: as a row of the EthogramEvents record and as a bout of an
    # EthogramBouts table linked to that record through source_events. Downstream tools (pynapple, the
    # Neurosift ethogram widget) read bouts, so a manual scoring reaches them in the same shape as a
    # segmentation. The bouts are cheap to write and can always be recomputed from the record. And in
    # behavior the line between an event with a duration and an interval is not clear, and a format rarely
    # says which one it meant, so every scored interval also goes into EthogramBouts and a reader does not
    # have to guess. A reader counts one table or the other, never both.

    def _get_bouts(self, nwbfile: NWBFile, metadata: dict) -> dict:
        """Add the scored events to ``nwbfile`` and return their closed states as the bouts.

        The events go to ``nwbfile.events`` as the ``EthogramEvents`` their ``EventTables`` entry describes, and
        the bouts link to it through ``source_events`` when every behavior routes to that one record.
        """
        from ...tools.events import _add_events_to_nwbfile

        events_data = self._get_aligned_events_data_dict()
        _add_events_to_nwbfile(nwbfile, events_data=events_data, metadata=metadata, metadata_key=self.metadata_key)

        # The bouts are the closed states: a state behavior's occurrences that have a duration. A point
        # has no extent, and a state nobody closed has no stop time.
        event_types = metadata["Events"][self.metadata_key]["event_types"]
        behavior_types = {row["behavior"]: row.get("behavior_type") for row in self._get_behaviors()}
        start_times, stop_times, labels = [], [], []
        for event_type_source_id, events in events_data.items():
            event_name = event_types[event_type_source_id]["event_name"]
            if behavior_types.get(event_name) != "state" or events.durations is None:
                continue
            closed = np.isfinite(events.durations)
            start_times.extend(events.timestamps[closed])
            stop_times.extend(events.timestamps[closed] + events.durations[closed])
            labels.extend([event_name] * int(closed.sum()))
        order = np.argsort(start_times, kind="stable")

        # The record the behaviors route to, when they all route to one.
        source_events = None
        event_tables = metadata["Events"].get("EventTables", {})
        table_metadata_keys = {
            entry.get("table_metadata_key", event_type_source_id) for event_type_source_id, entry in event_types.items()
        }
        if len(table_metadata_keys) == 1:
            table_entry = event_tables.get(next(iter(table_metadata_keys)), {})
            if table_entry.get("type") == "EthogramEvents":
                source_events = nwbfile.events[table_entry["table_name"]]

        return dict(
            start_times=[start_times[index] for index in order],
            stop_times=[stop_times[index] for index in order],
            labels=[labels[index] for index in order],
            source_events=source_events,
        )

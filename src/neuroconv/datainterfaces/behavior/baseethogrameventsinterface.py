import numpy as np
from pynwb.file import NWBFile

from .baseethograminterface import _BaseEthogramInterface
from ..events.baseeventsinterface import BaseEventsInterface

__all__ = ["BaseEthogramEventsInterface"]


class BaseEthogramEventsInterface(_BaseEthogramInterface, BaseEventsInterface):
    """Base class for interfaces of a list of scored behaviors: point events and states, which may overlap and leave
    gaps, as a manual scorer writes them.

    The scored occurrences are the interface's events, written as an ``ndx-ethogram`` ``EthogramEvents`` described
    by a typed ``EventTables`` entry. The bouts are derived from their closed states and linked to the record
    through ``source_events``, beside the catalogue of :class:`_BaseEthogramInterface`. A subclass supplies the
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
        closed_by_event_type = {
            event_type_source_id: np.isfinite(events.durations)
            for event_type_source_id, events in events_data.items()
            if behavior_types.get(event_types[event_type_source_id]["event_name"]) == "state"
            and events.durations is not None
        }
        # A bout carries the columns of its event that every closed state has, so the subjects of a shared table
        # can still be told apart.
        column_specifications = [
            event_types[event_type_source_id].get("columns", {}) for event_type_source_id in closed_by_event_type
        ]
        payload_keys = [
            payload_key
            for payload_key in (column_specifications[0] if column_specifications else {})
            if all(payload_key in specification for specification in column_specifications)
        ]
        start_times, stop_times, labels = [], [], []
        payload_values = {payload_key: [] for payload_key in payload_keys}
        for event_type_source_id, closed in closed_by_event_type.items():
            events = events_data[event_type_source_id]
            start_times.extend(events.timestamps[closed])
            stop_times.extend(events.timestamps[closed] + events.durations[closed])
            labels.extend([event_types[event_type_source_id]["event_name"]] * int(closed.sum()))
            for payload_key in payload_keys:
                payload_values[payload_key].extend(np.asarray(events.payload[payload_key])[closed])
        order = np.argsort(start_times, kind="stable")
        bout_columns = {
            column_specifications[0][payload_key].get("column_name", payload_key): dict(
                description=column_specifications[0][payload_key]["description"],
                data=[payload_values[payload_key][index] for index in order],
            )
            for payload_key in payload_keys
        }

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
            bout_columns=bout_columns,
        )

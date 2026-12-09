"""Data-free tests of the shared events writer, driven by ``MockEventsInterface``."""

import re

import numpy as np
import pytest
from jsonschema.validators import Draft7Validator
from pynwb import NWBHDF5IO
from pynwb.event import EventsTable
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin
from neuroconv.tools.testing.mock_interfaces import MockEventsInterface


class TestMockEventsInterface(EventsInterfaceTestMixin):
    data_interface_cls = MockEventsInterface
    expected_temporal_alignment_keys = ("events",)
    expected_event_sources = ("events", "silent", "digital_port", "analog", "line_changes")
    expected_rows_per_table = {"Events": 4}
    expected_columns_per_table = {"Events": ("timestamp",)}
    interface_kwargs = dict()

    def test_get_metadata(self):
        interface = MockEventsInterface()
        Draft7Validator.check_schema(interface.get_metadata_schema())

        # The Events block nests event_types under the metadata_key. No EventTables entry is emitted:
        # a solo type names its own table from its event_name. The entry holds nothing else: the default
        # mock type carries no description and no value columns, so get_metadata reports neither key
        # rather than emitting an empty description and an empty columns map.
        expected_metadata = {
            "mock_events": {
                "event_types": {
                    "events": {"event_name": "events"},
                },
            },
        }
        assert interface.get_metadata()["Events"] == expected_metadata

        overridden = MockEventsInterface(metadata_key="my_events").get_metadata()["Events"]
        assert set(overridden.keys()) == {"my_events"}

    def test_event_types_are_added_at_construction(self, monkeypatch):
        interface = MockEventsInterface(num_event_types=2)
        expected_keys = interface.get_event_type_source_ids()

        def fail_if_listed_again():
            raise AssertionError("temporal_alignment listed the event types after construction")

        monkeypatch.setattr(interface, "get_event_type_source_ids", fail_if_listed_again)

        assert list(interface.temporal_alignment.keys()) == expected_keys

    def test_events_with_timestamps_only(self):
        interface = MockEventsInterface(event_payload="timestamps only")
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        # The solo type "events" names its table by CamelCasing event_name ("events" -> "Events"), and
        # describes it from event_description, which nothing here set: the table's description stays
        # empty rather than being generated from the source id.
        events = nwbfile.get_events_table("Events")
        assert events.colnames == ("timestamp",)
        assert len(events) == 4
        assert events.description == ""

    def test_event_type_with_no_events_writes_empty_table(self, tmp_path):
        """An event type with zero occurrences is written as a zero-row EventsTable rather than being
        rejected. A source that enumerates its channels from a header (an Intan digital word) relies on
        this to write an enabled-but-idle line faithfully instead of dropping it or erroring. The empty
        table survives a disk roundtrip; whether it is acceptable for archival is the NWB Inspector's
        call, not the writer's."""
        interface = MockEventsInterface(num_events=0)
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        events = nwbfile.get_events_table("Events")
        assert len(events) == 0
        assert events.colnames == ("timestamp",)

        path = tmp_path / "empty_events.nwb"
        with NWBHDF5IO(path, "w") as io:
            io.write(nwbfile)
        with NWBHDF5IO(path, "r") as io:
            read_events = io.read().get_events_table("Events")
            assert len(read_events) == 0
            assert read_events.colnames == ("timestamp",)

    def test_events_single_value(self):
        # A point event type carrying one categorical value.
        interface = MockEventsInterface(event_payload="single value")
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        events = nwbfile.get_events_table("Events")
        assert isinstance(events, EventsTable)
        assert events.colnames == ("timestamp", "outcome")
        assert len(events) == 4
        # The payload codes [0, 1, 0, 1] map through column_categories["labels"].
        assert list(events["outcome"][:]) == ["go", "no_go", "go", "no_go"]
        # This mode declares meanings as well as labels, so the column earns a MeaningsTable.
        assert set(events.meanings_tables.keys()) == {"outcome_meanings"}

    def test_meanings_table_mapping(self):
        # A MeaningsTable holds a row per meaning the user filled in: explaining "go" and leaving "no_go"
        # blank gives a one-row table. The cells are unaffected, since they carry the display labels.
        interface = MockEventsInterface(event_payload="single value")
        metadata = interface.get_metadata()
        categories = metadata["Events"]["mock_events"]["event_types"]["events"]["columns"]["outcome"][
            "column_categories"
        ]
        categories["meanings"] = {0: "A go outcome.", 1: ""}
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("Events")
        assert list(events["outcome"][:]) == ["go", "no_go", "go", "no_go"]
        meanings_table = events.meanings_tables["outcome_meanings"]
        assert dict(zip(meanings_table["value"][:], meanings_table["meaning"][:])) == {"go": "A go outcome."}

    def test_empty_meanings_adds_no_meanings_table(self):
        # A meanings map whose entries are all blank explains nothing, so no MeaningsTable is written at
        # all. The column keeps its display labels.
        interface = MockEventsInterface(event_payload="single value")
        metadata = interface.get_metadata()
        categories = metadata["Events"]["mock_events"]["event_types"]["events"]["columns"]["outcome"][
            "column_categories"
        ]
        categories["meanings"] = {0: "", 1: ""}
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("Events")
        assert list(events["outcome"][:]) == ["go", "no_go", "go", "no_go"]
        assert (events.meanings_tables or {}) == {}

    def test_events_multi_value_payload(self):
        # A struct payload fans each field into its own column, on the same rows, one per way the writer
        # treats a value column: 'outcome' declares labels and meanings, 'cue' labels only, and
        # 'amplitude' no categories at all.
        interface = MockEventsInterface(num_events=3, event_payload="multi value")
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        events = nwbfile.get_events_table("Events")
        assert set(events.colnames) == {"timestamp", "outcome", "cue", "amplitude", "side"}
        assert list(events["outcome"][:]) == ["go", "no_go", "go"]
        assert list(events["cue"][:]) == ["tone", "tone", "light"]
        assert list(events["amplitude"][:]) == [0.0, 1.0, 2.0]
        assert list(events["side"][:]) == ["left", "left", "right"]
        # Only the column that declares meanings earns a MeaningsTable: 'cue' writes its display labels
        # without one, and 'amplitude' writes raw values.
        assert set(events.meanings_tables.keys()) == {"outcome_meanings"}

    def test_variable_length_values_convert_to_ragged_column(self):
        # A payload field holding several values per event becomes a ragged column: an event tagged with
        # two conditions at once, or a behavior scored with two qualifiers. Nothing in the metadata says
        # "ragged"; the shape is read off the data, so there is no second place for it to disagree.
        interface = MockEventsInterface(num_events=5, event_payload="single value variable length")
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        events = nwbfile.get_events_table("Events")
        assert set(events.colnames) == {"timestamp", "conditions"}
        # A row with nothing to say holds an empty list, which is the only fill that means what the
        # scalar fills mean for a one-value column.
        assert [list(cell) for cell in events["conditions"][:]] == [
            [],
            ["go"],
            ["go", "no_go"],
            ["go", "no_go", "catch"],
            [],
        ]
        # Relabelling applies per value rather than per cell, and the MeaningsTable targets the values
        # underneath rather than the index that groups them into rows.
        assert set(events.meanings_tables.keys()) == {"conditions_meanings"}
        meanings = events.meanings_tables["conditions_meanings"]
        assert meanings.target.name == "conditions"
        assert list(meanings["value"][:]) == ["go", "no_go", "catch"]

    def test_ragged_column_survives_time_sorting_when_merged(self):
        # Pooling two types time-sorts the merged rows, and a ragged column cannot be permuted the way a
        # column of scalars is: its rows are spans of a values dataset rather than elements of it, so the
        # offsets and the values are rebuilt from the reordered rows. The two types are staggered in time,
        # so the sort really does move rows here.
        interface = MockEventsInterface(num_event_types=2, num_events=4, event_payload="single value variable length")
        metadata = interface.get_metadata()
        event_types = metadata["Events"]["mock_events"]["event_types"]
        event_types["events_0"]["table_metadata_key"] = "pooled"
        event_types["events_1"]["table_metadata_key"] = "pooled"
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("Pooled")
        assert list(events["timestamp"][:]) == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        expected_event_types = [
            "events_0",
            "events_1",
            "events_0",
            "events_1",
            "events_0",
            "events_1",
            "events_0",
            "events_1",
        ]
        assert list(events["event_type"][:]) == expected_event_types
        # Each type owns its own ragged column, so every row holds one type's values and the empty fill
        # for the other, and both have to land on the row the sort moved them to.
        assert [list(cell) for cell in events["conditions_0"][:]] == [
            [],
            [],
            ["go"],
            [],
            ["go", "no_go"],
            [],
            ["go", "no_go", "catch"],
            [],
        ]
        assert [list(cell) for cell in events["conditions_1"][:]] == [
            [],
            [],
            [],
            ["go"],
            [],
            ["go", "no_go"],
            [],
            ["go", "no_go", "catch"],
        ]

    def test_writing_one_value_into_a_ragged_column_raises(self):
        # A column is one shape or the other for every contributor. Without the check this fails silently:
        # a scalar handed to a ragged column reaches `VectorIndex.add_vector`, which extends the values
        # with it, so a string is appended one character at a time.
        ragged = MockEventsInterface(num_events=4, event_payload="single value variable length")
        ragged_metadata = ragged.get_metadata()
        ragged_type = ragged_metadata["Events"]["mock_events"]["event_types"]["events"]
        ragged_type["table_metadata_key"] = "pooled"
        ragged_type["columns"]["conditions"]["column_name"] = "conditions"
        ragged_metadata["Events"]["EventTables"] = {"pooled": {"table_name": "Pooled", "description": "Pooled."}}
        nwbfile = mock_NWBFile()
        ragged.add_to_nwbfile(nwbfile=nwbfile, metadata=ragged_metadata)

        scalar = MockEventsInterface(num_events=4, event_payload="single value")
        scalar_metadata = scalar.get_metadata()
        scalar_type = scalar_metadata["Events"]["mock_events"]["event_types"]["events"]
        scalar_type["event_name"] = "scalar_events"
        scalar_type["table_metadata_key"] = "pooled"
        scalar_type["columns"]["outcome"]["column_name"] = "conditions"
        scalar_metadata["Events"]["EventTables"] = {"pooled": {"table_name": "Pooled", "description": "Pooled."}}

        expected_error = (
            "Column 'conditions' on table 'Pooled' holds several values per event, and this interface "
            "writes one. A column is one shape or the other for every contributor."
        )
        with pytest.raises(ValueError, match=re.escape(expected_error)):
            scalar.add_to_nwbfile(nwbfile=nwbfile, metadata=scalar_metadata)

    def test_writing_several_values_into_a_scalar_column_raises(self):
        # The same rule from the other side: the column already holds one value per event, so a
        # contributor writing several into it has to raise rather than reshape what is there.
        scalar = MockEventsInterface(num_events=4, event_payload="single value")
        scalar_metadata = scalar.get_metadata()
        scalar_type = scalar_metadata["Events"]["mock_events"]["event_types"]["events"]
        scalar_type["table_metadata_key"] = "pooled"
        scalar_type["columns"]["outcome"]["column_name"] = "conditions"
        scalar_metadata["Events"]["EventTables"] = {"pooled": {"table_name": "Pooled", "description": "Pooled."}}
        nwbfile = mock_NWBFile()
        scalar.add_to_nwbfile(nwbfile=nwbfile, metadata=scalar_metadata)

        ragged = MockEventsInterface(num_events=4, event_payload="single value variable length")
        ragged_metadata = ragged.get_metadata()
        ragged_type = ragged_metadata["Events"]["mock_events"]["event_types"]["events"]
        ragged_type["event_name"] = "ragged_events"
        ragged_type["table_metadata_key"] = "pooled"
        ragged_type["columns"]["conditions"]["column_name"] = "conditions"
        ragged_metadata["Events"]["EventTables"] = {"pooled": {"table_name": "Pooled", "description": "Pooled."}}

        expected_error = (
            "Column 'conditions' on table 'Pooled' holds one value per event, and this interface writes "
            "several. A column is one shape or the other for every contributor."
        )
        with pytest.raises(ValueError, match=re.escape(expected_error)):
            ragged.add_to_nwbfile(nwbfile=nwbfile, metadata=ragged_metadata)

    def test_events_with_duration(self):
        # An event-with-duration type carries per-event durations, so the writer adds a `duration` column.
        interface = MockEventsInterface(
            num_events=3,
            event_extent="event with duration",
            event_payload="single value",
        )
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        events = nwbfile.get_events_table("Events")
        assert set(events.colnames) == {"timestamp", "duration", "outcome"}
        assert list(events["duration"][:]) == [0.05, 0.05, 0.05]

    def test_metadata_customization(self):
        # The user-facing overrides all take effect from one explicit metadata dict: the (solo) table is
        # renamed via event_name (CamelCased), both columns are renamed, one column is categorical (a
        # relabelled value plus meanings) while the other stays numeric. Renaming never breaks the write
        # because the value is keyed on the field (the columns key), not on the output column_name; and
        # labels/meanings are both keyed by the raw value, so relabelling a value does not orphan its meaning.
        interface = MockEventsInterface(num_events=2, event_payload="multi value")
        metadata = {
            "Events": {
                "mock_events": {
                    "event_types": {
                        "events": {
                            "event_name": "choices",
                            "event_description": "Trial choices.",
                            "columns": {
                                "outcome": {
                                    "column_name": "choice",
                                    "column_categories": {
                                        "labels": {0: "GO", 1: "no_go"},
                                        "meanings": {
                                            0: "A go outcome.",
                                            1: "A no-go outcome.",
                                        },
                                    },
                                },
                                "amplitude": {"column_name": "signal"},
                            },
                        }
                    }
                },
            }
        }
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        # The table is retrievable by its renamed name (event_name CamelCased); a solo table has no
        # event_type discriminator, and both columns appear under their new names.
        events = nwbfile.get_events_table("Choices")
        assert set(events.colnames) == {"timestamp", "choice", "signal"}
        # Categorical column: the relabelled value ("GO") and the kept one ("no_go").
        assert list(events["choice"][:]) == ["GO", "no_go"]
        # Numeric column (no categories): raw values pass through under the renamed name.
        assert list(events["signal"][:]) == [0.0, 1.0]
        # The meaning follows the relabelled value (keyed by the raw value, not the label text).
        meanings_table = events.meanings_tables["choice_meanings"]
        value_to_meaning = dict(zip(meanings_table["value"][:], meanings_table["meaning"][:]))
        assert value_to_meaning["GO"] == "A go outcome."

        # The event_description of a type alone on its table becomes the table's description.
        expected_description = "Trial choices."
        description = events.description
        assert description == expected_description

    def test_solo_table_name_casing(self):
        # A solo table's object name derives from event_name: a snake_case or all-lowercase name is
        # CamelCased, and a raw source id that already carries casing keeps it.
        interface = MockEventsInterface(event_payload="timestamps only")

        snake = interface.get_metadata()
        snake["Events"]["mock_events"]["event_types"]["events"]["event_name"] = "port_entries"
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=snake)
        assert "PortEntries" in nwbfile.events

        verbatim = interface.get_metadata()
        verbatim["Events"]["mock_events"]["event_types"]["events"]["event_name"] = "PtAB"
        other = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=other, metadata=verbatim)
        assert "PtAB" in other.events

    def test_declaring_a_column_for_a_missing_payload_field_errors(self):
        # A columns entry whose field_source_id is absent from the data payload is a mismatch and must
        # fail with a clear message.
        interface = MockEventsInterface(event_payload="timestamps only")
        metadata = interface.get_metadata()
        metadata["Events"]["mock_events"]["event_types"]["events"]["columns"] = {"ghost": {"column_name": "ghost"}}
        expected_error = "Event type 'events' declares a column for payload field 'ghost', but its payload has no such field (has [])."
        with pytest.raises(AssertionError, match=re.escape(expected_error)):
            interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=metadata)

    def test_merge_event_types_in_single_table(self):
        # Both event types route to one shared table (shared table_metadata_key + a declared EventTables
        # entry), so the writer pools them into a single time-sorted table with an event_type discriminator
        # column holding each type's event_name. Each type carries a categorical column (outcome) and a
        # numeric one (amplitude), so both fill kinds are exercised on the rows a column does not own.
        interface = MockEventsInterface(num_event_types=2, num_events=2, event_payload="multi value")
        metadata = {
            "Events": {
                "EventTables": {"pooled": {"table_name": "Choices", "description": "Pooled events."}},
                "mock_events": {
                    "event_types": {
                        "events_0": {
                            "event_name": "left",
                            "event_description": "Left-port events.",
                            "table_metadata_key": "pooled",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome_0",
                                    "column_categories": {"labels": {0: "go", 1: "no_go"}},
                                },
                                "amplitude": {"column_name": "amplitude_0"},
                            },
                        },
                        "events_1": {
                            "event_name": "right",
                            "event_description": "Right-port events.",
                            "table_metadata_key": "pooled",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome_1",
                                    "column_categories": {"labels": {0: "go", 1: "no_go"}},
                                },
                                "amplitude": {"column_name": "amplitude_1"},
                            },
                        },
                    }
                },
            }
        }
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("Choices")
        assert set(events.colnames) == {
            "timestamp",
            "event_type",
            "outcome_0",
            "outcome_1",
            "amplitude_0",
            "amplitude_1",
        }
        assert len(events) == 4
        # Timestamps are staggered per type, so the pooled table is time-sorted and interleaved;
        # event_type names each row's type by its event_name.
        assert list(events["timestamp"][:]) == pytest.approx([0.1, 0.2, 0.3, 0.4])
        assert list(events["event_type"][:]) == ["left", "right", "left", "right"]
        # Each type's columns are filled only on its own rows. On the other type's rows a categorical
        # column fills "" and a numeric column fills NaN.
        assert list(events["outcome_0"][:]) == ["go", "", "no_go", ""]
        assert list(events["outcome_1"][:]) == ["", "go", "", "no_go"]
        assert list(events["amplitude_0"][:]) == pytest.approx([0.0, float("nan"), 1.0, float("nan")], nan_ok=True)
        assert list(events["amplitude_1"][:]) == pytest.approx([float("nan"), 0.0, float("nan"), 1.0], nan_ok=True)
        # The discriminator carries a MeaningsTable mapping each event_name to its event_description.
        event_type_meanings = events.meanings_tables["event_type_meanings"]
        value_to_meaning = dict(zip(event_type_meanings["value"][:], event_type_meanings["meaning"][:]))
        assert value_to_meaning == {"left": "Left-port events.", "right": "Right-port events."}

    def test_merge_event_types_with_only_timestamps(self):
        # Pool two value-less types (empty columns) into one table: without event_type their rows
        # would be indistinguishable.
        interface = MockEventsInterface(num_event_types=2, num_events=2, event_payload="timestamps only")
        metadata = {
            "Events": {
                "EventTables": {"pooled": {"table_name": "Pooled", "description": "Pooled events."}},
                "mock_events": {
                    "event_types": {
                        "events_0": {
                            "event_name": "left",
                            "event_description": "Left events.",
                            "table_metadata_key": "pooled",
                            "columns": {},
                        },
                        "events_1": {
                            "event_name": "right",
                            "event_description": "Right events.",
                            "table_metadata_key": "pooled",
                            "columns": {},
                        },
                    }
                },
            }
        }
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("Pooled")
        assert set(events.colnames) == {"timestamp", "event_type"}
        # Both types' rows survive the pool: 2 events x 2 types, none dropped or duplicated.
        assert len(events) == 4
        # Staggered timestamps interleave the two types; event_type is the only thing telling
        # otherwise-identical (value-less) rows apart.
        assert list(events["timestamp"][:]) == pytest.approx([0.1, 0.2, 0.3, 0.4])
        assert list(events["event_type"][:]) == ["left", "right", "left", "right"]

    def test_empty_event_description_does_not_create_meaning_rows_when_merged(self):
        # The discriminator's MeaningsTable holds a row per type the user described: describing one of
        # the two pooled types gives a one-row table.
        interface = MockEventsInterface(num_event_types=2, num_events=2)
        metadata = interface.get_metadata()
        event_types = metadata["Events"]["mock_events"]["event_types"]
        event_types["events_0"]["table_metadata_key"] = "pooled"
        event_types["events_1"]["table_metadata_key"] = "pooled"
        event_types["events_0"]["event_description"] = "Nose pokes into the reward port."
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("Pooled")
        assert "event_type" in events.colnames  # a merge always keeps its rows' identity
        meanings_table = events.meanings_tables["event_type_meanings"]
        assert dict(zip(meanings_table["value"][:], meanings_table["meaning"][:])) == {
            "events_0": "Nose pokes into the reward port."
        }

    def test_all_empty_event_descriptions_create_no_meanings_table_when_merged(self):
        # With neither type described the MeaningsTable would map each event_name to "", explaining
        # nothing, so it is not written at all. The event_type column still is: without it a bare
        # marker's row would lose its identity.
        interface = MockEventsInterface(num_event_types=2, num_events=2)
        metadata = interface.get_metadata()
        event_types = metadata["Events"]["mock_events"]["event_types"]
        event_types["events_0"]["table_metadata_key"] = "pooled"
        event_types["events_1"]["table_metadata_key"] = "pooled"
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("Pooled")
        assert "event_type" in events.colnames
        assert (events.meanings_tables or {}) == {}

    def test_merged_table_is_time_sorted(self):
        # One interface with two event types. The mock staggers each type's timestamps so the types
        # interleave in time, but each type is generated on its own: "events_0" (-> "left") fires at 0.1
        # and 0.3, "events_1" (-> "right") at 0.2 and 0.4. The payload is timestamps-only, hence the empty
        # "columns": {}.
        interface = MockEventsInterface(num_event_types=2, num_events=2, event_payload="timestamps only")

        # Each type on its own is chronological; the interleaving only appears once they are pooled.
        events_data = interface._get_events_data_dict()
        assert list(events_data["events_0"].timestamps) == pytest.approx([0.1, 0.3])
        assert list(events_data["events_1"].timestamps) == pytest.approx([0.2, 0.4])
        assert events_data["events_0"].payload == {}  # timestamps-only -> no value columns

        metadata = {
            "Events": {
                "EventTables": {"pooled": {"table_name": "Pooled", "description": "Pooled events."}},
                "mock_events": {
                    "event_types": {
                        "events_0": {
                            "event_name": "left",
                            "event_description": "Left events.",
                            "table_metadata_key": "pooled",
                        },
                        "events_1": {
                            "event_name": "right",
                            "event_description": "Right events.",
                            "table_metadata_key": "pooled",
                        },
                    }
                },
            }
        }
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("Pooled")
        timestamps = list(events["timestamp"][:])
        # The two types are appended as blocks, so the pre-sort order is [0.1, 0.3, 0.2, 0.4]; the
        # end-of-write re-sort interleaves them into a single chronological timeline.
        assert timestamps == pytest.approx([0.1, 0.2, 0.3, 0.4])
        # Each row survived the sort as a unit: event_type still pairs "left" with 0.1/0.3 and "right"
        # with 0.2/0.4 (a sort that moved only the timestamp column would break this).
        assert list(events["event_type"][:]) == ["left", "right", "left", "right"]

    def test_two_event_types_with_same_name_errors(self):
        # Two event types with the same event_name resolve to the same table name, but neither asked to
        # combine (no shared table_metadata_key, no EventTables entry): they are two separate tables
        # colliding on a name. The writer rejects it and points at the two real fixes (rename, or combine
        # on purpose), rather than advising a merge that was never intended or letting pynwb fail obscurely.
        interface = MockEventsInterface(num_event_types=2, event_payload="timestamps only")
        metadata = interface.get_metadata()
        metadata["Events"]["mock_events"]["event_types"]["events_0"]["event_name"] = "shared"
        metadata["Events"]["mock_events"]["event_types"]["events_1"]["event_name"] = "shared"
        expected_error = "Event types 'events_0', 'events_1' resolve to the same events table name 'Shared'"
        with pytest.raises(ValueError, match=re.escape(expected_error)):
            interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=metadata)


class TestEventSourceResolution:
    def test_missing_event_source(self):
        missing_source = "missing_test_source"
        event_extraction_configuration = {"requested": {"event_source": missing_source}}
        expected_error = (
            f"Event extraction entry 'requested' requests missing source '{missing_source}'. "
            "Available sources: ['events_0', 'events_1', 'silent', 'digital_port', 'analog', 'line_changes']. "
            "Use MockEventsInterface.get_available_event_sources(...) to inspect the recording."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            MockEventsInterface(num_event_types=2, event_extraction_configuration=event_extraction_configuration)

    def test_two_event_types_can_read_the_same_source(self):
        num_event_types = 2
        source_name = "events_1"
        default_interface = MockEventsInterface(num_event_types=num_event_types)
        expected_timestamps = default_interface.get_event_times(source_name)
        event_extraction_configuration = {
            "first_read": {"event_source": source_name},
            "second_read": {"event_source": source_name},
        }
        interface = MockEventsInterface(
            num_event_types=num_event_types,
            event_extraction_configuration=event_extraction_configuration,
        )
        assert len(expected_timestamps) > 0
        assert interface.get_event_type_source_ids() == ["first_read", "second_read"]
        np.testing.assert_array_equal(interface.get_event_times("first_read"), expected_timestamps)
        np.testing.assert_array_equal(interface.get_event_times("second_read"), expected_timestamps)

    def test_requested_silent_source_writes_empty_table_with_native_payload_dtype(self):
        requested_event_type = "silent_read"
        event_extraction_configuration = {requested_event_type: {"event_source": "silent"}}
        interface = MockEventsInterface(
            event_payload="multi value",
            event_extraction_configuration=event_extraction_configuration,
        )
        assert interface.get_event_type_source_ids() == [requested_event_type]
        assert len(interface.get_event_times(requested_event_type)) == 0

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("SilentRead")
        assert len(table) == 0
        assert table["amplitude"].data.dtype == np.dtype("float32")

    def test_omitted_source_with_multiple_discovered_sources(self):
        configuration = {"requested": {}}
        expected_error = (
            "Event extraction entry 'requested' must specify 'event_source' because this recording has "
            "multiple event sources. Available sources: ['events', 'silent', 'digital_port', 'analog', 'line_changes']."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            MockEventsInterface(event_extraction_configuration=configuration)

    def test_omitted_source_uses_the_only_discovered_source(self):
        class CameraRecording(MockEventsInterface):
            @classmethod
            def _get_event_source_info(cls, num_event_types):
                return {"camera": {"supported_operations": []}}

        configuration = {"requested": {}}
        schema = CameraRecording.get_source_schema()
        assert Draft7Validator(schema).is_valid({"event_extraction_configuration": configuration})
        expected_timestamps = CameraRecording().get_event_times("camera")
        interface = CameraRecording(event_extraction_configuration=configuration)
        np.testing.assert_array_equal(interface.get_event_times("requested"), expected_timestamps)
        assert configuration == {"requested": {}}

    def test_initialization_fails_when_input_has_no_event_sources(self):
        class MockInterfaceWithoutEventSources(MockEventsInterface):
            @classmethod
            def _get_event_source_info(cls, num_event_types):
                return {}

        expected_error = "No event sources were found in the input data."
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            MockInterfaceWithoutEventSources()

    def test_extraction_configuration_rejects_unsupported_operation(self):
        configuration = {"requested": {"event_source": "events", "event_detection": {"on_change": {"onset": "rising"}}}}
        expected_error = (
            "Event extraction entry 'requested' requests unsupported operations ['event_detection'] "
            "for source 'events'. Supported operations: ['event_selection', 'separation']."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            MockEventsInterface(event_extraction_configuration=configuration)


class TestEventDetection:
    """``event_detection`` on the sampled sources of ``MockEventsInterface``.

    ``digital_port`` holds three lines sampled every 0.1 s. Line 0 rises at 0.1, 0.5 and 0.9 s and falls at
    0.3, 0.7 and 1.1 s. Line 1 rises at 0.3 s and falls at 0.8 s. Line 2, a strobe, rises at 0.2, 0.4, 0.7
    and 1.0 s and falls one sample later. ``analog`` is a magnitude that crosses
    2.5 upward at 0.2 and 0.6 s and downward at 0.4 and 0.8 s.
    """

    def test_lines_selects_one_bit_of_a_digital_port(self):
        configuration = {
            "camera": {
                "event_source": "digital_port",
                "event_detection": {"lines": [1], "on_change": {"onset": "rising"}},
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Camera")
        np.testing.assert_allclose(table["timestamp"][:], [0.3])

        # The line read is the line written, and the direction of the change is written even when the entry fixes it.
        expected_columns = ("timestamp", "line_index", "line_change")
        assert table.colnames == expected_columns
        assert list(table["line_index"][:]) == [1]
        assert list(table["line_change"][:]) == ["rising"]

    def test_either_onset_on_a_sampled_line_writes_the_direction_of_each_change(self):
        """With ``"either"``, line 1 rises at 0.3 s and falls at 0.8 s, and ``line_change`` says which is which."""
        configuration = {
            "camera": {
                "event_source": "digital_port",
                "event_detection": {"lines": [1], "on_change": {"onset": "either"}},
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Camera")

        expected_timestamps = [0.3, 0.8]
        np.testing.assert_allclose(table["timestamp"][:], expected_timestamps)

        expected_line_changes = ["rising", "falling"]
        assert list(table["line_change"][:]) == expected_line_changes

    def test_onset_and_end_give_an_event_with_duration(self):
        configuration = {
            "camera": {
                "event_source": "digital_port",
                "event_detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Camera")
        np.testing.assert_allclose(table["timestamp"][:], [0.1, 0.5, 0.9])
        np.testing.assert_allclose(table["duration"][:], [0.2, 0.2, 0.2])

    def test_analog_signal_is_cut_into_a_line(self):
        configuration = {
            "photodiode": {
                "event_source": "analog",
                "signal_conditioning": {"binarize": 2.5},
                "event_detection": {"on_change": {"onset": "rising", "end": "falling"}},
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Photodiode")
        np.testing.assert_allclose(table["timestamp"][:], [0.2, 0.6])
        np.testing.assert_allclose(table["duration"][:], [0.2, 0.2])

        # A line cut out of an analog signal has no position, so no line_index is written.
        expected_columns = ("timestamp", "line_change", "duration")
        assert table.colnames == expected_columns

    @pytest.mark.parametrize(
        "timestamp_estimate, expected_timestamps",
        [
            ("first_sample_after_change", [0.1, 0.5, 0.9]),
            ("last_sample_before_change", [0.0, 0.4, 0.8]),
            ("halfway_between_samples", [0.05, 0.45, 0.85]),
        ],
    )
    def test_timestamp_estimate_picks_the_time_of_each_change(self, timestamp_estimate, expected_timestamps):
        configuration = {
            "camera": {
                "event_source": "digital_port",
                "event_detection": {
                    "lines": [0],
                    "on_change": {"onset": "rising"},
                    "timestamp_estimate": timestamp_estimate,
                },
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Camera")
        np.testing.assert_allclose(table["timestamp"][:], expected_timestamps)

    def test_end_equal_to_the_onset_raises(self):
        configuration = {
            "camera": {
                "event_source": "digital_port",
                "event_detection": {"lines": [0], "on_change": {"onset": "rising", "end": "rising"}},
            }
        }
        expected_error = (
            "Event extraction entry 'camera' sets 'on_change' with onset 'rising' and end 'rising'. An event that "
            "starts on a rising change ends on a falling one and the reverse, and an 'either' onset takes no end."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            MockEventsInterface(event_extraction_configuration=configuration)

    def test_detection_on_a_digital_source_without_lines_raises(self):
        configuration = {
            "camera": {"event_source": "digital_port", "event_detection": {"on_change": {"onset": "rising"}}}
        }
        expected_error = (
            "Event extraction entry 'camera' detects events on 'digital_port' without naming the line to read. "
            "Set 'lines' in 'event_detection', for example 'lines': [0]."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            MockEventsInterface(event_extraction_configuration=configuration)

    def test_detection_on_an_analog_source_without_signal_conditioning_raises(self):
        configuration = {
            "photodiode": {"event_source": "analog", "event_detection": {"on_change": {"onset": "rising"}}}
        }
        expected_error = (
            "Event extraction entry 'photodiode' detects events on 'analog' without 'signal_conditioning'. "
            "Set it to say where the signal is cut into high and low, for example "
            "'signal_conditioning': {'binarize': 'midpoint'}."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            MockEventsInterface(event_extraction_configuration=configuration)

    @pytest.mark.parametrize(
        "lines, expected_lines_codes",
        [([0, 1], [1, 2, 3, 2, 0, 1, 0]), ([1, 0], [2, 1, 3, 1, 0, 2, 0])],
    )
    def test_code_change_gives_one_event_per_change_of_the_code(self, lines, expected_lines_codes, tmp_path):
        """Each change of the code is an event (*), carrying the code it changed to.

        time          0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1
        line 0         0   1   1   0   0   1   1   0   0   1   1   0
        line 1         0   0   0   1   1   1   1   1   0   0   0   0
        lines_code     0   1   1   2   2   3   3   2   0   1   1   0
        events             *       *       *       *   *   *       *

        At 0.3 s both lines change on the same sample, which is one event. With lines [1, 0] line 1 is
        bit 0, so the codes are 2, 1, 3, 1, 0, 2, 0.
        """
        configuration = {
            "codes": {"event_source": "digital_port", "event_detection": {"lines": lines, "on_code_change": {}}}
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)
        nwbfile_path = tmp_path / "codes.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path)

        with NWBHDF5IO(nwbfile_path, "r") as io:
            table = io.read().get_events_table("Codes")
            assert table.colnames == ("timestamp", "lines_code")
            np.testing.assert_allclose(table["timestamp"][:], [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.1])
            np.testing.assert_array_equal(table["lines_code"][:], expected_lines_codes)
            assert table["lines_code"].data.dtype == np.dtype("uint8")

    def test_code_change_separated_by_lines_code(self):
        """Selecting lines_code 1 and 3 keeps the events marked x, as two event types.

        time          0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1
        line 0         0   1   1   0   0   1   1   0   0   1   1   0
        line 1         0   0   0   1   1   1   1   1   0   0   0   0
        lines_code     0   1   1   2   2   3   3   2   0   1   1   0
        events             *       *       *       *   *   *       *
        select             x               x               x
        """
        configuration = {
            "codes": {
                "event_source": "digital_port",
                "event_detection": {"lines": [0, 1], "on_code_change": {}},
                "separation": {"by_payload_fields": ["lines_code"], "select": [1, 3]},
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        assert set(nwbfile.events) == {"Codes1", "Codes3"}

        codes_1_table = nwbfile.get_events_table("Codes1")
        expected_codes_1_timestamps = [0.1, 0.9]
        np.testing.assert_allclose(codes_1_table["timestamp"][:], expected_codes_1_timestamps)
        np.testing.assert_array_equal(codes_1_table["lines_code"][:], [1, 1])

        codes_3_table = nwbfile.get_events_table("Codes3")
        expected_codes_3_timestamps = [0.5]
        np.testing.assert_allclose(codes_3_table["timestamp"][:], expected_codes_3_timestamps)
        np.testing.assert_array_equal(codes_3_table["lines_code"][:], [3])

    def test_strobe_reads_the_code_at_each_strobe(self):
        """Each rise of the strobe on line 2 is an event (*), carrying the code of lines 0 and 1 at that sample.

        time          0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1
        line 0         0   1   1   0   0   1   1   0   0   1   1   0
        line 1         0   0   0   1   1   1   1   1   0   0   0   0
        lines_code     0   1   1   2   2   3   3   2   0   1   1   0
        line 2         0   0   1   0   1   0   0   1   0   0   1   0
        events                 *       *           *           *

        The strobes at 0.4 and 0.7 s both find code 2, which is two events. The code 3 at 0.5 s is never read.
        """
        configuration = {
            "codes": {
                "event_source": "digital_port",
                "event_detection": {"lines": [0, 1], "on_strobe": {"line": 2, "onset": "rising"}},
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Codes")
        assert table.colnames == ("timestamp", "lines_code")

        expected_timestamps = [0.2, 0.4, 0.7, 1.0]
        np.testing.assert_allclose(table["timestamp"][:], expected_timestamps)

        expected_lines_codes = [1, 2, 2, 1]
        np.testing.assert_array_equal(table["lines_code"][:], expected_lines_codes)

    def test_strobe_reads_the_code_at_each_falling_strobe(self):
        """Each fall of the strobe on line 2 is an event (*), carrying the code of lines 0 and 1 at that sample.

        time          0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1
        line 0         0   1   1   0   0   1   1   0   0   1   1   0
        line 1         0   0   0   1   1   1   1   1   0   0   0   0
        lines_code     0   1   1   2   2   3   3   2   0   1   1   0
        line 2         0   0   1   0   1   0   0   1   0   0   1   0
        events                     *       *           *           *
        """
        configuration = {
            "codes": {
                "event_source": "digital_port",
                "event_detection": {"lines": [0, 1], "on_strobe": {"line": 2, "onset": "falling"}},
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Codes")
        assert table.colnames == ("timestamp", "lines_code")

        expected_timestamps = [0.3, 0.5, 0.8, 1.1]
        np.testing.assert_allclose(table["timestamp"][:], expected_timestamps)

        expected_lines_codes = [2, 3, 0, 0]
        np.testing.assert_array_equal(table["lines_code"][:], expected_lines_codes)

    def test_two_patterns_give_events_with_their_codes(self):
        """The patterns [0, 2] and [1, 2] hold where marked (x). Each stretch is an event (*) that ends when the
        lines leave the patterns (|), and its code says which pattern the lines entered.

        time          0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1
        line 0         0   1   1   0   0   1   1   0   0   1   1   0
        line 1         0   0   0   1   1   1   1   1   0   0   0   0
        line 2         0   0   1   0   1   0   0   1   0   0   1   0
        lines_code     0   1   5   2   6   3   3   6   0   1   5   0
        patterns               x       x           x           x
        events                 *---|   *---|       *---|       *---|
        """
        configuration = {
            "trials": {
                "event_source": "digital_port",
                "event_detection": {
                    "lines": [0, 1, 2],
                    "on_pattern": {"patterns": [[0, 2], [1, 2]], "onset": "entering", "end": "leaving"},
                },
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Trials")

        expected_timestamps = [0.2, 0.4, 0.7, 1.0]
        np.testing.assert_allclose(table["timestamp"][:], expected_timestamps)

        expected_durations = [0.1, 0.1, 0.1, 0.1]
        np.testing.assert_allclose(table["duration"][:], expected_durations)

        expected_lines_codes = [5, 6, 6, 5]
        np.testing.assert_array_equal(table["lines_code"][:], expected_lines_codes)

    def test_moving_between_listed_patterns_is_not_an_event(self):
        """The patterns [1] and [1, 2] hold where marked (x). Entering them is an event (*) that ends when the
        lines leave them (|).

        time          0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1
        line 0         0   1   1   0   0   1   1   0   0   1   1   0
        line 1         0   0   0   1   1   1   1   1   0   0   0   0
        line 2         0   0   1   0   1   0   0   1   0   0   1   0
        lines_code     0   1   5   2   6   3   3   6   0   1   5   0
        patterns                   x   x           x
        events                     *-------|       *---|

        The move from [1] to [1, 2] at 0.4 s stays inside the patterns, so it is not an event. At 0.5 s line 0
        rises, so the lines leave them.
        """
        configuration = {
            "trials": {
                "event_source": "digital_port",
                "event_detection": {
                    "lines": [0, 1, 2],
                    "on_pattern": {"patterns": [[1], [1, 2]], "onset": "entering", "end": "leaving"},
                },
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Trials")

        expected_timestamps = [0.3, 0.7]
        np.testing.assert_allclose(table["timestamp"][:], expected_timestamps)

        expected_durations = [0.2, 0.1]
        np.testing.assert_allclose(table["duration"][:], expected_durations)

        expected_lines_codes = [2, 6]
        np.testing.assert_array_equal(table["lines_code"][:], expected_lines_codes)

    def test_pattern_leaving_gives_one_event_per_exit(self):
        """Each time the lines leave the pattern [0] (x) is an event (*), carrying the code they changed to.

        time          0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1
        line 0         0   1   1   0   0   1   1   0   0   1   1   0
        line 1         0   0   0   1   1   1   1   1   0   0   0   0
        line 2         0   0   1   0   1   0   0   1   0   0   1   0
        lines_code     0   1   5   2   6   3   3   6   0   1   5   0
        pattern            x                               x
        events                 *                               *

        Line 0 stays high at 0.2 and 1.0 s, but line 2 rises, so the lines leave the pattern.
        """
        configuration = {
            "exits": {
                "event_source": "digital_port",
                "event_detection": {"lines": [0, 1, 2], "on_pattern": {"patterns": [[0]], "onset": "leaving"}},
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Exits")

        expected_timestamps = [0.2, 1.0]
        np.testing.assert_allclose(table["timestamp"][:], expected_timestamps)

        expected_lines_codes = [5, 5]
        np.testing.assert_array_equal(table["lines_code"][:], expected_lines_codes)

    def test_end_pairs_line_changes_into_events_with_duration(self):
        """Each rise of line 1 is paired with its next fall (|) into one event (*).

        time         0.05 0.10 0.15 0.30 0.40 0.42 0.45 0.70
        line_index     1    0    0    1    0    1    0    1
        line_change    F    R    F    R    R    F    F    R
        events                        *---------|         *

        The fall at 0.05 s closes a pulse whose rise was not recorded, so it is dropped. The rise at 0.70 s
        is never closed, so its duration is missing.
        """
        configuration = {
            "pulses": {
                "event_source": "line_changes",
                "event_detection": {"lines": [1], "on_change": {"onset": "rising", "end": "falling"}},
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Pulses")

        expected_timestamps = [0.30, 0.70]
        np.testing.assert_allclose(table["timestamp"][:], expected_timestamps)

        expected_durations = [0.12, np.nan]
        np.testing.assert_allclose(table["duration"][:], expected_durations)

    def test_onset_keeps_the_line_changes_of_one_direction(self):
        """With only an onset, the rises of line 0 are the events (*).

        time         0.05 0.10 0.15 0.30 0.40 0.42 0.45 0.70
        line_index     1    0    0    1    0    1    0    1
        line_change    F    R    F    R    R    F    F    R
        events              *              *
        """
        configuration = {
            "rises": {
                "event_source": "line_changes",
                "event_detection": {"lines": [0], "on_change": {"onset": "rising"}},
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        expected_timestamps = [0.10, 0.40]
        table = nwbfile.get_events_table("Rises")
        assert table.colnames == ("timestamp", "line_index", "line_change")
        np.testing.assert_allclose(table["timestamp"][:], expected_timestamps)

        expected_line_indices = [0, 0]
        np.testing.assert_array_equal(table["line_index"][:], expected_line_indices)

        expected_line_changes = ["rising", "rising"]
        assert list(table["line_change"][:]) == expected_line_changes

    def test_either_onset_writes_the_direction_of_each_change(self):
        """With ``"either"``, every change of line 0 is an event (*), and ``line_change`` says which way it went.

        time         0.05 0.10 0.15 0.30 0.40 0.42 0.45 0.70
        line_index     1    0    0    1    0    1    0    1
        line_change    F    R    F    R    R    F    F    R
        events              *    *         *         *
        """
        configuration = {
            "changes": {
                "event_source": "line_changes",
                "event_detection": {"lines": [0], "on_change": {"onset": "either"}},
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Changes")

        expected_timestamps = [0.10, 0.15, 0.40, 0.45]
        np.testing.assert_allclose(table["timestamp"][:], expected_timestamps)

        expected_line_changes = ["rising", "falling", "rising", "falling"]
        assert list(table["line_change"][:]) == expected_line_changes


class TestEventSeparation:
    """``separation`` in ``event_extraction_configuration``, applied by ``neuroconv.tools.events._separate_events``."""

    def test_one_field_gives_one_event_type_per_recorded_value(self):
        num_events = 8
        unseparated = MockEventsInterface(
            num_events=num_events, event_payload="multi value", event_extent="event with duration"
        )
        recorded = unseparated._get_events_data_dict()["events"]
        configuration = {
            "choices": {"event_source": "events", "separation": {"by_payload_fields": ["outcome"], "select": "all"}}
        }
        interface = MockEventsInterface(
            num_events=num_events,
            event_payload="multi value",
            event_extent="event with duration",
            event_extraction_configuration=configuration,
        )

        expected_identifiers = ["choices_0", "choices_1"]
        assert interface.get_event_type_source_ids() == expected_identifiers
        assert list(interface.temporal_alignment.keys()) == expected_identifiers

        expected_rows = {"choices_0": [0, 2, 4, 6], "choices_1": [1, 3, 5, 7]}
        events_data_dict = interface._get_events_data_dict()
        for identifier, rows in expected_rows.items():
            events = events_data_dict[identifier]
            np.testing.assert_array_equal(interface.get_event_times(identifier), recorded.timestamps[rows])
            np.testing.assert_array_equal(events.durations, recorded.durations[rows])
            for field, values in recorded.payload.items():
                np.testing.assert_array_equal(events.payload[field], values[rows])

    def test_text_field_gives_text_identifiers(self):
        configuration = {
            "choices": {"event_source": "events", "separation": {"by_payload_fields": ["side"], "select": "all"}}
        }
        interface = MockEventsInterface(event_payload="multi value", event_extraction_configuration=configuration)

        expected_times = {"choices_left": [0.1, 0.2], "choices_right": [0.3, 0.4]}
        assert interface.get_event_type_source_ids() == list(expected_times)
        for identifier, times in expected_times.items():
            np.testing.assert_allclose(interface.get_event_times(identifier), times)

    def test_two_fields_give_one_event_type_per_recorded_pair(self):
        configuration = {
            "choices": {
                "event_source": "events",
                "separation": {"by_payload_fields": ["outcome", "side"], "select": "all"},
            }
        }
        interface = MockEventsInterface(
            num_events=8, event_payload="multi value", event_extraction_configuration=configuration
        )

        expected_times = {
            "choices_0_left": [0.1, 0.5],
            "choices_1_left": [0.2, 0.6],
            "choices_0_right": [0.3, 0.7],
            "choices_1_right": [0.4, 0.8],
        }
        assert interface.get_event_type_source_ids() == list(expected_times)
        for identifier, times in expected_times.items():
            np.testing.assert_allclose(interface.get_event_times(identifier), times)

    def test_selected_value_without_occurrences_writes_typed_empty_table(self):
        selected_outcomes = [1, 2]
        configuration = {
            "choices": {
                "event_source": "events",
                "separation": {"by_payload_fields": ["outcome"], "select": selected_outcomes},
            }
        }
        interface = MockEventsInterface(event_payload="multi value", event_extraction_configuration=configuration)

        expected_identifiers = ["choices_1", "choices_2"]
        assert interface.get_event_type_source_ids() == expected_identifiers
        np.testing.assert_allclose(interface.get_event_times("choices_1"), [0.2, 0.4])

        nwbfile = interface.create_nwbfile()
        empty_table = nwbfile.get_events_table("Choices2")
        assert len(empty_table) == 0
        assert empty_table["amplitude"].data.dtype == np.dtype("float32")
        assert empty_table["side"].data.dtype.kind == "U"

    def test_selected_pair(self):
        selected_pair = {"outcome": 1, "side": "right"}
        configuration = {
            "choices": {
                "event_source": "events",
                "separation": {"by_payload_fields": ["outcome", "side"], "select": [selected_pair]},
            }
        }
        interface = MockEventsInterface(
            num_events=8, event_payload="multi value", event_extraction_configuration=configuration
        )

        assert interface.get_event_type_source_ids() == ["choices_1_right"]
        np.testing.assert_allclose(interface.get_event_times("choices_1_right"), [0.4, 0.8])

    def test_missing_value_gets_an_event_type_of_its_own(self):
        # The amplitude of events 5 and 6 is NaN; both go to one event type, though NaN is not equal to itself.
        configuration = {
            "choices": {"event_source": "events", "separation": {"by_payload_fields": ["amplitude"], "select": "all"}}
        }
        interface = MockEventsInterface(
            num_events=6, event_payload="multi value", event_extraction_configuration=configuration
        )

        nwbfile = interface.create_nwbfile()
        assert set(nwbfile.events) == {"Choices0.0", "Choices1.0", "Choices2.0", "Choices3.0", "ChoicesMissing"}
        table = nwbfile.get_events_table("ChoicesMissing")
        np.testing.assert_allclose(table["timestamp"][:], [0.5, 0.6])
        np.testing.assert_array_equal(table["amplitude"][:], [np.nan, np.nan])

    def test_declared_missing_value_gets_the_missing_event_type(self):
        # The side of events 3 and 4 is "right", declared here as the value that stands for a missing one.
        configuration = {
            "choices": {"event_source": "events", "separation": {"by_payload_fields": ["side"], "select": "all"}}
        }
        interface = MockEventsInterface(
            num_events=6,
            event_payload="multi value",
            event_extraction_configuration=configuration,
            missing_values={"side": "right"},
        )

        nwbfile = interface.create_nwbfile()
        assert set(nwbfile.events) == {"ChoicesLeft", "ChoicesMissing"}
        table = nwbfile.get_events_table("ChoicesMissing")
        np.testing.assert_allclose(table["timestamp"][:], [0.3, 0.4])

    def test_none_selects_the_missing_value_of_a_pair(self):
        selected_pair = {"outcome": 0, "amplitude": None}
        configuration = {
            "choices": {
                "event_source": "events",
                "separation": {"by_payload_fields": ["outcome", "amplitude"], "select": [selected_pair]},
            }
        }
        interface = MockEventsInterface(
            num_events=8, event_payload="multi value", event_extraction_configuration=configuration
        )

        nwbfile = interface.create_nwbfile()
        assert set(nwbfile.events) == {"Choices0Missing"}
        table = nwbfile.get_events_table("Choices0Missing")
        np.testing.assert_allclose(table["timestamp"][:], [0.5])

    def test_text_missing_and_missing_values_in_one_entry_raise(self):
        # Here the text "missing" is requested; a field that records it next to missing values raises the same way.
        configuration = {
            "choices": {
                "event_source": "events",
                "separation": {"by_payload_fields": ["side"], "select": ["missing", None]},
            }
        }
        expected_message = (
            "Event extraction entry 'choices' separates by 'side', where some occurrences have the text 'missing' "
            "and others have no value (None or NaN). Occurrences with no value get an event type ending in "
            "'_missing', so the two can't be told apart in one entry. Split it into two entries with the same "
            "settings as 'choices' except for the separation, for example:\n"
            "    'choices': 'separation': {'by_payload_fields': ['side'], 'select': ['missing']}\n"
            "    'choices_without_side': 'separation': {'by_payload_fields': ['side'], 'select': [None]}"
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_message)}\Z"):
            MockEventsInterface(num_events=6, event_payload="multi value", event_extraction_configuration=configuration)

    def test_entry_named_like_a_separated_type_raises(self):
        configuration = {
            "choices_1": {"event_source": "events"},
            "choices": {"event_source": "events", "separation": {"by_payload_fields": ["outcome"], "select": "all"}},
        }
        expected_error = (
            "Two event types get the identifier 'choices_1': entry 'choices_1' and entry 'choices' with "
            "{'outcome': 1}."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            MockEventsInterface(event_payload="multi value", event_extraction_configuration=configuration)

    def test_separation_without_select_raises(self):
        configuration = {"choices": {"event_source": "events", "separation": {"by_payload_fields": ["outcome"]}}}
        expected_error = (
            "Invalid event_extraction_configuration['choices']['separation']: 'select' is a required property"
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            MockEventsInterface(event_payload="multi value", event_extraction_configuration=configuration)


class TestEventSelection:
    """``event_selection`` in ``event_extraction_configuration``, applied by ``neuroconv.tools.events._separate_events``."""

    def test_basic_selection(self):
        """Selecting outcome 1 gives one event type, named by the entry, with the events of outcome 1.

        time       0.1   0.2   0.3   0.4   0.5   0.6   0.7   0.8
        outcome    0     1     0     1     0     1     0     1
        side       left  left  right right left  left  right right
        amplitude  0     1     2     3     NaN   NaN   6     7
        """
        configuration = {"no_go": {"event_source": "events", "event_selection": {"outcome": [1]}}}
        interface = MockEventsInterface(
            num_events=8, event_payload="multi value", event_extraction_configuration=configuration
        )

        nwbfile = interface.create_nwbfile()

        expected_table_names = {"NoGo"}
        table_names = set(nwbfile.events)
        assert table_names == expected_table_names

        table = nwbfile.get_events_table("NoGo")

        # The events whose outcome is 1.
        expected_timestamps = [0.2, 0.4, 0.6, 0.8]
        timestamps = table["timestamp"][:]
        np.testing.assert_allclose(timestamps, expected_timestamps)

        # The other payload fields come with the selected events.
        expected_sides = ["left", "right", "left", "right"]
        sides = list(table["side"][:])
        assert sides == expected_sides

    def test_select_two_possible_values(self):
        """Selecting amplitudes 0 and 7 keeps the events with either of them.

        time       0.1   0.2   0.3   0.4   0.5   0.6   0.7   0.8
        outcome    0     1     0     1     0     1     0     1
        side       left  left  right right left  left  right right
        amplitude  0     1     2     3     NaN   NaN   6     7
        """
        configuration = {"ends": {"event_source": "events", "event_selection": {"amplitude": [0.0, 7.0]}}}
        interface = MockEventsInterface(
            num_events=8, event_payload="multi value", event_extraction_configuration=configuration
        )

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("Ends")

        # The first event has amplitude 0 and the last amplitude 7.
        expected_timestamps = [0.1, 0.8]
        timestamps = table["timestamp"][:]
        np.testing.assert_allclose(timestamps, expected_timestamps)

    def test_select_values_from_two_fields(self):
        """Selecting outcome 1 and side right keeps the events with both.

        time       0.1   0.2   0.3   0.4   0.5   0.6   0.7   0.8
        outcome    0     1     0     1     0     1     0     1
        side       left  left  right right left  left  right right
        amplitude  0     1     2     3     NaN   NaN   6     7

        Two fields work as an intersection, so an event is kept only if it matches every field. A union across
        fields can be written as one entry per field, but an intersection has no other way to be written. The
        union needed in practice is within one field, and the list of values already gives it.
        """
        configuration = {
            "no_go_right": {"event_source": "events", "event_selection": {"outcome": [1], "side": ["right"]}}
        }
        interface = MockEventsInterface(
            num_events=8, event_payload="multi value", event_extraction_configuration=configuration
        )

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("NoGoRight")

        # The events whose outcome is 1 and whose side is right.
        expected_timestamps = [0.4, 0.8]
        timestamps = table["timestamp"][:]
        np.testing.assert_allclose(timestamps, expected_timestamps)

    def test_select_none_fetches_missing_values(self):
        """Selecting None keeps the events with no value, whichever way the field stores it.

        time       0.1   0.2   0.3   0.4   0.5   0.6   0.7   0.8
        outcome    0     1     0     1     0     1     0     1
        side       left  left  right right left  left  right right
        amplitude  0     1     2     3     NaN   NaN   6     7

        The float field ``amplitude`` stores a missing value as NaN. The integer field ``outcome`` cannot hold NaN,
        so here outcome 0 is declared in ``missing_values`` as the value that stands for a missing one.
        """
        configuration = {
            "no_amplitude": {"event_source": "events", "event_selection": {"amplitude": [None]}},
            "no_outcome": {"event_source": "events", "event_selection": {"outcome": [None]}},
        }
        interface = MockEventsInterface(
            num_events=8,
            event_payload="multi value",
            event_extraction_configuration=configuration,
            missing_values={"outcome": 0},
        )

        nwbfile = interface.create_nwbfile()

        # The amplitude of the fifth and sixth events is NaN.
        expected_no_amplitude_timestamps = [0.5, 0.6]
        no_amplitude_timestamps = nwbfile.get_events_table("NoAmplitude")["timestamp"][:]
        np.testing.assert_allclose(no_amplitude_timestamps, expected_no_amplitude_timestamps)

        # The events whose outcome is the declared missing value 0.
        expected_no_outcome_timestamps = [0.1, 0.3, 0.5, 0.7]
        no_outcome_timestamps = nwbfile.get_events_table("NoOutcome")["timestamp"][:]
        np.testing.assert_allclose(no_outcome_timestamps, expected_no_outcome_timestamps)

    def test_select_value_that_never_occurs(self):
        """Selecting outcome 2, which no event has, gives an empty table.

        time       0.1   0.2   0.3   0.4   0.5   0.6   0.7   0.8
        outcome    0     1     0     1     0     1     0     1
        side       left  left  right right left  left  right right
        amplitude  0     1     2     3     NaN   NaN   6     7
        """
        configuration = {
            "outcome_with_non_existent_value": {"event_source": "events", "event_selection": {"outcome": [2]}}
        }
        interface = MockEventsInterface(
            num_events=8, event_payload="multi value", event_extraction_configuration=configuration
        )

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("OutcomeWithNonExistentValue")

        # No event has outcome 2.
        expected_number_of_rows = 0
        number_of_rows = len(table)
        assert number_of_rows == expected_number_of_rows

    def test_selection_applies_to_the_detected_events(self):
        """Selecting lines_code 1 keeps the events marked x.

        time        0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1
        line 0       0   1   1   0   0   1   1   0   0   1   1   0
        line 1       0   0   0   1   1   1   1   1   0   0   0   0
        lines_code   0   1   1   2   2   3   3   2   0   1   1   0
        events           *       *       *       *   *   *       *
        select           x                               x
        """
        configuration = {
            "lines_code_1": {
                "event_source": "digital_port",
                "event_detection": {"lines": [0, 1], "on_code_change": {}},
                "event_selection": {"lines_code": [1]},
            }
        }
        interface = MockEventsInterface(event_extraction_configuration=configuration)

        nwbfile = interface.create_nwbfile()
        table = nwbfile.get_events_table("LinesCode1")

        expected_timestamps = [0.1, 0.9]
        timestamps = table["timestamp"][:]
        np.testing.assert_allclose(timestamps, expected_timestamps)

    def test_bare_value_raises(self):
        configuration = {"no_go": {"event_source": "events", "event_selection": {"outcome": 1}}}

        expected_error = (
            "Invalid event_extraction_configuration['no_go']['event_selection']['outcome']: 1 is not of type 'array'"
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            MockEventsInterface(event_payload="multi value", event_extraction_configuration=configuration)

    def test_empty_list_raises(self):
        configuration = {"no_go": {"event_source": "events", "event_selection": {"outcome": []}}}

        expected_error = (
            "Invalid event_extraction_configuration['no_go']['event_selection']['outcome']: [] should be non-empty"
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            MockEventsInterface(event_payload="multi value", event_extraction_configuration=configuration)

    def test_selection_and_separation_in_one_entry_raise(self):
        configuration = {
            "choices": {
                "event_source": "events",
                "event_selection": {"outcome": [1]},
                "separation": {"by_payload_fields": ["side"], "select": "all"},
            }
        }

        expected_error = (
            "Event extraction entry 'choices' sets both 'event_selection' and 'separation'. An entry with "
            "'event_selection' is one event type, so it takes no 'separation'."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            MockEventsInterface(event_payload="multi value", event_extraction_configuration=configuration)


class TestColumnFilledBySeveralEventTypes:
    """A value column shared across event types pooled into one ``EventsTable`` (issue #1786).

    All single-interface: one ``MockEventsInterface`` whose event types route to one table via a shared
    ``table_metadata_key`` and each declare the same ``column_name``. Identical declarations merge into one
    column filled from every type's rows; declarations that genuinely conflict (different description, or
    the same code mapped to different meanings) raise. Each test spells out its own metadata in full so it
    reads on its own.
    """

    def test_shared_column_across_merged_event_types(self):
        # The #1786 repro: two event types pooled into one table both write the same column_name
        # ("outcome") with identical specs. That is one shared column, filled from both types' rows, not a
        # collision. Formerly this tripped a uniqueness assert; now it merges.
        interface = MockEventsInterface(num_event_types=2, num_events=2, event_payload="single value")
        metadata = {
            "Events": {
                "EventTables": {"pooled": {"table_name": "Pooled", "description": "Pooled events."}},
                "mock_events": {
                    "event_types": {
                        "events_0": {
                            "event_name": "left",
                            "event_description": "Left events.",
                            "table_metadata_key": "pooled",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "column_categories": {
                                        "labels": {0: "go", 1: "no_go"},
                                        "meanings": {0: "A go outcome.", 1: "A no-go outcome."},
                                    },
                                }
                            },
                        },
                        "events_1": {
                            "event_name": "right",
                            "event_description": "Right events.",
                            "table_metadata_key": "pooled",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "column_categories": {
                                        "labels": {0: "go", 1: "no_go"},
                                        "meanings": {0: "A go outcome.", 1: "A no-go outcome."},
                                    },
                                }
                            },
                        },
                    }
                },
            }
        }
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("Pooled")
        # A single shared column, not outcome_0 / outcome_1.
        assert set(events.colnames) == {"timestamp", "event_type", "outcome"}
        assert len(events) == 4
        assert list(events["timestamp"][:]) == pytest.approx([0.1, 0.2, 0.3, 0.4])
        assert list(events["event_type"][:]) == ["left", "right", "left", "right"]
        # Every row is filled from its own type; no fill-value gaps ("" would mark an unowned row).
        assert list(events["outcome"][:]) == ["go", "go", "no_go", "no_go"]
        # Exactly one MeaningsTable for the shared column, created once.
        assert set(events.meanings_tables.keys()) == {"event_type_meanings", "outcome_meanings"}
        value_to_meaning = dict(
            zip(
                events.meanings_tables["outcome_meanings"]["value"][:],
                events.meanings_tables["outcome_meanings"]["meaning"][:],
            )
        )
        assert value_to_meaning == {"go": "A go outcome.", "no_go": "A no-go outcome."}

    def test_shared_column_with_conflicting_meanings_raises(self):
        # Same column_name and the same label "go", but the two types explain it with different meanings.
        # One MeaningsTable cannot map "go" to two meanings, so this must raise. (Two types giving the same
        # raw code different labels is NOT a conflict, codes are per-source; only a shared label with two
        # meanings is.)
        interface = MockEventsInterface(num_event_types=2, num_events=2, event_payload="single value")
        metadata = {
            "Events": {
                "EventTables": {"pooled": {"table_name": "Pooled", "description": "Pooled events."}},
                "mock_events": {
                    "event_types": {
                        "events_0": {
                            "event_name": "left",
                            "event_description": "Left events.",
                            "table_metadata_key": "pooled",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "column_categories": {
                                        "labels": {0: "go", 1: "no_go"},
                                        "meanings": {0: "went", 1: "withheld"},
                                    },
                                }
                            },
                        },
                        "events_1": {
                            "event_name": "right",
                            "event_description": "Right events.",
                            "table_metadata_key": "pooled",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "column_categories": {
                                        "labels": {0: "go", 1: "no_go"},
                                        "meanings": {0: "proceeded", 1: "withheld"},  # "go" means something else
                                    },
                                }
                            },
                        },
                    }
                },
            }
        }
        expected_error = (
            "Event types 'left' (interface 'mock_events') and 'right' (interface 'mock_events') disagree on "
            "column 'outcome' in the shared events table 'Pooled': label 'go' means 'went' vs 'proceeded'"
        )
        with pytest.raises(ValueError, match=re.escape(expected_error)):
            interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=metadata)

    def test_shared_column_with_conflicting_description_raises(self):
        # Same column_name and categories, but the two types describe it differently. Merging would have to
        # silently drop one description, so it must raise.
        interface = MockEventsInterface(num_event_types=2, num_events=2, event_payload="single value")
        metadata = {
            "Events": {
                "EventTables": {"pooled": {"table_name": "Pooled", "description": "Pooled events."}},
                "mock_events": {
                    "event_types": {
                        "events_0": {
                            "event_name": "left",
                            "event_description": "Left events.",
                            "table_metadata_key": "pooled",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "description": "Outcome of the left port.",
                                    "column_categories": {"labels": {0: "go", 1: "no_go"}},
                                }
                            },
                        },
                        "events_1": {
                            "event_name": "right",
                            "event_description": "Right events.",
                            "table_metadata_key": "pooled",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "description": "Outcome of the right port.",
                                    "column_categories": {"labels": {0: "go", 1: "no_go"}},
                                }
                            },
                        },
                    }
                },
            }
        }
        expected_error = (
            "Event types 'left' (interface 'mock_events') and 'right' (interface 'mock_events') disagree on "
            "column 'outcome' in the shared events table 'Pooled': description 'Outcome of the left port.' vs "
            "'Outcome of the right port.'"
        )
        with pytest.raises(ValueError, match=re.escape(expected_error)):
            interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=metadata)

    def test_shared_column_reusing_a_code_with_different_labels_merges(self):
        # Two types share the "outcome" column and both use raw code 0, but map it to different labels
        # (go vs left). Codes are per-source, so this is a valid heterogeneous merge, not a conflict: each
        # type's rows render its own label and the column holds the union. Regression: this used to raise a
        # spurious "raw value 0 is labeled 'go' vs 'left'".
        interface = MockEventsInterface(num_event_types=2, num_events=2, event_payload="single value")
        metadata = {
            "Events": {
                "EventTables": {"pooled": {"table_name": "Pooled", "description": "Pooled events."}},
                "mock_events": {
                    "event_types": {
                        "events_0": {
                            "event_name": "left",
                            "event_description": "Left events.",
                            "table_metadata_key": "pooled",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "column_categories": {"labels": {0: "go", 1: "no_go"}},
                                }
                            },
                        },
                        "events_1": {
                            "event_name": "right",
                            "event_description": "Right events.",
                            "table_metadata_key": "pooled",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "column_categories": {"labels": {0: "left", 1: "right"}},
                                }
                            },
                        },
                    }
                },
            }
        }
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)  # must not raise

        events = nwbfile.get_events_table("Pooled")
        assert set(events.colnames) == {"timestamp", "event_type", "outcome"}
        # Each type renders its own label for its own rows; the column is the union of both vocabularies.
        assert list(events["outcome"][:]) == ["go", "left", "no_go", "right"]


class TestEventsAcrossInterfaces:
    """Events written by several interfaces into one shared ``EventsTable``, the converter-pipeline pattern.

    A converter (``NWBConverter``/``ConverterPipe``) adds each interface in turn by calling its
    ``add_to_nwbfile`` on the same file; these tests reproduce that by hand with two ``MockEventsInterface``
    instances (distinct ``metadata_key``) routing into one table via a shared ``table_metadata_key`` and a
    declared ``EventTables`` entry. The second interface appends to the table the first wrote, which is a
    different write path from the single-interface merges in ``TestMockEventsInterface``.
    """

    def test_merge_across_two_interfaces(self):
        # Two separate interface instances (distinct metadata_key) route their single type into one shared
        # table via the same table_metadata_key and a declared EventTables entry. The second interface
        # appends to the table the first wrote: its column is backfilled on the existing rows, the existing
        # column is filled on its own rows, the discriminator's MeaningsTable is extended, and the pooled
        # table is re-sorted so it is globally time-ordered regardless of which interface ran first.
        metadata_key_a = "events_a"
        metadata_key_b = "events_b"
        interface_a = MockEventsInterface(metadata_key=metadata_key_a, num_events=2, event_payload="single value")
        interface_b = MockEventsInterface(metadata_key=metadata_key_b, num_events=2, event_payload="single value")
        metadata = {
            "Events": {
                "EventTables": {"shared": {"table_name": "Trials", "description": "Trials from two systems."}},
                metadata_key_a: {
                    "event_types": {
                        "events": {
                            "event_name": "acquisition",
                            "event_description": "From the acquisition system.",
                            "table_metadata_key": "shared",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome_a",
                                    "column_categories": {"labels": {0: "go", 1: "no_go"}},
                                }
                            },
                        }
                    }
                },
                metadata_key_b: {
                    "event_types": {
                        "events": {
                            "event_name": "auxiliary",
                            "event_description": "From the auxiliary board.",
                            "table_metadata_key": "shared",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome_b",
                                    "column_categories": {"labels": {0: "go", 1: "no_go"}},
                                }
                            },
                        }
                    }
                },
            }
        }
        nwbfile = mock_NWBFile()
        interface_a.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        interface_b.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        # One shared table object, holding both interfaces' events.
        assert list(nwbfile.events.keys()) == ["Trials"]
        events = nwbfile.get_events_table("Trials")
        assert len(events) == 4
        assert set(events.colnames) == {"timestamp", "event_type", "outcome_a", "outcome_b"}
        # Globally time-sorted across interfaces (both fire at 0.1 and 0.2; stable order keeps A before B).
        assert list(events["timestamp"][:]) == pytest.approx([0.1, 0.1, 0.2, 0.2])
        assert list(events["event_type"][:]) == ["acquisition", "auxiliary", "acquisition", "auxiliary"]
        # Backfill: each interface's column is filled only on its own rows, "" elsewhere.
        assert list(events["outcome_a"][:]) == ["go", "", "no_go", ""]
        assert list(events["outcome_b"][:]) == ["", "go", "", "no_go"]
        # The discriminator's MeaningsTable was created by A and extended by B.
        event_type_meanings = events.meanings_tables["event_type_meanings"]
        value_to_meaning = dict(zip(event_type_meanings["value"][:], event_type_meanings["meaning"][:]))
        assert value_to_meaning == {
            "acquisition": "From the acquisition system.",
            "auxiliary": "From the auxiliary board.",
        }

    def test_shared_column_across_two_interfaces(self):
        # The cross-interface counterpart of TestColumnFilledBySeveralEventTypes.test_shared_column_across_merged_event_types:
        # both interfaces write the SAME column_name ("outcome") with identical categories. The second
        # interface appends to the first's column instead of getting its own, so it is one shared column
        # filled from both, not outcome_a / outcome_b with fill-value gaps.
        interface_a = MockEventsInterface(metadata_key="events_a", num_events=2, event_payload="single value")
        interface_b = MockEventsInterface(metadata_key="events_b", num_events=2, event_payload="single value")
        shared_outcome = {
            "column_name": "outcome",
            "column_categories": {
                "labels": {0: "go", 1: "no_go"},
                "meanings": {0: "A go outcome.", 1: "A no-go outcome."},
            },
        }
        metadata = {
            "Events": {
                "EventTables": {"shared": {"table_name": "Trials", "description": "Trials from two systems."}},
                "events_a": {
                    "event_types": {
                        "events": {
                            "event_name": "acquisition",
                            "event_description": "From the acquisition system.",
                            "table_metadata_key": "shared",
                            "columns": {"outcome": shared_outcome},
                        }
                    }
                },
                "events_b": {
                    "event_types": {
                        "events": {
                            "event_name": "auxiliary",
                            "event_description": "From the auxiliary board.",
                            "table_metadata_key": "shared",
                            "columns": {"outcome": dict(shared_outcome)},
                        }
                    }
                },
            }
        }
        nwbfile = mock_NWBFile()
        interface_a.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        interface_b.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("Trials")
        assert set(events.colnames) == {"timestamp", "event_type", "outcome"}
        assert len(events) == 4
        assert list(events["event_type"][:]) == ["acquisition", "auxiliary", "acquisition", "auxiliary"]
        # One shared column, every row filled from its own interface, no "" gaps.
        assert list(events["outcome"][:]) == ["go", "go", "no_go", "no_go"]
        # A created the outcome MeaningsTable; B reused it rather than duplicating.
        assert set(events.meanings_tables.keys()) == {"event_type_meanings", "outcome_meanings"}

    def test_unset_table_metadata_key_is_not_shared_across_interfaces(self):
        # An unset table_metadata_key defaults to each type's own event_type_source_id, a per-type handle,
        # NOT a shared table. Two solo types in different interfaces that both leave it unset are not a merge,
        # even though they happen to share the default source id "events". Each writes its own table named from
        # its event_name, with its own independent outcome column, so the differing labels are not a conflict.
        interface_a = MockEventsInterface(metadata_key="events_a", num_events=2, event_payload="single value")
        interface_b = MockEventsInterface(metadata_key="events_b", num_events=2, event_payload="single value")
        metadata = {
            "Events": {
                "events_a": {
                    "event_types": {
                        "events": {
                            "event_name": "left",
                            "event_description": "Left events.",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "column_categories": {"labels": {0: "go", 1: "no_go"}},
                                }
                            },
                        }
                    }
                },
                "events_b": {
                    "event_types": {
                        "events": {
                            "event_name": "right",
                            "event_description": "Right events.",
                            # Same column_name, different labels: a conflict ONLY if these shared a table.
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "column_categories": {"labels": {0: "left", 1: "right"}},
                                }
                            },
                        }
                    }
                },
            }
        }
        nwbfile = mock_NWBFile()
        interface_a.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        interface_b.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        # Two separate solo tables named from each type's event_name, not one merged table.
        assert set(nwbfile.events.keys()) == {"Left", "Right"}
        left = nwbfile.get_events_table("Left")
        right = nwbfile.get_events_table("Right")
        # A solo table has no event_type discriminator, and each carries its own independent outcome column.
        assert "event_type" not in left.colnames
        assert "event_type" not in right.colnames
        assert list(left["outcome"][:]) == ["go", "no_go"]
        assert list(right["outcome"][:]) == ["left", "right"]

    def test_cross_interface_conflicting_shared_column_errors(self):
        # Two interfaces route into one declared shared table and both write column "outcome", agreeing on the
        # label "go" but explaining it with different meanings. That is a genuine cross-interface conflict (one
        # MeaningsTable cannot map "go" two ways); the validator catches it up front (on the first interface's
        # write, before anything is added) with a message naming both types and their interfaces.
        interface_a = MockEventsInterface(metadata_key="events_a", num_events=2, event_payload="single value")
        interface_b = MockEventsInterface(metadata_key="events_b", num_events=2, event_payload="single value")
        metadata = {
            "Events": {
                "EventTables": {"shared": {"table_name": "Trials", "description": "Trials from two systems."}},
                "events_a": {
                    "event_types": {
                        "events": {
                            "event_name": "acquisition",
                            "event_description": "From the acquisition system.",
                            "table_metadata_key": "shared",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "column_categories": {
                                        "labels": {0: "go", 1: "no_go"},
                                        "meanings": {0: "went", 1: "withheld"},
                                    },
                                }
                            },
                        }
                    }
                },
                "events_b": {
                    "event_types": {
                        "events": {
                            "event_name": "auxiliary",
                            "event_description": "From the auxiliary board.",
                            "table_metadata_key": "shared",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "column_categories": {
                                        "labels": {0: "go", 1: "no_go"},
                                        "meanings": {0: "proceeded", 1: "withheld"},  # "go" means something else
                                    },
                                }
                            },
                        }
                    }
                },
            }
        }
        expected_error = (
            "Event types 'acquisition' (interface 'events_a') and 'auxiliary' (interface 'events_b') disagree "
            "on column 'outcome' in the shared events table 'Trials': label 'go' means 'went' vs 'proceeded'"
        )
        with pytest.raises(ValueError, match=re.escape(expected_error)):
            interface_a.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=metadata)

    def test_cross_interface_heterogeneous_shared_column_keeps_all_meanings(self):
        # Two interfaces write one shared "outcome" column. They agree on the codes they both declare (0, 1),
        # and interface B additionally declares a code A never does (2 -> "abort"). The declarations are
        # consistent on the intersection, so they merge; B's extra meaning must be added to the column's
        # MeaningsTable rather than dropped (the bug this fixes).
        interface_a = MockEventsInterface(metadata_key="events_a", num_events=2, event_payload="single value")
        interface_b = MockEventsInterface(metadata_key="events_b", num_events=2, event_payload="single value")
        shared_labels = {0: "go", 1: "no_go"}
        shared_meanings = {0: "A go outcome.", 1: "A no-go outcome."}
        metadata = {
            "Events": {
                "EventTables": {"shared": {"table_name": "Trials", "description": "Trials from two systems."}},
                "events_a": {
                    "event_types": {
                        "events": {
                            "event_name": "acquisition",
                            "event_description": "From the acquisition system.",
                            "table_metadata_key": "shared",
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "column_categories": {"labels": shared_labels, "meanings": shared_meanings},
                                }
                            },
                        }
                    }
                },
                "events_b": {
                    "event_types": {
                        "events": {
                            "event_name": "auxiliary",
                            "event_description": "From the auxiliary board.",
                            "table_metadata_key": "shared",
                            # Agrees on 0/1, adds 2 -> "abort" that A never declares.
                            "columns": {
                                "outcome": {
                                    "column_name": "outcome",
                                    "column_categories": {
                                        "labels": {**shared_labels, 2: "abort"},
                                        "meanings": {**shared_meanings, 2: "An aborted trial."},
                                    },
                                }
                            },
                        }
                    }
                },
            }
        }
        nwbfile = mock_NWBFile()
        interface_a.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        interface_b.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("Trials")
        # One MeaningsTable for the shared column, holding the union of both interfaces' meanings, including
        # B's "abort", which the old writer dropped because the column already existed when B appended.
        value_to_meaning = dict(
            zip(
                events.meanings_tables["outcome_meanings"]["value"][:],
                events.meanings_tables["outcome_meanings"]["meaning"][:],
            )
        )
        assert value_to_meaning == {
            "go": "A go outcome.",
            "no_go": "A no-go outcome.",
            "abort": "An aborted trial.",
        }

    def test_combining_into_an_existing_single_type_table_errors(self):
        # An interface writes its one event type as its own table "Trials" without knowing the table will be
        # shared (it was handed only its own metadata). A second interface then arrives with metadata that
        # declares "Trials" as a shared table and routes its type there. The existing "Trials" has no
        # event_type column and its rows' type was never recorded, so combining errors rather than mislabeling
        # those rows. This only arises with partial metadata; a converter hands every interface the merged
        # metadata, so the first writer would build "Trials" as a shared table from the start.
        interface_a = MockEventsInterface(metadata_key="events_a", num_events=2, event_payload="timestamps only")
        interface_b = MockEventsInterface(metadata_key="events_b", num_events=2, event_payload="timestamps only")
        nwbfile = mock_NWBFile()

        metadata_a = interface_a.get_metadata()
        metadata_a["Events"]["events_a"]["event_types"]["events"]["event_name"] = "Trials"
        interface_a.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata_a)  # writes a single-type table "Trials"

        metadata_b = interface_b.get_metadata()
        metadata_b["Events"]["EventTables"] = {"shared": {"table_name": "Trials", "description": "Trials."}}
        metadata_b["Events"]["events_b"]["event_types"]["events"]["table_metadata_key"] = "shared"
        expected_error = "already exists but holds a single event type"
        with pytest.raises(ValueError, match=re.escape(expected_error)):
            interface_b.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata_b)


class TestEventsTemporalAlignment:
    """Gross temporal alignment on ``BaseEventsInterface``: ``interface.temporal_alignment.shift_times`` offsets event times at write.

    The mock's single "events" type has native timestamps ``[0.1, 0.2, 0.3, 0.4]`` (``[0.1, 0.2, 0.3]`` at
    ``num_events=3``), so two interfaces built the same way sit on top of each other until one is shifted.
    """

    def test_unshifted_events_are_written_at_native_times(self):
        interface = MockEventsInterface()
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)
        written = np.asarray(nwbfile.get_events_table("Events")["timestamp"][:])
        np.testing.assert_allclose(written, [0.1, 0.2, 0.3, 0.4])

    def test_shift_times_offsets_written_timestamps_and_accumulates(self):
        # Relative and rigid: repeated shifts sum, and the written events move by the total.
        interface = MockEventsInterface()
        interface.temporal_alignment.shift_times(1.0)
        interface.temporal_alignment.shift_times(0.5)
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)
        written = np.asarray(nwbfile.get_events_table("Events")["timestamp"][:])
        np.testing.assert_allclose(written, [1.6, 1.7, 1.8, 1.9])

    def test_shift_preserves_durations(self):
        # A shift moves timestamps but leaves each event's duration unchanged.
        interface = MockEventsInterface(event_extent="event with duration")
        interface.temporal_alignment.shift_times(5.0)
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)
        events = nwbfile.get_events_table("Events")
        np.testing.assert_allclose(np.asarray(events["timestamp"][:]), [5.1, 5.2, 5.3, 5.4])
        np.testing.assert_allclose(np.asarray(events["duration"][:]), [0.05, 0.05, 0.05, 0.05])

    def test_merged_table_is_time_sorted_on_aligned_times(self):
        # The cross-interface counterpart of TestMockEventsInterface.test_merged_table_is_time_sorted, and the
        # only case where two different offsets meet: two systems pooling their events into one shared table,
        # the second one shifted onto the first one's clock. Both interfaces fire at the same native times, so
        # unshifted they land on top of each other and the table falls back to insertion order, A's block then
        # B's (asserted in TestEventsAcrossInterfaces.test_merge_across_two_interfaces). The interleaving below
        # can therefore only come from the offset: the end-of-write re-sort has to see aligned times, which is
        # what a single-interface shift cannot pin, since a rigid shift never reorders a stream against itself.
        interface_a = MockEventsInterface(metadata_key="events_a", num_events=3, event_payload="timestamps only")
        interface_b = MockEventsInterface(metadata_key="events_b", num_events=3, event_payload="timestamps only")
        interface_b.temporal_alignment.shift_times(0.15)  # B's clock started 0.15 s after A's
        metadata = {
            "Events": {
                "EventTables": {"shared": {"table_name": "Trials", "description": "Trials from two systems."}},
                "events_a": {
                    "event_types": {
                        "events": {
                            "event_name": "acquisition",
                            "event_description": "From the acquisition system.",
                            "table_metadata_key": "shared",
                        }
                    }
                },
                "events_b": {
                    "event_types": {
                        "events": {
                            "event_name": "auxiliary",
                            "event_description": "From the auxiliary board.",
                            "table_metadata_key": "shared",
                        }
                    }
                },
            }
        }
        nwbfile = mock_NWBFile()
        interface_a.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        interface_b.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        events = nwbfile.get_events_table("Trials")
        # A stays at 0.1/0.2/0.3, B is written at 0.25/0.35/0.45, and the two interleave into one timeline.
        written = np.asarray(events["timestamp"][:])
        np.testing.assert_allclose(written, [0.1, 0.2, 0.25, 0.3, 0.35, 0.45])
        # Each row crossed the sort as a unit, so event_type still says which system fired when.
        assert list(events["event_type"][:]) == [
            "acquisition",
            "acquisition",
            "auxiliary",
            "acquisition",
            "auxiliary",
            "auxiliary",
        ]


class TestGetEventTimes:
    """``get_event_times``, the read-only query for events a caller wants to read rather than write.

    A camera's frame-out pulse or an alignment pulse is configured like any other event type; the query
    hands back its times so another stream can be aligned against them. It is base-class behaviour, so it
    works the same on a pre-extracted source as on a signal-encoded one, and there is no second place to
    state a reading, which is what makes the array it returns the array the writer writes.
    """

    def test_returns_the_onsets_the_writer_writes(self):
        """The property the single path buys: the query cannot disagree with the file."""
        interface = MockEventsInterface()

        queried_timestamps = interface.get_event_times(event_type_source_id="events")
        expected_timestamps = [0.1, 0.2, 0.3, 0.4]
        np.testing.assert_allclose(queried_timestamps, expected_timestamps)

        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        written_timestamps = np.asarray(nwbfile.get_events_table("Events")["timestamp"][:])
        np.testing.assert_allclose(queried_timestamps, written_timestamps)

    def test_answers_on_the_interfaces_current_clock(self):
        """Shifted times, not native ones, so the events can be the input to another stream's alignment."""
        interface = MockEventsInterface()
        interface.temporal_alignment.shift_times(5.0)

        shifted_timestamps = interface.get_event_times(event_type_source_id="events")
        expected_timestamps = [5.1, 5.2, 5.3, 5.4]

        np.testing.assert_allclose(shifted_timestamps, expected_timestamps)

    def test_lists_the_event_types_it_reads(self):
        """The handles the query takes, since a derived identifier is not guessable."""
        interface = MockEventsInterface(num_event_types=3)

        event_type_source_ids = interface.get_event_type_source_ids()
        expected_event_type_source_ids = ["events_0", "events_1", "events_2"]

        assert event_type_source_ids == expected_event_type_source_ids
        for event_type_source_id in event_type_source_ids:
            assert interface.get_event_times(event_type_source_id=event_type_source_id).size == 4

    def test_an_event_type_that_is_not_read_raises_naming_the_ones_that_are(self):
        interface = MockEventsInterface(num_event_types=2)
        expected_error = (
            "No event type 'camera' in MockEventsInterface. This interface reads ['events_0', 'events_1'], "
            "which get_event_type_source_ids lists."
        )

        with pytest.raises(KeyError, match=re.escape(expected_error)):
            interface.get_event_times(event_type_source_id="camera")

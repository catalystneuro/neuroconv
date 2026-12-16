.. _events_metadata_structure:

Events Metadata Structure
=========================

This document describes the dict-based events metadata system in NeuroConv, used by the
discrete-events interfaces (TTL lines, strobes, epocs, markers). It is intended as a reference for
developers contributing new events interfaces or modifying existing ones, and to document the design
decisions behind the format.

A discrete event is a timestamp with an optional payload (a code, a category, a measurement),
produced by an acquisition system such as a TDT store, a NIDQ line, or a marker channel. A single
source file may contain more than one **event type** (a licking behavior, a frame start, a photodiode
turning on), so an interface can expose multiple event types; and an experiment may record events
with several acquisition systems at once, so a conversion can run multiple events interfaces
together. The purpose of the events metadata dict is to let the user specify how the data and
metadata is written under such various configurations.

For user-facing instructions on annotating events, see :ref:`annotate_events_metadata`.

Throughout this document, ``event_type_id`` is the string an interface uses to
identify a type of event (licking, a camera frame onset, a reward). It may be a human-readable
label, a code, or a store or line name (e.g. a TDT store ``PtAB``). When the
user supplies an ``event_extraction_configuration``, each key in that dictionary is an
``event_type_id`` (see :ref:`extract_events_from_signals`).

Design Principles
-----------------

.. TODO
   Explain why default extraction omits quiet inputs and an explicit request preserves a type
   with zero matches. An unused connector and a monitored sensor with no detections can look
   identical. Only the experimenter knows which zeros matter. Show what separate and shared
   tables preserve and why a missing table alone cannot distinguish observed absence from
   absence of observation.

The events metadata system follows the same core principles as every modality (see
:ref:`metadata_principles`), specialized to discrete events:

1. **Dictionary-Based Organization.** Everything lives under ``metadata["Events"]``, dict-keyed at
   every level: each interface is namespaced by its ``metadata_key``, each event type within it by
   its ``event_type_id`` under an ``event_types`` block.
   Each event type carries a required ``event_name`` and an optional
   ``event_description``, and optionally a ``table_metadata_key`` naming a shared output table it
   joins. Keying every level lets several interfaces run in one conversion without clashing, and is
   consistent with the rest of the NeuroConv metadata.

   .. code-block:: python

       metadata["Events"] = {
           "behavioral_session": {                       # an interface, keyed by its metadata_key
               "event_types": {
                   "licking": {                          # an event type, keyed by its event_type_id
                       "event_name": "licking",           # names its own table (CamelCased -> "Licking")
                       "event_description": "Lick detections.",
                       "columns": {                      # value columns, keyed by field_source_id
                           "port": {"column_name": "lick", "description": "Lick detections."},
                       },
                   },
                   "frame_start": {                      # a second event type in the same interface
                       "event_name": "frame_start",
                       "event_description": "Camera frame-start pulses.",
                   },                                    # a bare marker: no columns
               },
           },
       }

   The keys are detailed in :ref:`The metadata_key Parameter <events_metadata_key_param>`,
   :ref:`The event_type_id <events_event_type_id>`, and :ref:`The table_metadata_key
   <events_handling_tables>`.

2. **Each event type produces its own table by default.**
   The table is named and described from the event type's ``event_name``
   (CamelCased) and ``event_description``, with no ``EventTables`` entry needed. A global
   ``EventTables`` block (at the top level of ``metadata["Events"]``, not under any interface) lets
   several interfaces **share** a table, and when present it has the last word on
   that table's name and description. See :ref:`The table_metadata_key <events_handling_tables>`.

3. **Categorical columns define their own labels and meanings.** Use ``column_categories`` to set
   the ``labels`` shown for each raw value and the optional ``meanings`` that become a ``MeaningsTable``.
   See :ref:`The event_type_id <events_event_type_id>`.

Metadata Structure Overview
---------------------------

The complete events metadata structure, with two interfaces (a TDT tank and a SpikeGLX NIDQ stream)
and a mix of solo and shared-table layouts. The solo types (``PtAB``, ``XD0``) name their own tables
from ``event_name``, so they need no ``EventTables`` entry; only the shared ``behavior`` table (pooled
across both interfaces) is declared in ``EventTables``. Store names and values are real: ``PtAB`` port
codes and the constant ``PC0_`` strobe value are from TDT demo tanks.

Here the user chose ``XD0`` and ``XD1`` as the ``event_type_id`` values for lines 0 and 1 of the
same NIDQ word, ``XD0``. The user also omitted the line columns and the constant ``strobe`` column
of ``PC0_`` from the metadata.

.. code-block:: python

    metadata["Events"] = {

        "EventTables": {                              # GLOBAL: table declarations shared across interfaces
            "behavior": {
                "table_name": "BehavioralEvents",     # the NWB object name (CamelCase)
                "description": "Rewards and trial starts sharing one table across interfaces.",
            },
        },

        "tdt_session": {                              # interface 1 (a TDT tank), keyed by its metadata_key
            "event_types": {
                "PtAB": {                             # one entry per event_type_id (a TDT epoc store code)
                    "event_name": "port_entries",      # solo: names its own table -> "PortEntries"
                    "event_description": "Nose-poke port entries, coded by port.",
                    "columns": {
                        "strobe": {                   # one value column, keyed by field_source_id
                            "column_name": "port_entry",
                            "description": "Nose-poke port entry, coded by port.",
                            "column_categories": {
                                # keys are the raw strobe values the hardware latched (TDT port codes)
                                "labels":   {64959: "left", 65023: "center", 65535: "right"},
                                "meanings": {64959: "left port entry", 65023: "center port entry", 65535: "right port entry"},
                            },
                        },
                    },
                },
                "PC0_": {                             # a second store, with a constant strobe value of 1.0
                    "event_name": "reward",            # its label in the shared table's event_type column
                    "event_description": "Reward delivery.",
                    "table_metadata_key": "behavior",       # pooled into the shared table
                },                                    # the duration is kept even without value columns
            },
        },

        "nidq_session": {                            # interface 2 (a SpikeGLX NIDQ stream)
            "event_types": {
                "XD1": {                              # the configured event_type_id for line 1
                    "event_name": "trial_start",
                    "event_description": "Trial-start pulse.",
                    "table_metadata_key": "behavior",       # pooled into the same shared table
                },
                "XD0": {
                    "event_name": "camera_frame",      # solo: names its own table -> "CameraFrame"
                    "event_description": "Camera exposure pulses.",
                },
            },
        },
    }


.. _events_metadata_key_param:

The metadata_key Parameter
--------------------------

Events interfaces accept a ``metadata_key`` string parameter that selects the interface's ``event_types``
block. It is **keyword-only** and defaults to ``None``.

.. code-block:: python

    class SomeEventsInterface(BaseEventsInterface):
        def __init__(self, *, metadata_key: Optional[str] = None, **source_data):
            self.metadata_key = metadata_key or "some_events"
            ...

When ``None``, the interface supplies its default key. For example, the TDT and SpikeGLX NIDQ
interfaces use ``"tdt_events"`` and ``"spikeglx_nidq"``, respectively. When two instances of the
*same* interface share a converter, give each a distinct ``metadata_key``. See
:ref:`metadata_key_naming` for the cross-modality rule.

Its **role is disambiguation across interfaces**: every interface's columns live under its own
``metadata_key``, so two interfaces can expose the same ``event_type_id`` (two tanks both with a
store ``PtAB``, two boards both with a line ``XD0``) and never collide, because the full address
includes the namespace: ``metadata["Events"][metadata_key]["event_types"][event_type_id]``.
The NWB table names must still be distinct unless the types share a table.

An interface's event types are nested inside an ``event_types`` block (rather than sitting directly
under the ``metadata_key``), which reserves the per-interface block so another kind of per-interface
data could be added alongside the event types in the future without reshaping the dict.


.. _events_event_metadata_key:
.. _events_event_type_id:

The event_type_id
-----------------

Inside an interface's ``event_types`` block, each event type is keyed by its ``event_type_id``.
It is **what you use to reach and edit one event type's
metadata**, and its entry holds the type's name and description, its (optional) table routing, and its
value columns:

.. code-block:: python

    metadata["Events"]["behavioral_session"]["event_types"]["licking"] = {
        "event_name": "licking",                # the type's name (see the dual role below)
        "event_description": "Lick detections, left or right port.",
        "columns": {                            # value columns, keyed by field_source_id
            "port": {
                "column_name": "lick",          # the column header in the output table
                "description": "Lick detections, left or right port.",
                "column_categories": {          # present only for a categorical column
                    "labels":   {1: "left", 2: "right"},
                    "meanings": {1: "left lick", 2: "right lick"},
                },
            },
        },
    }

Use the identifiers returned by ``get_event_type_ids()`` as the keys in both
``_get_events_data_dict()`` and the ``event_types`` metadata. Editing ``event_name`` or
``table_metadata_key`` leaves the identifier unchanged. In the overview above,
``get_event_times("PtAB")`` still returns the port entry times after the user names the
event ``"port_entries"``.

An entry holds:

- ``event_name`` (required) and ``event_description`` (optional) , the type's name and description.
  Interfaces often seed ``event_name`` from the ``event_type_id`` and omit ``event_description``
  when the source carries none. They have a **dual role by layout**: when the type has
  its own table (the default), ``event_name`` becomes that table's NWB object name (CamelCased) and
  ``event_description`` its table description; when the type is pooled into a shared table (a merge),
  ``event_name`` becomes the type's label in that table's ``event_type`` discriminator column and
  ``event_description`` the meaning of that label in the column's ``MeaningsTable``.
- ``table_metadata_key`` (optional) , which output table the event type is written into; defaults to
  the ``event_type_id`` so the type gets its own table (see :ref:`The
  table_metadata_key <events_handling_tables>`).
- ``columns`` , the value columns of the event type, keyed by ``field_source_id``. An absent or empty
  ``columns`` map omits the payload. The timestamps and any durations are still written.

``get_metadata()`` should declare every payload field in ``columns``. To omit a field, the user
removes its entry. To rename it, the user changes ``column_name`` and keeps the original key.
The writer skips omitted fields without warning. Check the default columns in the interface's
conversion tests. A key naming a field absent from the payload raises an error.

Each column entry holds:

- ``column_name`` (required), the column header in the output table.
  It also decides whether event types pooled into one table
  share a column or get one each (see :ref:`Role of column_name when merging <events_shared_column>`).
- ``description`` (optional) , a free-text description of the column, written as its ``VectorData``
  description in the output table.
- ``column_categories`` , the column's value vocabulary (see below); present only for a categorical
  column.

The column's value vocabulary is ``column_categories``:

- **Presence means categorical.** ``column_categories = {labels, meanings}`` declares the column's
  values. The **keys of both maps are the raw values the source emits** (a TDT strobe value, a
  decoded code, a line state, e.g. the port codes ``64959/65023/65535`` above). ``labels`` map each
  raw value to a display label, and ``meanings`` map each raw value to a description. Supply a label
  for every categorical value written. ``meanings`` are optional.
- **Absence means not categorical.** Omit ``column_categories`` and a numeric column retains its
  raw values and a string column is free-text.

.. _events_handling_tables:

The table_metadata_key
----------------------

``table_metadata_key`` identifies an output table. Unlike the other keys (which *nest* metadata under
them), this one is a **reference**: an event type names, in its ``table_metadata_key`` field, the
table it is written into. It is **optional** and defaults to the ``event_type_id``, so by
default each event type routes to its own table.

A **solo** event type (the only one routing to its table) needs no ``EventTables`` entry at all: the
writer names and describes its table from the type's ``event_name`` (CamelCased) and
``event_description``. Within one interface, several types can **share** a ``table_metadata_key``
without an ``EventTables`` entry. The table then takes its name from that key (CamelCased) and has
an empty description. To name and describe it explicitly, declare it in the global ``EventTables``
block, at the top level of ``metadata["Events"]`` (separate from any interface's block):

.. code-block:: python

    metadata["Events"]["EventTables"] = {
        "behavior": {"table_name": "BehavioralEvents", "description": "Rewards and trial starts."},
    }

``EventTables`` is the only reserved key under ``metadata["Events"]`` (every other top-level key is an
interface ``metadata_key``). Each entry's ``table_name`` is the NWB object name (CamelCase) of the
output ``EventsTable``, and its key is the ``table_metadata_key`` that event types point at. When an
``EventTables`` entry is present it has the **last word** on the table's name and description,
overriding what a solo type would otherwise derive. Both ``table_name`` and ``description`` are required.

By default each event type gets its own table with no edits. To put several event types in one table
instead, **share by linking**: point each one's ``table_metadata_key`` at one shared key, and declare
that key in ``EventTables`` to name the pooled table; see :ref:`annotate_events_shared_table` for a
worked example. To share across interfaces, declare the table before the first interface writes
so that it records the type of each row even if it contributes only one event type. The
writer pools the shared types' events into one **time-sorted** table and adds an ``event_type``
discriminator column holding each row's ``event_name`` (with a ``MeaningsTable`` mapping those names
to their ``event_description``, for the types that carry one), so a bare marker (which adds no value column) keeps its identity; each
event type contributes only the value columns it carries, filled on its own rows and empty on the
others.

Keep empty tables for explicitly requested event types
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Only the experimenter knows which events were expected. An explicit configuration communicates
that expectation to NeuroConv, making the absence of matching events a meaningful result.

Without that expectation, NeuroConv cannot distinguish an unused connector from a functioning
sensor that detected no events. By default, sampled digital lines with no changes get no table.

For a valid request with no matches, keep the type in ``event_types`` and return its ``_EventsData``
with typed empty arrays. A separate table with zero rows records that no events matched the
requested rule.

In a shared table, a type with zero matches has no rows to carry its name in ``event_type``.
The ``event_type_meanings`` table includes it if it has a nonempty ``event_description``.
Only described types appear there. Use a separate table when the zero must be visible from
the row count alone.

.. _events_multi_value:

Handling events with multiple values per event
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In most acquisition systems an event is either a **pure timestamp** (a bare marker, e.g. a TTL pulse
or a reward) or a timestamp with a **single value** (a code or label, e.g. a port code). Both write
straightforwardly. Every event table has a built-in ``timestamp`` column, so a pure timestamp needs
no value column at all, it is just an ``EventsTable`` with its ``timestamp`` column and nothing else
(empty ``columns``). A single value adds one value column alongside ``timestamp`` (one ``columns``
entry).

For an event with a duration, the table also has a ``duration`` column. Both ``timestamp`` and
``duration`` are in seconds. An interval with an unknown end keeps its onset and has a ``NaN``
duration.

Some events, though, carry **more than one value per occurrence** (a structured payload, e.g. a
Spike2 TextMark tagged with both a numeric ``marker`` code and a ``text`` string). Here each field is
its own ``columns`` entry, keyed by its ``field_source_id`` (the field name in the event's payload),
all under the one event type. In the following examples, ``event_types`` is the interface's
``event_types`` dictionary.

.. code-block:: python

    # one event type, two fields -> two columns on one table
    event_types["TextMark"] = {
        "event_name": "TextMark",
        "table_metadata_key": "textmark",
        "columns": {
            "marker": {"column_name": "marker"},
            "text":   {"column_name": "text"},
        },
    }

Because the fields come from the *same* event, they share its timestamps and the columns sit on the
same rows of one table. Each field is named and described independently (its own ``column_name`` /
``description`` / ``column_categories``).

A single field can also carry several values per occurrence, such as the conditions attached to
a trial. The writer infers a ragged column from the values. It takes just one ``columns`` entry.

.. _events_shared_column:

Role of ``column_name`` when merging into one table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Value columns are declared per event type, so pooling several types into one table forces a decision:
do two declarations name one output column or two? ``column_name`` is the whole of that decision.
``_append_events_to_table`` collects the pooled types' specs into a ``column_specs`` dict keyed by
``column_name`` (``column_specs.setdefault(column_name, column_spec)``), so equal names collapse to one
entry and distinct names stay separate.

Distinct names, the usual case, give each type its own column, filled on its own rows and empty on the
others:

.. code-block:: python

    event_types["left"] = {
        "event_name": "left",
        "table_metadata_key": "trials",
        "columns": {
            "outcome": {                          # keyed by field_source_id
                "column_name": "outcome_left",
                "column_categories": {"labels": {0: "go", 1: "no_go"}},
            },
        },
    }
    event_types["right"] = {
        "event_name": "right",
        "table_metadata_key": "trials",
        "columns": {
            "outcome": {
                "column_name": "outcome_right",
                "column_categories": {"labels": {0: "go", 1: "no_go"}},
            },
        },
    }

.. code-block:: text

    Trials
    ┌───────────┬────────────┬──────────────┬───────────────┐
    │ timestamp │ event_type │ outcome_left │ outcome_right │
    ├───────────┼────────────┼──────────────┼───────────────┤
    │       0.1 │ left       │ go           │               │
    │       0.2 │ right      │              │ go            │
    │       0.3 │ left       │ no_go        │               │
    │       0.4 │ right      │              │ no_go         │
    └───────────┴────────────┴──────────────┴───────────────┘

Setting the same name on both collapses them into one column, filled from every contributor's rows:

.. code-block:: python

    event_types["left"] = {
        "event_name": "left",
        "table_metadata_key": "trials",
        "columns": {
            "outcome": {
                "column_name": "outcome",
                "column_categories": {"labels": {0: "go", 1: "no_go"}},
            },
        },
    }
    event_types["right"] = {
        "event_name": "right",
        "table_metadata_key": "trials",
        "columns": {
            "outcome": {
                "column_name": "outcome",
                "column_categories": {"labels": {0: "go", 1: "no_go"}},
            },
        },
    }

.. code-block:: text

    Trials
    ┌───────────┬────────────┬─────────┐
    │ timestamp │ event_type │ outcome │
    ├───────────┼────────────┼─────────┤
    │       0.1 │ left       │ go      │
    │       0.2 │ right      │ go      │
    │       0.3 │ left       │ no_go   │
    │       0.4 │ right      │ no_go   │
    └───────────┴────────────┴─────────┘

What is shared is the column's *identity*: its name, its ``description``, and its ``MeaningsTable``.
The writer compares descriptions and meanings only where the contributors declared them,
so two columns with neither ``column_categories`` nor a ``description`` merge **silently** if they
have the same name and shape (scalar or ragged). A disagreement in descriptions or meanings
raises before anything is written (``neuroconv.tools.events._add_events_to_nwbfile``):

- **A value in a shared column can have only one meaning.** If two event types both write ``go``
  into the same column and both provide a meaning for it, those meanings must agree.
  Keep all meanings supplied by the contributing event types, even if only one defines a given value.
- **Two non-empty column descriptions must match.** If only one contributor supplies a
  ``description``, use it as the column's description.

The values themselves are never reconciled. A plain numeric or string column takes each contributor's
raw values as they come. For a categorical column, each event type uses its own ``labels`` map, so
two types may map the same raw code to different labels and still fill one column.


When Objects Are Created
------------------------

The NWB table *objects* are created at ``add_to_nwbfile`` time from the ``event_types`` entries and
any ``EventTables`` overrides. Unlike the ophys/ecephys pipelines, ``get_metadata()`` does **not**
seed an ``EventTables`` entry per event type: a solo table is named and described directly from its
type's ``event_name``/``event_description``. The rules:

1. **A solo type creates its own table.** An event type whose ``table_metadata_key`` no other type
   shares is written to a table named ``_to_events_table_name(event_name)`` with ``event_description``
   as its description, no ``EventTables`` entry required.
2. **A shared table is created once.** When several event types point at one
   ``table_metadata_key``, an ``EventTables`` entry can name the pooled table (its
   ``table_name``/``description`` have the last word). The table is created by whichever interface
   writes first, and later interfaces append to it. If some types carry durations, write
   those first. A later interface cannot add durations to a populated table without a ``duration``
   column.
3. **An EventTables override wins.** A ``table_metadata_key`` that does have an ``EventTables`` entry
   takes that entry's ``table_name``/``description``, whether the table is solo or shared.

Table keys are independent of any interface's ``metadata_key``: a ``table_metadata_key`` such as
``"behavior"`` need not match any interface's key. No interface owns a table; it is created at write
time by whichever event type first references it, and a second interface routing into the same table
appends to it (its new columns backfilled on the existing rows, the existing columns filled on its new
rows), after which the table is re-sorted so it stays chronological.

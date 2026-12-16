.. _annotate_events_metadata:

How to Annotate Discrete Events Metadata
========================================

This guide provides instructions for annotating discrete-event data (TTL lines, strobes, epocs,
markers) using NeuroConv's dict-based events metadata format.

It covers what the events are called and how they are laid out in the file. Which events exist is
decided when the interface is constructed. For details on ``event_extraction_configuration``,
see :ref:`How to Configure Event Extraction <extract_events_from_signals>`.


.. _annotate_events_single_interface:

How to Annotate Events from a Single Interface
----------------------------------------------

In the simplest case one interface reads one recording. Construct it and convert with no metadata
editing at all; the interface extracts everything needed for a faithful file.

.. code-block:: python

    from neuroconv.datainterfaces import TDTEventsInterface

    interface = TDTEventsInterface(folder_path="path/to/tank", metadata_key="behavioral_session")
    nwbfile = interface.create_nwbfile()

For a tank with two epoc stores, ``PtAB`` (port-entry codes) and ``PC0_`` (reward pulses with recorded
offsets), this writes one ``EventsTable`` per store, **named after the store**, with the raw values
written as-is and no value labels. The times below are illustrative, in seconds.

.. code-block:: text

    PtAB  (EventsTable in /events; the table is named after the store's event_type_id)
    ┌───────────┬────────┐
    │ timestamp │ strobe │   <- the value column, named after its field_source_id; raw codes, no MeaningsTable
    ├───────────┼────────┤
    │    12.084 │  64959 │
    │    13.553 │  65535 │
    │       ... │    ... │
    └───────────┴────────┘

    PC0  (EventsTable for the PC0_ store)
    ┌───────────┬────────┬──────────┐
    │ timestamp │ strobe │ duration │
    ├───────────┼────────┼──────────┤
    │     8.500 │      1 │    0.300 │
    │    19.310 │      1 │    0.300 │
    │       ... │    ... │      ... │
    └───────────┴────────┴──────────┘

This is already correct: every event, every timestamp, every raw value is preserved. What it lacks
is *meaning*, the table is named ``PtAB``, its value column ``strobe``, and the code ``64959`` has no human label.
Annotation supplies that, and it is just editing the dict ``get_metadata()`` seeds. The examples below
edit that dict in sequence, then pass the result to ``create_nwbfile``.

**Inspect what the interface extracted.** Print the seeded dict to see the event types the
interface found (each keyed by its ``event_type_id``) and the seeded defaults:

.. code-block:: python

    metadata = interface.get_metadata()
    print(metadata["Events"])

.. code-block:: python

    {
        "behavioral_session": {                   # the interface's metadata_key
            "event_types": {
                "PtAB": {                         # one entry per event type found (its event_type_id)
                    "event_name": "PtAB",          # seeded to the source id; names its own table
                    "columns": {                  # value columns, keyed by field_source_id
                        "strobe": {               # the strobe value field
                            "column_name": "strobe",   # seeded to the field_source_id
                        },
                    },
                },
                "PC0_": {
                    "event_name": "PC0_",
                    "columns": {
                        "strobe": {"column_name": "strobe"},
                    },
                },
            },
        },
    }

There is no ``EventTables`` block because each event type names its own table from its ``event_name``.
The store ``PC0_`` keeps its key in ``event_types`` even though the table is called ``PC0``.

**Rename an event column.** ``column_name`` is the column header in the output table, seeded to the
``field_source_id``. Reach the value column through its event type and rename it:

.. code-block:: python

    column = metadata["Events"]["behavioral_session"]["event_types"]["PtAB"]["columns"]["strobe"]
    column["column_name"] = "choice"

The column header changes; the values are still the raw codes (this edit only renamed the column):

.. code-block:: text

    PtAB  (table not renamed yet)
    ┌───────────┬────────┐
    │ timestamp │ choice │
    ├───────────┼────────┤
    │    12.084 │  64959 │
    │    13.553 │  65535 │
    │       ... │    ... │
    └───────────┴────────┘

**Label categorical values.** For a code-like column, ``column_categories["labels"]`` maps each raw
value the hardware emitted to the display text written in its place:

.. code-block:: python

    column["column_categories"] = {"labels": {64959: "left", 65023: "center", 65535: "right"}}

The cells now show the labels instead of the raw codes:

.. code-block:: text

    PtAB
    ┌───────────┬────────┐
    │ timestamp │ choice │
    ├───────────┼────────┤
    │    12.084 │ left   │
    │    13.553 │ right  │
    │       ... │ ...    │
    └───────────┴────────┘

**Describe what each value means.** ``column_categories["meanings"]`` gives each label a longer
description. The descriptions become a ``MeaningsTable`` that is **contained in the events table**
(in its ``meanings_tables`` group), named after the column it describes (``choice_meanings``):

.. code-block:: python

    column["column_categories"]["meanings"] = {
        64959: "Subject chose the left port",
        65023: "Subject chose the center port",
        65535: "Subject chose the right port",
    }

The ``choice`` column is unchanged; the events table now holds a ``choice_meanings`` MeaningsTable
describing each value:

.. code-block:: text

    PtAB  (EventsTable)
    ┌───────────┬────────┐
    │ timestamp │ choice │
    ├───────────┼────────┤
    │    12.084 │ left   │
    │    13.553 │ right  │
    │       ... │ ...    │
    └───────────┴────────┘
       meanings_tables/
       choice_meanings  (MeaningsTable, describes the choice column)
       ┌────────┬───────────────────────────────┐
       │ value  │ meaning                       │
       ├────────┼───────────────────────────────┤
       │ left   │ Subject chose the left port   │
       │ center │ Subject chose the center port │
       │ right  │ Subject chose the right port  │
       └────────┴───────────────────────────────┘

**Rename or describe the output table.** A solo event type names its own table from its ``event_name``
(CamelCased for the NWB object name) and ``event_description``. Edit those to rename or describe the
table:

.. code-block:: python

    event_type = metadata["Events"]["behavioral_session"]["event_types"]["PtAB"]
    event_type["event_name"] = "choices"                                  # table becomes "Choices"
    event_type["event_description"] = "Subject's choice (left, center, right)."

The table is now named ``Choices``. Its key in ``event_types`` is still ``PtAB``. The final state is
the events table with its contained ``choice_meanings`` MeaningsTable.

.. code-block:: text

    Choices  (EventsTable)
    ┌───────────┬────────┐
    │ timestamp │ choice │
    ├───────────┼────────┤
    │    12.084 │ left   │
    │    13.553 │ right  │
    │       ... │ ...    │
    └───────────┴────────┘
       meanings_tables/
       choice_meanings  (MeaningsTable)
       ┌────────┬───────────────────────────────┐
       │ value  │ meaning                       │
       ├────────┼───────────────────────────────┤
       │ left   │ Subject chose the left port   │
       │ center │ Subject chose the center port │
       │ right  │ Subject chose the right port  │
       └────────┴───────────────────────────────┘

**Omit an event column.** In this tank the ``strobe`` value is always ``1`` for a reward.
To keep just the time and duration of each reward, remove that field from ``columns``.

.. code-block:: python

    del metadata["Events"]["behavioral_session"]["event_types"]["PC0_"]["columns"]["strobe"]

``timestamp`` and ``duration`` are written independently of the payload fields in ``columns``.

**Apply the edits.** Pass the edited metadata to the conversion:

.. code-block:: python

    nwbfile = interface.create_nwbfile(metadata=metadata)

The events have the same timestamps and durations as in the first run. The ``Choices`` table now
holds the labels and their meanings, and the ``PC0`` table no longer has a ``strobe`` column.

**Write a continuous (numeric) column.** When a column carries a self-describing measurement rather
than codes (e.g. a TDT ``Freq`` store of stimulus frequencies in Hz), omit ``column_categories``
entirely and the raw numbers are written as a plain numeric column. Carry the unit in the
``column_name`` (e.g. ``"frequency_hz"``).


.. _annotate_events_shared_table:

How to Write Multiple Event Types to a Single EventsTable
---------------------------------------------------------

In :ref:`annotate_events_single_interface` we annotated the tank's events. Give the reward pulses
their own ``Reward`` table the same way, by setting their ``event_name``.

.. code-block:: python

    event_types = metadata["Events"]["behavioral_session"]["event_types"]
    event_types["PC0_"]["event_name"] = "reward"
    event_types["PC0_"]["event_description"] = "Reward delivery."
    nwbfile = interface.create_nwbfile(metadata=metadata)

The interface writes two separate tables.

.. code-block:: text

    Choices  (EventsTable)        Reward  (EventsTable)
    ┌───────────┬────────┐        ┌───────────┬──────────┐
    │ timestamp │ choice │        │ timestamp │ duration │
    ├───────────┼────────┤        ├───────────┼──────────┤
    │    12.084 │ left   │        │     8.500 │    0.300 │
    │    13.553 │ right  │        │    19.310 │    0.300 │
    │       ... │ ...    │        │       ... │      ... │
    └───────────┴────────┘        └───────────┴──────────┘

That is fine when the events are genuinely separate kinds. But sometimes you want the different event
types of one interface in **one** table, for semantic grouping or to simplify a downstream read.
Within one interface, give both event types the same ``table_metadata_key`` to group them.
The optional ``EventTables`` entry below gives the shared table a name and description.

.. code-block:: python

    # Define the shared table once, then point both event types at it instead of their own tables.
    metadata["Events"]["EventTables"]["behavior"] = {
        "table_name": "BehavioralEvents",
        "description": "Choices and rewards in one table.",
    }
    event_types["PtAB"]["table_metadata_key"] = "behavior"   # the choice event type
    event_types["PC0_"]["table_metadata_key"] = "behavior"   # the reward marker

    nwbfile = interface.create_nwbfile(metadata=metadata)

Both event types now land in one ``BehavioralEvents`` table, one row per event, ordered by
``timestamp``. The shared table carries an ``event_type`` column holding each row's ``event_name``.
Only the choices have a ``choice`` value, so that cell is empty for a reward. Only the rewards
have a duration, so the ``duration`` column holds ``NaN`` for a choice.

.. code-block:: text

    BehavioralEvents  (EventsTable)
    ┌───────────┬────────────┬────────┬──────────┐
    │ timestamp │ event_type │ choice │ duration │
    ├───────────┼────────────┼────────┼──────────┤
    │     8.500 │ reward     │        │    0.300 │
    │    12.084 │ choices    │ left   │      NaN │
    │    13.553 │ choices    │ right  │      NaN │
    │    19.310 │ reward     │        │    0.300 │
    │       ... │ ...        │ ...    │      ... │
    └───────────┴────────────┴────────┴──────────┘
       meanings_tables/
       event_type_meanings  (MeaningsTable, describes each event type)
       ┌─────────┬─────────────────────────────────────────┐
       │ value   │ meaning                                 │
       ├─────────┼─────────────────────────────────────────┤
       │ choices │ Subject's choice (left, center, right). │
       │ reward  │ Reward delivery.                        │
       └─────────┴─────────────────────────────────────────┘

The ``event_type`` column identifies each row even when an event carries only a timestamp.
For each event type you described, the ``event_type_meanings`` MeaningsTable maps its ``event_name``
to its ``event_description``. The ``choice`` column keeps its ``choice_meanings`` MeaningsTable,
now also contained in ``BehavioralEvents``.

By default each event type stays in its own table (no ``event_type`` column needed, since the table
*is* the type); you share a table when the grouping is worth it, and the writer adds the ``event_type``
column (with its meanings) to keep the rows distinguishable and named.

To share a table across *different* interfaces, declare it in ``EventTables`` before either
interface writes to it, as shown next.


How to Annotate Multiple Events Interfaces
------------------------------------------

How closely do the times reported by a lick sensor agree with those scored by an observer
watching the video? Here Open Ephys records a pulse from the sensor on line 0 of ``PXIe-6341/TTL``.
In BORIS, the observer marks the first frame of each tongue contact with the spout as a point
event with the code ``lick``. This example assumes the video and Open Ephys timestamps are already
:doc:`on the same clock <../user_guide/temporal_alignment>`.

We use ``lick`` as the key in :ref:`event_extraction_configuration <extract_events_from_signals>`
for Open Ephys. Both interfaces now have the same ``event_type_id``, but each has its own
``metadata_key``, so you can edit the two entries independently.

.. code-block:: python

    from neuroconv.datainterfaces import BORISInterface, OpenEphysBinaryEventsInterface
    from neuroconv import ConverterPipe

    video = BORISInterface(
        file_path="path/to/project.boris",
        observation_name="Session 1",
        metadata_key="boris",
    )
    sensor = OpenEphysBinaryEventsInterface(
        folder_path="path/to/experiment1",
        metadata_key="open_ephys",
        event_extraction_configuration={
            "lick": {
                "event_source": "PXIe-6341/TTL",
                "event_detection": {"lines": [0], "on_change": {"onset": "rising"}},
            },
        },
    )

    converter = ConverterPipe(data_interfaces={"video": video, "sensor": sensor})
    metadata = converter.get_metadata()

    video_lick = metadata["Events"]["boris"]["event_types"]["lick"]
    sensor_lick = metadata["Events"]["open_ephys"]["event_types"]["lick"]

To share a table **across** interfaces, point each event type's ``table_metadata_key`` at the same
entry in the global ``EventTables`` block. Keep the BORIS code ``lick`` as the observer's
``event_name`` and name the sensor event ``sensor_pulse`` so you can tell the two apart.

.. code-block:: python

    metadata["Events"]["EventTables"]["licks"] = {
        "table_name": "LickEvents",
        "description": "Licks scored on video and pulses from the lick sensor.",
    }

    video_lick["event_description"] = "First video frame showing tongue contact with the spout."
    video_lick["table_metadata_key"] = "licks"

    sensor_lick["event_name"] = "sensor_pulse"
    sensor_lick["event_description"] = "Rising edge of the lick sensor signal."
    sensor_lick["table_metadata_key"] = "licks"

    converter.run_conversion(nwbfile_path="session.nwb", metadata=metadata)

Both event types land in one ``LickEvents`` table, ordered by timestamp. As with sharing within a
single interface, the ``event_type`` column holds each row's ``event_name`` and the
``event_type_meanings`` table holds the descriptions. These illustrative rows show just the two
columns needed for the comparison.

.. code-block:: text

    LickEvents  (EventsTable)
    ┌───────────┬──────────────┐
    │ timestamp │ event_type   │
    ├───────────┼──────────────┤
    │   62.8450 │ lick         │
    │   62.8463 │ sensor_pulse │
    │   63.8464 │ sensor_pulse │
    │   63.8480 │ lick         │
    │       ... │ ...          │
    └───────────┴──────────────┘

The first two rows are 1.3 milliseconds apart and may describe the same lick. NeuroConv keeps
both observations. You decide how close in time they have to be to count as a match.

When several pooled types record the *same* quantity, give them one shared column by declaring the
identical ``column_name`` (with matching ``column_categories`` and ``description``) on each; the writer
merges them into a single column filled from every type's rows instead of one column per type. Declaring
the same ``column_name`` with conflicting meanings or descriptions is an error.

If you have a use case not covered here, please open an issue at `NeuroConv GitHub Issues
<https://github.com/catalystneuro/neuroconv/issues>`_.

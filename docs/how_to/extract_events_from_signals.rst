.. _extract_events_from_signals:

How to Configure Event Extraction
=================================

An events interface reads the events of a recording and writes each event type as a table in the NWB
file. ``event_extraction_configuration`` is the argument that says which event types are written and how
each one is obtained from the recording. This guide explains that argument on a synthetic recording. The
page of each format in the :ref:`conversion gallery <conversion_gallery>` names the sources of that
format and shows a conversion of real data.

What the event types are called and how they are laid out in the file is set in the events metadata,
covered in :ref:`annotate_events_metadata`.

Glossary
--------

Source
    One input of the recording that holds events, under the name the format gives it: a digital port, an
    analog channel, a message stream. ``get_available_event_sources`` lists the sources of a recording.

Line
    One digital input with two values, high and low. A digital port carries several lines.

Event
    One thing that happened at one time: a timestamp, an optional duration, and the values recorded with
    it.

Payload field
    One of the values an event carries, such as the word on a port or the text of a message.

Event type
    The events of one kind, under one identifier and with the same payload fields. Each entry of the
    configuration defines one event type, or several with ``separation``.

How a recording stores its events
---------------------------------

What a configuration can ask of a source depends on how the recording stores it. There are three forms.

.. list-table::
   :header-rows: 1
   :widths: 18 42 22 18

   * - Form
     - What the file holds
     - Operations
     - Examples
   * - Sampled signals
     - A value at every sample: a digital word whose bits are lines, or an analog trace. The events are
       detected in the samples.
     - ``signal_conditioning`` for an analog trace, then ``detection``
     - Intan, SpikeGLX NIDQ, Doric, pyPhotometry, Inscopix GPIO
   * - Captured line state
     - A timestamped record that the hardware wrote when a line changed or a strobe arrived. The record
       still describes the lines.
     - ``detection`` on the readers that offer it, and ``separation``
     - The digital inputs of Open Ephys, Blackrock, Neuralynx and Plexon
   * - Posted or stored events
     - Finished events, each a time and its values: a message, a comment, an array written by a
       behavior program.
     - ``separation``
     - Open Ephys messages, Blackrock comments, MedPC arrays

The three operations are applied in this order:

- ``signal_conditioning`` turns an analog trace into a line.
- ``detection`` turns lines into events.
- ``separation`` splits events into event types by the value of a payload field.

The shape of a configuration
----------------------------

A configuration is a dictionary with one entry per event type. The key is the identifier of the event
type, and the entry says where it is read and which operations produce it:

.. code-block:: python

    event_extraction_configuration = {
        "<event type>": {
            "event_source": "<source>",       # the source of the recording that is read
            "signal_conditioning": {...},     # an analog trace becomes a line
            "detection": {...},               # lines become events
            "separation": {...},              # events are split by their values
            "event_source_options": {...},    # options that only one format has
        },
        # more event types
    }

An entry holds only the operations its source supports. One that asks for another raises when the
interface is constructed and names the operations the source supports.

Choose an event source
----------------------

``get_available_event_sources`` lists the sources of a recording that the interface can read, in the
order of the file. It is a class method, so it runs before an interface is built. Pass the arguments
that locate the recording, such as ``file_path``. The synthetic recording of this guide has five
sources:

.. code-block:: python

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
    >>> MockEventsInterface.get_available_event_sources()
    ['events', 'silent', 'digital_port', 'analog', 'line_changes']

``events`` holds stored events and ``silent`` is a source with no events. ``digital_port`` is
a sampled word of three lines and ``analog`` a sampled analog trace. ``line_changes`` holds the
timestamped changes of two lines.

Each entry names its source in ``event_source``. An entry can leave it out when the recording has
exactly one source. A name that the recording does not have raises, and the error lists the names it
has:

.. code-block:: python

    >>> MockEventsInterface(event_extraction_configuration={"trials": {"event_source": "other"}})
    Traceback (most recent call last):
        ...
    ValueError: Event extraction entry 'trials' requests missing source 'other'. Available sources: ['events', 'silent', 'digital_port', 'analog', 'line_changes']. Use MockEventsInterface.get_available_event_sources(...) to inspect the recording.

A source that the recording has can still hold no events. An entry that names it writes an empty
table, which records that the source was there and nothing happened on it:

.. code-block:: python

    >>> configuration = {"unused_input": {"event_source": "silent"}}
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> interface.get_event_times("unused_input").size
    0

Without a configuration, an interface writes its default event types: what the format provides, one
table per source that has events and no empty tables. To leave out the sources with no events, the
interface reads the events of every source when it is constructed, which is slow on a long recording.
With a configuration, the interfaces that read sampled signals check the entries against the header of
the file and read the samples only when the file is written.

Sampled signals
---------------

A sampled source is read in two stages. Conditioning turns an analog trace into a line, a signal with
two values on the same timeline. Detection reads the changes of a line as events. A digital word already
holds lines, so its entries skip conditioning and name the line to read.

.. image:: ../_static/images/events_pipeline_model.png
   :width: 620px
   :align: center
   :alt: Three boxes stacked on a shared time axis, joined by downward arrows. The top box, the file's
         signal, holds a sampled trace with two humps, captioned "any values, one per sample". An arrow
         labelled "conditioning, signal to signal" leads to the middle box, a digital line, holding a square
         wave that is high across each hump, captioned "two values, same timeline". An arrow labelled
         "detection, signal to events" leads to the bottom box, the detected events, holding a marker at
         each of the line's rising edges, captioned "a time per event".

.. _events_conditioning:

Conditioning: how an analog trace becomes a line
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``signal_conditioning`` holds ``binarize``, the level at which the trace is cut into high and low. An
entry on an analog source has to state it, since there is no default cut.

- ``{"binarize": 550.0}`` cuts at the level given. This is the case of a pulse wired into an analog
  input, or a photodiode trace.
- ``{"binarize": "midpoint"}`` cuts at ``(min + max) / 2`` of the data. This is for a signal that
  already has two values, whatever they are, such as a pulse between 0 and 5. On a trace with more than
  two levels the minimum and maximum are whatever extremes the recording reached, so give a number
  there.

.. image:: ../_static/images/events_conditioning_binarize.png
   :width: 640px
   :alt: An analog trace of six samples, 480, 510, 700, 690, 505 and 660, with a dashed red cut line
         at 550 across it. Below, the line the cut gives, reading 0, 0, 1, 1, 0, 1.

Lines: how a digital word is addressed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A digital source carries several lines at once, and ``lines`` inside ``detection`` names the one to
read by its position, counted from 0. In a word, line ``k`` is bit ``k``. The page of each format says
how the names the device gives its lines map to positions.

.. image:: ../_static/images/events_conditioning_bits.png
   :width: 640px
   :alt: A digital word drawn as a grid of bit cells, four lines by six samples, with the word values
         13, 15, 15, 11, 9 and 1 above it and the line 1 row boxed in red. Below, the line that row
         gives, reading 0, 1, 1, 1, 0, 0. A note points out that 9 is bigger than 1 but line 1 is low
         in both, so the line is low across the pair.

.. _events_detection:

Detection: how a line becomes events
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``on_change`` reads the changes of one line. Its ``onset`` says which change starts an event:
``"rising"``, ``"falling"`` or ``"either"``. An optional ``end`` names the opposite change, and each
event then runs from its onset to the next end and has a duration.

.. image:: ../_static/images/events_five_readings.png
   :width: 700px
   :align: center
   :alt: A two-valued line at the top, then five rows reading it on the same time axis. Grouped first are the
         forms with only an onset, drawn as triangle markers: an onset of rising at each low-to-high change,
         falling at each high-to-low one, and either at every change in both directions. Grouped below are
         the forms with an end, drawn as horizontal spans: onset rising and end falling from each rising
         change to the next falling one, and onset falling and end rising from each falling change to the
         next rising one.

In the synthetic recording, line 0 of ``digital_port`` pulses three times and line 1 once. The first
entry below reads the pulses of line 0 with their durations, and the second reads every change of
line 1:

.. code-block:: python

    >>> configuration = {
    ...     "camera_exposure": {
    ...         "event_source": "digital_port",
    ...         "detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
    ...     },
    ...     "lever": {
    ...         "event_source": "digital_port",
    ...         "detection": {"lines": [1], "on_change": {"onset": "either"}},
    ...     },
    ... }
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> nwbfile = interface.create_nwbfile()
    >>> nwbfile.events["CameraExposure"].to_dataframe().reset_index(drop=True)
       timestamp  line_index line_change  duration
    0        0.1           0      rising       0.2
    1        0.5           0      rising       0.2
    2        0.9           0      rising       0.2
    >>> nwbfile.events["Lever"].to_dataframe().reset_index(drop=True)
       timestamp  line_index line_change
    0        0.3           1      rising
    1        0.8           1     falling

Each row keeps the ``line_change`` of its onset and, on a digital source, the ``line_index`` it was read
from. An event whose end is not in the recording has a ``NaN`` duration.

An entry on an analog source states its conditioning and takes no ``lines``:

.. code-block:: python

    >>> configuration = {
    ...     "stimulus": {
    ...         "event_source": "analog",
    ...         "signal_conditioning": {"binarize": 2.5},
    ...         "detection": {"on_change": {"onset": "rising", "end": "falling"}},
    ...     },
    ... }
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> interface.create_nwbfile().events["Stimulus"].to_dataframe().reset_index(drop=True)
       timestamp line_change  duration
    0        0.2      rising       0.2
    1        0.6      rising       0.2

.. _events_event_time_convention:

Which sample time an event gets
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A sampled line changes level between two consecutive samples, and the true edge falls somewhere in the
gap between them. The optional ``timestamp_estimate`` inside ``detection`` says where in that gap the
event is timed:

- ``"first_sample_after_change"``, the default, is the time of the first sample at the new level.
- ``"last_sample_before_change"`` is the time of the last sample at the old level.
- ``"halfway_between_samples"`` is the middle of the gap. It is off from the true edge by at most half a
  sample, where the other two can be off by up to a whole one, and it does not equal any of the signal's
  timestamps.

.. image:: ../_static/images/events_event_time_convention.png
   :width: 700px
   :align: center
   :alt: Two panels sharing one time axis. The top panel shows one edge of a two-valued line drawn with its
         samples as dots: the line steps up between two samples, at a dashed line marking the true edge as
         not recorded. Below it, one event row holds three markers: last_sample_before_change on the last
         sample before the edge, halfway_between_samples in the middle of the gap, and
         first_sample_after_change on the first sample after it. A legend beside the panel names the three
         in their colours and says what each means. The bottom panel reads a line with three edges with the
         five forms of on_change. For the three forms with only an onset, each edge gets the same three
         markers. For the two forms with an end, each event is drawn three times as spans of the same
         length, shifted by half a sample from one estimate to the next.

The setting applies to the onset and the end alike, so on a regular clock the duration of an event does
not change. Leave the default unless the events have to line up with times another pipeline already
produced. A constant offset of exactly one sample against that pipeline is the sign that it assigned its
edges to the other sample.

.. code-block:: python

    >>> configuration = {
    ...     "camera_exposure": {
    ...         "event_source": "digital_port",
    ...         "detection": {
    ...             "lines": [0],
    ...             "on_change": {"onset": "rising"},
    ...             "timestamp_estimate": "halfway_between_samples",
    ...         },
    ...     },
    ... }
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> interface.get_event_times("camera_exposure").round(2).tolist()
    [0.05, 0.45, 0.85]

Codes: several lines read together
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Some rigs send a number on several lines at once, such as a trial condition. Three detection methods
read the lines listed in ``lines`` as one code, where the first line listed is bit 0 of the code. Each
event carries its code in a ``lines_code`` column.

- ``"on_code_change": {}`` writes an event every time the code changes.
- ``"on_strobe": {"line": 2, "onset": "rising"}`` reads the code each time a strobe line changes in the
  direction given. Two strobes that find the same code give two events.
- ``"on_pattern": {"patterns": [[0, 1]], "onset": "entering", "end": "leaving"}`` writes an event when
  the lines enter one of the patterns, or leave it with ``"onset": "leaving"``. A pattern lists the lines
  that are high, and the other lines of ``lines`` are low. The optional ``end`` gives a duration.

Line 2 of ``digital_port`` is a strobe for the code on lines 0 and 1:

.. code-block:: python

    >>> configuration = {
    ...     "trial_condition": {
    ...         "event_source": "digital_port",
    ...         "detection": {"lines": [0, 1], "on_strobe": {"line": 2, "onset": "rising"}},
    ...     },
    ... }
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> interface.create_nwbfile().events["TrialCondition"].to_dataframe().reset_index(drop=True)
       timestamp  lines_code
    0        0.2           1
    1        0.4           2
    2        0.7           2
    3        1.0           1

Every source that supports ``detection`` reads ``on_change``. The three code methods are not available
on every source yet. At the moment :doc:`Blackrock <../conversion_examples_gallery/events/blackrock_events>`
reads them on its digital input port.

Captured line state
-------------------

Some acquisition systems do not store the samples of their digital inputs. They write a timestamped
record each time a line changes, as Open Ephys does, or each time a strobe arrives. Nothing has to be
found in samples, so there is no conditioning and no ``timestamp_estimate``: the time of an event is the
one the hardware recorded.

With no operations, an entry on such a source writes one row per record. The ``line_changes`` source of
the synthetic recording holds the changes of two lines:

.. code-block:: python

    >>> configuration = {"digital_input": {"event_source": "line_changes"}}
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> interface.create_nwbfile().events["DigitalInput"].to_dataframe().reset_index(drop=True)
       timestamp  line_index line_change
    0       0.05           1     falling
    1       0.10           0      rising
    2       0.15           0     falling
    3       0.30           1      rising
    4       0.40           0      rising
    5       0.42           1     falling
    6       0.45           0     falling
    7       0.70           1      rising

``detection`` addresses the lines of such a source as it does on a sampled one, so a rig that moves from
one acquisition system to another keeps its configuration. ``on_change`` picks the recorded changes of
the line, and with an ``end`` it pairs each onset with the next end on the same line:

.. code-block:: python

    >>> configuration = {
    ...     "reward_window": {
    ...         "event_source": "line_changes",
    ...         "detection": {"lines": [1], "on_change": {"onset": "rising", "end": "falling"}},
    ...     },
    ... }
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> interface.create_nwbfile().events["RewardWindow"].to_dataframe().reset_index(drop=True)
       timestamp  line_index line_change  duration
    0        0.3           1      rising      0.12
    1        0.7           1      rising       NaN

Line 1 falls at 0.05 s before any recorded rise, so that change closes an event whose onset is not in
the recording and is left out. Its last rise at 0.7 s has no fall after it and gets a ``NaN`` duration.

A port that the hardware captured as a whole word holds one word per record, as on Plexon and
Neuralynx. The word is a value of the record, and ``separation`` makes one event type per word.

Posted or stored events
-----------------------

A source of this form holds finished events: a time and the values recorded with it. With no
operations, an entry writes them as one event type whose table has a column per value.

``separation`` splits the events into one event type per value of a field. ``by_payload_fields`` names
the field and ``select`` lists the values to keep. In the synthetic recording the events of the
``events`` source carry an ``outcome`` of 0 or 1:

.. code-block:: python

    >>> configuration = {
    ...     "trial": {
    ...         "event_source": "events",
    ...         "separation": {"by_payload_fields": ["outcome"], "select": [0, 1, 7]},
    ...     },
    ... }
    >>> interface = MockEventsInterface(event_payload="single value", event_extraction_configuration=configuration)
    >>> interface.get_event_type_source_ids()
    ['trial_0', 'trial_1', 'trial_7']
    >>> interface.get_event_times("trial_0").round(2).tolist()
    [0.1, 0.3]
    >>> interface.get_event_times("trial_7").size
    0

The identifier of each event type is the entry name followed by the value. ``select`` takes the values
as the source stores them, here ``0`` and ``1``. The labels that the metadata gives them are applied
when the file is written. A selected value with no events, ``7`` above, writes an empty table. In
``select``:

- ``"all"`` gives one event type per value found in the recording, in the order they first appear. The
  event types are then known only after the events are read.
- ``None`` selects the events that have no value in the field. Their identifier ends in
  ``_missing``.
- With two fields in ``by_payload_fields``, each item names a value of both, as in
  ``{"outcome": 0, "side": "left"}``, and the identifier holds the two values in that order.

``separation`` also applies to the events that ``detection`` produced. This entry reads the strobed
codes of the previous section and writes one event type per code:

.. code-block:: python

    >>> configuration = {
    ...     "trial_condition": {
    ...         "event_source": "digital_port",
    ...         "detection": {"lines": [0, 1], "on_strobe": {"line": 2, "onset": "rising"}},
    ...         "separation": {"by_payload_fields": ["lines_code"], "select": [1, 2]},
    ...     },
    ... }
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> interface.get_event_type_source_ids()
    ['trial_condition_1', 'trial_condition_2']

Options of one format
---------------------

``event_source_options`` holds what only one format needs to read a source, and the page of that format
documents it. A MedPC program, for example, can store the durations of an event type in a second
array, and the entry names it:

.. code-block:: python

    event_extraction_configuration = {
        # G holds the onsets of the port entries and E their durations
        "port_entry": {"event_source": "G", "event_source_options": {"duration": "E"}},
    }

From event types to tables
--------------------------

The identifier of an event type is the key of its entry, followed by the selected values when the entry
has a ``separation``. The events metadata is keyed by that identifier, so it is what you address to
name an event type, describe it or route it into a shared table. By default each event type gets its own
table, named with the identifier in camel case: ``camera_exposure`` is written as ``CameraExposure``.
See :ref:`annotate_events_metadata`.

``get_event_type_source_ids()`` lists the event types a configuration resolves to, and
``get_event_times(event_type_source_id)`` returns the times of one of them without writing a file. That
is the quickest way to find that a cut sits on the wrong side of the noise, or that a line never
changed.

Doing the detection yourself
----------------------------

A configuration states parameters, so anything that needs an algorithm is out of its reach:

- hysteresis or a Schmitt trigger, for a trace that chatters across the cut
- debouncing a mechanical contact
- an adaptive or drifting threshold, or one derived per trial
- peak detection, template matching, or anything reading the history of the trace

Configure what the configuration can express, take those times out, refine them in your own code, and
write the result with the pynwb API. Build the file with the interface, add your own ``EventsTable`` to
it, and write it:

.. code-block:: python

    from pynwb.event import EventsTable

    from neuroconv.tools.nwb_helpers import configure_and_write_nwbfile

    # Everything the interface can do on its own.
    nwbfile = interface.create_nwbfile(metadata=metadata)

    # The times the configuration resolved to, refined however you need.
    times = interface.get_event_times("lever_press")
    onsets, durations = your_event_detection_pipeline(times)

    # Your own table, added to the same file.
    table = EventsTable(name="LeverPresses", description="Lever presses, from your own detection.")
    for onset, duration in zip(onsets, durations):
        # check_ragged=False keeps the fill linear: without it hdmf rescans the whole column on
        # every add_row, and every value here is a scalar so the check can only answer False.
        table.add_row(timestamp=onset, duration=duration, check_ragged=False)
    nwbfile.add_events_table(table)

    configure_and_write_nwbfile(nwbfile, nwbfile_path="session.nwb")

``add_events_table`` puts the table in ``nwbfile.events``, which is where the events interfaces write
too, so a file assembled this way has the same layout as one written entirely by NeuroConv.

Limitations and gotchas
-----------------------

A configuration is the complete list of event types
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An interface that is given a configuration writes the event types it names and no others, and nothing
warns about the sources it leaves out. A source that is named and has no events gets an empty table,
where the default would have left it out. So either pass no configuration and take the default, or name
every event type you want and keep that list current with your rig.

Cut points are in stored values
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A ``binarize`` level is compared against the numbers the file holds. The ``TimeSeries`` written for
the same channel declares its physical unit and a conversion factor, so a level in volts is a different
number. Read the traces of the channel without scaling to see the values your level is compared
against.

A duration can be the sampling grid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A duration detected on a sampled line is a whole number of sampling periods, so it carries little
information when the sampling rate is low for the pulse. A 130 Hz line samples every 7.69 ms, so a 9 ms
frame pulse of a camera covers one sample or two depending on where it started, and its duration reads
7.69 ms or 15.38 ms though every pulse is identical.

.. image:: ../_static/images/events_high_period_limit.png
   :width: 700px
   :align: center
   :alt: Four rows on a shared time axis. The real pulse train, every pulse 9 ms wide. The same train as
         sampled at 130 Hz, where one pulse covers one sample and the next covers two. The spans of an
         onset of rising with an end of falling read 7.69 ms, 15.38 ms and 7.69 ms for pulses that are all
         identical. The row of an onset of rising alone gives one time per pulse.

Use ``on_change`` without an ``end`` on such a line. A duration is worth writing once the high period
covers roughly ten samples or more, as for a trial gate or a lever hold, where one sample of
quantization is a small fraction of the real duration.

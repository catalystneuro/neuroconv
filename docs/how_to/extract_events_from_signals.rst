.. _extract_events_from_signals:

How to Configure Event Extraction
=================================

An events interface reads the events of a recording and writes each event type as a table in the NWB
file. ``event_extraction_configuration`` is the argument that says which event types are written and how
each one is obtained from the recording.

We use ``MockEventsInterface`` so you can try the different configurations on a single recording
that includes all four ways of storing events described below. Your own recording may support only
some of these configurations. The page for your format in the :ref:`conversion gallery <conversion_gallery>`
lists the available event sources and shows how to convert a real recording.

This guide explains how to extract events from the sources in a recording. To learn how to name,
describe, and organize those events into tables in the NWB file, see :ref:`annotate_events_metadata`.

How acquisition systems store events
------------------------------------

At its simplest, an :dfn:`event` is a point in time that has meaning in the context of an experiment.
Think of the times a rat licks a spout, the times a reward is delivered, the onset of aggregation in
a group of flies, the moment a rat presses a lever, and so on.

Licks, reward deliveries, aggregation onsets and lever presses are examples of :dfn:`event types`.
If the rat licks the spout 20 times, you have 20 events of the same type, each with its own timestamp.
To represent those licks, all you need is the set of timestamps and a description of what they
mean in your experiment.

An event can also have a duration, such as the time the rat held the lever down. The acquisition
system may record additional values with each event, such as which spout the rat licked or how much
water it received as a reward. We call these values the :dfn:`payload` of the event. For example,
if the rat can lick either of two spouts, ``side`` might be a :dfn:`payload field` with possible
values ``"left"`` and ``"right"``.

Where do you find those timestamps in a recording? One acquisition system might record the time of
each lever press directly. Another might record the voltage across a switch on the lever, leaving
you to work out when the rat pressed it.

An :dfn:`event source` is an input or data stream from which you extract events. For example, if
the lever is connected to analog channel 3, channel 3 is the event source and a lever press is the
event type. In practice, acquisition systems store this information in four common ways.

With :dfn:`analog signals`, the system stores the voltage of an analog channel at every sample. In
the example below, the voltage is high while the rat holds the lever down. You can tell when the
rat pressed and released the lever from the changes in voltage.

.. image:: ../_static/images/events_storage_form_analog_signals.png
   :width: 760px
   :align: center
   :alt: Analog signals: an analog channel, labelled as an event source, drawn as a trace with a dot at
         every sample. Two stretches where the trace is high are shaded and labelled lever pressed. The
         caption says that the file holds a voltage at every sample and that the presses are in the
         signal, but nothing in the file marks them.

With :dfn:`sampled lines`, the system stores a digital port at every sample. A :dfn:`line` is one
digital input with two values, high and low. A port carries several lines. Many systems store them
read together as one number, a :dfn:`word`, and others store each line on its own. A task often sends a
number on some of those lines, such as the number of a stimulus, and that number is a :dfn:`code`. As
with an analog signal, the file holds samples and the events have to be detected in them.

.. image:: ../_static/images/events_storage_form_sampled_lines.png
   :width: 760px
   :align: center
   :alt: Sampled lines: a digital port, labelled as an event source, with its three lines drawn under
         its name at eight samples. One of them is labelled as a line. Two rows under the lines give
         the value of the port at every sample, in binary and as a number, and are labelled together as
         a word. One sample is shaded, where lines 2 and 0 are high and the word is 101 in binary and 5
         as a number. The caption says that the file holds one number at every sample, the lines of the
         port read together, and no events yet.

With :dfn:`change-triggered events`, the hardware records a timestamp each time a line changes or a
strobe arrives. The payload can identify which line changed and whether it rose or fell, or hold the
word captured at the strobe.

.. image:: ../_static/images/events_storage_form_change_triggered_events.png
   :width: 760px
   :align: center
   :alt: Change-triggered events: the same three lines of a digital port as a fine gray line, which a
         key names as the signal that is not in the file, with a small black triangle on each of their
         five changes, pointing up or down, which the key names as a change the hardware captured.
         Under each triangle are a timestamp, a line index and a line change that is rising or falling.
         One of the five is framed and labelled as an event, and the row of line changes is labelled as
         a payload field. The caption says that the hardware does not store the signal and that the
         file holds an event at each change and nothing else.

With :dfn:`logged events`, the acquisition software or the task program writes finished events, each
with its time and its values: a message, a comment, an array written by a behavior program.

.. image:: ../_static/images/events_storage_form_logged_events.png
   :width: 760px
   :align: center
   :alt: Logged events: a task program, labelled as an event source, and a table of four rows with the
         columns timestamp, outcome, amplitude and side. One row is framed and labelled as an event and
         the column side as a payload field. The caption says that the task program wrote each event
         itself, with its time and the values that go with it.

Even when the task program gives you a timestamp for every trial, you still have to decide which
trials belong to the same event type. Take the highlighted trial at 0.2 s in the figure above.
If you group trials by ``side``, it belongs with the trial at 0.1 s because both were on the left.
If you group them by ``outcome``, it belongs with the trial at 0.4 s because both had an outcome
of ``1``.

With a digital port, you also need to know how the experiment was set up. Depending on how the
lever was wired, a press might correspond to a rising or a falling edge on one line. In another
setup, the task program might send a code for a lever press on several lines at once.

Use ``event_extraction_configuration`` to tell NeuroConv how to extract the event types you want
to track from the recorded data.

The shape of a configuration
----------------------------

A configuration is a dictionary with one :dfn:`entry` per event type. The key you choose for each
entry is the :dfn:`event type id`. Each entry must name the source in ``event_source``. The
operations you specify depend on what the source stores and what you want to extract.

.. code-block:: python

    event_extraction_configuration = {
        "<event type id>": {
            "event_source": "<source>",       # required in every entry
            "signal_conditioning": {...},     # an analog trace becomes a line
            "event_detection": {...},         # lines become events
            "event_selection": {...},         # the events with the values listed are kept
            "event_source_options": {...},    # options that only one format has
        },
        # more event types
    }

NeuroConv applies the operations you specify in the following order.

- ``signal_conditioning`` turns an analog trace into a line.
- ``event_detection`` turns lines into events.
- ``event_selection`` keeps the events whose payload fields have the values listed.

The top row of the figure shows the data at each stage: an analog trace, lines, events, and the events
that a selection keeps. Each row under it is one storage form. It starts under what its file holds and
has a box at each operation that its entry can hold.

.. image:: ../_static/images/events_pipeline_model.png
   :width: 760px
   :align: center
   :alt: A top row with four small drawings joined by arrows: an analog trace, lines, four events with the
         values 1, 2, 2 and 1, and the same events with the two of value 2 faded, labelled "the events of
         one event type". Under the arrows are the three operations: signal_conditioning, "a trace becomes a
         line"; event_detection, "the changes of lines become events"; event_selection, "the events with the
         values listed are kept". Four rows follow, one per storage form. Analog signals starts under the
         analog trace and has a solid box labelled "needed" at signal_conditioning and at event_detection.
         Sampled lines starts under the lines and has a solid box labelled "needed" at event_detection.
         Change-triggered events starts under the lines and has a dashed box labelled "optional" at
         event_detection and at event_selection. Logged events starts under the events and has a dashed box
         labelled "optional" at event_selection. A note says that a dashed box is optional, and only on the
         event sources that offer it.

Find the example that best matches what your file stores, then follow the link to that section.

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Storage form
     - Example
     - Start reading at
   * - Analog signals
     - Voltage samples from a photodiode
     - :ref:`Conditioning <events_conditioning>`
   * - Sampled lines
     - The state of a digital port at every sample
     - :ref:`Detection <events_detection>`
   * - Change-triggered events
     - Timestamped line changes or words captured at strobes
     - :ref:`Change-triggered events <events_detection_change_triggered>`
   * - Logged events
     - Trial times and outcomes written by a task program
     - :ref:`Selection <events_selection>`

The operations and detection methods available depend on the source and how it was recorded.
If an entry requests an unsupported operation, the interface raises an error at construction
and lists the operations the source supports.

Default extraction
^^^^^^^^^^^^^^^^^^

For most formats, you can omit ``event_extraction_configuration``. NeuroConv tries to follow the
vendor's reader in deciding what counts as an event and how to group events. See the
:ref:`conversion gallery <conversion_gallery>` for the defaults of each format.

Be careful when comparing sessions. NeuroConv omits empty event tables by default. See
:ref:`events_complete_configuration`.

We recommend an explicit configuration for
:ref:`reproducible extraction across sessions <events_reproducibility>`. You choose the sources,
the keys for your event types and the rules for detecting and selecting events. An explicit
configuration can also reduce the
:ref:`cost of reading large recordings <events_reading_performance>`.

Choose an event source
----------------------

``get_available_event_sources`` lists the sources of a recording that the interface can read, in the
order of the file. It is a class method and runs before an interface is built. Pass the arguments
that locate the recording, such as ``file_path``. The synthetic recording of this guide has five
sources:

.. code-block:: python-console

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
    >>> MockEventsInterface.get_available_event_sources()
    ['events', 'silent', 'digital_port', 'analog', 'line_changes']

``events`` holds logged events and ``silent`` is a source with no events. ``digital_port`` holds
sampled lines, a word of three lines, and ``analog`` is an analog signal. ``line_changes`` holds the
change-triggered events of two lines.

Every entry must include ``event_source``, even when the recording has only one source.
This entry reads the ``events`` source as the event type ``task_events``.

.. code-block:: python-console

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
    >>> configuration = {"task_events": {"event_source": "events"}}
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> interface.get_event_times("task_events").round(2).tolist()
    [0.1, 0.2, 0.3, 0.4]

If you name a source the recording does not have, the error lists the available sources.

.. code-block:: python-console

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
    >>> MockEventsInterface(event_extraction_configuration={"trials": {"event_source": "other"}})
    Traceback (most recent call last):
        ...
    ValueError: Event extraction entry 'trials' requests missing source 'other'. Available sources: ['events', 'silent', 'digital_port', 'analog', 'line_changes']. Use MockEventsInterface.get_available_event_sources(...) to inspect the recording.

A source can be present even when it recorded no events. Here, explicitly requesting ``silent``
gives ``unused_input`` an empty table.

.. code-block:: python-console

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
    >>> configuration = {"unused_input": {"event_source": "silent"}}
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> interface.get_event_times("unused_input").size
    0

Options of one format
---------------------

``event_source_options`` holds settings specific to the format. In this example, a task program stores
onsets in one array and durations in another. The entry names the onset array in ``event_source``
and the duration array in ``event_source_options``.

.. code-block:: python

    event_extraction_configuration = {
        # G holds the onsets of the port entries and E their durations
        "port_entry": {"event_source": "G", "event_source_options": {"duration": "E"}},
    }

.. _events_conditioning:

Conditioning: how an analog trace becomes a line
------------------------------------------------

Only analog signals need conditioning. A sampled digital word already holds lines, so an entry on
that source starts at detection.

For an analog source, set ``binarize`` in ``signal_conditioning`` to specify the threshold.
Samples at or above the threshold are high. Samples below it are low.

- A numeric threshold requires ``stored_value``. For example, ``{"binarize": {"stored_value": 550}}``
  sets the threshold at 550 on the unscaled trace shown below.
- For a signal that already has two levels, such as a pulse between 0 and 5,
  ``{"binarize": "midpoint"}`` sets the threshold at ``(min + max) / 2`` of the recorded samples.
  On a noisy trace the extremes can vary between recordings. Use ``stored_value`` to keep
  the same threshold across recordings.

.. image:: ../_static/images/events_conditioning_binarize.png
   :width: 640px
   :alt: An analog trace of six samples, 480, 510, 700, 690, 505 and 660, with a dashed red cut line
         at 550 across it. Below, the line the cut gives, reading 0, 0, 1, 1, 0, 1.

.. _events_detection:

Detection: how lines become events
----------------------------------

``event_detection`` reads the changes of lines as events. On an analog source it reads the line that
conditioning gave. On a digital source it reads the lines that the entry names.

Lines: how a digital word is addressed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A digital source carries several lines at once, and ``lines`` inside ``event_detection`` names the one
to read by its position, counted from 0. In a word, line ``k`` is bit ``k``. The page of each format says
how the names the device gives its lines map to positions.

.. image:: ../_static/images/events_conditioning_bits.png
   :width: 640px
   :alt: A digital word drawn as a grid of bit cells, four lines by six samples, with the word values
         13, 15, 15, 11, 9 and 1 above it and the line 1 row boxed in red. Below, the line that row
         gives, reading 0, 1, 1, 1, 0, 0. A note points out that 9 is bigger than 1 but line 1 is low
         in both, so the line is low across the pair.

Changes of one line
^^^^^^^^^^^^^^^^^^^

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

The figures show only complete intervals. If the recording ends before an interval closes, NeuroConv
keeps the onset and writes ``NaN`` for the duration.

In the synthetic recording, line 0 of ``digital_port`` pulses three times and line 1 once. The first
entry below reads the pulses of line 0 with their durations, and the second reads every change of
line 1:

.. code-block:: python-console

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
    >>> configuration = {
    ...     "camera_exposure": {
    ...         "event_source": "digital_port",
    ...         "event_detection": {"lines": [0], "on_change": {"onset": "rising", "end": "falling"}},
    ...     },
    ...     "lever": {
    ...         "event_source": "digital_port",
    ...         "event_detection": {"lines": [1], "on_change": {"onset": "either"}},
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

Each row keeps the ``line_change`` of its onset and, for a digital source, the ``line_index``.

An entry on an analog source states its conditioning and takes no ``lines``:

.. code-block:: python-console

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
    >>> configuration = {
    ...     "stimulus": {
    ...         "event_source": "analog",
    ...         "signal_conditioning": {"binarize": {"stored_value": 2.5}},
    ...         "event_detection": {"on_change": {"onset": "rising", "end": "falling"}},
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
gap between them. The optional ``timestamp_estimate`` inside ``event_detection`` says where in that gap
the event is timed:

- ``"first_sample_after_change"``, the default, is the time of the first sample at the new level.
- ``"last_sample_before_change"`` is the time of the last sample at the old level.
- ``"halfway_between_samples"`` is the middle of the gap. It is off from the true edge by at most half a
  sample, where the other two can be off by up to a whole one. It does not equal any of the signal's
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

The setting applies to the onset and the end alike. On a regular clock the duration of an event does
not change. Leave the default unless the events have to line up with times another pipeline already
produced. A constant offset of exactly one sample against that pipeline is the sign that it assigned its
edges to the other sample.

.. code-block:: python-console

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
    >>> configuration = {
    ...     "camera_exposure": {
    ...         "event_source": "digital_port",
    ...         "event_detection": {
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

Some rigs send a number on several lines at once, such as a trial condition. Reading that number
requires the state of all the selected lines at the same instant. Some sources support only
``on_change`` on a single line.

The following three methods read the lines listed in ``lines`` as one code. The first line listed
is bit 0. Each event carries its code in a ``lines_code`` column. The figures show all three methods
on the ``digital_port`` source of the synthetic recording with ``"lines": [0, 1]``.

``"on_code_change": {}`` writes an event every time the code changes.

.. image:: ../_static/images/events_code_method_on_code_change.png
   :width: 760px
   :align: center
   :alt: The method on_code_change. The three lines of a digital port at twelve samples, 0.1 s apart. A
         bracket labelled "lines": [0, 1] marks lines 1 and 0, and line 2 is gray and labelled "not in
         lines". Under them, the code of lines 0 and 1 at each sample: 0, 1, 1, 2, 2, 3, 3, 2, 0, 1, 1, 0.
         Under the code, seven events, one at each sample where the code differs from the one before: at
         0.1 s with the code 1, 0.3 s with 2, 0.5 s with 3, 0.7 s with 2, 0.8 s with 0, 0.9 s with 1 and
         1.1 s with 0. Line 2 rises at 0.4 s and no event is written there.

``"on_strobe": {"line": 2, "onset": "rising"}`` reads the code each time a strobe line changes in the
direction given. Two strobes that find the same code give two events.

.. image:: ../_static/images/events_code_method_on_strobe.png
   :width: 760px
   :align: center
   :alt: The method on_strobe. The same three lines, with the bracket on lines 1 and 0 and with line 2
         in black as the strobe. The strobe rises at 0.2, 0.4, 0.7 and 1.0 s, and those four samples are
         shaded down to the code. Under the code, four events at those times, with the codes 1, 2, 2 and 1.

``"on_pattern": {"patterns": [[0], [1]], "onset": "entering", "end": "leaving"}`` writes an event when
the lines enter one of the patterns, or leave it with ``"onset": "leaving"``. A pattern lists the lines
that are high, and the other lines of ``lines`` are low. The optional ``end`` gives a duration. The lines
are in the patterns while they match any of them. A move from one listed pattern to another starts no
new event, and each event keeps the ``lines_code`` it had at its onset.

.. image:: ../_static/images/events_code_method_on_pattern.png
   :width: 760px
   :align: center
   :alt: The method on_pattern. The same three lines, with the bracket on lines 1 and 0 and with line 2
         in gray. The samples where only line 0 is high, at 0.1, 0.2, 0.9 and 1.0 s, are shaded in one tint
         and labelled [0]. The samples where only line 1 is high, at 0.3, 0.4 and 0.7 s, are shaded in a
         second tint and labelled [1]. Under the code, three events with a duration: from 0.1 s to 0.5 s
         with the code 1, from 0.7 s to 0.8 s with the code 2 and from 0.9 s to 1.1 s with the code 1. A
         note at 0.3 s, where the lines move from the pattern [0] to the pattern [1], says "to [1], same
         event".

This entry reads the code on lines 0 and 1 each time line 2 rises, as in the picture of ``on_strobe``:

.. code-block:: python-console

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
    >>> configuration = {
    ...     "trial_condition": {
    ...         "event_source": "digital_port",
    ...         "event_detection": {"lines": [0, 1], "on_strobe": {"line": 2, "onset": "rising"}},
    ...     },
    ... }
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> interface.create_nwbfile().events["TrialCondition"].to_dataframe().reset_index(drop=True)
       timestamp  lines_code
    0        0.2           1
    1        0.4           2
    2        0.7           2
    3        1.0           1

.. _events_detection_change_triggered:

Change-triggered events
^^^^^^^^^^^^^^^^^^^^^^^

When the hardware timestamps a line change or a strobe, NeuroConv uses the recorded time.
Leave out ``signal_conditioning`` and ``timestamp_estimate`` for these digital events.

With no operations, an entry on such a source writes one row per event. The ``line_changes`` source of
the synthetic recording holds the changes of two lines:

.. code-block:: python-console

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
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

On sources that support ``on_change``, use ``lines`` to choose a line just as you would on a sampled
port. With an ``end``, ``on_change`` pairs each onset with the next opposite change on that line
within the same recording.

.. code-block:: python-console

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
    >>> configuration = {
    ...     "reward_window": {
    ...         "event_source": "line_changes",
    ...         "event_detection": {"lines": [1], "on_change": {"onset": "rising", "end": "falling"}},
    ...     },
    ... }
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> interface.create_nwbfile().events["RewardWindow"].to_dataframe().reset_index(drop=True)
       timestamp  line_index line_change  duration
    0        0.3           1      rising      0.12
    1        0.7           1      rising       NaN

Line 1 falls at 0.05 s before any recorded rise. That change closes an event whose onset is not in
the recording, and it is left out. Its last rise at 0.7 s has no fall after it and gets a ``NaN`` duration.

.. _events_selection:

Selection: which events are kept
--------------------------------

``event_selection`` keeps the events that have the values listed and leaves the others out of the event
type. It maps a payload field to the list of values to keep.

Logged events
^^^^^^^^^^^^^

A source of logged events holds finished events: a time and the values recorded with it. With no
operations, an entry writes them as one event type whose table has a column per payload field.

In the synthetic recording the events of the ``events`` source carry an ``outcome`` of 0 or 1, and each
entry below is the event type of one outcome:

.. code-block:: python-console

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
    >>> configuration = {
    ...     "go_trial": {"event_source": "events", "event_selection": {"outcome": [0]}},
    ...     "no_go_trial": {"event_source": "events", "event_selection": {"outcome": [1]}},
    ...     "aborted_trial": {"event_source": "events", "event_selection": {"outcome": [7]}},
    ... }
    >>> interface = MockEventsInterface(event_payload="single value", event_extraction_configuration=configuration)
    >>> interface.get_event_type_ids()
    ['go_trial', 'no_go_trial', 'aborted_trial']
    >>> interface.get_event_times("go_trial").round(2).tolist()
    [0.1, 0.3]
    >>> interface.get_event_times("aborted_trial").size
    0

.. image:: ../_static/images/events_selection.png
   :width: 760px
   :align: center
   :alt: The table of the events source on the left, with the columns timestamp and outcome and four
         events: 0.1 with outcome 0, 0.2 with outcome 1, 0.3 with outcome 0 and 0.4 with outcome 1. Three
         arrows go from it to three tables, each arrow with the selection of one entry. go_trial, with
         "outcome": [0], holds the events at 0.1 and 0.3. no_go_trial, with "outcome": [1], holds the
         events at 0.2 and 0.4. aborted_trial, with "outcome": [7], holds no events.

The event type id of each event type is the key of its entry. ``event_selection`` takes the values as the
source stores them, here ``0`` and ``1``. The labels that the metadata gives them are applied when the
file is written. A value with no events in the recording, ``7`` above, gives an empty table. That is,
the events were looked for and not found. In ``event_selection``:

- The values of a field are always a list, also when there is one value. A value outside a list, or an
  empty list, raises an error when the interface is constructed.
- Several values keep the events that have any of them, as in ``{"outcome": [0, 1]}``.
- Several fields keep the events that have a listed value in every one of them, as in
  ``{"outcome": [0], "side": ["left"]}``.
- ``None`` in a list keeps the events that have no value in the field.
- A value is compared with the values of the field as they are stored. ``"7"`` in a field of whole
  numbers matches no event and gives an empty table.

Detected and change-triggered events
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On sources that support both operations, ``event_selection`` filters the events produced by
``event_detection``. The following example reads the strobed codes from the detection section
and writes one event type per code.

.. code-block:: python-console

    >>> from neuroconv.tools.testing.mock_interfaces import MockEventsInterface
    >>> strobed_code = {"lines": [0, 1], "on_strobe": {"line": 2, "onset": "rising"}}
    >>> configuration = {
    ...     "left_trial": {
    ...         "event_source": "digital_port",
    ...         "event_detection": strobed_code,
    ...         "event_selection": {"lines_code": [1]},
    ...     },
    ...     "right_trial": {
    ...         "event_source": "digital_port",
    ...         "event_detection": strobed_code,
    ...         "event_selection": {"lines_code": [2]},
    ...     },
    ... }
    >>> interface = MockEventsInterface(event_extraction_configuration=configuration)
    >>> interface.get_event_times("left_trial").round(2).tolist()
    [0.2, 1.0]
    >>> interface.get_event_times("right_trial").round(2).tolist()
    [0.4, 0.7]

If the hardware already captured one word per strobe, the word is a payload field of the recorded
event. Use ``event_selection`` on that field to keep the words you want.

From event types to tables
--------------------------

The event type id is the key of the entry. The events metadata is keyed by it. It is what you
address to name an event type, describe it or route it into a shared table. By default each event type
gets its own table, named with the event type id in camel case: ``camera_exposure`` is written as
``CameraExposure``.
See :ref:`annotate_events_metadata`.

``get_event_type_ids()`` lists the event type ids a configuration resolves to, and
``get_event_times(event_type_id)`` returns the times of one of them without writing a file. That
is the quickest way to find that a cut sits on the wrong side of the noise, or that a line never
changed.

Doing the detection yourself
----------------------------

A configuration states parameters. Anything that needs an algorithm is out of its reach:

- hysteresis or a Schmitt trigger, for a trace that chatters across the cut
- debouncing a mechanical contact
- an adaptive or drifting threshold, or one derived per trial
- peak detection, template matching, or anything reading the history of the trace

For peak detection or hysteresis, work from the original trace. If your rule only needs event times,
get them with ``get_event_times()``. Here a rise on line 0 counts as a lever press, and we ignore
further rises for 0.5 s after each press.

.. code-block:: python

    from pynwb.event import EventsTable

    from neuroconv.tools.nwb_helpers import configure_and_write_nwbfile
    from neuroconv.tools.testing.mock_interfaces import MockEventsInterface

    configuration = {
        "lever_rise": {
            "event_source": "digital_port",
            "event_detection": {"lines": [0], "on_change": {"onset": "rising"}},
        },
    }
    interface = MockEventsInterface(event_extraction_configuration=configuration)
    nwbfile = interface.create_nwbfile()

    table = EventsTable(name="LeverPresses", description="Lever presses at least 0.5 seconds apart.")
    last_press = float("-inf")
    for time in interface.get_event_times("lever_rise"):
        if time - last_press >= 0.5:
            table.add_row(timestamp=time)
            last_press = time
    nwbfile.add_events_table(table)
    configure_and_write_nwbfile(nwbfile, nwbfile_path="session.nwb")

``add_events_table`` puts ``LeverPresses`` beside ``LeverRise`` in ``nwbfile.events``. ``LeverRise`` holds
all three rises at 0.1, 0.5 and 0.9 s. ``LeverPresses`` holds the two that count as presses at 0.1 and
0.9 s.

Limitations and gotchas
-----------------------

.. _events_complete_configuration:

Empty and missing event tables
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In the :ref:`selection example <events_selection>`, the empty ``AbortedTrial`` table tells you that
NeuroConv looked for outcome ``7`` and found zero matches. If you omit the ``aborted_trial`` entry,
NeuroConv skips that table even in sessions where outcome ``7`` occurs.

A missing table leaves the count unknown. For example, the default can omit a digital line that
NeuroConv checked and found quiet. You would see the same result if the line was never recorded.
To preserve zero counts, explicitly request each event type you want to track and give it its own
table.

.. _events_reproducibility:

Reproducible extraction across sessions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose you connect a lever to a sampled digital line. By default, NeuroConv reports both changes
on that line, one when the rat presses the lever and another when it releases it. To count presses,
check how the lever is wired. If the line goes high when the rat presses the lever, use
``"on_change": {"onset": "rising"}``.

Reuse the same configuration across sessions with the same wiring. A configuration replaces the
defaults, so include every event type you want to track, even if you expect zero matches.
NeuroConv gives no warning about sources you leave out.

.. _events_reading_performance:

Reading large recordings
^^^^^^^^^^^^^^^^^^^^^^^^

Without a configuration, NeuroConv may need to read an entire recording when you construct the
interface. For example, to find out which digital lines changed, it may have to check every sample.
If you specify the lines to read, NeuroConv tries to defer reading the samples until you ask for
the events. Some formats still require a scan to identify the available sources.

A selection leaves out the values it does not list
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An entry with ``event_selection`` writes the events that have the listed values, and nothing warns about
the events that have other values. This matters for a configuration that is saved and applied to many
sessions: a value that was not listed and first appears in a later session is not in the file. An entry
on the same source with no ``event_selection`` keeps every event, with the payload fields as columns. It
can be
written beside the entries that select, with the same ``event_detection`` when they have one:

.. code-block:: python

    event_extraction_configuration = {
        "go_trial": {"event_source": "events", "event_selection": {"outcome": [0]}},
        "all_trials": {"event_source": "events"},
    }

The events of ``go_trial`` are then in the file twice, once in each table.

Cut points are in stored values
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Inspect the channel without scaling to choose ``stored_value``. The ``TimeSeries`` for that
channel may use a conversion factor to express the samples in volts. For example, if a stored
value of 550 corresponds to 0.0336 volts on your channel, set ``stored_value`` to ``550``.

A duration can be the sampling grid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A duration detected on a sampled line is a whole number of sampling periods. It carries little
information when the sampling rate is low for the pulse. A 130 Hz line samples every 7.69 ms. A 9 ms
frame pulse of a camera covers one sample or two depending on where it started. Its duration reads
7.69 ms or 15.38 ms, but every pulse is identical.

.. image:: ../_static/images/events_high_period_limit.png
   :width: 700px
   :align: center
   :alt: Four rows on a shared time axis. The real pulse train, every pulse 9 ms wide. The same train as
         sampled at 130 Hz, where one pulse covers one sample and the next covers two. The spans of an
         onset of rising with an end of falling read 7.69 ms, 15.38 ms and 7.69 ms for pulses that are all
         identical. The row of an onset of rising alone gives one time per pulse.

Use ``on_change`` without an ``end`` on such a line. A duration is worth writing once the high period
covers roughly ten samples or more, as for a trial gate or a lever hold. There one sample of
quantization is a small fraction of the real duration.

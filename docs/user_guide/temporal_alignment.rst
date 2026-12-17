Temporal Alignment
==================

Neurophysiology experiments combine several acquisition systems, and each system timestamps its data against its own
**clock**. A conversion has to bring all of them onto one shared clock, the NWB file's ``session_start_time``: every
time stored in the file is measured from it.

NeuroConv does not try to infer the correct timestamps on its own: how your systems were wired and synchronized is
rarely recorded in the files, so in general only you know it. When the source carries timing information the interface
uses the source's native times, so you start from the times the acquisition system actually recorded. Those times are
on that system's clock, which need not coincide with the session clock. By default the interface writes them unchanged, which amounts to
assuming the two clocks coincide; when they do not, aligning is how you place the system's data on the session clock.
Aligning changes only when each sample occurred, never the samples themselves.

Time-bearing objects and the alignment API
------------------------------------------

Alignment acts on an interface's **time-bearing objects**: the units of timed data it exposes for independent
alignment. In most cases, these correspond to neurodata types that carry timestamps.
Examples are the ``TwoPhotonSeries`` of an imaging interface, the ``ElectricalSeries`` of a recording interface,
each ``EventsTable`` of an events interface, with its times in the ``timestamp`` column, and each time column of a
trials table: ``start_time``, ``stop_time`` and any other column whose name ends in ``_time``. By contrast, neurodata types
such as a ``Device``, an
``ImagingPlane`` or the electrodes table are written by interfaces but carry no times, so they are not time-bearing
objects.

Every interface exposes its alignment methods under ``interface.temporal_alignment``, and each time-bearing object is reached
there by its name: ``imaging_interface.temporal_alignment["two_photon_series"]`` is the ``TwoPhotonSeries`` of an imaging
interface. ``get_times`` returns the times an object will write. Before you align anything, those are the source's
native times:

.. code-block:: python

    imaging_interface.temporal_alignment["two_photon_series"].get_times()   # one time per sample, in seconds

Gross and fine alignment
------------------------

You might record a session as separate trials on the same rig, each file's clock starting near zero. Nothing about any
single trial is wrong; the trials just have to be laid out one after another on the session timeline, and sliding each
to the time it began does it, with nothing inside a trial touched. Or a behavior box that ran alongside the recording
may have started a few seconds later: a single trigger shared between the two tells you the gap, and because both ran
at the same rate, sliding the box's whole stream by that one number lines them up. Both are **gross alignment**: the
samples are already correctly spaced on a clock you trust, and only their placement as a whole is off, so a single
rigid shift fixes it.

.. image:: ../_static/images/time_alignment_concatenate.png
   :width: 600px
   :align: center
   :alt: Two panels. On the left, three trial files each start near zero, piled at the start of the axis. On the
         right, each trial is shifted to its own start so the three tile one after another along one session clock,
         the samples inside each trial untouched.

Now put a camera next to the electrophysiology. It keeps its own clock, and because the two clocks tick at slightly
different rates its frame times slide away from the recording, tens of milliseconds by the end of a long session, so
no single shift fixes both the first frame and the last. Two acquisition systems logging in parallel do the same, each
free-running on its own oscillator at a nominally identical rate: they drift apart as the session runs on. This is
**fine alignment**: the streams live on different clocks and the offset between them changes over the session, so no
rigid shift places one on the other and the time of each sample has to be rewritten, usually by interpolating each
stream onto the reference clock through synchronization pulses the systems share. Drift is one way two clocks
disagree, and the same holds when one varies irregularly against the other.

.. image:: ../_static/images/time_alignment_retime.png
   :width: 600px
   :align: center
   :alt: Two panels. On the left, the camera's frames sit on the camera's own clock, and the synchronization pulses
         both systems recorded fall at different times on the camera and on the recording. On the right, each
         frame is re-timed onto the recording's clock, so every pulse coincides on the two and the spacing between
         frames has changed.

An operational way to think about this is to ask whether one rigid shift could ever be right: it is gross alignment
if sliding the stream as a whole lines it up, and fine alignment if no slide does, as when sliding makes the beginning
line up but leaves the end wrong because the gap grows as the session runs on.

.. image:: ../_static/images/time_alignment_gross_vs_fine.png
   :width: 600px
   :align: center
   :alt: Two panels contrasting gross and fine alignment. On the left, a second stream sits at a constant offset from
         every recording instant, so one rigid shift lines it up. On the right, the gap to each recording instant
         grows across the session as the clocks drift, so no single shift works and the times must be rewritten.

The two kinds combine in one conversion: a behavior stream can be shifted by its start delay while the camera is
re-timed against the recording, and an object whose times were rewritten can still be shifted afterwards.

Aligning one object
-------------------

The examples in this section align one time-bearing object. We use the ``TwoPhotonSeries`` of an imaging interface
throughout, reached as ``imaging_interface.temporal_alignment["two_photon_series"]``. Interfaces that write several objects are
covered in `Interfaces with several objects`_.

Gross alignment
~~~~~~~~~~~~~~~

Gross alignment is the case where your data is already on the same clock and only its placement on that clock is wrong.
There are two operations for it, and which one you reach for depends on what you know:

* ``shift_times(delta)``, when you know how far the object is off. It moves the object by ``delta`` seconds from
  wherever it sits now.
* ``move_earliest_observation_to(t)``, when you know when the object's earliest observation occurred. It moves the
  object so that its earliest frame, sample or event sits at ``t`` seconds after ``session_start_time``.

Both are rigid moves: the spacing between samples, the gaps between events and all durations are preserved, and only
the object's position on the session clock changes. They differ when repeated: ``shift_times`` is relative, so repeated
calls add up, while ``move_earliest_observation_to`` is absolute, so repeating it changes nothing.

.. image:: ../_static/images/time_alignment_coarse.png
   :width: 600px
   :align: center
   :alt: Three panels of one time-bearing object. As loaded; after shift_times(3.0), the object 3.0 seconds from
         where it was; after move_earliest_observation_to(5.0), its earliest observation at 5.0 seconds from session start.
         In both moved panels the spacing between its samples is unchanged.

The canonical case for ``shift_times`` is a secondary system that sends a single pulse to the primary system as it
starts: that pulse tells you the offset, and one call moves the whole stream onto the shared clock:

.. code-block:: python

    imaging_interface.temporal_alignment["two_photon_series"].shift_times(3.0)   # every sample now sits 3.0 seconds later

When you know when the earliest observation occurred, for instance that the first imaging sample was acquired 4.2
seconds into the session, give that position to ``move_earliest_observation_to``:

.. code-block:: python

    imaging_interface.temporal_alignment["two_photon_series"].move_earliest_observation_to(4.2)   # the first sample now sits at 4.2 seconds

The reference is the earliest timestamp, even when observations are stored out of chronological order. It is an
actual observation, not the origin of the recording clock. The call preserves observation order and associations
with sample values or event labels. A later ``shift_times`` moves the object from that position.

Fine alignment
~~~~~~~~~~~~~~

Fine alignment is the case where the clocks themselves disagree, so no single shift lines things up and the times have
to be rewritten. There are two ways to do it, and which you use depends on what you already have.

**Set the times directly.** When you already have the correct per-sample times, from a per-sample synchronization
signal or any computation you trust, hand them to ``set_times``:

.. code-block:: python

    imaging_interface.temporal_alignment["two_photon_series"].set_times(frame_times)

These are the times the file will carry: ``set_times`` writes them exactly as given. Call ``get_times`` afterwards
and you get back what you just set. The call replaces whatever the object had, including any earlier shift or
placement, while a shift or placement made afterwards moves the times you set.

**Re-time against a reference clock.** When you do not have the true times, you recover them by comparison with a clock
you trust, the reference clock.

A stream keeps its timestamps on its own clock. Beyond a constant offset, which a shift already handles, two clocks
can diverge in ways no shift can absorb: drifting at slightly different rates, or varying irregularly with no single
rate connecting them at all. When a constant shift cannot reconcile them, you map one clock onto the other point by
point.

That map comes from events the two clocks share, and two systems on different clocks have none, so you create some.
Feed one physical signal into both at once and each records the very same events on its own clock; in practice that
signal is a train of TTL (transistor-transistor logic) pulses, wired into both systems so every pulse is timestamped
twice. Each pulse is then a pair, its time on the reference clock and its time on the stream's clock, and the pairs pin
the two together. ``remap_times`` re-expresses the object's timestamps through those pairs, interpolating for the
samples that fall between pulses:

.. code-block:: python

    # The shared pulses, timestamped on each clock.
    pulses_local = ...       # on the timeline the object currently reports
    pulses_reference = ...   # the same pulses on the reference clock

    imaging_interface.temporal_alignment["two_photon_series"].remap_times(
        local_sync_times=pulses_local,
        reference_sync_times=pulses_reference,
    )

.. figure:: ../_static/images/time_alignment_interpolation.png
   :width: 600px
   :align: center
   :alt: Paired local_sync_times and reference_sync_times define a mapping between clocks. Arrows connect each
         sample's timestamp before and after remapping, including 3.2 seconds becoming 4.8 seconds. Brackets show
         the duration between the same two samples decreasing from 0.5 seconds to 0.25 seconds.

   Same samples, new timestamp values. Remapping can change the duration between two samples: the brackets show
   Δt decreasing from 0.5 s to 0.25 s for the same pair of samples.

``local_sync_times`` is on the timeline the object currently reports, so if you have already shifted it these have to
carry that shift too, while ``reference_sync_times`` is on the clock you are aligning to and cannot vary that way. The
two arrays pair up positionally, index by index, so a pulse that only one system recorded has to be dropped from the
other as well; equal lengths are not proof that the pairing is right.

The pulse times usually come from the TTL line each system recorded: :ref:`extract_events_from_signals` shows how to
read such a line into events, and ``get_event_times`` returns one event type's times.

Choosing how the map is built
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The map between the pulses is built with :func:`numpy.interp`, so a sample falling between two pulses is placed
proportionally between them, and samples outside the first and last pulse are clamped to the nearest reference time
rather than extrapolated. ``interpolation_function`` is how you change that, and there are two cases.

The first is when you want ``numpy.interp`` itself, with different arguments. Bind them with :func:`functools.partial`,
for instance to mark the samples outside the pulse range instead of clamping them:

.. code-block:: python

    from functools import partial

    imaging_interface.temporal_alignment["two_photon_series"].remap_times(
        local_sync_times=pulses_local,
        reference_sync_times=pulses_reference,
        interpolation_function=partial(np.interp, left=np.nan, right=np.nan),
    )

The second is when you want a different scheme altogether, a spline or a fit that extrapolates. Any callable will do,
as long as it takes the object's times and the two pulse arrays and returns the remapped times, which is
``numpy.interp``'s own signature:

.. code-block:: python

    from scipy.interpolate import interp1d

    def extrapolating(times, local_sync_times, reference_sync_times):
        return interp1d(local_sync_times, reference_sync_times, fill_value="extrapolate")(times)

    imaging_interface.temporal_alignment["two_photon_series"].remap_times(
        local_sync_times=pulses_local,
        reference_sync_times=pulses_reference,
        interpolation_function=extrapolating,
    )

None of this is a closed set. If the map you need is not expressible this way, compute the times you want by whatever
means you like and hand them to ``set_times``, which writes exactly what you give it.

Interfaces with several objects
-------------------------------

Many interfaces write more than one time-bearing object: an events interface has one per event type, and a video
interface one per file. Which objects an interface writes depends on the interface. A few examples:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Interface
     - Time-bearing objects
   * - Recording
     - one ``ElectricalSeries`` per recording segment
   * - Events
     - each ``EventsTable``
   * - External video
     - one object per video file, named after the file
   * - Audio
     - the ``AcousticWaveformSeries``, keyed by its ``metadata_key``
   * - Trials or epochs
     - each column whose name ends in ``_time``, keyed by that name: ``start_time``, ``stop_time`` and so on

``temporal_alignment`` works as a dictionary whose keys (which as a general rule are derived from a ``metadata_key`` plus
qualifiers) allow access to the specific time-bearing objects:

.. code-block:: python

    video_interface.temporal_alignment.keys()                    # e.g. ("trial_01", "trial_02", "trial_03")

    video_interface.temporal_alignment["trial_01"].get_times()
    video_interface.temporal_alignment["trial_01"].set_times(times)
    video_interface.temporal_alignment["trial_01"].remap_times(local_sync_times=pulses_local, reference_sync_times=pulses_reference)

A session recorded as separate trial files may have each file's clock starting near zero. When you know the time each
file's first frame was acquired on the session clock, place each object with ``move_earliest_observation_to``:

.. code-block:: python

    video_interface.temporal_alignment["trial_01"].move_earliest_observation_to(0.0)
    video_interface.temporal_alignment["trial_02"].move_earliest_observation_to(65.0)
    video_interface.temporal_alignment["trial_03"].move_earliest_observation_to(130.0)

Each call places one file and leaves its siblings where they are.

A correction can also belong to one object. If a synchronization check finds one already-positioned trial video
40 milliseconds late, shift that video without moving its siblings:

.. code-block:: python

    video_interface.temporal_alignment["trial_02"].shift_times(-0.040)

As a convenience, we allow some of the methods to work on all the items of the ``temporal_alignment``. Calling
``shift_times``, ``move_earliest_observation_to`` and ``remap_times`` without a key will operate on all the time-bearing objects.

``temporal_alignment.shift_times(delta)`` moves every object of the interface by ``delta``, so their relationships stay intact:
they slide together by the same amount. Use it when their relative timing is already correct and the whole group needs
the same correction:

.. code-block:: python

    video_interface.temporal_alignment.shift_times(3.0)   # every video now sits 3.0 seconds later on the session clock

You can also move an entire interface to a known position:

.. code-block:: python

    video_interface.temporal_alignment.move_earliest_observation_to(100.0)

The interface uses the earliest observation across its objects and moves every object by the same amount. The three trials
above now start at 100, 164.96 and 230 seconds, preserving the correction to the second trial. Their relative timing
stays intact.
Calling ``move_earliest_observation_to(100.0)`` separately on each trial would instead put each trial's earliest
observation at 100 seconds.

.. image:: ../_static/images/time_alignment_moves_together.png
   :width: 600px
   :align: center
   :alt: Three panels of one interface's three time-bearing objects. As loaded; after temporal_alignment.shift_times(3.0),
         every object 3.0 seconds from where it was; after temporal_alignment.move_earliest_observation_to(5.0), the earliest observation at
         5.0 seconds from session start. In both moved panels the gaps between the objects are unchanged.

Calling ``temporal_alignment.remap_times`` uses one set of synchronization-pulse pairs to transform every object's
timestamps. As an example, consider a recording setup with a camera and an electrophysiology system that both
timestamp the same synchronization pulses. The camera saves several video files while keeping its clock running
between files. Use the camera's pulse times as ``local_sync_times`` and the electrophysiology system's pulse times
as ``reference_sync_times``. Calling ``video_interface.temporal_alignment.remap_times`` then maps every file's frame times
onto the electrophysiology clock.

.. figure:: ../_static/images/time_alignment_remap_together.png
   :width: 600px
   :align: center
   :alt: One set of local_sync_times and reference_sync_times defines a mapping from the continuous camera clock
         to the electrophysiology clock. A single video_interface.temporal_alignment.remap_times call applies this mapping
         to sample timestamps in trial_01, trial_02 and trial_03. Each file remains a separate object.

   Each video file is a separate time-bearing object. Because their timestamps share one continuous camera clock,
   one set of pulse pairs maps all three files onto the electrophysiology clock.

If each trial restarts the camera clock at zero and needs different pulse pairs, remap each video separately
through its key.

Alignment in a converter
------------------------

A converter is where alignment usually happens, since that is where several interfaces meet. A converter has a
``temporal_alignment`` of its own, and its keys nest: the first key is the name of an interface the converter holds, and
``converter.temporal_alignment[name]`` is that interface's ``temporal_alignment``. From there, indexing continues into the interface's
own objects as before:

.. code-block:: python

    converter.temporal_alignment.keys()               # e.g. ("Recording", "Behavior", "Video")
    converter.temporal_alignment["Video"].keys()      # e.g. ("trial_01", "trial_02", "trial_03")
    converter.temporal_alignment["Video"]["trial_02"].shift_times(-0.040)   # one file of the video interface

Called on the converter's ``temporal_alignment`` itself, ``shift_times`` and ``move_earliest_observation_to`` move every interface it holds by
one common amount, just as an interface moves its objects. An interface without a ``temporal_alignment`` is skipped with
a warning. Calling ``remap_times`` there applies one map to every interface, which is right only when all of them run
on one clock. Each interface usually has its own clock and its own correction, so most alignment is one call per
interface.

With a ``ConverterPipe``
~~~~~~~~~~~~~~~~~~~~~~~~

A ``ConverterPipe`` joins interfaces you have already built. Pass them as a dictionary so that you choose their names;
given a list, the pipe names each interface after its class and numbers repeated classes. Align after building the pipe
and before running the conversion:

.. code-block:: python

    from neuroconv import ConverterPipe

    converter = ConverterPipe(data_interfaces=dict(Recording=recording_interface, Behavior=behavior_interface))

    behavior_delay = ...  # how far the behavior box starts after the recording, however you obtain it
    converter.temporal_alignment["Behavior"].shift_times(behavior_delay)

    converter.run_conversion(nwbfile_path="session.nwb")

With an ``NWBConverter``
~~~~~~~~~~~~~~~~~~~~~~~~

A subclass of :py:class:`.NWBConverter` packages a conversion you run repeatedly. Its interface names are the keys of
``data_interface_classes``, and the alignment goes in the same place, after building the converter and before running
the conversion:

.. code-block:: python

    from neuroconv import NWBConverter

    class ExampleNWBConverter(NWBConverter):
        data_interface_classes = dict(
            Recording=SpikeGLXRecordingInterface,
            Behavior=TDTEventsInterface,
        )

    converter = ExampleNWBConverter(source_data=source_data)

    behavior_delay = ...  # how far the behavior box starts after the recording, however you obtain it
    converter.temporal_alignment["Behavior"].shift_times(behavior_delay)

    converter.run_conversion(nwbfile_path="session.nwb")

With either converter you apply whatever each stream needs: ``shift_times`` for a correction,
``move_earliest_observation_to`` for a destination, or ``remap_times`` to re-time a drifting stream against the
reference, on ``converter.temporal_alignment[name]`` for a whole interface or on
``converter.temporal_alignment[name][key]`` for one of its objects.

One caveat applies to both: the calls mutate the live interfaces, so a step that runs twice compounds unless it states
a result. A ``shift_times`` shifts twice and a ``remap_times`` remaps times that were already remapped, while
``move_earliest_observation_to`` and ``set_times`` can be repeated. Build the converter fresh per conversion.

Remapping in a converter
~~~~~~~~~~~~~~~~~~~~~~~~

``remap_times`` on ``converter.temporal_alignment[name]`` remaps every object of that interface with the pulse pairs
you pass. Interfaces on different clocks each get their own call, with their own pulses:

.. code-block:: python

    converter.temporal_alignment["Video"].remap_times(
        local_sync_times=camera_pulses_local,
        reference_sync_times=camera_pulses_reference,
    )
    converter.temporal_alignment["Behavior"].remap_times(
        local_sync_times=behavior_pulses_local,
        reference_sync_times=behavior_pulses_reference,
    )

.. figure:: ../_static/images/time_alignment_converter_remap.png
   :width: 600px
   :align: center
   :alt: A converter drawn as a box holding three interfaces. The recording has one time-bearing object and gets
         no call. The video has three trial files, shown as recorded and after one remap_times call on the Video
         interface, with an arrow from every frame of the three files to its new time. The behavior stream has one
         object, shown the same way after its own call.

   Each dashed box is one interface of the converter. The call on ``converter.temporal_alignment["Video"]`` remaps
   its three files together, the call on ``converter.temporal_alignment["Behavior"]`` remaps its one object, and
   the recording, which gets no call, keeps its times.

``remap_times`` on a converter applies one set of pulse pairs to every interface it holds. Use it where all of those
interfaces were recorded on one clock. A camera is a common case. In this example each pose estimate carries the time
of the video frame it came from, so the video and the pose both run on the camera's clock. Group the two in a
converter of their own and one call remaps both:

.. code-block:: python

    video_and_pose = ConverterPipe(data_interfaces=dict(Video=video_interface, Pose=pose_interface))

    # Right: both interfaces under video_and_pose run on the camera's clock.
    video_and_pose.temporal_alignment.remap_times(
        local_sync_times=camera_pulses_local,
        reference_sync_times=camera_pulses_reference,
    )

    # The session converter holds the recording next to them. The recording gets no call and keeps its times.
    converter = ConverterPipe(data_interfaces=dict(Recording=recording_interface, VideoAndPose=video_and_pose))

.. figure:: ../_static/images/time_alignment_camera_converter.png
   :width: 600px
   :align: center
   :alt: Two panels, as loaded and after remapping, inside an outline labelled session converter. At the top of
         each panel is a neural recording on the reference clock. Below it a shaded box labelled video_and_pose,
         a converter on the camera clock, holds a row of video frames and a trace of paw height from the pose
         estimates, with the call video_and_pose.temporal_alignment.remap_times printed inside the box. As loaded,
         the frame where the paw peaks is stamped 600.00 seconds while the recording at that instant reads 600.06
         seconds. After remapping, that frame and its pose sample both sit at 600.06 seconds, and the recording
         is unchanged.

   The call is made on ``video_and_pose``, so it reaches the video and the pose estimates and nothing else. The
   recording, which is the reference, keeps its times.

Once the group is part of the session converter it is also reachable there, as
``converter.temporal_alignment["VideoAndPose"]``. The same call on the session converter itself would apply the
camera's pulse pairs to the recording as well:

.. code-block:: python

    # Wrong: the recording runs on its own clock and is remapped with the camera's pulses.
    converter.temporal_alignment.remap_times(
        local_sync_times=camera_pulses_local,
        reference_sync_times=camera_pulses_reference,
    )

NeuroConv does not know which clock an interface runs on, so this call raises no error and writes wrong recording
times.

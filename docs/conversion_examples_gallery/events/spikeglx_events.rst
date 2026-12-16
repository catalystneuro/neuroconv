SpikeGLX Events Conversion
--------------------------

.. code-block:: bash

    pip install "neuroconv[spikeglx]"

Use :py:class:`~neuroconv.datainterfaces.ecephys.spikeglx.spikeglxnidqeventsinterface.SpikeGLXNIDQEventsInterface`
to convert events from the NIDQ board. By default, NeuroConv reads the digital lines when you
create the interface. Each line that changes state gets one table with a row for each rising
or falling edge.

.. code-block:: python

    >>> from neuroconv.datainterfaces import SpikeGLXNIDQEventsInterface
    >>>
    >>> folder_path = f"{ECEPHY_DATA_PATH}/spikeglx/DigitalChannelTest_g0"
    >>>
    >>> interface = SpikeGLXNIDQEventsInterface(folder_path=folder_path)
    >>>
    >>> metadata = interface.get_metadata()
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> nwbfile_path = output_folder / "my_spikeglx_nidq_events.nwb"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

Only line 0 changes state in this recording, so the conversion writes one events table,
``NidqXD0Bit0``, with 326 rows.

SpikeGLX packs up to 16 digital lines into one word per sample. To select a line, use the
word name (for example, ``XD0``) as the ``event_source`` and its zero-based bit position in
``lines``. If your recording includes analog channels, use the board name of the channel
(for example, ``XA3``) and specify a threshold in stored values.
``SpikeGLXNIDQEventsInterface.get_available_event_sources`` lists the word and the analog
channels of a recording.

The analog channels are written as continuous signals by
:py:class:`~neuroconv.datainterfaces.ecephys.spikeglx.spikeglxnidqanaloginterface.SpikeGLXNIDQAnalogInterface`,
see :doc:`the SpikeGLX recording page <../recording/spikeglx>`.

See :ref:`extract_events_from_signals` and :ref:`annotate_events_metadata`.

.. note::

    ``SpikeGLXNIDQInterface`` also writes events, the high periods of every digital line
    by default. The interface is deprecated and will be removed in v0.13.0, together with its
    ``digital_channel_groups`` and ``detection_configuration`` arguments. Use
    ``SpikeGLXNIDQEventsInterface`` with ``event_extraction_configuration`` instead.

Sync line of a probe or a OneBox
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every imec and OneBox stream ends with an ``SY`` word, and line 6 of the word carries the sync
square wave that is used to align the streams of a run. Use
:py:class:`~neuroconv.datainterfaces.ecephys.spikeglx.spikeglxsynceventsinterface.SpikeGLXSyncEventsInterface`
to write the changes of that line as events. Name the sync stream to read in ``stream_id``, for
example ``"imec0.ap-SYNC"``, ``"imec1.lf-SYNC"`` or ``"obx0-SYNC"``.

.. code-block:: python

    >>> from neuroconv.datainterfaces import SpikeGLXSyncEventsInterface
    >>>
    >>> folder_path = f"{ECEPHY_DATA_PATH}/spikeglx/multi_probe_multi_dock_multi_shank_filename_without_info"
    >>>
    >>> interface = SpikeGLXSyncEventsInterface(folder_path=folder_path, stream_id="imec0.ap-SYNC")
    >>>
    >>> metadata = interface.get_metadata()
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> nwbfile_path = output_folder / "my_spikeglx_sync_events.nwb"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

The sync line rises once in this short recording, so the conversion writes one events table,
``Imec0Sync``, with one row. The table is named after the stream, so the sync lines of several
probes can be written to one file. :py:class:`~neuroconv.converters.SpikeGLXConverterPipe` adds
this interface for each probe by default.

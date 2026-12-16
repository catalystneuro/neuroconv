SpikeGLX Events Conversion
--------------------------

.. code-block:: bash

    pip install "neuroconv[spikeglx]"

Use :py:class:`~neuroconv.datainterfaces.ecephys.spikeglx.spikeglxnidqinterface.SpikeGLXNIDQInterface`
to convert events from the NIDQ board. By default, NeuroConv reads the digital lines when you
create the interface. Each line that changes state gets one table with a row for each rising
or falling edge. Analog channels are written as continuous signals.

.. code-block:: python

    >>> from neuroconv.datainterfaces import SpikeGLXNIDQInterface
    >>>
    >>> folder_path = f"{ECEPHY_DATA_PATH}/spikeglx/DigitalChannelTest_g0"
    >>>
    >>> interface = SpikeGLXNIDQInterface(folder_path=folder_path)
    >>>
    >>> metadata = interface.get_metadata()
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> nwbfile_path = output_folder / "my_spikeglx_nidq_events.nwb"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

Only line 0 changes state in this recording, so the conversion writes one events table,
``XD0Bit0``, with 326 rows.

SpikeGLX packs up to 16 digital lines into one word per sample. To select a line, use the
word name (for example, ``XD0``) as the ``event_source`` and its zero-based bit position in
``lines``. If your recording includes analog channels, use the board name of the channel
(for example, ``XA3``) and specify a threshold in stored values. Pass
``event_extraction_configuration={}`` to write only the continuous signals.

See :ref:`extract_events_from_signals` and :ref:`annotate_events_metadata`.

.. note::

    ``digital_channel_groups`` is deprecated and will be removed in v0.13.0. Use
    ``event_extraction_configuration`` instead. Each legacy group now produces one
    ``EventsTable`` in ``nwbfile.events`` with both edges on the recording clock.
    The ``event_type`` column identifies each edge using the names in ``labels_map``.

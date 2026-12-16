Blackrock Events data conversion
--------------------------------

Install NeuroConv with the additional dependencies necessary for reading Blackrock event files.

.. code-block:: bash

    pip install "neuroconv[blackrock_events]"

Use :py:class:`~neuroconv.datainterfaces.events.blackrock_events.blackrockeventsdatainterface.BlackrockEventsInterface`
to convert a Blackrock event file (``.nev``). By default, NeuroConv writes one table for each
source that recorded events (``digital_inputs``, ``serial_input``, ``comments`` or ``recording_events``).

.. code-block:: python

    >>> from neuroconv.datainterfaces import BlackrockEventsInterface

    >>> file_path = ECEPHY_DATA_PATH / "blackrock" / "version_2_3" / "events" / "frame_counter_comments" / "frame_counter_comments.nev"
    >>> interface = BlackrockEventsInterface(file_path=file_path, verbose=False)

    >>> # Extract what metadata we can from the source file (session_start_time is read from the header)
    >>> metadata = interface.get_metadata()
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")

    >>> # Choose a path for saving the nwb file and run the conversion
    >>> interface.run_conversion(nwbfile_path=path_to_save_nwbfile, metadata=metadata)

To extract events from individual digital lines, set ``digital_inputs_capture_mode`` to the
capture mode you used in Central. The event file does not record this setting.

See :ref:`extract_events_from_signals` and :ref:`annotate_events_metadata`.

.. seealso::

    Other Blackrock data interfaces:

    - :doc:`../recording/blackrock` to convert Blackrock extracellular electrophysiology recordings.
    - :doc:`../sorting/blackrock` to convert Blackrock spike sorting data.

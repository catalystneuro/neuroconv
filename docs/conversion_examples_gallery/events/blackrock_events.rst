Blackrock Events data conversion
--------------------------------

Install NeuroConv with the additional dependencies necessary for reading Blackrock event files.

.. code-block:: bash

    pip install "neuroconv[blackrock_events]"

Convert the digital input events, the serial input events, the comments and the recording events of a Blackrock event file (``.nev``) to NWB using :py:class:`~neuroconv.datainterfaces.events.blackrock_events.blackrockeventsdatainterface.BlackrockEventsInterface`.
The packets of each of these sources that the file holds (``digital_inputs``, ``serial_input``, ``comments`` and ``recording_events``) are written as a ``pynwb.event.EventsTable`` into ``nwbfile.events``.
To read events on the lines of the digital input port, state how Central captured the port with ``digital_inputs_capture_mode`` and describe the events in ``event_extraction_configuration``. See :ref:`extract_events_from_signals`.

How the event types are named, described and grouped into tables is driven entirely by the editable events metadata. See :ref:`annotate_events_metadata`.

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

.. seealso::

    Other Blackrock data interfaces:

    - :doc:`../recording/blackrock` to convert Blackrock extracellular electrophysiology recordings.
    - :doc:`../sorting/blackrock` to convert Blackrock spike sorting data.

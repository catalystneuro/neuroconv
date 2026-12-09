Neuralynx Events data conversion
--------------------------------

Install NeuroConv with the additional dependencies necessary for reading Neuralynx event files.

.. code-block:: bash

    pip install "neuroconv[neuralynx_events]"

Convert the events of a Neuralynx event file (``.nev``) to NWB using :py:class:`~neuroconv.datainterfaces.events.neuralynx_events.neuralynxeventsdatainterface.NeuralynxEventsInterface`.
Every record of the file (TTL changes, recording starts and stops, typed comments) is written as a row of a ``pynwb.event.EventsTable`` in ``nwbfile.events``.

How the event types are named, described and grouped into tables is driven entirely by the editable events metadata. See :ref:`annotate_events_metadata`.

.. code-block:: python

    >>> from neuroconv.datainterfaces import NeuralynxEventsInterface

    >>> file_path = ECEPHY_DATA_PATH / "neuralynx" / "pegasus" / "version_2_1_1_development" / "events" / "ttl_and_start_stop" / "Events_0008.nev"
    >>> interface = NeuralynxEventsInterface(file_path=file_path, verbose=False)

    >>> # Extract what metadata we can from the source file (session_start_time is read from the header)
    >>> metadata = interface.get_metadata()
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")

    >>> # Choose a path for saving the nwb file and run the conversion
    >>> interface.run_conversion(nwbfile_path=path_to_save_nwbfile, metadata=metadata)

To read the records of one source as event types of their own, list the sources and name one in
``event_extraction_configuration``. The source of a TTL record is its text without the captured word, so the records of
a port share it, and ``event_selection`` keeps the records of one word of the port. Each entry is one event type.
Records with no TTL value, such as the start and stop of the recording, have no source and are written only in the
default table:

.. code-block:: python

    >>> NeuralynxEventsInterface.get_available_event_sources(file_path=file_path)
    ['TTL Input on AcqSystem1_0 board 0 port 2']
    >>> event_extraction_configuration = {
    ...     "port_2": {
    ...         "event_source": "TTL Input on AcqSystem1_0 board 0 port 2",
    ...         "event_selection": {"ttl_value": [1]},
    ...     },
    ... }
    >>> interface = NeuralynxEventsInterface(file_path=file_path, event_extraction_configuration=event_extraction_configuration)
    >>> interface.get_event_type_source_ids()
    ['port_2']

.. seealso::

    Other Neuralynx data interfaces:

    - :doc:`../recording/neuralynx` to convert Neuralynx extracellular electrophysiology recordings.
    - :doc:`../sorting/neuralynx` to convert Neuralynx spike sorting data.

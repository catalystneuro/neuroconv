Neuralynx Events data conversion
--------------------------------

Install NeuroConv with the additional dependencies necessary for reading Neuralynx event files.

.. code-block:: bash

    pip install "neuroconv[neuralynx_events]"

Convert the events of a Neuralynx event file (``.nev``) to NWB using :py:class:`~neuroconv.datainterfaces.events.neuralynx_events.neuralynxeventsdatainterface.NeuralynxEventsInterface`.
By default, NeuroConv writes all records to one table in file order, including TTL changes,
recording starts and stops, and typed comments.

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

Each TTL port is a source, such as ``TTL Input on AcqSystem1_0 board 0 port 2``. To keep
specific words from a port, use ``event_selection`` on ``ttl_value``. Records without a TTL
value, such as recording starts and stops, appear only in the default table.

See :ref:`extract_events_from_signals` and :ref:`annotate_events_metadata`.

.. seealso::

    Other Neuralynx data interfaces:

    - :doc:`../recording/neuralynx` to convert Neuralynx extracellular electrophysiology recordings.
    - :doc:`../sorting/neuralynx` to convert Neuralynx spike sorting data.

TDT Events data conversion
--------------------------

Install NeuroConv with the additional dependencies necessary for reading `Tucker-Davis Technologies (TDT) <https://www.tdt.com/>`_ event data.

.. code-block:: bash

    pip install "neuroconv[tdt_events]"

Convert discrete TDT events (epocs such as port entries or nose pokes) to NWB using :py:class:`~neuroconv.datainterfaces.events.tdt_events.tdteventsdatainterface.TDTEventsInterface`.
By default, each epoc store with events gets its own table. To skip specific stores,
pass their names in ``exclude_events``.

.. code-block:: python

    >>> from neuroconv.datainterfaces import TDTEventsInterface

    >>> folder_path = ECEPHY_DATA_PATH / "tdt" / "epocs_with_offsets_1"

    >>> interface = TDTEventsInterface(folder_path=folder_path, verbose=False)

    >>> # Extract what metadata we can from the source files (session_start_time is read from the tank)
    >>> metadata = interface.get_metadata()
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")

    >>> # Choose a path for saving the nwb file and run the conversion
    >>> interface.run_conversion(nwbfile_path=path_to_save_nwbfile, metadata=metadata)

For an overview of logged events, see :ref:`extract_events_from_signals`.
To describe what each epoc represents, see :ref:`annotate_events_metadata`.

.. seealso::

    Other TDT data interfaces:

    - :doc:`../recording/tdt` to convert TDT extracellular electrophysiology recordings.
    - :doc:`../fiberphotometry/tdt_fp` to convert TDT fiber photometry signals.

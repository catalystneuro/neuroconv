OpenEphys Binary Events data conversion
---------------------------------------

Convert the discrete events of an `Open Ephys <https://open-ephys.org/gui>`_ binary recording to NWB using
:py:class:`~neuroconv.datainterfaces.events.openephys_events.openephysbinaryeventsdatainterface.OpenEphysBinaryEventsInterface`.
By default, NeuroConv writes one table for each digital event stream that recorded changes
and a separate table for Message Center annotations, if present. Each rising or falling edge
gets its own row. The timestamp is the sample number divided by the stream's sampling rate.

Install NeuroConv with the additional dependencies necessary for reading Open Ephys binary events.

.. code-block:: bash

    pip install "neuroconv[openephys_events]"

Pass an experiment folder (``Record Node <id>/experiment<index>``) or a parent folder containing
a single experiment. Use ``get_available_experiments`` to list the experiments in a session.

.. code-block:: python

    >>> from neuroconv.datainterfaces import OpenEphysBinaryEventsInterface

    >>> folder_path = ECEPHY_DATA_PATH / "openephysbinary" / "v0.6.x_neuropixels_missing_folders"

    >>> interface = OpenEphysBinaryEventsInterface(folder_path=folder_path)

    >>> # session_start_time is the computer clock when the experiment's sample count started
    >>> metadata = interface.get_metadata()
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")

    >>> # Choose a path for saving the nwb file and run the conversion
    >>> interface.run_conversion(nwbfile_path=path_to_save_nwbfile, metadata=metadata)

Digital sources are named after the stream and event folder, such as ``PXIe-6341/TTL``.
Each edge keeps its ``sample_number``, signed ``open_ephys_state``, zero-based ``line_index``,
``line_change`` and, when available, ``full_word``. Text annotations come from ``MessageCenter``.
The interface skips events from plugins such as Phase Detector and Network Events.

To pair rising and falling edges into pulses, see :ref:`extract_events_from_signals`.
To describe the resulting events, see :ref:`annotate_events_metadata`.

.. seealso::

    - :doc:`../recording/openephys` to convert the Open Ephys extracellular electrophysiology recording
      these events were recorded alongside.

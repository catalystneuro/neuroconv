NeuroExplorer Events data conversion
------------------------------------

Convert the Event and Marker variables of a NeuroExplorer file (``.nex`` or ``.nex5``) to NWB using
:py:class:`~neuroconv.datainterfaces.events.neuroexplorer_events.neuroexplorereventsdatainterface.NeuroExplorerEventsInterface`.
By default each populated event source gets its own ``EventsTable``. A Marker variable adds one
column per stored marker field. ``FrameStart`` and ``FrameEnd`` are omitted from the event sources
when their timestamps are already represented by the stored ``Frame`` intervals.

.. code-block:: python

    >>> from datetime import datetime
    >>> from zoneinfo import ZoneInfo
    >>> from pynwb import NWBHDF5IO
    >>> from neuroconv.datainterfaces import NeuroExplorerEventsInterface

    >>> file_path = ECEPHY_DATA_PATH / "neuroexplorer" / "TestDataFileForHowTo.nex5"
    >>> interface = NeuroExplorerEventsInterface(file_path=file_path)
    >>> interface.get_event_type_ids()
    ['Event04', 'Event05', 'Trial_start', 'Strobed', 'StrobedStoredAsNumbers']

    >>> metadata = interface.get_metadata()
    >>> # The file does not store when the recording started, so set it
    >>> metadata["NWBFile"]["session_start_time"] = datetime(2020, 1, 1, 12, 0, tzinfo=ZoneInfo("US/Pacific"))
    >>> interface.run_conversion(nwbfile_path=path_to_save_nwbfile, metadata=metadata)
    >>> with NWBHDF5IO(path_to_save_nwbfile, mode="r") as io:
    ...     strobed = io.read().get_events_table("Strobed")
    ...     print(strobed["DIO"][:3].tolist())
    ['25624', '01000', '00000']

How the event types are named, described and grouped into tables is driven by the editable events metadata. See
:ref:`annotate_events_metadata`.

Name each requested variable with ``event_source`` in ``event_extraction_configuration``. Use
``event_selection`` to keep marker rows by their stored field values. An entry that names an empty
Event or Marker variable writes an empty table.

.. code-block:: python

    >>> NeuroExplorerEventsInterface.get_available_event_sources(file_path=file_path)
    ['Event04', 'Event05', 'Trial_start', 'Strobed', 'StrobedStoredAsNumbers']
    >>> event_extraction_configuration = {
    ...     "trial_start": {"event_source": "Trial_start"},
    ...     "strobe": {"event_source": "Strobed", "event_selection": {"DIO": ["01000"]}},
    ... }
    >>> interface = NeuroExplorerEventsInterface(
    ...     file_path=file_path, event_extraction_configuration=event_extraction_configuration
    ... )
    >>> interface.get_event_type_ids()
    ['trial_start', 'strobe']
    >>> interface.get_event_times("strobe").tolist()
    [1.73595, 3.764725, 5.84025, 7.8384, 9.89255]

Plexon Events Conversion
------------------------

Use :py:class:`~neuroconv.datainterfaces.ecephys.plexon.plexoneventsinterface.PlexonEventsInterface`
to convert the individual digital inputs and strobed words recorded in a PLX file.
By default, each populated experimental event channel gets its own table. The
``strobed_word`` column holds the full unsigned 16-bit value captured at each strobe.

.. code-block:: python

    >>> from zoneinfo import ZoneInfo
    >>> from pynwb import NWBHDF5IO
    >>> from neuroconv.datainterfaces import PlexonEventsInterface
    >>>
    >>> file_path = (
    ...     ECEPHY_DATA_PATH / "plexon" / "plx" / "trode_layout" / "tetrode"
    ...     / "spikes_wideband_field_potentials_and_events.plx"
    ... )
    >>> interface = PlexonEventsInterface(file_path=file_path)
    >>> interface.get_event_type_ids()
    ['EVT01', 'EVT02', 'EVT03', 'Strobed']
    >>> metadata = interface.get_metadata()
    >>> session_start_time = metadata["NWBFile"]["session_start_time"].replace(tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> metadata["NWBFile"].update(session_start_time=session_start_time)
    >>> events_path = output_folder / "plexon_events.nwb"
    >>> interface.run_conversion(nwbfile_path=events_path, metadata=metadata)
    >>> with NWBHDF5IO(events_path, mode="r") as io:
    ...     print(io.read().events["Strobed"]["strobed_word"][:].tolist())
    [65281, 65282, 65283, 65284]

``get_available_event_sources(file_path)`` lists the supported channels in the PLX header,
including channels that recorded no events.

To keep specific words, use ``event_selection`` on ``strobed_word``. See
:ref:`extract_events_from_signals` and :ref:`annotate_events_metadata`.

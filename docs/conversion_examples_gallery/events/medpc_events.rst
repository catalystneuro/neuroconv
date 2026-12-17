MedPC Events data conversion
----------------------------

MedPC output files contain information about operant behavior such as nose pokes and rewards. MedPC events need
only NeuroConv's core dependencies, but the ``medpc`` extra is available for a consistent install command.

.. code-block:: bash

    pip install "neuroconv[medpc]"

MedPC names variables with single letters. Check the MSN program to identify which variables
hold the event times and which of the two layouts below your file uses.

See :ref:`extract_events_from_signals` for the extraction settings and
:ref:`annotate_events_metadata` for how to describe the variables and event codes.

Each event type in its own variable
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The program gave each kind of event its own variable, so ``A`` holds the times of one event type and ``C`` the
times of another. Nothing is packed into the values.

.. code-block:: text

    A:
         0:      175.150      270.750      762.050      762.900     1042.600
    C:
         0:      330.050      362.500      947.200     1232.100     1233.400

Use :py:class:`~neuroconv.datainterfaces.events.medpc_events.medpceventsdatainterface.MedPCArrayEventsInterface`.
Nothing in the file marks a variable as events, so ``event_extraction_configuration`` has one entry per event
type, naming the variable that holds it as the ``event_source``.

.. code-block:: python

    >>> from zoneinfo import ZoneInfo
    >>> from neuroconv.datainterfaces import MedPCArrayEventsInterface
    >>>
    >>> # For this data interface we need to pass the output file from MedPC
    >>> file_path = f"{BEHAVIOR_DATA_PATH}/medpc/example_medpc_file_06_06_2024.txt"
    >>> # Change the file_path to the appropriate location in your system
    >>> array_interface = MedPCArrayEventsInterface(
    ...     file_path=file_path,
    ...     session_header={"Start Date": "04/09/19", "Start Time": "10:34:30"},
    ...     event_extraction_configuration={
    ...         "left_nose_poke": {"event_source": "A"},
    ...         "left_reward": {"event_source": "B"},
    ...         "right_nose_poke": {"event_source": "C"},
    ...         "right_reward": {"event_source": "D"},
    ...         # An entry naming a duration is durative: G holds the port entry onsets and E their durations
    ...         "port_entry": {"event_source": "G", "event_source_options": {"duration": "E"}},
    ...     },
    ...     # This program stored elapsed times in seconds, the default. Pass time_unit where yours used
    ...     # another unit, and relative_mode=True where it stored the gap since the previous event.
    ...     # The file records neither.
    ... )
    >>>
    >>> # Extract what metadata we can from the source file, which includes the session start time and the
    >>> # subject read from the header
    >>> metadata = array_interface.get_metadata()
    >>> # The file states no time zone, so we add it
    >>> session_start_time = metadata["NWBFile"]["session_start_time"].replace(tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> metadata["NWBFile"].update(session_start_time=session_start_time)
    >>> # The subject_id comes from the file; the rest is required for DANDI upload
    >>> metadata["Subject"].update(species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> # Choose a path for saving the nwb file and run the conversion
    >>> nwbfile_path = f"{path_to_save_nwbfile}"  # This should be something like: "./saved_file.nwb"
    >>> array_interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

If a second variable holds one value per event, include it as a column using
``event_source_options``. For example, if ``S`` holds stimulus times and ``K`` identifies
each stimulus, the entry is ``{"event_source": "S", "event_source_options": {"payload": ["K"]}}``.

Every event in one variable
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The program put every event into a single variable, with the time before the decimal point and a code for the
event type after it.

.. code-block:: text

    A:
         0:    10602.001    10602.011    10602.051    10852.021    10900.001

Use :py:class:`~neuroconv.datainterfaces.events.medpc_events.medpceventsdatainterface.MedPCPackedEventsInterface`.
Specify the duration of one tick in seconds with ``time_unit``. The file does not record it.
The example writes one table for all events in ``A``. The ``event_code`` column holds the
digits after the decimal point as an integer, so ``.011`` becomes ``11``. To write a separate
table for each code present, pass ``events_variable="A"`` in place of the configuration.

.. code-block:: python

    >>> from zoneinfo import ZoneInfo
    >>> from neuroconv.datainterfaces import MedPCPackedEventsInterface
    >>>
    >>> file_path = f"{BEHAVIOR_DATA_PATH}/medpc/event_type_in_column_laubach_lab/ExampleFile2"
    >>> packed_interface = MedPCPackedEventsInterface(
    ...     file_path=file_path,
    ...     session_header={"Start Date": "09/25/15", "Subject": "ML03"},
    ...     event_extraction_configuration={"pump_and_lick_events": {"event_source": "A"}},
    ...     time_unit=0.002,  # a 2 ms system, so each stored tick is worth 0.002 s
    ...     # A wrong unit still decodes, so the times read are checked against the session length the
    ...     # header states and for running backwards
    ... )
    >>>
    >>> metadata = packed_interface.get_metadata()
    >>> session_start_time = metadata["NWBFile"]["session_start_time"].replace(tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> metadata["NWBFile"].update(session_start_time=session_start_time)
    >>> metadata["Subject"].update(species="Rattus norvegicus", sex="M", age="P90D")
    >>>
    >>> nwbfile_path = output_folder / "medpc_packed.nwb"
    >>> packed_interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

Not supported yet
~~~~~~~~~~~~~~~~~

The MSN program decides how an event's type is stored, and it can do it in ways NeuroConv does not read yet. If
your file matches neither layout above, please
`open an issue <https://github.com/catalystneuro/neuroconv/issues>`_ with the MSN program and a sample file.

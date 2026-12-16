Doric Events data conversion
----------------------------

Doric Neuroscience Studio records digital lines as sequences of zeros and ones.
By default, NeuroConv reads the lines when you create either interface. Each line that
changes state gets its own table with one row per change. The ``line_change`` column
records whether the line rose or fell.

Numbered lines belong to the ``DigitalIO`` source. Line 0 is called ``DigitalCh1``,
``DI--O-1`` or ``DI/O-1``, depending on the layout. A line with its own name, such as
``Camera1``, is line 0 of a separate source with that name.

See :ref:`extract_events_from_signals` and :ref:`annotate_events_metadata`.

Convert from a .doric HDF5 file
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use :py:class:`~neuroconv.datainterfaces.events.doric_events.doriceventsdatainterface.DoricEventsInterface`
for both modern ``.doric`` files and legacy EPConsole files. NeuroConv detects the layout automatically
and reads ``session_start_time`` from the ``Created`` attribute when present. For legacy
files, supply the session start time in the metadata.

.. code-block:: python

    >>> from neuroconv.datainterfaces import DoricEventsInterface

    >>> file_path = OPHYS_DATA_PATH / "events_datasets" / "doric" / "root_is_data_acquisition" / "single_line.doric"

    >>> interface = DoricEventsInterface(file_path=file_path, verbose=False)

    >>> # session_start_time is read from the file's "Created" attribute
    >>> metadata = interface.get_metadata()
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")

    >>> # Choose a path for saving the nwb file and run the conversion
    >>> interface.run_conversion(nwbfile_path=path_to_save_nwbfile, metadata=metadata)


Convert from a DoricStudio CSV export
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use :py:class:`~neuroconv.datainterfaces.events.doric_events.doriccsveventsdatainterface.DoricCSVEventsInterface`
to read the columns grouped under ``Digital I/O`` in the two-row header. The export has
no session start time, so supply it in the metadata.

.. code-block:: python

    >>> from datetime import datetime
    >>> from zoneinfo import ZoneInfo

    >>> from neuroconv.datainterfaces import DoricCSVEventsInterface

    >>> file_path = OPHYS_DATA_PATH / "events_datasets" / "doric" / "csv_export" / "interval_events.csv"

    >>> interface = DoricCSVEventsInterface(file_path=file_path, verbose=False)

    >>> metadata = interface.get_metadata()
    >>> # The DoricStudio CSV export carries no session start time, so it must be set explicitly.
    >>> metadata["NWBFile"]["session_start_time"] = datetime(2024, 1, 1, tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")

    >>> # Choose a path for saving the nwb file and run the conversion
    >>> interface.run_conversion(nwbfile_path=path_to_save_nwbfile, metadata=metadata, overwrite=True)

.. seealso::

    - :doc:`../fiberphotometry/doric_fp` to convert Doric fiber photometry signals.

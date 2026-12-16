pyPhotometry Events data conversion
-----------------------------------

Install NeuroConv with the additional dependencies necessary for reading pyPhotometry data.

.. code-block:: bash

    pip install "neuroconv[pyphotometry_events]"

A pyPhotometry ``.ppd`` file carries its digital lines inside the same words as the fluorescence, so this
interface reads the same file as ``PyPhotometryFiberPhotometryInterface``. Each line is sampled at the
rate of the analog input it travels with instead of being logged as a list of onsets, so an edge is
located only to within one sample of that input's clock.

Convert pyPhotometry Events data to NWB
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use :py:class:`~neuroconv.datainterfaces.events.pyphotometry_events.pyphotometryeventsdatainterface.PyPhotometryEventsInterface`.
By default, NeuroConv reads the digital lines when you create the interface and writes one
table per line that changes state. Each row records a change, with ``line_change`` indicating
whether the line rose or fell. The table names follow pyPhotometry's reader.

.. code-block:: python

    >>> from neuroconv.datainterfaces import PyPhotometryEventsInterface

    >>> file_path = OPHYS_DATA_PATH / "events_datasets" / "pyphotometry" / "narrow_pulses_and_idle_line" / "one_colour_time_division_window.ppd"

    >>> interface = PyPhotometryEventsInterface(file_path=file_path, verbose=False)

    >>> # Every digital line with events becomes an event type, named after its digital input.
    >>> metadata = interface.get_metadata()
    >>> list(metadata["Events"]["pyphotometry_events"]["event_types"])
    ['digital_1']

    >>> # The recording start time is in the file's header, so it does not have to be supplied.
    >>> metadata["NWBFile"]["session_start_time"]
    datetime.datetime(2021, 6, 8, 16, 52, 48)

    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")

    >>> # Choose a path for saving the nwb file and run the conversion
    >>> interface.run_conversion(nwbfile_path=path_to_save_nwbfile, metadata=metadata, overwrite=True)

To select a line, use ``digital`` as the source and count from zero. For example,
``digital_1`` is line 0.

See :ref:`extract_events_from_signals` and :ref:`annotate_events_metadata`.

.. seealso::

    - :doc:`../fiberphotometry/pyphotometry_fp` to convert the fluorescence carried in the same words,
      and ``PyPhotometryConverter`` on that page to write the fluorescence and the lines in one call.

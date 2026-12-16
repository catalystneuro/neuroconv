EDF+ and BDF+ Events Conversion
-------------------------------

Use :py:class:`~neuroconv.datainterfaces.ecephys.edf.edfeventsinterface.EDFEventsInterface`
to convert annotations recorded alongside the signals in an EDF+ or BDF+ file.
By default, NeuroConv writes one row per annotation in the ``EDFAnnotations`` table.
The ``annotation`` column holds the original text. If any annotation has a duration,
the ``duration`` column records durations in seconds. An explicit zero stays zero,
and a missing duration appears as ``NaN``.

.. code-block:: python

    >>> from pynwb import NWBHDF5IO
    >>> from neuroconv.datainterfaces import EDFEventsInterface

    >>> file_path = ECEPHY_DATA_PATH / "edf" / "events" / "test_subsecond.edf"
    >>> interface = EDFEventsInterface(file_path=file_path)
    >>> interface.run_conversion(nwbfile_path=path_to_save_nwbfile)
    >>> with NWBHDF5IO(path_to_save_nwbfile, mode="r") as io:
    ...     print(list(io.read().events["EDFAnnotations"]["annotation"][:]))
    ['XLSpike', 'Clip Note', 'XLEvent', 'XLSpike']

To keep only the two ``XLSpike`` annotations, set ``event_source`` to ``"annotations"``
and use ``event_selection`` on ``annotation``. See :ref:`extract_events_from_signals` and
:ref:`annotate_events_metadata`.

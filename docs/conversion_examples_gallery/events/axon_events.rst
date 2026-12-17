Axon Events Conversion
----------------------

Use :py:class:`~neuroconv.datainterfaces.icephys.axon.axoneventsinterface.AxonEventsInterface`
to convert tags recorded in an Axon Binary Format (ABF) file. By default, NeuroConv
writes all tags to one ``Tags`` table, including tags recorded between sweeps.
The ``tag_type`` column holds the type of each tag. An annotation tag can have
both a short ``comment`` and a separate ``annotation`` text.

.. code-block:: python

    >>> from pynwb import NWBHDF5IO
    >>> from neuroconv.datainterfaces import AxonEventsInterface

    >>> file_path = ECEPHY_DATA_PATH / "axon" / "intracellular_data" / "tags" / "time_and_comment.abf"
    >>> interface = AxonEventsInterface(file_path=file_path)
    >>> interface.run_conversion(nwbfile_path=path_to_save_nwbfile)
    >>> with NWBHDF5IO(path_to_save_nwbfile, mode="r") as io:
    ...     print(list(io.read().events["Tags"]["tag_type"][:]))
    ['time', 'comment']

To keep only comment tags, set ``event_source`` to ``"tags"`` and use ``event_selection``
on ``tag_type``. See :ref:`extract_events_from_signals` and :ref:`annotate_events_metadata`.

Axon tags
---------

Use :py:class:`~neuroconv.datainterfaces.AxonEventsInterface` once per file to write the tags
recorded during acquisition, including tags between sweeps. All tags go in one events table,
``tags``. Each row carries the event ``timestamp`` in seconds and the ``tag_type`` as text. An annotation tag can have both a short ``comment`` and a separate
``annotation`` text.

.. code-block:: python

    >>> from neuroconv.datainterfaces import AxonEventsInterface
    >>> file_path = f"{ECEPHY_DATA_PATH}/axon/intracellular_data/tags/time_and_comment.abf"
    >>> interface = AxonEventsInterface(file_path=file_path)
    >>> interface.get_event_type_ids()
    ['tags']
    >>> interface.run_conversion(nwbfile_path=f"{path_to_save_nwbfile}")

To keep only the comment tags, select their type in ``tag_type`` with ``event_selection``. A
selected type with no matching tags produces an empty table.

.. code-block:: python

    >>> configuration = {"comment_tags": {"event_source": "tags", "event_selection": {"tag_type": ["comment"]}}}
    >>> interface = AxonEventsInterface(file_path=file_path, event_extraction_configuration=configuration)
    >>> interface.get_event_type_ids()
    ['comment_tags']

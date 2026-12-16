CSV Events data conversion
--------------------------

:py:class:`~neuroconv.datainterfaces.events.csv_events.csveventsdatainterface.CSVEventsInterface`
reads one event per row. Set ``timestamps_column`` to the column of onset times.
Use ``event_type_column=None`` for a single event type or name a column to get one table
per event type. To include durations or other values, specify ``durations_column`` or
``value_columns``. NeuroConv skips columns you omit.

For an overview of logged events, see :ref:`extract_events_from_signals`.
To name and describe the event types and their columns, see :ref:`annotate_events_metadata`.

CSV events need only NeuroConv's core dependencies, but the ``csv_events`` extra is available for a
consistent install command.

.. code-block:: bash

    pip install "neuroconv[csv_events]"

CSV recordings carry no embedded recording-start timestamp, so ``session_start_time`` must be
supplied explicitly in the metadata.

.. code-block:: python

    >>> from datetime import datetime
    >>> from zoneinfo import ZoneInfo

    >>> import pandas as pd

    >>> from neuroconv.datainterfaces import CSVEventsInterface

    >>> # This format is just a CSV; here we write a small example event file with a single
    >>> # ``timestamps`` column holding the event timestamps (seconds).
    >>> file_path = output_folder / "ttl.csv"
    >>> pd.DataFrame({"timestamps": [1.5, 2.5, 3.5, 4.5]}).to_csv(file_path, index=False)

    >>> interface = CSVEventsInterface(
    ...     file_path=file_path, timestamps_column="timestamps", event_type_column=None, verbose=False
    ... )
    >>> metadata = interface.get_metadata()
    >>> # CSV recordings have no embedded start time, so it must be set explicitly.
    >>> metadata["NWBFile"]["session_start_time"] = datetime.now(tz=ZoneInfo("Asia/Tokyo"))
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")

    >>> # Choose a path for saving the nwb file and run the conversion
    >>> nwbfile_path = f"{path_to_save_nwbfile}"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

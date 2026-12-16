Neurophotometrics (NPM) Events data conversion
----------------------------------------------

:py:class:`~neuroconv.datainterfaces.events.npm_events.npmeventsdatainterface.NPMEventsInterface`
reads the standalone Bonsai stimuli CSV from a Neurophotometrics recording. The file has
no header. The first column holds onset times and the second holds labels such as
``whitenoise`` or ``pinknoise``. By default, NeuroConv reads the times in seconds and writes
one table per label. If the times use a different unit, specify it with ``time_unit``.

For an overview of logged events, see :ref:`extract_events_from_signals`.
To describe the stimuli, see :ref:`annotate_events_metadata`.

NPM events need only NeuroConv's core dependencies, but the ``npm_events`` extra is available for a
consistent install command.

.. code-block:: bash

    pip install "neuroconv[npm_events]"

This interface expects one row per stimulus. It cannot extract events from digital lines
sampled alongside the fluorescence or from the ``Flags`` or ``LedState`` columns.

NPM recordings carry no embedded recording-start timestamp, so ``session_start_time`` must be
supplied explicitly in the metadata.

.. code-block:: python

    >>> from datetime import datetime
    >>> from zoneinfo import ZoneInfo

    >>> import pandas as pd

    >>> from neuroconv.datainterfaces import NPMEventsInterface

    >>> # NPM events are a headerless two-column CSV: onset time (seconds) + event-type label. Here we
    >>> # write a small example event file with two event types ("stim" and "noise").
    >>> file_path = output_folder / "npm_events.csv"
    >>> pd.DataFrame([[1.0, "stim"], [2.0, "noise"], [3.0, "stim"]]).to_csv(file_path, index=False, header=False)

    >>> interface = NPMEventsInterface(file_path=file_path, verbose=False)
    >>> metadata = interface.get_metadata()
    >>> # NPM recordings have no embedded start time, so it must be set explicitly.
    >>> metadata["NWBFile"]["session_start_time"] = datetime.now(tz=ZoneInfo("Asia/Tokyo"))
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")

    >>> # Choose a path for saving the nwb file and run the conversion
    >>> nwbfile_path = f"{path_to_save_nwbfile}"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

.. seealso::

    - :doc:`csv_events` for other CSV layouts with one row per event.

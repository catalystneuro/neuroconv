Blackrock sorting data conversion
---------------------------------

Install NeuroConv with the additional dependencies necessary for reading Blackrock sorting data.

.. code-block:: bash

    pip install "neuroconv[blackrock]"

Convert Blackrock sorting data to NWB using
:py:class:`~neuroconv.datainterfaces.ecephys.blackrock.blackrockdatainterface.BlackrockSortingInterface`.

.. code-block:: python

    >>> from datetime import datetime
    >>> from zoneinfo import ZoneInfo
    >>> from pathlib import Path
    >>> from neuroconv.datainterfaces import BlackrockSortingInterface
    >>>
    >>> file_path = f"{ECEPHY_DATA_PATH}/blackrock/FileSpec2.3001.nev"
    >>> # Change the file_path to the location of the file in your system
    >>> interface = BlackrockSortingInterface(file_path=file_path, sampling_frequency=30000.0, verbose=False)
    >>>
    >>> # Extract what metadata we can from the source files
    >>> metadata = interface.get_metadata()
    >>> # File spec 2.3 .nev files can hold local time, so we add the time zone of the recording.
    >>> # Skip this for file spec 3.0 files, whose session_start_time is already in UTC.
    >>> session_start_time = datetime.fromisoformat(metadata["NWBFile"]["session_start_time"])
    >>> session_start_time = session_start_time.replace(tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> metadata["NWBFile"].update(session_start_time=session_start_time)
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> nwbfile_path = f"{path_to_save_nwbfile}" # This should be something like: "./saved_file.nwb"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

Events
~~~~~~

See how to :doc:`convert digital and serial inputs, comments and recording events <../events/blackrock_events>`
from a Blackrock ``.nev`` file.

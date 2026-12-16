Blackrock data conversion
-------------------------

Install NeuroConv with the additional dependencies necessary for reading Blackrock data.

.. code-block:: bash

    pip install "neuroconv[blackrock]"

Convert Blackrock data to NWB using
:py:class:`~neuroconv.datainterfaces.ecephys.blackrock.blackrockdatainterface.BlackrockRecordingInterface`.

.. code-block:: python

    >>> from pathlib import Path
    >>> from neuroconv.datainterfaces import BlackrockRecordingInterface
    >>>
    >>> # For this interface we need to pass the location of the ``.ns5`` file
    >>> file_path = f"{ECEPHY_DATA_PATH}/blackrock/FileSpec2.3001.ns5"
    >>> # Change the file_path to the location in your system
    >>> interface = BlackrockRecordingInterface(file_path=file_path, verbose=False)
    >>>
    >>> # Extract what metadata we can from the source files
    >>> metadata = interface.get_metadata()
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> # Choose a path for saving the nwb file and run the conversion
    >>> nwbfile_path = f"{path_to_save_nwbfile}"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

Ripple Neuro records data in this format as well.

Events
~~~~~~

See how to :doc:`convert digital and serial inputs, comments and recording events <../events/blackrock_events>`
from a Blackrock ``.nev`` file.

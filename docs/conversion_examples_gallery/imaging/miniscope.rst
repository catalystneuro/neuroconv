Miniscope data conversion
-------------------------

Install NeuroConv with the additional dependencies necessary for reading Miniscope data.

.. code-block:: bash

    pip install "neuroconv[miniscope]"

Miniscope simultaneously records optical physiology and behavior in the form of video data.

Miniscope Converter
~~~~~~~~~~~~~~~~~~~

The :py:class:`~neuroconv.datainterfaces.ophys.miniscope.miniscopeconverter.MiniscopeConverter` follows the folder
hierarchy recorded by the Miniscope acquisition software. That layout is defined by the
``directoryStructure`` array in ``UserConfigFile.json``—many templates include ``"date"`` and ``"time"`` keys (yielding
``YYYY_MM_DD/HH_MM_SS`` folders), but users can replace those entries with any fields they prefer. The converter reads
that configuration to discover session folders and per-device subdirectories, combining imaging and behavioral video
streams into a single NWB conversion. Behavioral video is handled automatically when present in the dataset.


.. code-block:: python

    >>> from pathlib import Path
    >>> from zoneinfo import ZoneInfo
    >>> from neuroconv.converters import MiniscopeConverter
    >>>
    >>> folder_path = OPHYS_DATA_PATH / "imaging_datasets" / "Miniscope" / "dual_miniscope_with_config"
    >>> converter = MiniscopeConverter(
    ...     folder_path=folder_path,
    ...     user_configuration_file_path=folder_path / "UserConfigFile.json",
    ...     verbose=False,
    ... )
    >>>
    >>> metadata = converter.get_metadata()
    >>> session_start_time = metadata["NWBFile"]["session_start_time"]
    >>> metadata["NWBFile"].update(session_start_time=session_start_time.replace(tzinfo=ZoneInfo("Asia/Tokyo")))
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> nwbfile_path = f"{path_to_save_nwbfile}"
    >>> converter.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

NeuroConv aims to automatically add all the metadata annotations that are present in the source format.
It is often the case that crucial information is not available there, such as the anatomical location,
the meaning of the values, or a semantically meaningful description of the data. Follow
:ref:`the ophys how-to <annotate_ophys_metadata>` for a modality-relevant guide to adding
this extra metadata, which makes the data more useful for future users and for the community as a whole.
Its :ref:`section on templates <how_to_annotate_ophys_from_a_template>` starts from scratch, and the
:ref:`reference template <ophys_imaging_metadata_template>` lists every element the metadata accepts.

.. deprecated::
   The legacy mode (omitting ``user_configuration_file_path``) is deprecated and will be removed on or after
   December 2026. The legacy path assumes all recordings within a session are back-to-back, which does not hold
   in general and can produce silently incorrect results. If your DAQ version does not produce a configuration
   file, use ``MiniscopeImagingInterface`` directly or build a custom ``ConverterPipe`` as shown in the
   `Combining Multiple Acquisitions`_ section below.

Miniscope Imaging Interface
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :py:class:`~neuroconv.datainterfaces.ophys.miniscope.MiniscopeImagingInterface` provides a flexible interface
for converting imaging data from a single Miniscope acquisition. It supports two usage modes to accommodate
different folder structures and data organizations.

**Standard Usage with folder_path:**

The interface expects a folder with the following structure:

.. code-block::

    miniscope_folder/
    ├── 0.avi                  # video file 1
    ├── 1.avi                  # video file 2
    ├── 2.avi                  # video file 3
    ├── ...                    # additional video files
    ├── metaData.json          # required configuration file
    └── timeStamps.csv         # required timestamps file

.. code-block:: python

    >>> from zoneinfo import ZoneInfo
    >>> from neuroconv.datainterfaces import MiniscopeImagingInterface
    >>>
    >>> # Point directly to a Miniscope folder containing .avi files and metaData.json
    >>> folder_path = str(OPHYS_DATA_PATH / "imaging_datasets" / "Miniscope" / "C6-J588_Disc5" / "15_03_28" / "Miniscope")
    >>> interface = MiniscopeImagingInterface(folder_path=folder_path)
    >>>
    >>> # Get metadata (session_start_time is automatically extracted from parent folder's metaData.json)
    >>> metadata = interface.get_metadata()
    >>> session_start_time = metadata["NWBFile"]["session_start_time"]
    >>> # For data provenance we can add the time zone information to the conversion
    >>> metadata["NWBFile"]["session_start_time"] = session_start_time.replace(tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> # Convert to NWB
    >>> nwbfile_path = f"{path_to_save_nwbfile}"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

**Alternative Parameters for Custom File Locations:**

If your data is organized differently than the format above (e.g., you have changed the names, or the
timestamps are in another directory), you can specify the structure using the following parameters:

- ``file_paths``: List of .avi file paths (must be named 0.avi, 1.avi, 2.avi, ...) from the same acquisition
- ``timeStamps_file_path``: Path to the timeStamps.csv file. If not provided, the interface looks for ``timeStamps.csv`` in the same directory as the video files

For more information see the
:py:class:`~neuroconv.datainterfaces.ophys.miniscope.MiniscopeImagingInterface` docstring.

Miniscope Head Orientation Interface
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :py:class:`~neuroconv.datainterfaces.behavior.miniscope.miniscopeheadorientationinterface.MiniscopeHeadOrientationInterface`
converts head orientation quaternion data from the BNO055 IMU sensor recorded in a ``headOrientation.csv`` file to NWB.

The quaternion data (qw, qx, qy, qz) represents the rotation from a fixed reference frame to the head-mounted sensor
frame using Hamilton convention (scalar-first).

.. code-block:: python

    >>> from pathlib import Path
    >>> from neuroconv.datainterfaces import MiniscopeHeadOrientationInterface

    >>> # Path to the headOrientation.csv file in the device folder
    >>> file_path = OPHYS_DATA_PATH / "imaging_datasets" / "Miniscope" / "dual_miniscope_with_config" / "researcher_name" / "experiment_name" / "animal_name" / "2025_06_12" / "15_26_31" / "HPC_miniscope1" / "headOrientation.csv"

    >>> interface = MiniscopeHeadOrientationInterface(file_path=file_path, verbose=False)

    >>> # Extract metadata from the source files
    >>> # This automatically includes session_start_time from the session-level metaData.json
    >>> # and device information (deviceName, deviceType) from the device-level metaData.json
    >>> metadata = interface.get_metadata()

    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P90D")

    >>> # Choose a path for saving the nwb file and run the conversion
    >>> nwbfile_path = f"{path_to_save_nwbfile}"
    >>> interface.run_conversion(nwbfile_path=path_to_save_nwbfile, metadata=metadata, overwrite=True)

Combining Multiple Acquisitions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :py:class:`~neuroconv.nwbconverter.ConverterPipe` allows you to assemble multiple interfaces
into a single converter for complex experimental sessions with multiple data streams and flexible folder structures.
This is also the recommended approach when your data does not include a ``UserConfigFile.json``
(for example, data acquired with DAQ software versions prior to 1.0).

To illustrate how a workflow with :py:class:`~neuroconv.nwbconverter.ConverterPipe` works, we'll use the same folder structure that :py:class:`~neuroconv.datainterfaces.ophys.miniscope.miniscopeconverter.MiniscopeConverter`
expects. **Note:** This is purely for demonstration purposes. You should adapt the paths below to match
your actual data organization, which may be completely different.

The example folder structure:

.. code-block::

    C6-J588_Disc5/
    ├── 15_03_28/
    │   ├── Miniscope/
    │   │   ├── 0.avi
    │   │   ├── metaData.json
    │   │   └── timeStamps.csv
    │   ├── BehavCam_2/
    │   │   ├── 0.avi
    │   │   ├── metaData.json
    │   │   └── timeStamps.csv
    │   └── metaData.json
    └── 15_06_28/
        └── ...

In this structure, the two timestamp folders (``15_03_28`` and ``15_06_28``) represent **sequential acquisitions** -
recordings that occurred one after the other at different times. To preserve the time gap between these acquisitions,
we need to use ``temporal_alignment.move_earliest_observation_to()`` to place the second acquisition after the first.

.. code-block:: python

    >>> from neuroconv.datainterfaces import MiniscopeImagingInterface
    >>> from neuroconv import ConverterPipe
    >>> from zoneinfo import ZoneInfo
    >>>
    >>> # Initialize imaging interfaces for sequential acquisitions
    >>> # Acquisition 1 starts at time 0
    >>> acquisition1_interface = MiniscopeImagingInterface(
    ...     folder_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "Miniscope" / "C6-J588_Disc5" / "15_03_28" / "Miniscope"),
    ...     metadata_key="acquisition1",
    ... )
    >>> acquisition1_interface.temporal_alignment.move_earliest_observation_to(0.0)
    >>>
    >>> # Acquisition 2 starts 180 seconds after acquisition 1 (preserving the time gap)
    >>> acquisition2_interface = MiniscopeImagingInterface(
    ...     folder_path=str(OPHYS_DATA_PATH / "imaging_datasets" / "Miniscope" / "C6-J588_Disc5" / "15_06_28" / "Miniscope"),
    ...     metadata_key="acquisition2",
    ... )
    >>> acquisition2_interface.temporal_alignment.move_earliest_observation_to(180.0)
    >>>
    >>> # Compose using ConverterPipe with descriptive names
    >>> # Each interface creates its own OnePhotonSeries
    >>> converter = ConverterPipe(data_interfaces={
    ...     "MiniscopeAcquisition1": acquisition1_interface,
    ...     "MiniscopeAcquisition2": acquisition2_interface
    ... })
    >>>
    >>> # Configure metadata (session_start_time is automatically extracted from first acquisition)
    >>> metadata = converter.get_metadata()
    >>> session_start_time = metadata["NWBFile"]["session_start_time"]
    >>> metadata["NWBFile"]["session_start_time"] = session_start_time.replace(tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> # Each interface has its own entry, keyed by the metadata_key it was given, so name them apart
    >>> metadata["Ophys"]["MicroscopySeries"]["acquisition1"]["name"] = "OnePhotonSeriesAcquisition1"
    >>> metadata["Ophys"]["MicroscopySeries"]["acquisition2"]["name"] = "OnePhotonSeriesAcquisition2"
    >>>
    >>> nwbfile_path = f"{path_to_save_nwbfile}"
    >>> converter.run_conversion(
    ...     nwbfile_path=nwbfile_path,
    ...     metadata=metadata,
    ...     overwrite=True
    ... )

When you instantiate multiple ``MiniscopeImagingInterface`` objects directly they still produce individual
``OnePhotonSeries`` entries—exactly what happens under the hood when ``MiniscopeConverter`` discovers multiple
segments for a device. With ``ConverterPipe`` you can configure metadata and conversion options explicitly, while
``MiniscopeConverter`` handles that bookkeeping automatically based on the Miniscope configuration.

If your acquisitions were **simultaneous** (e.g., recording from two brain regions at the same time), you would
NOT need to use ``temporal_alignment.move_earliest_observation_to()`` - each interface would have its own ``OnePhotonSeries`` with
timestamps that naturally start at the same relative time (both starting at 0.0 seconds).

To summarize the workflow for aggregating multiple Miniscope acquisitions:

1. Create a ``MiniscopeImagingInterface`` for each folder with data, giving each its own ``metadata_key``.
2. For sequential acquisitions, use ``temporal_alignment.move_earliest_observation_to()`` to set the starting time for each acquisition to preserve the temporal relationship between them
3. Combine interfaces with ``ConverterPipe`` using descriptive names
4. Give each acquisition's ``MicroscopySeries`` entry a unique name, addressing it by its ``metadata_key``
5. (Optional) Add behavioral video using :py:class:`~neuroconv.datainterfaces.behavior.video.externalvideodatainterface.ExternalVideoInterface`

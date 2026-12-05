TIFF data conversion
--------------------

Install NeuroConv with the additional dependencies necessary for reading TIFF data.

.. code-block:: bash

    pip install "neuroconv[tiff]"

Convert TIFF imaging data to NWB using
:py:class:`~neuroconv.datainterfaces.ophys.tiff.tiffdatainterface.TiffImagingInterface`.

Preparing a TIFF stack from sequential image files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If the source format has no NeuroConv interface, but ImageMagick can read
its individual frames, you can assemble a single-channel movie from those
frames. This example assumes identically sized grayscale images with
zero-padded sequential names, so the shell lists the frames in recording
order. Install ImageMagick 7 separately to use the ``magick`` command:

.. code-block:: bash

    magick frame_*.png -adjoin stack.tif

Keep the original files and verify that the TIFF preserves the expected
frame count, pixel dimensions, and bit depth. The TIFF stack does not
supply the acquisition timing. For evenly spaced frames, specify the
recorded acquisition frequency explicitly:

.. code-block:: python

    from neuroconv.datainterfaces import TiffImagingInterface

    interface = TiffImagingInterface(file_paths=["stack.tif"], sampling_frequency=15.0)

Replace the example frequency with your recording's rate. Follow the
example below to add the session metadata and write the NWB file.

Single File, Planar and Single-Channel TIFF conversion
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    >>> from datetime import datetime
    >>> from zoneinfo import ZoneInfo
    >>> from pathlib import Path
    >>> from neuroconv.datainterfaces import TiffImagingInterface
    >>>
    >>> # Single TIFF file
    >>> file_paths = [OPHYS_DATA_PATH / "imaging_datasets" / "Tif" / "demoMovie.tif"]
    >>> interface = TiffImagingInterface(file_paths=file_paths, sampling_frequency=15.0, verbose=False)
    >>>
    >>> metadata = interface.get_metadata()
    >>> # For data provenance we add the time zone information to the conversion
    >>> session_start_time = datetime(2020, 1, 1, 12, 30, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> metadata["NWBFile"].update(session_start_time=session_start_time)
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> # Choose a path for saving the nwb file and run the conversion
    >>> nwbfile_path = f"{path_to_save_nwbfile}"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

NeuroConv aims to automatically add all the metadata annotations that are present in the source format.
It is often the case that crucial information is not available there, such as the anatomical location,
the meaning of the values, or a semantically meaningful description of the data. Follow
:ref:`the ophys how-to <annotate_ophys_metadata>` for a modality-relevant guide to adding
this extra metadata, which makes the data more useful for future users and for the community as a whole.
Its :ref:`section on templates <how_to_annotate_ophys_from_a_template>` starts from scratch, and the
:ref:`reference template <ophys_imaging_metadata_template>` lists every element the metadata accepts.

By default, the :py:class:`~neuroconv.datainterfaces.ophys.tiff.tiffdatainterface.TiffImagingInterface`
assumes that the data is single-channel and planar (i.e., non-volumetric). In terms of data layout,
this means each acquired image is stored as a separate **frame** (also called a page or IFD in TIFF
terminology), representing successive samples for a single channel.

Multi-channel, volumetric, and multi-file TIFF conversion
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For multi-channel and/or volumetric data (optionally split across multiple files), you specify the
number of channels, which channel to extract, and number of planes:

.. code-block:: python

    >>> from datetime import datetime
    >>> from zoneinfo import ZoneInfo
    >>> from pathlib import Path
    >>> from neuroconv.datainterfaces import TiffImagingInterface
    >>>
    >>> # Multi-file TIFF dataset with 2 channels and 5 z-planes
    >>> file_paths = [
    ...     OPHYS_DATA_PATH / "imaging_datasets" / "ScanImage" / "tiff_format_version_4" / "time_structure" / "planar_two_channels_loop_version_2023_1" / "planar_00001.tif",
    ...     OPHYS_DATA_PATH / "imaging_datasets" / "ScanImage" / "tiff_format_version_4" / "time_structure" / "planar_two_channels_loop_version_2023_1" / "planar_00002.tif",
    ...     OPHYS_DATA_PATH / "imaging_datasets" / "ScanImage" / "tiff_format_version_4" / "time_structure" / "planar_two_channels_loop_version_2023_1" / "planar_00003.tif",
    ... ]
    >>> interface = TiffImagingInterface(
    ...     file_paths=file_paths,
    ...     sampling_frequency=30.0,
    ...     num_channels=2,
    ...     dimension_order="CZT", # Channels vary fastest, then Z-planes, then time
    ...     channel_name="0",       # Extract channel 0
    ...     num_planes=5,           # 5 z-planes per volume
    ...     verbose=False,
    ... )
    >>>
    >>> metadata = interface.get_metadata()
    >>> session_start_time = datetime(2020, 1, 1, 12, 30, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> metadata["NWBFile"].update(session_start_time=session_start_time)
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> nwbfile_path = f"{path_to_save_nwbfile}"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

The example above assumes that frames are laid out on disk with channels varying fastest, then Z-planes,
then time (``dimension_order="CZT"``). This is the default and matches the layout used by ScanImage.
See the next section if your data uses a different frame layout.

When using multiple files, frames are assumed to continue **contiguously** across files. For example,
if the first file ends at frame 23, the first frame of the second file is treated as frame 24. This is
common when microscope software splits large acquisitions across multiple files to avoid file size limits.

Specifying frame layout on disk
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If your data is laid out differently on disk, you can specify the frame layout using the ``dimension_order``
parameter. This uses the concept of dimension order from the
`OME-TIFF specification <https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html#dimensionorder>`_.

The dimension order uses three letters:

* **Z**: Depth plane (z-axis position in volumetric imaging)
* **C**: Channel (e.g., different fluorophores or wavelengths)
* **T**: Time (or acquisition cycles)

The order indicates which dimension varies **fastest** (leftmost) to **slowest** (rightmost) when
reading frames sequentially from the TIFF file. The key principle is that the leftmost dimension
changes most frequently between consecutive frames. The following interactive visualizer illustrates
the dimension order concept visually:


.. raw:: html
    :file: ../../_static/js/dimension-order-visualizer-embed.html

|

For detailed explanations of all six dimension orders (ZCT, CZT, ZTC, CTZ, TCZ, TZC) with example
sequences and use cases, see the
:py:class:`~neuroconv.datainterfaces.ophys.tiff.tiffdatainterface.TiffImagingInterface` documentation.


.. note::
   The dimension order describes how frames (IFDs) are laid out on disk, which does not necessarily
   match the order in which they were acquired. For example, some acquisition software may reorganize
   frames during saving, or post-processing tools may reorder them. The ``dimension_order`` parameter
   tells NeuroConv how to interpret the file as it exists, regardless of acquisition history.

.. note::
   **Terminology**: In this documentation, we use "frame" to refer to each acquired image in the TIFF file.
   This is equivalent to an **IFD (Image File Directory)** in the TIFF specification, or a **page** in
   common TIFF libraries like tifffile.

Inscopix GPIO data conversion
-----------------------------

An Inscopix ``.gpio`` file carries a mix of channels: LED-power and focus monitors, general-purpose
inputs, digital lines, and BNC sync/trigger, plus coded inputs such as an odor-concentration line. The
file records no way to tell which channels are continuous signals versus discrete events, so NeuroConv
exposes two interfaces that read the same file independently: one stores channels as ``TimeSeries``, the
other derives discrete events. You can run either or both.

Install NeuroConv with the additional dependencies necessary for reading Inscopix data.

.. code-block:: bash

    pip install "neuroconv[inscopix]"

.. note::

    The ``isx`` package these interfaces read through does not resolve on Python 3.13 or on macOS with
    Apple Silicon, so a conversion needs Python 3.9 to 3.12 on a supported platform. See the
    `pyisx installation instructions <https://github.com/inscopix/pyisx?tab=readme-ov-file#install>`_.

Channels as TimeSeries
^^^^^^^^^^^^^^^^^^^^^^^

Store the channels as irregular ``TimeSeries`` (one per channel) using
:py:class:`~neuroconv.datainterfaces.ophys.inscopix.inscopixgpiodatainterface.InscopixGpioInterface`.
By default every channel is written (storing a raw trace is always faithful); pass ``channels_to_exclude``
to drop channels you do not want. To see what a file contains before configuring, use
``InscopixGpioInterface.get_available_channels(file_path)``, which lists each channel's name, sample
count, and value range.

.. code-block:: python

    >>> from neuroconv.datainterfaces import InscopixGpioInterface
    >>>
    >>> file_path = OPHYS_DATA_PATH / "analog_datasets" / "inscopix" / "gpio" / "odor_concentration_stimulus.gpio"
    >>> interface = InscopixGpioInterface(file_path=file_path, verbose=False)
    >>>
    >>> # session_start_time is read from the file; add subject information (required for DANDI upload)
    >>> metadata = interface.get_metadata()
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> nwbfile_path = f"{path_to_save_nwbfile}"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

Digital and coded channels as events
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Derive discrete events from the digital and coded channels with
:py:class:`~neuroconv.datainterfaces.events.inscopix_gpio_events.inscopixgpioeventsdatainterface.InscopixGpioEventsInterface`,
which requires an ``event_extraction_configuration``. Use
``InscopixGpioEventsInterface.get_available_channels(file_path)`` to inspect the values
recorded on each channel. The channels named ``Digital GPI 0`` through ``7`` and
``Digital GPO 0`` through ``7`` are currently unsupported as event sources.

Here the frame clock has two levels, so the midpoint separates them. The odor stimulus has
several levels. Each threshold defines an interval during which the signal is at or above
that level.

See :ref:`extract_events_from_signals` and :ref:`annotate_events_metadata`.

.. code-block:: python

    >>> from neuroconv.datainterfaces import InscopixGpioEventsInterface
    >>>
    >>> file_path = OPHYS_DATA_PATH / "analog_datasets" / "inscopix" / "gpio" / "odor_concentration_stimulus.gpio"
    >>> event_extraction_configuration = {
    ...     # A 0/1 frame clock: the derived cut lands between its two levels.
    ...     "frames": {
    ...         "event_source": "BNC Sync Output",
    ...         "signal_conditioning": {"binarize": "midpoint"},
    ...         "event_detection": {"on_change": {"onset": "rising"}},
    ...     },
    ...     # An odor-concentration stimulus, cut at two boundaries worth telling apart.
    ...     "odor_low": {
    ...         "event_source": "GPIO-2",
    ...         "signal_conditioning": {"binarize": {"stored_value": 136}},
    ...         "event_detection": {"on_change": {"onset": "rising", "end": "falling"}},
    ...     },
    ...     "odor_high": {
    ...         "event_source": "GPIO-2",
    ...         "signal_conditioning": {"binarize": {"stored_value": 192}},
    ...         "event_detection": {"on_change": {"onset": "rising", "end": "falling"}},
    ...     },
    ... }
    >>> interface = InscopixGpioEventsInterface(
    ...     file_path=file_path, event_extraction_configuration=event_extraction_configuration, verbose=False
    ... )
    >>>
    >>> metadata = interface.get_metadata()
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> nwbfile_path = output_folder / "inscopix_gpio_events.nwb"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

.. seealso::

    Other Inscopix data interfaces:

    - :doc:`../imaging/inscopix` to convert Inscopix imaging movies.
    - :doc:`../segmentation/inscopix` to convert Inscopix segmentation output.

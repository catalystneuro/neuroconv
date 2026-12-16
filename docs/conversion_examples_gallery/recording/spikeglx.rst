SpikeGLX data conversion
------------------------

Install NeuroConv with the additional dependencies necessary for reading SpikeGLX data.

.. code-block:: bash

    pip install "neuroconv[spikeglx]"



SpikeGLXConverter
~~~~~~~~~~~~~~~~~

We can easily convert all data stored in the native SpikeGLX folder structure to NWB using
:py:class:`~neuroconv.converters.SpikeGLXConverterPipe`.

.. code-block:: python

    >>> from datetime import datetime
    >>> from zoneinfo import ZoneInfo
    >>> from pathlib import Path
    >>> from neuroconv.converters import SpikeGLXConverterPipe
    >>>
    >>> folder_path = f"{ECEPHY_DATA_PATH}/spikeglx/Noise4Sam_g0"
    >>> converter = SpikeGLXConverterPipe(folder_path=folder_path)
    >>> # Extract what metadata we can from the source files
    >>> metadata = converter.get_metadata()
    >>> # For data provenance we add the time zone information to the conversion
    >>> session_start_time = metadata["NWBFile"]["session_start_time"].replace(tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> metadata["NWBFile"].update(session_start_time=session_start_time)
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> # Choose a path for saving the nwb file and run the conversion
    >>> nwbfile_path = output_folder / "my_spikeglx_converter_session.nwb"
    >>> converter.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

Note that by default, the converter includes the sync streams of the Neuropixel probes (one per probe, preferring AP over LF).
It writes the changes of the sync line of each probe as events, and the ``SY`` word of the stream as a ``TimeSeries``.
The ``TimeSeries`` is deprecated and will no longer be written in v0.13.0.
To exclude both, explicitly pass a ``streams`` argument with a list of streams without the '-SYNC' streams.

The converter reads the NIDQ board with two interfaces: its analog channels under the key ``"nidq"`` and the events of
its digital lines under the key ``"nidq_events"``. Each one is left out when the board did not record its kind of signal.

Single-stream
~~~~~~~~~~~~~

Defining a 'stream' as a single band on a single NeuroPixels probe, we can convert either an AP or LF SpikeGLX stream to NWB using
:py:class:`~neuroconv.datainterfaces.ecephys.spikeglx.spikeglxdatainterface.SpikeGLXRecordingInterface`.

.. code-block:: python

    >>> from datetime import datetime
    >>> from zoneinfo import ZoneInfo
    >>> from pathlib import Path
    >>> from neuroconv.datainterfaces import SpikeGLXRecordingInterface
    >>>
    >>> # For this interface we need to pass the location of the ``.bin`` file
    >>> folder_path = f"{ECEPHY_DATA_PATH}/spikeglx/Noise4Sam_g0/Noise4Sam_g0_imec0"
    >>> # Options for the streams are "imec0.ap", "imec0.lf", "imec1.ap", "imec1.lf", etc.
    >>> # Depending on the device and the band of interest, choose the appropriate stream
    >>> interface = SpikeGLXRecordingInterface(folder_path=folder_path, stream_id="imec0.ap", verbose=False)
    >>>
    >>> # Extract what metadata we can from the source files
    >>> metadata = interface.get_metadata()
    >>> # For data provenance we add the time zone information to the conversion
    >>> session_start_time = metadata["NWBFile"]["session_start_time"].replace(tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> metadata["NWBFile"].update(session_start_time=session_start_time)
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> # Choose a path for saving the nwb file and run the conversion
    >>> nwbfile_path = output_folder / "my_spikeglx_session.nwb"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)


NIDQ Board
~~~~~~~~~~

In SpikeGLX, the NIDQ stream is used to record both analog and digital (usually non-neural) signals.
The :py:class:`~neuroconv.datainterfaces.ecephys.spikeglx.spikeglxnidqanaloginterface.SpikeGLXNIDQAnalogInterface`
interface converts the analog channels (XA and MA channels) to NWB as a ``TimeSeries``.

.. code-block:: python

    >>> from datetime import datetime
    >>> from zoneinfo import ZoneInfo
    >>> from pathlib import Path
    >>> from neuroconv.datainterfaces import SpikeGLXNIDQAnalogInterface
    >>>
    >>> # For this interface we need to pass the folder containing the .nidq files
    >>> folder_path = f"{ECEPHY_DATA_PATH}/spikeglx/Noise4Sam_g0"
    >>> interface = SpikeGLXNIDQAnalogInterface(folder_path=folder_path, verbose=False)
    >>>
    >>> # Extract what metadata we can from the source files
    >>> metadata = interface.get_metadata()
    >>> # For data provenance we add the time zone information to the conversion
    >>> session_start_time = metadata["NWBFile"]["session_start_time"].replace(tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> metadata["NWBFile"].update(session_start_time=session_start_time)
    >>> # Add subject information (required for DANDI upload)
    >>> metadata["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> # Choose a path for saving the nwb file and run the conversion
    >>> nwbfile_path = output_folder / "my_spikeglx_nidq_session.nwb"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)


Converting digital lines to events
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See how to :doc:`extract events from digital lines and analog channels <../events/spikeglx_events>`
on the NIDQ board.

Customizing analog channel metadata
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Analog channels (XA and MA channels) can be split into separate TimeSeries objects by specifying
channel groups at interface initialization. This is useful when different analog channels represent
different signal types (e.g., audio, sensors, accelerometers).

.. code-block:: python

    >>> from neuroconv.datainterfaces import SpikeGLXNIDQAnalogInterface
    >>>
    >>> folder_path = f"{ECEPHY_DATA_PATH}/spikeglx/Noise4Sam_g0"
    >>> metadata_key = "my_custom_metadata_key"
    >>>
    >>> # Specify channel groups at initialization
    >>> analog_channel_groups = {
    ...     "audio": {
    ...         "channels": ["XA0"],  # Single channel for audio
    ...     },
    ...     "accel": {
    ...         "channels": ["XA3", "XA4", "XA5"],  # Group 3 channels for accelerometer
    ...     },
    ... }
    >>> interface = SpikeGLXNIDQAnalogInterface(
    ...     folder_path=folder_path,
    ...     metadata_key=metadata_key,
    ...     analog_channel_groups=analog_channel_groups,
    ... )
    >>>
    >>> # Get metadata - groups are automatically structured with CamelCase default names
    >>> metadata = interface.get_metadata()
    >>>
    >>> # Customize metadata (names, descriptions, etc.)
    >>> metadata["TimeSeries"][metadata_key].update({
    ...     "audio": {
    ...         "name": "TimeSeriesAudioSignal",
    ...         "description": "Microphone audio recording",
    ...     },
    ...     "accel": {
    ...         "name": "TimeSeriesAccelerometer",
    ...         "description": "3-axis accelerometer (X, Y, Z)",
    ...     },
    ... })
    >>>
    >>> # Run conversion - only specified channels are written
    >>> nwbfile_path = output_folder / "my_spikeglx_nidq_custom_analog.nwb"
    >>> interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

Note: If ``analog_channel_groups`` is ``None`` (default), all analog channels are written
to a single TimeSeries. If ``analog_channel_groups`` is specified, only channels included
in a group will be written and the rest will be ignored.

Aligning the analog channels and the events
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The analog channels and the events of the board are read by two interfaces from the same clock, so
both take the same correction. Join them in a ``ConverterPipe`` and move them together.

.. code-block:: python

    >>> from neuroconv import ConverterPipe
    >>> from neuroconv.datainterfaces import SpikeGLXNIDQAnalogInterface, SpikeGLXNIDQEventsInterface
    >>>
    >>> folder_path = f"{ECEPHY_DATA_PATH}/spikeglx/Noise4Sam_g0"
    >>> analog_interface = SpikeGLXNIDQAnalogInterface(folder_path=folder_path)
    >>> event_extraction_configuration = {
    ...     "lever_press": {
    ...         "event_source": "XA3",
    ...         "signal_conditioning": {"binarize": {"stored_value": 550.0}},
    ...         "event_detection": {"on_change": {"onset": "rising", "end": "falling"}},
    ...     },
    ... }
    >>> events_interface = SpikeGLXNIDQEventsInterface(
    ...     folder_path=folder_path,
    ...     event_extraction_configuration=event_extraction_configuration,
    ... )
    >>>
    >>> converter = ConverterPipe(data_interfaces=dict(nidq=analog_interface, nidq_events=events_interface))
    >>> # The first sample of the board goes to 0 and the events move by the same amount
    >>> converter.temporal_alignment.move_earliest_observation_to(0.0)

Calling ``move_earliest_observation_to`` on each interface separately would put the first sample and the
first event at the same time, and the time between them would be lost.

.. note::

    ``SpikeGLXNIDQInterface``, which converts the analog channels and the events of the board together, is
    deprecated and will be removed in v0.13.0.


Synchronization Channel
~~~~~~~~~~~~~~~~~~~~~~~

By default, the :py:class:`~neuroconv.converters.SpikeGLXConverterPipe` includes the sync streams (one per probe,
preferring AP over LF when both are available). To convert the sync line of a stream on its own, use
:py:class:`~neuroconv.datainterfaces.ecephys.spikeglx.spikeglxsynceventsinterface.SpikeGLXSyncEventsInterface`,
which writes its changes as events. See :doc:`the SpikeGLX events page <../events/spikeglx_events>` for an example.

.. note::

    :py:class:`~neuroconv.datainterfaces.ecephys.spikeglx.spikeglxsyncchannelinterface.SpikeGLXSyncChannelInterface`,
    which writes the ``SY`` word of a stream as a ``TimeSeries``, is deprecated and will be removed in v0.13.0.

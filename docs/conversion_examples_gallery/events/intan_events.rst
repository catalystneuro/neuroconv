Intan Events Conversion
-----------------------

.. code-block:: bash

    pip install "neuroconv[intan]"

Digital TTL events
~~~~~~~~~~~~~~~~~~

Convert Intan digital TTL lines to discrete events using
:py:class:`~neuroconv.datainterfaces.ecephys.intan.intandigitalinterface.IntanDigitalInterface`.
By default, NeuroConv reads the digital lines when you create the interface. Each line
that changes state gets a table named after the line, with one row per change.
The ``line_change`` column records whether the line rose or fell.

.. code-block:: python

    >>> from datetime import datetime
    >>> from zoneinfo import ZoneInfo
    >>> from neuroconv.datainterfaces import IntanDigitalInterface
    >>>
    >>> file_path_digital = f"{ECEPHY_DATA_PATH}/intan/intan_fps_test_231117_052500/info.rhd"
    >>>
    >>> interface_digital = IntanDigitalInterface(
    ...     file_path=file_path_digital,
    ...     verbose=False,
    ... )
    >>>
    >>> metadata_digital = interface_digital.get_metadata()
    >>> # session_start_time is required but not available on intan
    >>> session_start_time = datetime(2020, 1, 1, 12, 30, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
    >>> metadata_digital["NWBFile"].update(session_start_time=session_start_time)
    >>> metadata_digital["Subject"] = dict(subject_id="subject1", species="Mus musculus", sex="M", age="P30D")
    >>>
    >>> nwbfile_path_digital = output_folder / "intan_digital_conversion.nwb"
    >>> interface_digital.run_conversion(nwbfile_path=nwbfile_path_digital, metadata=metadata_digital, overwrite=True)

To select a line, use ``digital_inputs`` or ``digital_outputs`` as the source and count
positions on the port from zero. Intan software versions use different names for the same
position. For example, ``DIN-00`` and ``DIGITAL-IN-01`` both refer to input line 0.

.. _intan-event-detections:

Analog and digital events
~~~~~~~~~~~~~~~~~~~~~~~~~

By default, ``IntanConverter`` writes analog channels as continuous signals. To extract events
from an analog channel, specify a threshold in the stored ADC values. For events alone,
use :py:class:`~neuroconv.datainterfaces.ecephys.intan.intananalogueventsinterface.IntanAnalogEventsInterface`.

With ``IntanConverter``, one configuration selects both digital lines and analog channels.
This example records rising edges on digital input 0 and upward crossings of 5000 on
``ANALOG-OUT-1``.

.. code-block:: python

    >>> from neuroconv.converters import IntanConverter
    >>>
    >>> file_path_output = f"{ECEPHY_DATA_PATH}/intan/rhs_stim_data_single_file_format/intanTestFile.rhs"
    >>> converter = IntanConverter(
    ...     file_path=file_path_output,
    ...     event_extraction_configuration={
    ...         "DIGITAL-IN-01": {
    ...             "event_source": "digital_inputs",
    ...             "event_detection": {"lines": [0], "on_change": {"onset": "rising"}},
    ...         },
    ...         "ANALOG-OUT-1": {
    ...             "event_source": "ANALOG-OUT-1",
    ...             "signal_conditioning": {"binarize": {"stored_value": 5000}},
    ...             "event_detection": {"on_change": {"onset": "rising"}},
    ...         },
    ...     },
    ... )

See :ref:`extract_events_from_signals` and :ref:`annotate_events_metadata`.

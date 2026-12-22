import warnings
from collections import defaultdict
from copy import deepcopy
from typing import Any, Literal

import numpy as np
import psutil
import pynwb
from hdmf.common.table import VectorIndex
from hdmf.data_utils import AbstractDataChunkIterator
from natsort import natsorted
from packaging.version import Version
from pydantic import FilePath
from spikeinterface import BaseRecording, BaseSorting, SortingAnalyzer
from spikeinterface.core.segmentutils import AppendSegmentRecording

from .spikeinterfacerecordingdatachunkiterator import (
    SpikeInterfaceRecordingDataChunkIterator,
)
from ..importing import get_package_version, is_package_installed
from ..nwb_helpers import (
    BACKEND_NWB_IO,
    HDF5BackendConfiguration,
    ZarrBackendConfiguration,
    configure_backend,
    get_default_backend_configuration,
    get_default_nwbfile_metadata,
    get_module,
    make_nwbfile_from_metadata,
)
from ..nwb_helpers._metadata_and_file_helpers import (
    _add_device_to_nwbfile,
    _fetch_backend_from_nwbfile_on_disk,
    _validate_metadata_key,
    configure_and_write_nwbfile,
)
from ...utils import (
    DeepDict,
    calculate_regular_series_rate,
)
from ...utils._metadata_translation import (
    _ecephys_block_is_old,
    _translate_old_metadata,
)
from ...utils.str_utils import human_readable_size


def _is_dict_based_metadata(metadata: dict) -> bool:
    """Detect whether ecephys metadata uses the new dict-based format or the old list-based format.

    Dict-based format has a top-level ``"Devices"`` key and/or plural dict-valued keys under
    ``"Ecephys"`` (``"ElectrodeGroups"``, ``"ElectricalSeries"`` as a dict keyed by
    ``metadata_key``). The old list-based format has ``"Device"`` (list) and
    ``"ElectrodeGroup"`` (list, singular) under ``"Ecephys"``, plus ``"ElectricalSeries"``
    as a single dict (or entries keyed by an ``es_key`` name).

    Returns True for dict-based, False for list-based.
    """
    # A dict-valued top-level ``Devices`` is the dict-based shape. A list-valued ``Devices`` is the
    # legacy shape, ``metadata["Devices"] = [device_dict, ...]``. No interface emits it any more, so this
    # branch now only catches hand-written metadata, which must still route to the old-list-format path.
    if isinstance(metadata.get("Devices"), dict):
        return True

    ecephys = metadata.get("Ecephys", {})

    if "ElectrodeGroups" in ecephys:
        return True

    # A dict-valued "ElectricalSeries" that holds per-metadata-key entries (each value being a
    # dict of per-series fields) is the dict-based shape. The old format's "ElectricalSeries"
    # value is a flat dict of fields like {"name": ..., "description": ...}.
    electrical_series = ecephys.get("ElectricalSeries")
    if isinstance(electrical_series, dict) and electrical_series:
        first_value = next(iter(electrical_series.values()))
        if isinstance(first_value, dict):
            return True

    if "ElectrodeGroup" in ecephys or "Device" in ecephys:
        return False

    # Ambiguous or empty metadata falls back to the old list-based format so existing callers
    # (including those using the historical flat ``es_key`` pattern under ``metadata["Ecephys"]``)
    # see no behavior change. Opt in to dict-based by passing ``metadata_key`` to
    # ``add_recording_to_nwbfile`` or by populating ``metadata["Devices"]`` /
    # ``metadata["Ecephys"]["ElectrodeGroups"]``.
    return False


def _get_ecephys_metadata_placeholders():
    """
    Returns fresh ecephys metadata with centralized placeholder values.

    Placeholders are kept in one place so they are easy to identify downstream and
    we make up as little metadata as possible. All fields included here are strictly
    required by the NWB schema. Each call returns an independent copy.
    """
    metadata = get_default_nwbfile_metadata()

    default_metadata_key = "default_metadata_key"

    metadata["Devices"] = {
        default_metadata_key: {
            "name": "PlaceholderElectrodeDevice",
        },
    }

    metadata["Ecephys"] = {
        "ElectrodeGroups": {
            default_metadata_key: {
                "name": "ElectrodeGroup",
                "description": "no description",
                "location": "unknown",
                "device_metadata_key": default_metadata_key,
            },
        },
        # ElectricalSeries entries are not part of the placeholders: the pipeline already
        # determines defaults for ``name`` and ``description`` from ``parent_container`` inside
        # ``_add_recording_segment_to_nwbfile``. Users who want to customize either field
        # pass their own ``metadata["Ecephys"]["ElectricalSeries"][metadata_key]`` entry.
    }

    return metadata


def _get_probe_device_metadata(probe) -> dict | None:
    """
    What a probe says about itself, as a ``Device`` entry and a ``DeviceModel`` entry.

    Returns ``None`` unless the probe names a model, which is the only case where there is anything to
    write: a ``DeviceModel`` needs a ``model_number`` to be reconstructable, and a ``Device`` carrying
    neither a model nor a serial number says no more than the placeholder does.

    Only fields the probe states are present, so a caller can merge its own on top without overwriting
    anything it did not mean to. Addressing is not here: which registry key each entry is filed under is
    the caller's, since the ``Devices`` key has to differ per interface and the caller is the one that
    knows its own ``metadata_key``.

    Parameters
    ----------
    probe : probeinterface.Probe
        The probe to read. Whether the recording has one, and which one, is the caller's question.

    Returns
    -------
    dict | None
        ``{"device": ..., "device_model": ...}``, or ``None`` when the probe names no model. Both are
        entries rather than registries, freshly built, so the caller's metadata is never touched. The
        outer keys are lowercase because this is a return value and not a metadata fragment.

    Examples
    --------
    A Neuropixels probe read from SpikeGLX, which reports a part number and the unit's serial number but
    no name of its own, since ``Imec0`` comes from the filename::

        {
            "device": {"serial_number": "18194809281"},
            "device_model": {
                "name": "PRB_1_4_0480_1",
                "model_number": "PRB_1_4_0480_1",
                "manufacturer": "imec",
                "description": "Neuropixels 1.0 probe",
            },
        }

    A Cambridge Neurotech probe the user attached themselves with
    ``recording.set_probe(get_probe("cambridgeneurotech", "ASSY-156-E-1"))``. The catalogue names the
    product but not the individual unit, so the device entry is empty::

        {
            "device": {},
            "device_model": {
                "name": "ASSY-156-E-1",
                "model_number": "ASSY-156-E-1",
                "manufacturer": "cambridgeneurotech",
            },
        }

    An Open Ephys probe, which the Neuropix-PXI plugin names in ``settings.xml``::

        {
            "device": {"name": "ProbeA", "serial_number": "21144110211"},
            "device_model": {"name": "NP1110", "model_number": "NP1110", "manufacturer": "imec"},
        }
    """
    model_number = probe.model_name
    if not model_number:
        return None

    # ``model_number`` holds probeinterface's ``model_name`` verbatim, since that string is the
    # ``get_probe`` lookup key.
    device_model = dict(name=model_number, model_number=model_number)
    if probe.manufacturer:
        device_model["manufacturer"] = probe.manufacturer
    if probe.annotations.get("description"):
        device_model["description"] = probe.annotations["description"]

    device = dict()
    if probe.name:
        device["name"] = probe.name
    # Open Ephys writes ``probe_serial_number="0"`` into ``settings.xml`` when the plugin could not read
    # one off the probe, so that value names no unit and the field is left out rather than claiming a
    # serial number of zero. Checked here rather than in that interface because a caller can override a
    # value the helper reports but cannot remove one.
    if probe.serial_number not in (None, "", "0"):
        device["serial_number"] = probe.serial_number

    return {"device": device, "device_model": device_model}


def _add_electrode_groups_to_nwbfile(
    recording: BaseRecording,
    nwbfile: pynwb.NWBFile,
    metadata: dict | None = None,
):
    """
    Add electrode groups to an NWBFile using the dict-based metadata format.

    Creates groups for entries in ``metadata["Ecephys"]["ElectrodeGroups"]`` whose ``name``
    matches a channel ``group_name`` on the recording. For channel groups not covered by
    user metadata, synthesizes default entries using the placeholders. Each entry's
    ``device_metadata_key`` is resolved against ``metadata["Devices"]`` and the device is
    created lazily on first reference; an entry naming no device falls to the attached probe when it
    names a model, and to the placeholder device otherwise.
    """
    assert isinstance(nwbfile, pynwb.NWBFile), "'nwbfile' should be of type pynwb.NWBFile"

    if metadata is None:
        metadata = {}

    placeholders = _get_ecephys_metadata_placeholders()
    default_group_template = placeholders["Ecephys"]["ElectrodeGroups"]["default_metadata_key"]
    default_device_metadata = placeholders["Devices"]["default_metadata_key"]

    # A group naming no device falls to the attached probe before it falls to the placeholder, so a
    # caller who passed no metadata at all still gets the probe's identity. Only a single-probe recording
    # is handled: with several probes a group would have to be traced back to the probe its contacts sit
    # on, which the channel ``group`` property does not answer, since a four-shank probe wired
    # ``by_shank`` reports four groups for one probe.
    probes = recording.get_probegroup().probes if recording.has_probe() else []
    probe_metadata = _get_probe_device_metadata(probe=probes[0]) if len(probes) == 1 else None
    if probe_metadata is not None:
        probe_device = probe_metadata["device"]
        device_model = probe_metadata["device_model"]
        # The name has to be unique per physical probe, since devices are reused by name. The reader's
        # own label comes first where there is one, then the serial number, and the model number last,
        # which collides only between two unnamed probes of one model in a single file.
        probe_device_name = probe_device.get("name") or (
            f"Probe{probe_device.get('serial_number') or device_model['model_number']}"
        )
        # Every caller has to key a model the same way, or two entries for one model collide on name.
        device_model_metadata_key = f"{device_model.get('manufacturer')}_{device_model['model_number']}"
        # Thrown away once the device is written, so ``"probe"`` is an internal handle.
        probe_metadata = {
            "Devices": {
                "probe": {
                    **probe_device,
                    "name": probe_device_name,
                    "device_model_metadata_key": device_model_metadata_key,
                }
            },
            "DeviceModels": {device_model_metadata_key: device_model},
        }

    electrode_groups_metadata = metadata.get("Ecephys", {}).get("ElectrodeGroups", {})
    channel_group_names = set(_get_group_name(recording=recording).tolist())

    user_entries = [entry for entry in electrode_groups_metadata.values() if entry.get("name") in channel_group_names]
    desired_names = {entry["name"] for entry in user_entries}
    missing_channel_group_names = channel_group_names - desired_names - set(nwbfile.electrode_groups.keys())
    auto_entries = [
        {
            "name": group_name,
            "description": default_group_template["description"],
            "location": default_group_template["location"],
        }
        for group_name in sorted(missing_channel_group_names)
    ]

    for group_metadata in (*user_entries, *auto_entries):
        group_kwargs = group_metadata.copy()

        # ``description`` and ``location`` are required by the NWB ``ElectrodeGroup`` object but are often
        # unknown to an interface, which may provide only a name and a device link. Fill any missing one
        # from the default template at write time, rather than forcing the interface's get_metadata to emit
        # a placeholder; this is the same template already applied to the auto-synthesized entries above.
        for field in ("description", "location"):
            group_kwargs.setdefault(field, default_group_template[field])

        if group_kwargs["name"] in nwbfile.electrode_groups:
            continue

        # Three tiers. A keyed entry resolves against the caller's ``metadata``, which goes down whole
        # because the device may name its model with ``device_model_metadata_key``, resolved against
        # ``metadata["DeviceModels"]``. An entry naming no device falls to the probe when the recording
        # carries one that names a model, so a caller who passed no metadata at all still gets the
        # probe's identity rather than an anonymous device. Failing both, the placeholder: a plain
        # Device carrying the one field NWB requires, built here rather than through the registry
        # writer since there is no registry entry to key it against. Both fallbacks are reused by name,
        # so several groups landing on the same tier share one device.
        device_metadata_key = group_kwargs.pop("device_metadata_key", None)
        if device_metadata_key is not None:
            group_kwargs["device"] = _add_device_to_nwbfile(
                nwbfile=nwbfile, metadata=metadata, metadata_key=device_metadata_key
            )
        elif probe_metadata is not None:
            group_kwargs["device"] = _add_device_to_nwbfile(
                nwbfile=nwbfile, metadata=probe_metadata, metadata_key="probe"
            )
        else:
            default_device_name = default_device_metadata["name"]
            if default_device_name not in nwbfile.devices:
                nwbfile.create_device(**default_device_metadata)
            group_kwargs["device"] = nwbfile.devices[default_device_name]

        nwbfile.create_electrode_group(**group_kwargs)


def add_recording_to_nwbfile(
    recording: BaseRecording,
    nwbfile: pynwb.NWBFile,
    metadata: dict | None = None,
    *,
    parent_container: Literal["acquisition", "processing/LFP", "processing/FilteredEphys"] = "acquisition",
    write_as: Literal["raw", "processed", "lfp"] | None = None,
    data_representation: Literal["digital_counts", "physical_units"] = "digital_counts",
    es_key: str | None = None,
    iterator_type: str = "v2",
    iterator_options: dict | None = None,
    always_write_timestamps: bool = False,
    null_values_for_properties: dict | None = None,
    metadata_key: str | None = None,
):
    """
    Adds traces from recording object as ElectricalSeries to an NWBFile object.

    Supports both the dict-based metadata format (primary) and the old list-based format
    (backward compatible). The shape is detected automatically from ``metadata``.

    Parameters
    ----------
    recording : SpikeInterfaceRecording
        A recording extractor from spikeinterface
    nwbfile : NWBFile
        nwb file to which the recording information is to be added
    metadata : dict, optional
        Metadata for constructing the NWB file. The primary (dict-based) format is::

            metadata["Devices"] = {
                "my_probe": {"name": ..., "manufacturer": ...},
            }
            metadata["Ecephys"] = {
                "ElectrodeGroups": {
                    "my_group": {
                        "name": ..., "description": ..., "location": ...,
                        "device_metadata_key": "my_probe",
                    },
                },
                "ElectricalSeries": {
                    "my_series": {"name": ..., "description": ...},
                },
            }

        The old list-based format remains supported for backward compatibility::

            metadata["Ecephys"]["ElectricalSeries"] = dict(name=my_name, description=my_description)

    parent_container : {'acquisition', 'processing/LFP', 'processing/FilteredEphys'}, default: 'acquisition'
        Which NWB container to write the traces to. Options:
        - 'acquisition': raw acquired data, in ``nwbfile.acquisition``.
        - 'processing/LFP': an ``LFP`` container in the ecephys processing module.
        - 'processing/FilteredEphys': a ``FilteredEphys`` container in the ecephys processing module.
    write_as : {'raw', 'processed', 'lfp'}, optional
        Deprecated. Use ``parent_container`` instead ('raw' -> 'acquisition', 'lfp' -> 'processing/LFP',
        'processed' -> 'processing/FilteredEphys'). Will be removed in v0.12.0.
    data_representation : {'digital_counts', 'physical_units'}, default: 'digital_counts'
        How the trace values are materialized in the stored data array.
        - 'digital_counts': store the raw integer samples and carry the per-channel gain in
          ``channel_conversion`` (or a scalar ``conversion`` when homogeneous) and the offset in the
          scalar ``offset``. Faithful and compact, but requires a common offset across channels.
        - 'physical_units': apply each channel's gain and offset and store float physical values, so
          the scalar ``offset`` is 0 and no ``channel_conversion`` is needed. This is the only
          representation that can hold heterogeneous per-channel offsets (and gains) in a single
          series, at the cost of float storage and no lossless integer round-trip.
    es_key : str, optional
        Key in metadata dictionary containing metadata info for the specific electrical series.
        Used with the old list-based metadata format; ignored when ``metadata_key`` is provided.
    iterator_type: {"v2",  None}, default: 'v2'
        The type of DataChunkIterator to use.
        'v2' is the locally developed SpikeInterfaceRecordingDataChunkIterator, which offers full control over chunking.
        None: write the TimeSeries with no memory chunking.
    iterator_options: dict, optional
        Dictionary of options for the iterator.
        See https://hdmf.readthedocs.io/en/stable/hdmf.data_utils.html#hdmf.data_utils.GenericDataChunkIterator
        for the full list of options.
    always_write_timestamps : bool, default: False
        Set to True to always write timestamps.
        By default (False), the function checks if the timestamps are uniformly sampled, and if so, stores the data
        using a regular sampling rate instead of explicit timestamps. If set to True, timestamps will be written
        explicitly, regardless of whether the sampling rate is uniform.
    null_values_for_properties : dict of str to Any, optional
        A dictionary mapping properties to their respective default values. If a property is not found in this
        dictionary, a sensible default value based on the type of `sample_data` will be used.
    metadata_key : str, optional
        Key in ``metadata["Ecephys"]["ElectricalSeries"]`` identifying the series to write.
        When provided, uses the dict-based metadata format and ``es_key`` is ignored.
        When omitted, the series name and description come from the per-``parent_container`` defaults
        in :func:`_add_recording_segment_to_nwbfile`.
        On a recording with several segments the entry applies to all of them, and an optional entry keyed
        ``{metadata_key}_{segment_index}`` overrides it field by field for that segment only, its ``name``
        used as given.

    Notes
    -----
    Missing keys in an element of metadata['Ecephys']['ElectrodeGroup'] will be auto-populated with defaults
    whenever possible.
    """
    if write_as is not None:
        warnings.warn(
            "The 'write_as' parameter of add_recording_to_nwbfile is deprecated and will be removed "
            "in v0.12.0. Use 'parent_container' instead "
            "('raw' -> 'acquisition', 'lfp' -> 'processing/LFP', 'processed' -> 'processing/FilteredEphys').",
            FutureWarning,
            stacklevel=2,
        )
        parent_container = {"raw": "acquisition", "lfp": "processing/LFP", "processed": "processing/FilteredEphys"}[
            write_as
        ]

    # Each segment's set time vector where it has one, otherwise its start at the sampling frequency
    segment_timestamps, segment_starting_times = [], []
    for segment_index in range(recording.get_num_segments()):
        if recording.has_time_vector(segment_index=segment_index):
            segment_timestamps.append(recording.get_times(segment_index=segment_index))
            segment_starting_times.append(None)
        else:
            segment_timestamps.append(None)
            segment_starting_times.append(recording.get_start_time(segment_index=segment_index))

    _add_recording_to_nwbfile(
        recording=recording,
        nwbfile=nwbfile,
        metadata=metadata,
        segment_timestamps=segment_timestamps,
        segment_starting_times=segment_starting_times,
        parent_container=parent_container,
        data_representation=data_representation,
        es_key=es_key,
        iterator_type=iterator_type,
        iterator_options=iterator_options,
        always_write_timestamps=always_write_timestamps,
        null_values_for_properties=null_values_for_properties,
        metadata_key=metadata_key,
    )


def _add_recording_to_nwbfile(
    *,
    recording: BaseRecording,
    nwbfile: pynwb.NWBFile,
    metadata: dict | None,
    segment_timestamps: list[np.ndarray | None],
    segment_starting_times: list[float | None],
    parent_container: Literal["acquisition", "processing/LFP", "processing/FilteredEphys"],
    data_representation: Literal["digital_counts", "physical_units"],
    es_key: str | None,
    iterator_type: str | None,
    iterator_options: dict | None,
    always_write_timestamps: bool,
    metadata_key: str | None,
    null_values_for_properties: dict | None = None,
):
    """``add_recording_to_nwbfile`` with each segment's times given instead of read from the recording.

    For an interface, which holds the aligned times itself. A segment's times are its entry in
    ``segment_timestamps``, one time per sample, or, where that entry is None, its entry in
    ``segment_starting_times`` at the recording's sampling frequency.
    """
    if parent_container not in ("acquisition", "processing/LFP", "processing/FilteredEphys"):
        raise ValueError(
            f"Argument parent_container ({parent_container}) should be one of "
            "'acquisition', 'processing/LFP', or 'processing/FilteredEphys'!"
        )

    # Checked before anything is added to the file, so a recording that cannot be written in this
    # representation does not leave behind the devices, groups and electrodes of a series that
    # never arrives.
    if data_representation == "physical_units" and not recording.has_scaleable_traces():
        raise ValueError(
            "data_representation='physical_units' requires the recording to have gains and offsets "
            "to convert the samples to microvolts, but this recording has none."
        )

    # Old-shaped metadata is converted here, the last public function before the private writers, so
    # everything below sees one format. This is also the only place that holds both names for the same
    # thing: ``es_key`` is where the entry lives in the old format and ``metadata_key`` where it goes in
    # the new one, so a caller who passed only the old name keeps it as the label.
    ecephys_metadata = (metadata or {}).get("Ecephys", {})
    if isinstance(ecephys_metadata, dict) and _ecephys_block_is_old(ecephys_metadata):
        if metadata_key is None:
            metadata_key = es_key
        metadata = _translate_old_metadata(metadata, es_key=es_key, metadata_key=metadata_key)
        if metadata_key is None:
            translated_series = metadata.get("Ecephys", {}).get("ElectricalSeries", {})
            metadata_key = next(iter(translated_series)) if len(translated_series) == 1 else None

    # Ask whether this metadata carries dict-based *ElectricalSeries* entries rather than whether it looks
    # dict-based anywhere: a converter hands every interface one dictionary, and another interface's
    # dict-based block (a camera's ``Devices``, a NIDQ board's) says nothing about this one's Ecephys.
    electrical_series_metadata = (metadata or {}).get("Ecephys", {}).get("ElectricalSeries", {})
    has_keyed_entries = isinstance(electrical_series_metadata, dict) and any(
        isinstance(entry, dict) for entry in electrical_series_metadata.values()
    )
    if metadata is not None and metadata_key is None and has_keyed_entries:
        raise ValueError(
            "Metadata was passed but no `metadata_key` was provided. `metadata_key` selects which "
            "`metadata['Ecephys']['ElectricalSeries']` entry to write, so it is required whenever "
            "metadata is passed. To write the recording with default metadata, pass no metadata at all."
        )

    if metadata is None:
        metadata = _get_ecephys_metadata_placeholders()
    if metadata_key is not None:
        _validate_metadata_key(
            metadata,
            metadata_path=("Ecephys", "ElectricalSeries"),
            metadata_key=metadata_key,
        )

    add_recording_metadata_to_nwbfile(
        recording=recording, nwbfile=nwbfile, metadata=metadata, null_values_for_properties=null_values_for_properties
    )

    number_of_segments = recording.get_num_segments()
    for segment_index in range(number_of_segments):
        _add_recording_segment_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            segment_index=segment_index,
            metadata=metadata,
            parent_container=parent_container,
            data_representation=data_representation,
            es_key=es_key,
            iterator_type=iterator_type,
            iterator_options=iterator_options,
            always_write_timestamps=always_write_timestamps,
            null_values_for_properties=null_values_for_properties,
            metadata_key=metadata_key,
            timestamps=segment_timestamps[segment_index],
            starting_time=segment_starting_times[segment_index],
        )


def _warn_about_units_table_options(
    units_name: str | None, units_description: str | None, parent_container: str | None, stacklevel: int
) -> None:
    """Warn for the conversion options that name, describe and place the units table, which metadata does now.

    ``stacklevel`` is passed to ``warnings.warn``, so each caller points the warning at the user's call.
    """
    if parent_container is not None:
        warnings.warn(
            "The 'parent_container' parameter is deprecated and will be removed in v0.13.0. A sorting whose entry "
            "in metadata['Ecephys']['Sortings'] gives a 'name' writes a table of its own in processing. Otherwise it "
            "writes nwbfile.units, or the shared table its 'units_table_metadata_key' names in "
            "metadata['Ecephys']['UnitsTables'], which is in processing for any key but 'canonical_units_table'.",
            FutureWarning,
            stacklevel=stacklevel,
        )
    if units_name is not None:
        warnings.warn(
            "The 'units_name' parameter is deprecated and will be removed in v0.13.0. Set 'name' in the sorting's "
            "entry in metadata['Ecephys']['Sortings'] instead, which writes the sorting into a table of its own in "
            "processing.",
            FutureWarning,
            stacklevel=stacklevel,
        )
    if units_description is not None:
        warnings.warn(
            "The 'units_description' parameter is deprecated and will be removed in v0.13.0. Set 'description' in "
            "the sorting's entry in metadata['Ecephys']['Sortings'] for a table of its own, in "
            "metadata['Ecephys']['UnitsTables']['canonical_units_table'] for nwbfile.units, or in the shared "
            "table's entry in metadata['Ecephys']['UnitsTables'].",
            FutureWarning,
            stacklevel=stacklevel,
        )


def _get_units_table_placement_name_and_description(
    *, metadata: dict | None, metadata_key: str | None, parent_container: str | None
) -> tuple[str, str, str]:
    """Where the units table a sorting writes into goes, and its name and description.

    A sorting writes ``nwbfile.units`` unless its entry in ``metadata["Ecephys"]["Sortings"]`` says otherwise. An
    entry giving a ``name`` writes a table of its own in processing, named and described by the entry. An entry
    giving ``units_table_metadata_key`` writes the table that key declares in ``metadata["Ecephys"]["UnitsTables"]``,
    which several sortings can share, so that table's entry gives the name and description and the sorting entry's
    own are ignored. ``"canonical_units_table"`` is the key of ``nwbfile.units``, which needs no entry, takes no
    ``name``, and is described only by its ``UnitsTables`` entry. Any other key is a table in processing under the
    ``name`` its entry must give. A name is a table's identity, so two entries giving one name raise. The deprecated
    ``parent_container`` contradicting the metadata raises, and passed without metadata stating a table it is used.
    """
    ecephys_metadata = (metadata or {}).get("Ecephys", {})
    sortings = ecephys_metadata.get("Sortings", {})
    if metadata_key is None and sortings:
        raise ValueError(
            "Metadata with entries in metadata['Ecephys']['Sortings'] was passed but no `metadata_key` was "
            "provided. `metadata_key` selects which entry describes this sorting."
        )
    sorting_entry = sortings.get(metadata_key, {})
    units_tables = ecephys_metadata.get("UnitsTables", {})
    named_entries = [(f"metadata['Ecephys']['UnitsTables']['{key}']", entry) for key, entry in units_tables.items()]
    named_entries += [
        (f"metadata['Ecephys']['Sortings']['{key}']", entry)
        for key, entry in sortings.items()
        if "units_table_metadata_key" not in entry
    ]
    entry_references_by_name = {}
    for entry_reference, entry in named_entries:
        name = entry.get("name")
        if name is None:
            continue
        if name in entry_references_by_name:
            raise ValueError(
                f"{entry_references_by_name[name]} and {entry_reference} both use the name '{name}'.\n"
                "For two tables, give each its own name:\n"
                f"    {entry_reference}['name'] = '<another name>'\n"
                "For one table shared by several sortings, declare it once and point each sorting's entry at its "
                "key:\n"
                f"    metadata['Ecephys']['UnitsTables'] = {{'<table key>': {{'name': '{name}'}}}}\n"
                "    metadata['Ecephys']['Sortings']['<sorting key>']['units_table_metadata_key'] = '<table key>'"
            )
        entry_references_by_name[name] = entry_reference
    if "units_table_metadata_key" not in sorting_entry and "name" in sorting_entry:
        if parent_container == "units":
            raise ValueError(
                f"metadata['Ecephys']['Sortings']['{metadata_key}'] gives a 'name', so the sorting writes a table of "
                "its own in processing, but parent_container='units'. Remove parent_container, which is deprecated."
            )
        description = sorting_entry.get("description", "Autogenerated by neuroconv.")
        return "processing", sorting_entry["name"], description
    if "units_table_metadata_key" not in sorting_entry and "description" in sorting_entry:
        raise ValueError(
            f"metadata['Ecephys']['Sortings']['{metadata_key}'] gives a 'description' but no 'name', so the sorting "
            "writes nwbfile.units, which only metadata['Ecephys']['UnitsTables']['canonical_units_table'] "
            "describes.\n"
            "To describe nwbfile.units:\n"
            "    metadata['Ecephys']['UnitsTables']['canonical_units_table'] = {'description': '<description>'}\n"
            "To write the sorting into a table of its own in processing, give its entry a name:\n"
            f"    metadata['Ecephys']['Sortings']['{metadata_key}']['name'] = '<table name>'"
        )
    units_table_metadata_key = sorting_entry.get("units_table_metadata_key", "canonical_units_table")
    if units_table_metadata_key != "canonical_units_table" and units_table_metadata_key not in units_tables:
        raise ValueError(
            f"metadata['Ecephys']['Sortings']['{metadata_key}'] writes into the units table "
            f"'{units_table_metadata_key}', which metadata['Ecephys']['UnitsTables'] does not declare. "
            f"Declared: {sorted(units_tables)}."
        )
    units_table_entry = units_tables.get(units_table_metadata_key, {})
    if units_table_metadata_key == "canonical_units_table" and "name" in units_table_entry:
        raise ValueError(
            "metadata['Ecephys']['UnitsTables']['canonical_units_table'] names the table "
            f"'{units_table_entry['name']}', but the canonical units table is nwbfile.units, which is always named "
            "'units'. Remove 'name' from the entry, or declare a table with another name under another key in "
            "metadata['Ecephys']['UnitsTables']."
        )
    placement = "units" if units_table_metadata_key == "canonical_units_table" else "processing"
    if placement == "processing" and parent_container == "units":
        raise ValueError(
            f"metadata['Ecephys']['Sortings']['{metadata_key}'] writes into the units table "
            f"'{units_table_metadata_key}', which goes in processing, but parent_container='units'. Only "
            "'canonical_units_table' is nwbfile.units. Remove parent_container, which is deprecated: the table's key "
            "decides where it goes."
        )
    if placement == "processing" and "name" not in units_table_entry:
        raise ValueError(
            f"metadata['Ecephys']['UnitsTables']['{units_table_metadata_key}'] gives no 'name'. A table other than "
            "'canonical_units_table' is written in processing and needs a name of its own, so that two tables "
            "never share one."
        )
    if placement == "units" and parent_container == "processing":
        states_the_canonical_table = (
            "units_table_metadata_key" in sorting_entry or "canonical_units_table" in units_tables
        )
        if states_the_canonical_table:
            raise ValueError(
                "The metadata writes this sorting into the units table 'canonical_units_table', which is "
                "nwbfile.units, but parent_container='processing'. To write the sorting into a table of its own in "
                "processing, give its entry in metadata['Ecephys']['Sortings'] a 'name' and no "
                "'units_table_metadata_key', and remove parent_container, which is deprecated."
            )
        placement = "processing"
    name = units_table_entry.get("name", "units")
    description = units_table_entry.get("description", "Autogenerated by neuroconv.")
    return placement, name, description


def add_sorting_to_nwbfile(
    sorting: BaseSorting,
    nwbfile: pynwb.NWBFile | None = None,
    unit_ids: list[str] | list[int] | None = None,
    property_descriptions: dict | None = None,
    skip_properties: list[str] | None = None,
    write_as: Literal["units", "processing"] | None = None,
    units_name: str | None = None,
    units_description: str | None = None,
    waveform_means: np.ndarray | None = None,
    waveform_sds: np.ndarray | None = None,
    unit_electrode_indices: list[list[int]] | None = None,
    *,
    parent_container: Literal["units", "processing"] | None = None,
    null_values_for_properties: dict | None = None,
    waveform_data_dict: dict | None = None,
    metadata: dict | None = None,
    metadata_key: str | None = None,
):
    """Add sorting data (units and their properties) to an NWBFile.

    This function serves as a convenient wrapper around `add_units_table` to match
    Spikeinterface's `SortingExtractor`

    Parameters
    ----------
    sorting : BaseSorting
        The SortingExtractor object containing unit data.
    nwbfile : pynwb.NWBFile, optional
        The NWBFile object to write the unit data into.
    unit_ids : list of int or str, optional
        The specific unit IDs to write. If None, all units are written.
    property_descriptions : dict, optional
        Custom descriptions for unit properties. Keys should match property names in `sorting`,
        and values will be used as descriptions in the Units table.
    skip_properties : list of str, optional
        Unit properties to exclude from writing.
    parent_container : {'units', 'processing'}, optional
        Deprecated. A sorting whose entry in ``metadata["Ecephys"]["Sortings"]`` gives a ``name`` writes a table of its
        own in processing. Otherwise it writes ``nwbfile.units``, or the shared table its ``units_table_metadata_key``
        names in ``metadata["Ecephys"]["UnitsTables"]``. Will be removed in v0.13.0.
    units_name : str, optional
        Deprecated. Set ``name`` in the sorting's entry in ``metadata["Ecephys"]["Sortings"]`` instead, which writes the
        sorting into a table of its own in processing. Will be removed in v0.13.0.
    units_description : str, optional
        Deprecated. Set ``description`` in the sorting's entry in ``metadata["Ecephys"]["Sortings"]`` for a table of its
        own, or in ``metadata["Ecephys"]["UnitsTables"]`` for ``nwbfile.units`` and for a shared table. Will be removed
        in v0.13.0.
    waveform_means : np.ndarray, optional
        Deprecated. Use `waveform_data_dict` instead.
        Waveform mean (template) for each unit. Shape: (num_units, num_samples, num_channels).
    waveform_sds : np.ndarray, optional
        Deprecated. Use `waveform_data_dict` instead.
        Waveform standard deviation for each unit. Shape: (num_units, num_samples, num_channels).
    unit_electrode_indices : list of lists of int, optional
        A list of lists of integers indicating the indices of the electrodes that each unit is associated with.
        The length of the list must match the number of units in the sorting extractor.
    null_values_for_properties : dict of str to Any, optional
        A dictionary mapping properties to their respective default values. If a property is not found in this
        dictionary, a sensible default value based on the type of `sample_data` will be used.
    waveform_data_dict : dict, optional
        Dictionary containing waveform data and metadata. Keys:
            - "means": np.ndarray of shape (num_units, num_samples, num_channels)
            - "sds": np.ndarray of shape (num_units, num_samples, num_channels), optional
            - "sampling_rate": float, the sampling rate of the waveforms in Hz
            - "unit": str, the unit of measurement (default: "volts")
            - "time_before_peak_in_ms": float, the time from the start of each waveform to the spike peak, optional
    metadata : dict, optional
        The units table this sorting writes into is read from ``metadata["Ecephys"]``. A sorting writes
        ``nwbfile.units``, described by ``UnitsTables["canonical_units_table"]``, unless its entry in ``Sortings``
        says otherwise. An entry giving a ``name`` writes a table of its own in processing, named and described by
        the entry. An entry giving ``units_table_metadata_key`` writes the table under that key in ``UnitsTables``,
        which several sortings can share and whose entry gives the ``name`` and ``description``.
    metadata_key : str, optional
        Key of this sorting's entry in ``metadata["Ecephys"]["Sortings"]``.
    write_as : {'units', 'processing'}, optional
        Deprecated. A sorting whose entry in ``metadata["Ecephys"]["Sortings"]`` gives a ``name`` writes a table of its
        own in processing. Otherwise it writes ``nwbfile.units``, or the shared table its ``units_table_metadata_key``
        names in ``metadata["Ecephys"]["UnitsTables"]``. Will be removed in v0.12.0.
    """
    if write_as is not None:
        warnings.warn(
            "The 'write_as' parameter of add_sorting_to_nwbfile is deprecated and will be removed "
            "in v0.12.0. A sorting whose entry in metadata['Ecephys']['Sortings'] gives a 'name' writes a table of its "
            "own in processing. Otherwise it writes nwbfile.units, or the shared table its 'units_table_metadata_key' "
            "names in metadata['Ecephys']['UnitsTables'].",
            FutureWarning,
            stacklevel=2,
        )
        parent_container = write_as

    # Handle backwards compatibility for waveform parameters
    if waveform_data_dict is None and waveform_means is not None:
        # Deprecated path - emit FutureWarning for gradual migration
        warnings.warn(
            "waveform_means and waveform_sds parameters are deprecated and will be removed in a future release. "
            "Use waveform_data_dict instead.",
            FutureWarning,
            stacklevel=2,
        )
        waveform_data_dict = dict(means=waveform_means, sds=waveform_sds)

    unit_ids_to_write = sorting.unit_ids if unit_ids is None else unit_ids
    _add_sorting_to_nwbfile(
        sorting=sorting,
        nwbfile=nwbfile,
        unit_ids=unit_ids,
        unit_spike_times=_get_unit_spike_times(sorting=sorting, unit_ids=unit_ids_to_write),
        property_descriptions=property_descriptions,
        skip_properties=skip_properties,
        units_name=units_name,
        units_description=units_description,
        parent_container=parent_container,
        unit_electrode_indices=unit_electrode_indices,
        null_values_for_properties=null_values_for_properties,
        waveform_data_dict=waveform_data_dict,
        metadata=metadata,
        metadata_key=metadata_key,
    )


def _get_unit_spike_times(*, sorting: BaseSorting, unit_ids) -> dict:
    """Each unit's spike times in seconds, keyed by unit id, with the segments joined in segment order."""
    return {
        unit_id: np.concatenate(
            [
                sorting.get_unit_spike_train(unit_id=unit_id, segment_index=segment_index, return_times=True)
                for segment_index in range(sorting.get_num_segments())
            ]
        )
        for unit_id in unit_ids
    }


def _add_sorting_to_nwbfile(
    *,
    sorting: BaseSorting,
    nwbfile: pynwb.NWBFile,
    unit_ids: list[str] | list[int] | None,
    unit_spike_times: dict,
    property_descriptions: dict | None,
    skip_properties: list[str] | None,
    units_name: str | None,
    units_description: str | None,
    parent_container: Literal["units", "processing"] | None,
    unit_electrode_indices: list[list[int]] | None,
    null_values_for_properties: dict | None,
    waveform_data_dict: dict | None,
    metadata: dict | None,
    metadata_key: str | None,
):
    """``add_sorting_to_nwbfile`` with each unit's spike times given instead of read from the sorting.

    For an interface, which holds the aligned times itself. ``unit_spike_times`` maps every unit written to its
    spike times, with the segments joined. The deprecated ``units_name``, ``units_description`` and
    ``parent_container`` are warned about here, so a call through an interface and a call through
    ``add_sorting_to_nwbfile`` are both warned.
    """
    _warn_about_units_table_options(
        units_name=units_name,
        units_description=units_description,
        parent_container=parent_container,
        stacklevel=4,
    )

    waveform_data_dict = waveform_data_dict or dict()

    # Resolution from sorting's sampling frequency
    _resolution = 1.0 / sorting.get_sampling_frequency()

    assert parent_container in [
        None,
        "units",
        "processing",
    ], f"Argument parent_container ({parent_container}) should be one of 'units' or 'processing'!"

    placement, metadata_units_name, metadata_units_description = _get_units_table_placement_name_and_description(
        metadata=metadata, metadata_key=metadata_key, parent_container=parent_container
    )
    write_in_processing_module = placement == "processing"
    units_name = units_name if units_name is not None else metadata_units_name
    units_description = units_description if units_description is not None else metadata_units_description

    _add_units_table_to_nwbfile(
        sorting=sorting,
        unit_ids=unit_ids,
        nwbfile=nwbfile,
        property_descriptions=property_descriptions,
        skip_properties=skip_properties,
        write_in_processing_module=write_in_processing_module,
        units_table_name=units_name,
        unit_table_description=units_description,
        waveform_means=waveform_data_dict.get("means"),
        waveform_sds=waveform_data_dict.get("sds"),
        unit_electrode_indices=unit_electrode_indices,
        unit_spike_times=unit_spike_times,
        metadata=metadata,
        metadata_key=metadata_key,
        null_values_for_properties=null_values_for_properties,
        waveform_rate=waveform_data_dict.get("sampling_rate"),
        waveform_unit=waveform_data_dict.get("unit", "volts"),
        waveform_time_before_peak_in_ms=waveform_data_dict.get("time_before_peak_in_ms"),
        resolution=_resolution,
    )


def _warn_on_computed_fields_in_series_entry(entry: dict, metadata_location: str):
    """Warn when a series metadata entry sets the data or the timing, which the writer computes from the recording."""
    computed_fields = [field for field in ("data", "starting_time", "rate", "timestamps") if field in entry]
    if computed_fields:
        warnings.warn(
            f"{metadata_location} sets {computed_fields}, which the writer computes from the recording. Setting the "
            "data or the timing of a series in its metadata entry is deprecated and will raise in v0.13.0. To change "
            "the times, use the interface's `temporal_alignment`, or set the times on the recording.",
            FutureWarning,
            stacklevel=2,
        )


def _add_recording_segment_to_nwbfile(
    recording: BaseRecording,
    nwbfile: pynwb.NWBFile,
    metadata: dict | None = None,
    segment_index: int = 0,
    parent_container: Literal["acquisition", "processing/LFP", "processing/FilteredEphys"] = "acquisition",
    data_representation: Literal["digital_counts", "physical_units"] = "digital_counts",
    es_key: str | None = None,
    iterator_type: str | None = "v2",
    iterator_options: dict | None = None,
    always_write_timestamps: bool = False,
    *,
    null_values_for_properties: dict | None = None,
    metadata_key: str | None = None,
    timestamps: np.ndarray | None,
    starting_time: float | None,
):
    """
    See add_recording_to_nwbfile for details. The segment's times are ``timestamps``, one per sample, or, when they
    are None, ``starting_time`` at the recording's sampling frequency.
    """

    assert parent_container in [
        "acquisition",
        "processing/LFP",
        "processing/FilteredEphys",
    ], (
        f"'parent_container' should be 'acquisition', 'processing/LFP' or 'processing/FilteredEphys', "
        f"but instead received value {parent_container}"
    )

    default_name = {
        "acquisition": "ElectricalSeries",
        "processing/LFP": "ElectricalSeriesLFP",
        "processing/FilteredEphys": "ElectricalSeries",
    }
    default_description = {
        "acquisition": "Raw acquired data",
        "processing/LFP": "Processed data - LFP",
        "processing/FilteredEphys": "Processed data",
    }

    eseries_kwargs = dict(name=default_name[parent_container], description=default_description[parent_container])

    # Select and/or create module if lfp or processed data is to be stored.
    if parent_container in ["processing/LFP", "processing/FilteredEphys"]:
        ecephys_mod = get_module(
            nwbfile=nwbfile,
            name="ecephys",
            description="Intermediate data from extracellular electrophysiology recordings, e.g., LFP.",
        )
        if parent_container == "processing/LFP" and "LFP" not in ecephys_mod.data_interfaces:
            ecephys_mod.add(pynwb.ecephys.LFP(name="LFP"))
        if parent_container == "processing/FilteredEphys" and "Processed" not in ecephys_mod.data_interfaces:
            ecephys_mod.add(pynwb.ecephys.FilteredEphys(name="Processed"))

    # The add_electrodes adds a column with channel name to the electrode table.
    _add_electrodes_to_nwbfile(
        recording=recording, nwbfile=nwbfile, metadata=metadata, null_values_for_properties=null_values_for_properties
    )

    # Create a region for the electrodes table by matching recording channels to table rows
    channel_map = _build_channel_id_to_electrodes_table_map(recording=recording, nwbfile=nwbfile)
    channel_ids = recording.get_channel_ids()
    electrode_table_indices = [channel_map[channel_id] for channel_id in channel_ids]
    electrode_table_region = nwbfile.create_electrode_table_region(
        region=electrode_table_indices,
        description="electrode_table_region",
    )
    eseries_kwargs["electrodes"] = electrode_table_region

    if data_representation == "physical_units":
        # The traces are written already in microvolts (each channel's gain and offset folded in), so
        # only the microvolt-to-volt factor remains and the shared offset is zero. This is the only
        # representation that can hold heterogeneous per-channel gains and offsets in a single series.
        eseries_kwargs["conversion"] = 1e-6
        eseries_kwargs["offset"] = 0.0
        # No channel_conversion: the per-channel gain is already applied to the stored data.
    elif recording.has_scaleable_traces():
        # Spikeinterface gains and offsets are gains and offsets to micro volts.
        # The units of the ElectricalSeries should be volts so we scale correspondingly.
        micro_to_volts_conversion_factor = 1e-6
        channel_gains_to_volts = recording.get_channel_gains() * micro_to_volts_conversion_factor
        channel_offsets_to_volts = recording.get_channel_offsets() * micro_to_volts_conversion_factor

        unique_gains = set(channel_gains_to_volts)
        if len(unique_gains) == 1:
            conversion_to_volts = channel_gains_to_volts[0]
            eseries_kwargs["conversion"] = conversion_to_volts
        else:
            eseries_kwargs["channel_conversion"] = channel_gains_to_volts

        unique_offset = set(channel_offsets_to_volts)
        if len(unique_offset) > 1:
            channel_ids = recording.get_channel_ids()
            # This prints a user friendly error where the user is provided with a map from offset to channels
            _report_variable_offset(recording=recording)

        unique_offset = channel_offsets_to_volts[0]
        eseries_kwargs["offset"] = unique_offset
    else:
        warning_message = (
            "The recording extractor does not have gains and offsets to convert to volts. "
            "That means that correct units are not guaranteed.  \n"
            "Set the correct gains and offsets to the recording extractor before writing to NWB."
        )
        warnings.warn(warning_message, UserWarning, stacklevel=2)

    # Iterator
    ephys_data_iterator = _recording_traces_to_hdmf_iterator(
        recording=recording,
        segment_index=segment_index,
        data_representation=data_representation,
        iterator_type=iterator_type,
        iterator_options=iterator_options,
    )
    eseries_kwargs["data"] = ephys_data_iterator

    if always_write_timestamps:
        if timestamps is None:
            number_of_samples = recording.get_num_samples(segment_index=segment_index)
            timestamps = starting_time + np.arange(number_of_samples) / recording.get_sampling_frequency()
        eseries_kwargs["timestamps"] = timestamps
    else:
        # By default we write the rate if the timestamps are regular
        if timestamps is not None:
            rate = calculate_regular_series_rate(series=timestamps)  # Returns None if it is not regular
            recording_t_start = timestamps[0]
        else:
            rate = recording.get_sampling_frequency()
            recording_t_start = starting_time

        if rate:
            starting_time = float(recording_t_start)
            eseries_kwargs.update(starting_time=starting_time, rate=rate)
        else:
            eseries_kwargs["timestamps"] = timestamps

    # Update with user metadata. An entry that sets the data or the timing still overrides them, with a deprecation
    # warning, until v0.13.0.
    if metadata_key is not None:
        series_entry = metadata["Ecephys"]["ElectricalSeries"][metadata_key]
        _warn_on_computed_fields_in_series_entry(
            entry=series_entry, metadata_location=f"metadata['Ecephys']['ElectricalSeries']['{metadata_key}']"
        )
        eseries_kwargs.update(series_entry)
    elif metadata is not None and "Ecephys" in metadata and es_key is not None:
        assert es_key in metadata["Ecephys"], f"metadata['Ecephys'] dictionary does not contain key '{es_key}'"
        _warn_on_computed_fields_in_series_entry(
            entry=metadata["Ecephys"][es_key], metadata_location=f"metadata['Ecephys']['{es_key}']"
        )
        eseries_kwargs.update(metadata["Ecephys"][es_key])

    # If the recording extractor has more than 1 segment, append the unpadded segment index to the name so that the
    # names are unique and match the ``{metadata_key}_{segment_index}`` keys, and state the segment in the description.
    number_of_segments = recording.get_num_segments()
    if number_of_segments > 1 and "name" in eseries_kwargs:
        eseries_kwargs["name"] += f"Segment{segment_index}"
        separator = "" if eseries_kwargs["description"].endswith(".") else "."
        eseries_kwargs["description"] += f"{separator} Segment {segment_index} of {number_of_segments}."

    # An entry keyed ``{metadata_key}_{segment_index}`` is optional and overrides the shared entry for this
    # segment only, its name used as given.
    segment_metadata_key = f"{metadata_key}_{segment_index}"
    has_segment_override = metadata_key is not None and segment_metadata_key in metadata["Ecephys"]["ElectricalSeries"]
    if has_segment_override:
        segment_entry = metadata["Ecephys"]["ElectricalSeries"][segment_metadata_key]
        _warn_on_computed_fields_in_series_entry(
            entry=segment_entry,
            metadata_location=f"metadata['Ecephys']['ElectricalSeries']['{segment_metadata_key}']",
        )
        eseries_kwargs.update(segment_entry)

    # Create ElectricalSeries object and add it to nwbfile
    es = pynwb.ecephys.ElectricalSeries(**eseries_kwargs)
    if parent_container == "acquisition":
        nwbfile.add_acquisition(es)
    elif parent_container == "processing/FilteredEphys":
        ecephys_mod.data_interfaces["Processed"].add_electrical_series(es)
    elif parent_container == "processing/LFP":
        ecephys_mod.data_interfaces["LFP"].add_electrical_series(es)


def _get_default_ecephys_metadata():
    """
    Returns fresh ecephys default metadata dictionary.

    Single source of truth for all ecephys default metadata.
    Structure matches the output of recording interfaces and extractor functions.
    Each call returns a new instance to prevent accidental mutation of global state.
    """
    from neuroconv.tools.nwb_helpers import get_default_nwbfile_metadata

    metadata = get_default_nwbfile_metadata()

    metadata["Ecephys"] = {
        "Device": [{"name": "Device", "description": "Ecephys probe. Automatically generated."}],
        "ElectrodeGroup": [
            {"name": "ElectrodeGroup", "description": "no description", "location": "unknown", "device": "Device"}
        ],
        "ElectricalSeries": {"name": "ElectricalSeries", "description": "Acquisition traces for the ElectricalSeries."},
    }

    return metadata


def _add_devices_to_nwbfile_old_list_format(nwbfile: pynwb.NWBFile, metadata: DeepDict | None = None):
    """
    Private implementation. Add devices from old list-based metadata.

    Reads ``metadata["Ecephys"]["Device"]`` as a list of device dicts
    ``{"name": ..., "description": ...}`` and creates each in the NWBFile.
    Called directly by the dispatcher in :func:`add_recording_metadata_to_nwbfile` so the
    public, deprecated :func:`add_devices_to_nwbfile` wrapper does not fire its warning on
    normal pipeline use.
    """
    if nwbfile is not None:
        assert isinstance(nwbfile, pynwb.NWBFile), "'nwbfile' should be of type pynwb.NWBFile"

    # Get default device metadata from single source of truth
    ecephys_defaults = _get_default_ecephys_metadata()
    defaults = ecephys_defaults["Ecephys"]["Device"][0]

    if metadata is None:
        metadata = dict()
    if "Ecephys" not in metadata:
        metadata["Ecephys"] = dict()
    if "Device" not in metadata["Ecephys"]:
        metadata["Ecephys"]["Device"] = [defaults]
    for device_metadata in metadata["Ecephys"]["Device"]:
        if device_metadata.get("name", defaults["name"]) not in nwbfile.devices:
            device_kwargs = dict(defaults, **device_metadata)
            nwbfile.create_device(**device_kwargs)


def add_devices_to_nwbfile(nwbfile: pynwb.NWBFile, metadata: DeepDict | None = None):
    """
    Add device information to nwbfile object.

    Will always ensure nwbfile has at least one device, but multiple
    devices within the metadata list will also be created.

    .. deprecated::
        ``add_devices_to_nwbfile`` is deprecated and will be removed in v0.12.0.
        Use the dict-based metadata format (``metadata["Devices"]``) with
        :func:`add_recording_to_nwbfile` instead, or call
        :func:`~neuroconv.tools.nwb_helpers._add_device_to_nwbfile` directly for a single device.

    Parameters
    ----------
    nwbfile: NWBFile
        nwb file to which the recording information is to be added
    metadata: DeepDict
        metadata info for constructing the nwb file (optional).
        Should be of the format::

            metadata['Ecephys']['Device'] = [
                {
                    'name': my_name,
                    'description': my_description
                },
                ...
            ]

        Missing keys in an element of metadata['Ecephys']['Device'] will be auto-populated with defaults.
    """
    warnings.warn(
        "add_devices_to_nwbfile is deprecated and will be removed in v0.12.0. "
        "Use _add_device_to_nwbfile with the new dict-based metadata format (metadata['Devices']) instead.",
        FutureWarning,
        stacklevel=2,
    )
    _add_devices_to_nwbfile_old_list_format(nwbfile=nwbfile, metadata=metadata)


def _add_electrode_groups_to_nwbfile_old_list_format(
    recording: BaseRecording, nwbfile: pynwb.NWBFile, metadata: dict | None = None
):
    """
    Add electrode group information to nwbfile object.

    Will always ensure nwbfile has at least one electrode group.
    Will auto-generate a linked device if the specified name does not exist in the nwbfile.

    Parameters
    ----------
    recording: spikeinterface.BaseRecording
    nwbfile: pynwb.NWBFile
        nwb file to which the recording information is to be added
    metadata: dict
        metadata info for constructing the nwb file (optional).
        Should be of the format::

            metadata['Ecephys']['ElectrodeGroup'] = [
                {
                    'name': my_name,
                    'description': my_description,
                    'location': electrode_location,
                    'device': my_device_name
                },
                ...
            ]

        Missing keys in an element of ``metadata['Ecephys']['ElectrodeGroup']`` will be auto-populated with defaults.
        Group names set by RecordingExtractor channel properties will also be included with passed metadata,
        but will only use default description and location.
    """
    assert isinstance(nwbfile, pynwb.NWBFile), "'nwbfile' should be of type pynwb.NWBFile"

    if metadata is None:
        metadata = dict()
    if "Ecephys" not in metadata:
        metadata["Ecephys"] = dict()

    _add_devices_to_nwbfile_old_list_format(nwbfile=nwbfile, metadata=metadata)

    group_names = _get_group_name(recording=recording)

    # Get default electrode group metadata from single source of truth
    ecephys_defaults = _get_default_ecephys_metadata()
    default_electrode_group = ecephys_defaults["Ecephys"]["ElectrodeGroup"][0]

    defaults = [
        dict(
            name=group_name,
            description=default_electrode_group["description"],
            location=default_electrode_group["location"],
            device=[i.name for i in nwbfile.devices.values()][0],
        )
        for group_name in group_names
    ]

    if "ElectrodeGroup" not in metadata["Ecephys"]:
        metadata["Ecephys"]["ElectrodeGroup"] = defaults
    assert all(
        [isinstance(x, dict) for x in metadata["Ecephys"]["ElectrodeGroup"]]
    ), "Expected metadata['Ecephys']['ElectrodeGroup'] to be a list of dictionaries!"

    for group_metadata in metadata["Ecephys"]["ElectrodeGroup"]:
        if group_metadata.get("name", defaults[0]["name"]) not in nwbfile.electrode_groups:
            device_name = group_metadata.get("device", defaults[0]["device"])
            if device_name not in nwbfile.devices:
                new_device_metadata = dict(Ecephys=dict(Device=[dict(name=device_name)]))
                _add_devices_to_nwbfile_old_list_format(nwbfile=nwbfile, metadata=new_device_metadata)
                warnings.warn(
                    f"Device '{device_name}' not detected in "
                    "attempted link to electrode group! Automatically generating."
                )
            electrode_group_kwargs = dict(defaults[0], **group_metadata)
            electrode_group_kwargs.update(device=nwbfile.devices[device_name])
            nwbfile.create_electrode_group(**electrode_group_kwargs)

    # TODO: Check this, probably not necessary
    if not nwbfile.electrode_groups:
        device_name = list(nwbfile.devices.keys())[0]
        device = nwbfile.devices[device_name]
        if len(nwbfile.devices) > 1:
            warnings.warn(
                "More than one device found when adding electrode group "
                f"via channel properties: using device '{device_name}'. To use a "
                "different device, indicate it the metadata argument."
            )
        electrode_group_kwargs = dict(defaults[0])
        electrode_group_kwargs.update(device=device)
        for group_name in np.unique(recording.get_channel_groups()).tolist():
            electrode_group_kwargs.update(name=str(group_name))
            nwbfile.create_electrode_group(**electrode_group_kwargs)


def _get_electrode_name(recording: BaseRecording) -> np.ndarray | None:
    """
    Extract electrode names from a recording when a probe is attached.

    The purpose of this auxiliary method is to unify electrode name extraction from a recording
    across the ecephys pipeline and neuroconv. This achieves consistency and avoids duplication of code.

    For recordings with attached probes (via ProbeInterface), electrode names are derived from
    probe contact identifiers. These represent physical electrodes, allowing multiple channels
    (e.g., AP and LF bands in neuropixel) from the same electrode to be properly grouped.

    When available, we use the electrode_name property. If not available but a probe is attached,
    we extract contact_ids from the probe. Otherwise, we return None to indicate no probe-based
    electrode information is available.

    Parameters
    ----------
    recording : BaseRecording
        The recording object from which to extract electrode names.

    Returns
    -------
    np.ndarray | None
        An array containing electrode names if available from the recording property or probe.
        Returns None if the recording has no electrode_name property and no probe attached.
    """
    # Check if recording has electrode_name property already set
    electrode_names = recording.get_property("electrode_name")
    if electrode_names is not None:
        return electrode_names

    # Try to get electrode names from probe contact_ids
    if recording.has_probe():
        # get_probegroup() works for both single and multiple probes
        probegroup = recording.get_probegroup()

        # Collect contact_ids from all probes
        all_contact_ids = []
        for probe in probegroup.probes:
            contact_ids = probe.contact_ids
            # contact_ids is None for microelectrode arrays (Biocam, Maxwell, MEArec) - this is valid in probeinterface
            # These formats have probes for geometry but rely on channel-based identification
            if contact_ids is not None:
                all_contact_ids.extend(contact_ids)

        if len(all_contact_ids) > 0:
            return np.array(all_contact_ids)

    # Return None if no electrode names available
    return None


def _get_channel_name(recording: BaseRecording) -> np.ndarray:
    """
    Extract channel names from a recording.

    The purpose of this auxiliary method is to unify channel name extraction from a recording
    across the ecephys pipeline and neuroconv. This achieves consistency and avoids duplication of code.

    Spike interface sometimes inherits channel names from neo, those are usually human
    readable names in comparison to channel ids that only serve the purpose of unique identification.

    When available, we use the channel names, otherwise we fallback to channel ids as strings.

    Parameters
    ----------
    recording : BaseRecording
        The recording object from which to extract the channel names.

    Returns
    -------
    np.ndarray
        An array containing the channel names. If the `channel_name` property is not
        available, the channel IDs as strings will be returned.
    """
    # Uses either the `channel_name` property or the channel ids as string otherwise
    channel_names = recording.get_property("channel_name")
    if channel_names is None:
        channel_names = recording.get_channel_ids().astype("str", copy=False)

    return channel_names


def _get_group_name(recording: BaseRecording) -> np.ndarray:
    """
    Extract the canonical `group_name` from the recording, which will be written
    in the electrodes table.

    Parameters
    ----------
    recording : BaseRecording
        The recording object from which to extract the group names.

    Returns
    -------
    np.ndarray
        An array containing the group names. If the `group_name` property is not
        available, the channel groups will be returned. If the group names are
        empty, a default value 'ElectrodeGroup' will be used.

    Raises
    ------
    ValueError
        If the number of unique group names doesn't match the number of unique groups,
        or if the mapping between group names and group numbers is inconsistent.
    """
    # Get default electrode group name from single source of truth
    ecephys_defaults = _get_default_ecephys_metadata()
    default_group_name = ecephys_defaults["Ecephys"]["ElectrodeGroup"][0]["name"]
    group_names = recording.get_property("group_name")
    groups = recording.get_channel_groups()

    if group_names is None:
        group_names = groups
    if group_names is None:
        group_names = np.full(recording.get_num_channels(), fill_value=default_group_name)

    # Always ensure group_names are strings
    group_names = group_names.astype("str", copy=False)

    # If for any reason the group names are empty, fill them with the default
    group_names[group_names == ""] = default_group_name

    # Validate group names against groups. The two disagree when the channels were re-grouped after
    # ``group_name`` was set, which is easy to do without noticing: several interfaces set a name of their
    # own at construction, so a later ``set_channel_groups`` leaves a stale one behind. Say so, since the
    # counts on their own do not point at the property to fix.
    remedy = (
        "This happens when the channels are re-grouped after 'group_name' is set. Set 'group_name' to match "
        "the new grouping, or delete the property to name the groups after 'group' instead."
    )
    if groups is not None:
        unique_groups = set(groups)
        unique_names = set(group_names)

        if len(unique_names) != len(unique_groups):
            # The values are numpy scalars, so they are formatted rather than repr'd to keep
            # ``np.str_('A')`` out of a message a user reads.
            listed_names = ", ".join(sorted(f"'{name}'" for name in unique_names))
            raise ValueError(
                f"The recording's 'group_name' property does not match its 'group' property: "
                f"{len(unique_names)} names ({listed_names}) against {len(unique_groups)} groups. {remedy}"
            )

        # Check consistency of group name to group number mapping
        group_to_name_map = {}
        for group, name in zip(groups, group_names):
            if group in group_to_name_map:
                if group_to_name_map[group] != name:
                    raise ValueError(
                        f"The recording's 'group_name' property does not match its 'group' property: group "
                        f"'{group}' is named both '{group_to_name_map[group]}' and '{name}'. {remedy}"
                    )
            else:
                group_to_name_map[group] = name

    return group_names


def _build_channel_id_to_electrodes_table_map(
    recording: BaseRecording, nwbfile: pynwb.NWBFile
) -> dict[str | int, int | None]:
    """
    Build a mapping from recording channel IDs to electrode table row indices.

    The purpose of this function is to work as a single source of truth for matching
    recordings with electrode table rows in NWB.

    The way that this works is that an element is fully identified by three fields:
    - group_name
    - electrode_name (if probe is attached)
    - channel_name

    We do the match in two passes, first for every row we build a virtual global id that has
    this format:
    {group_name}_{electrode_name}_{channel_name}

    Where the electrode_name is "" if no probe is attached.

    Then, to see to which row a channel belongs to, we build the same virtual id
    and we do a lookup in the table.

    **Matching Logic**:
    - If recording has probe → match by (group_name, electrode_name, channel_name)
    - If recording has no probe → match by (group_name, "", channel_name)

    Parameters
    ----------
    recording : BaseRecording
        The recording object whose channels need to be mapped.
    nwbfile : pynwb.NWBFile
        The NWBFile containing the electrode table.

    Returns
    -------
    dict[str | int, int | None]
        Dictionary mapping channel ID to electrode table row index.
        Value is None if the channel is not found in the table.
        Keys are channel IDs from recording.get_channel_ids().
    """
    num_channels = recording.get_num_channels()
    channel_ids = recording.get_channel_ids()

    # Initialize mapping with None (channel not in table)
    channel_to_electrode_row = defaultdict(lambda: None)

    # If no electrode table, all channels are unmapped
    if nwbfile.electrodes is None or len(nwbfile.electrodes) == 0:
        return {channel_id: None for channel_id in channel_ids}

    # Determine which columns exist in the table
    has_electrode_column = "electrode_name" in nwbfile.electrodes.colnames
    has_channel_column = "channel_name" in nwbfile.electrodes.colnames

    # Build lookup table from existing rows
    # Note: We check if columns exist before trying to access them
    table_lookup = {}
    for row_index in range(len(nwbfile.electrodes)):
        group = nwbfile.electrodes["group_name"][row_index]
        electrode = nwbfile.electrodes["electrode_name"][row_index] if has_electrode_column else ""
        channel = nwbfile.electrodes["channel_name"][row_index] if has_channel_column else ""
        virtual_id = f"{group}_{electrode}_{channel}"
        table_lookup[virtual_id] = row_index

    # When there is no probe id information, the field is populated with empty strings
    group_names = _get_group_name(recording=recording)
    electrode_names = _get_electrode_name(recording=recording)
    channel_names = _get_channel_name(recording=recording)

    # Use empty strings for electrode names when no probe is attached
    if electrode_names is None:
        electrode_names = [""] * num_channels

    for channel_id, group, electrode, channel in zip(channel_ids, group_names, electrode_names, channel_names):
        virtual_id = f"{group}_{electrode}_{channel}"
        channel_to_electrode_row[channel_id] = table_lookup.get(virtual_id, None)

    return dict(channel_to_electrode_row)


def _annotation_values_are_equal(written_value: Any, supplied_value: Any) -> bool:
    """Compare a value already in a table cell with a supplied one, treating two missing (NaN) values as equal."""
    written_value = np.asarray(written_value)
    supplied_value = np.asarray(supplied_value)
    both_numeric = written_value.dtype.kind in "iufc" and supplied_value.dtype.kind in "iufc"
    return bool(np.array_equal(written_value, supplied_value, equal_nan=both_numeric))


def _get_null_value_for_property(property: str, sample_data: Any, null_values_for_properties: dict[str, Any]) -> Any:
    """
    Retrieve the null value for a given property based on its data type or a provided mapping.

    Also performs type checking to ensure the default value matches the type of the existing data.

    Parameters
    ----------
    sample_data : Any
        The sample data for which the default value is being determined. This can be of any data type.
    null_values_for_properties : dict of str to Any, optional
        A dictionary mapping properties to their respective default values. If a property is not found in this
        dictionary, a sensible default value based on the type of `sample_data` will be used.

    Returns
    -------
    Any
        The default value for the specified property. The type of the default value will match the type of `sample_data`
        or the type specified in `null_values_for_properties`.

    Raises
    ------
    ValueError
        If a sensible default value cannot be determined for the given property and data type, or if the type of the
        provided default value does not match the type of the existing data.

    """

    type_to_default_value = {list: [], str: "", float: np.nan, complex: np.nan}

    # Check for numpy scalar types
    sample_data = sample_data.item() if isinstance(sample_data, np.generic) else sample_data

    default_value = null_values_for_properties.get(property, None)

    if default_value is None:
        # Rows of a multi-dimensional column such as `waveform_mean` need a null of their own
        # shape; a scalar cannot sit next to rows of shape (num_samples, num_channels).
        if isinstance(sample_data, np.ndarray) and np.issubdtype(sample_data.dtype, np.floating):
            return np.full(shape=sample_data.shape, fill_value=np.nan, dtype=sample_data.dtype)
        sample_data_type = type(sample_data)
        default_value = type_to_default_value.get(sample_data_type, None)
        if default_value is None:
            error_msg = (
                f"Could not find a sensible default value for property '{property}' of type {sample_data_type} \n"
                "This can be fixed by  by modifying the recording property or setting a sensible default value "
                "using the `add_electrodes` function argument `null_values_for_properties` as in: \n"
                "null_values_for_properties = {{property}': default_value}"
            )
            raise ValueError(error_msg)
        if type(default_value) != sample_data_type:
            error_msg = (
                f"Default value for property '{property}' in null_values_for_properties dict has a "
                f"different type {type(default_value)} than the currently existing data type {sample_data_type}. \n"
                "Modify the recording property or the default value to match"
            )
            raise ValueError(error_msg)

    return default_value


def _get_null_value_for_column(column, property: str, null_values_for_properties: dict[str, Any]) -> Any:
    """
    Retrieve the null value for a row appended to an already existing column of a `DynamicTable`.

    Parameters
    ----------
    column : VectorData or VectorIndex
        The existing column that the null value has to fit into.
    property : str
        The name of the column, used to look up a user provided null value and to report errors.
    null_values_for_properties : dict of str to Any
        A dictionary mapping properties to their respective default values.

    Returns
    -------
    Any
        The null value to pass for this column when adding a row.
    """

    # A ragged column takes an empty row whatever its element type is. This includes a
    # `DynamicTableRegion` such as `electrodes`, where reading a sample value to inspect its type
    # would also dereference the rows it points at in the target table.
    if isinstance(column, VectorIndex):
        return null_values_for_properties.get(property, [])

    return _get_null_value_for_property(
        property=property,
        sample_data=column[:][0],
        null_values_for_properties=null_values_for_properties,
    )


def _add_electrodes_to_nwbfile(
    recording: BaseRecording,
    nwbfile: pynwb.NWBFile,
    metadata: dict | None = None,
    exclude: tuple = (),
    *,
    null_values_for_properties: dict | None = None,
):
    """
    Build an electrode_table from the recording information and it to the nwbfile object.

    Parameters
    ----------
    recording: spikeinterface.BaseRecording
    nwbfile: NWBFile
        nwb file to which the recording information is to be added
    metadata: dict
        metadata info for constructing the nwb file (optional).
        Should be of the format::

            metadata['Ecephys']['Electrodes'] = [
                {
                    'name': my_name,
                    'description': my_description
                },
                ...
            ]

        Note that data intended to be added to the electrodes table of the NWBFile should be set as channel
        properties in the RecordingExtractor object.
        Missing keys in an element of metadata['Ecephys']['ElectrodeGroup'] will be auto-populated with defaults
        whenever possible.
        If 'my_name' is set to one of the required fields for nwbfile
        electrodes (id, x, y, z, imp, location, filtering, group_name),
        then the metadata will override their default values.
        Setting 'my_name' to metadata field 'group' is not supported as the linking to
        nwbfile.electrode_groups is handled automatically; please specify the string 'group_name' in this case.
        If no group information is passed via metadata, automatic linking to existing electrode groups,
        possibly including the default, will occur.
    exclude: tuple
        An iterable containing the string names of channel properties in the RecordingExtractor
        object to ignore when writing to the NWBFile.
    null_values_for_properties : dict of str to Any, optional
        A dictionary mapping properties to their respective default values. If a property is not found in this
        dictionary, a sensible default value based on the type of `sample_data` will be used.
    """
    assert isinstance(
        nwbfile, pynwb.NWBFile
    ), f"'nwbfile' should be of type pynwb.NWBFile but is of type {type(nwbfile)}"

    null_values_for_properties = dict() if null_values_for_properties is None else null_values_for_properties

    # Test that metadata has the expected structure
    electrodes_metadata = list()
    if metadata is not None:
        electrodes_metadata = metadata.get("Ecephys", dict()).get("Electrodes", list())

    required_keys = {"name", "description"}
    assert all(
        [isinstance(property, dict) and set(property.keys()) == required_keys for property in electrodes_metadata]
    ), (
        "Expected metadata['Ecephys']['Electrodes'] to be a list of dictionaries, "
        "containing the keys 'name' and 'description'"
    )

    assert all(
        [property["name"] != "group" for property in electrodes_metadata]
    ), "The recording property 'group' is not allowed; please use 'group_name' instead!"

    # Transform to a dict that maps property name to its description
    property_descriptions = dict()
    for property in electrodes_metadata:
        property_descriptions[property["name"]] = property["description"]

    # 1. Build columns details from extractor properties: dict(name: dict(description='',data=data, index=False))
    data_to_add = dict()

    recording_properties = recording.get_property_keys()
    spikeinterface_special_cases = [
        "offset_to_uV",  # Written in the ElectricalSeries
        "gain_to_uV",  # Written in the ElectricalSeries
        "gain_to_physical_unit",  # Written in the ElectricalSeries
        "offset_to_physical_unit",  # Written in the ElectricalSeries
        "physical_unit",  # Written in the ElectricalSeries
        "contact_vector",  # Structured array representing the probe
        "channel_name",  # We handle this here with _get_channel_name
        "channel_names",  # Some formats from neo also have this property, skip it
        "group_name",  # We handle this here _get_group_name
        "group",  # We handle this here with _get_group_name
        "contact_ids",  # Handled via _get_electrode_name
    ]

    excluded_properties = list(exclude) + spikeinterface_special_cases
    properties_to_extract = [property for property in recording_properties if property not in excluded_properties]

    for property in properties_to_extract:
        data = np.asarray(recording.get_property(property)).copy()  # Do not modify properties of the recording

        index = isinstance(data[0], (list, np.ndarray, tuple))
        if index and isinstance(data[0], np.ndarray):
            index = data[0].ndim

        # Fill with provided custom descriptions
        description = property_descriptions.get(property, "no description")
        data_to_add[property] = dict(description=description, data=data, index=index)

    # Special cases properties
    group_names = _get_group_name(recording=recording)
    electrode_names = _get_electrode_name(recording=recording)
    channel_names = _get_channel_name(recording=recording)

    # Always write channel_name column
    data_to_add["channel_name"] = dict(description="unique channel reference", data=channel_names, index=False)

    # Write electrode_name column when probe is attached
    if electrode_names is not None:
        data_to_add["electrode_name"] = dict(
            description="unique electrode reference from probe contact identifiers", data=electrode_names, index=False
        )

    data_to_add["group_name"] = dict(description="group_name", data=group_names, index=False)

    # Location in spikeinterface is equivalent to rel_x, rel_y, rel_z in the nwb standard
    # The "location" property is removed in SpikeInterface v0.105.0. Use the get_channel_locations
    # function instead
    locations_data = None
    if recording.has_probe():
        locations_data = recording.get_channel_locations()
    elif "location" in data_to_add:
        # Some Interfaces set the 'location' property instead of the probe to
        # prevent modifying groups (e.g. CellExplorer)
        locations_data = data_to_add["location"]["data"]
        data_to_add.pop("location")
    if locations_data is not None:
        column_number_to_property = {0: "rel_x", 1: "rel_y", 2: "rel_z"}
        for column_number in range(locations_data.shape[1]):
            property = column_number_to_property[column_number]
            data_to_add[property] = dict(description=property, data=locations_data[:, column_number], index=False)

    # In the electrode table location is the brain area of spikeinterface
    if "brain_area" in data_to_add:
        data_to_add["location"] = data_to_add["brain_area"]
        data_to_add["location"].update(description="location")
        data_to_add.pop("brain_area")
    else:
        default_location = _get_default_ecephys_metadata()["Ecephys"]["ElectrodeGroup"][0]["location"]
        data = np.full(recording.get_num_channels(), fill_value=default_location)
        data_to_add["location"] = dict(description="location", data=data, index=False)

    # Match the recording's channels to the rows already in the table, before anything is written
    channel_map = _build_channel_id_to_electrodes_table_map(recording=recording, nwbfile=nwbfile)
    channel_ids = recording.get_channel_ids()
    channel_id_to_index = {channel_id: index for index, channel_id in enumerate(channel_ids)}
    matched_channel_ids = [channel_id for channel_id, row in channel_map.items() if row is not None]

    # A reused row keeps its written values, so a supplied value that differs from the written one raises.
    columns_not_compared = {"group", "group_name", "channel_name", "electrode_name"}
    electrode_table_columns = set(nwbfile.electrodes.colnames) if nwbfile.electrodes is not None else set()
    columns_to_compare = natsorted(electrode_table_columns.intersection(data_to_add) - columns_not_compared)
    for channel_id in matched_channel_ids:
        row = channel_map[channel_id]
        channel_index = channel_id_to_index[channel_id]
        for property in columns_to_compare:
            written_value = np.asarray(nwbfile.electrodes[property][row])
            supplied_value = np.asarray(data_to_add[property]["data"][channel_index])
            both_numeric = written_value.dtype.kind in "iufc" and supplied_value.dtype.kind in "iufc"
            if not np.array_equal(written_value, supplied_value, equal_nan=both_numeric):
                written_value = written_value.tolist()
                supplied_value = supplied_value.tolist()
                raise ValueError(
                    f"Electrode with group_name={str(group_names[channel_index])!r} and "
                    f"channel_name={str(channel_names[channel_index])!r} is already in the electrodes table with "
                    f"{property}={written_value!r}, and this recording supplies {property}={supplied_value!r}. "
                    "When an electrode is already in the table, a write adds no new row for it and leaves the "
                    "values in its existing row unchanged. To resolve this, either:\n"
                    f"- Keep {property}={written_value!r} by removing the {property!r} property from this "
                    "recording before writing it.\n"
                    f"- Write {property}={supplied_value!r} by rebuilding the file, giving the recording that is "
                    f"written first the same {property!r} values."
                )

    # Add missing groups to the nwb file
    groupless_names = [group_name for group_name in group_names if group_name not in nwbfile.electrode_groups]
    if len(groupless_names) > 0:
        electrode_group_list = [dict(name=group_name) for group_name in groupless_names]
        missing_group_metadata = dict(Ecephys=dict(ElectrodeGroup=electrode_group_list))
        # The hand-rolled metadata above is old-format-shaped (a list under ``Ecephys.ElectrodeGroup``),
        # so it routes to the old-format helper directly regardless of the outer call's metadata shape.
        _add_electrode_groups_to_nwbfile_old_list_format(
            recording=recording, nwbfile=nwbfile, metadata=missing_group_metadata
        )

    group_list = [nwbfile.electrode_groups[group_name] for group_name in group_names]
    data_to_add["group"] = dict(description="the ElectrodeGroup object", data=group_list, index=False)

    schema_properties = {"group", "group_name", "location"}
    properties_to_add = set(data_to_add)
    electrode_table_previous_properties = set(nwbfile.electrodes.colnames) if nwbfile.electrodes else set()

    # The schema properties are always added by rows because they are required
    properties_to_add_by_rows = schema_properties.union(electrode_table_previous_properties)
    properties_to_add_by_columns = properties_to_add.difference(properties_to_add_by_rows)

    # We only add new electrodes to the table: the channels that don't have a row mapping (None)
    channel_ids_to_add = [channel_id for channel_id, row in channel_map.items() if row is None]

    # Properties that were added before require null values to add by rows if data is missing
    properties_requiring_null_values = electrode_table_previous_properties.difference(properties_to_add)
    nul_values_for_rows = dict()
    # Only compute null values when new rows will actually be added, to avoid querying for null values for already existing properties
    # See https://github.com/catalystneuro/neuroconv/issues/1629
    if len(channel_ids_to_add) > 0:
        for property in properties_requiring_null_values:
            null_value = _get_null_value_for_column(
                column=nwbfile.electrodes[property],
                property=property,
                null_values_for_properties=null_values_for_properties,
            )
            nul_values_for_rows[property] = null_value

    properties_with_data = properties_to_add_by_rows.intersection(data_to_add)
    for channel_id in channel_ids_to_add:
        channel_index = channel_id_to_index[channel_id]
        electrode_kwargs = nul_values_for_rows
        data_dict = {property: data_to_add[property]["data"][channel_index] for property in properties_with_data}
        electrode_kwargs.update(**data_dict)
        nwbfile.add_electrode(**electrode_kwargs, enforce_unique_id=True)

    # The channel_name/electrode_name column as we use it with group_name as a unique identifier
    # We fill previously inexistent values with the electrode table ids
    electrode_table_size = len(nwbfile.electrodes.id[:])
    num_channels_added = len(channel_ids_to_add)
    previous_table_size = electrode_table_size - num_channels_added

    # Handle channel_name and electrode_name columns (both may be present for probe-based recordings)
    if "channel_name" in properties_to_add_by_columns:
        cols_args = data_to_add["channel_name"]
        data = cols_args["data"]

        previous_ids = nwbfile.electrodes.id[:previous_table_size]
        default_value = np.array(previous_ids).astype("str")

        extended_data = np.hstack([default_value, data])
        cols_args["data"] = extended_data
        nwbfile.add_electrode_column("channel_name", **cols_args)

    if "electrode_name" in properties_to_add_by_columns:
        cols_args = data_to_add["electrode_name"]
        data = cols_args["data"]

        default_value = np.array([""] * previous_table_size)
        extended_data = np.hstack([default_value, data])
        cols_args["data"] = extended_data
        nwbfile.add_electrode_column("electrode_name", **cols_args)

    # Now find indices for this recording in the updated table
    # Rebuild the map after adding electrodes
    channel_map = _build_channel_id_to_electrodes_table_map(recording=recording, nwbfile=nwbfile)

    # Get indices where this recording's data goes (all should be found now)
    channel_ids = recording.get_channel_ids()
    indices_for_new_data = [channel_map[channel_id] for channel_id in channel_ids]
    new_indices_set = set(indices_for_new_data)
    indices_for_null_values = [index for index in range(electrode_table_size) if index not in new_indices_set]
    extending_column = len(indices_for_null_values) > 0

    # Add properties as columns (exclude channel_name and electrode_name as they were handled above).
    # Sorted as iterating the set makes the column order depend on string hashing, which python
    # randomizes per process, so the same recording produced a different column order on every run.
    # See https://github.com/catalystneuro/neuroconv/issues/792
    for property in natsorted(properties_to_add_by_columns - {"channel_name", "electrode_name"}):
        cols_args = data_to_add[property]
        data = cols_args["data"]

        # This is the simple case, early return
        if not extending_column:
            nwbfile.add_electrode_column(property, **cols_args)
            continue

        adding_ragged_array = cols_args["index"]
        if not adding_ragged_array:
            sample_data = data[0]
            dtype = data.dtype
            # Rows of a multi-dimensional property keep their own shape in the extended column.
            extended_data = np.empty(shape=(electrode_table_size, *data.shape[1:]), dtype=dtype)
            extended_data[indices_for_new_data] = data

            null_value = _get_null_value_for_property(
                property=property,
                sample_data=sample_data,
                null_values_for_properties=null_values_for_properties,
            )
            extended_data[indices_for_null_values] = null_value
        else:

            dtype = np.ndarray
            extended_data = np.empty(shape=electrode_table_size, dtype=dtype)
            for index, value in enumerate(data):
                index_in_extended_data = indices_for_new_data[index]
                index_in_extended_data = indices_for_new_data[index]
                extended_data[index_in_extended_data] = value.tolist()

            for index in indices_for_null_values:
                null_value = []
                extended_data[index] = null_value

        cols_args["data"] = extended_data
        nwbfile.add_electrode_column(property, **cols_args)


def add_electrodes_to_nwbfile(
    recording: BaseRecording,
    nwbfile: pynwb.NWBFile,
    metadata: dict | None = None,
    exclude: tuple = (),
    *,
    null_values_for_properties: dict | None = None,
):
    """
    Deprecated. Use ``add_recording_metadata_to_nwbfile`` instead.

    Calling this function on its own does not guarantee that the linked devices and
    electrode groups described in ``metadata`` are written to the NWBFile, which can
    lead to missing or spurious metadata. ``add_recording_metadata_to_nwbfile``
    orchestrates devices, electrode groups, and electrodes together and should be
    used to ensure all recording metadata is properly added.

    This function will be removed in v0.12.0.
    """
    warnings.warn(
        "add_electrodes_to_nwbfile is deprecated and will be removed in v0.12.0. "
        "Use add_recording_metadata_to_nwbfile to ensure all recording metadata "
        "(devices, electrode groups, and electrodes) is properly added.",
        FutureWarning,
        stacklevel=2,
    )
    _add_electrodes_to_nwbfile(
        recording=recording,
        nwbfile=nwbfile,
        metadata=metadata,
        exclude=exclude,
        null_values_for_properties=null_values_for_properties,
    )


def _check_if_recording_traces_fit_into_memory(recording: BaseRecording, segment_index: int = 0) -> None:
    """
    Raises an error if the full traces of a recording extractor are larger than psutil.virtual_memory().available.

    Parameters
    ----------
    recording : spikeinterface.BaseRecording
        A recording extractor object from spikeinterface.
    segment_index : int, optional
        The segment index of the recording extractor object, by default 0

    Raises
    ------
    MemoryError
    """
    element_size_in_bytes = recording.get_dtype().itemsize
    num_channels = recording.get_num_channels()
    num_frames = recording.get_num_samples(segment_index=segment_index)

    traces_size_in_bytes = element_size_in_bytes * num_channels * num_frames
    available_memory_in_bytes = psutil.virtual_memory().available

    if traces_size_in_bytes > available_memory_in_bytes:
        message = (
            f"Memory error, full electrical series is {human_readable_size(traces_size_in_bytes, binary=True)} but only"
            f" {human_readable_size(available_memory_in_bytes, binary=True)} are available. Use iterator_type='V2'"
        )
        raise MemoryError(message)


def _recording_traces_to_hdmf_iterator(
    recording: BaseRecording,
    segment_index: int = None,
    data_representation: Literal["digital_counts", "physical_units"] = "digital_counts",
    iterator_type: str | None = "v2",
    iterator_options: dict = None,
) -> AbstractDataChunkIterator:
    """Function to wrap traces of spikeinterface recording into an AbstractDataChunkIterator.

    Parameters
    ----------
    recording : spikeinterface.BaseRecording
        A recording extractor from spikeinterface
    segment_index : int, optional
        The recording segment to add to the NWBFile.
    data_representation : {"digital_counts", "physical_units"}, defaults to "digital_counts"
        "physical_units" materializes the traces in microvolts (each channel's gain and offset applied);
        "digital_counts" keeps the raw sample values.
    iterator_type: {"v2",  None}, default: 'v2'
        The type of DataChunkIterator to use.
        'v2' is the locally developed SpikeInterfaceRecordingDataChunkIterator, which offers full control over chunking.
        None: write the TimeSeries with no memory chunking.
    iterator_options: dict, optional
        Dictionary of options for the iterator.
        See https://hdmf.readthedocs.io/en/stable/hdmf.data_utils.html#hdmf.data_utils.GenericDataChunkIterator
        for the full list of options.

    Returns
    -------
    traces_as_iterator: AbstractDataChunkIterator
        The traces of the recording extractor wrapped in an iterator object.

    Raises
    ------
    ValueError
        If the iterator_type is not 'v2' or None.
    """

    supported_iterator_types = ["v2", None]
    if iterator_type not in supported_iterator_types:
        message = f"iterator_type '{iterator_type}' is not supported. Must be either 'v2' (recommended) or None."
        raise ValueError(message)

    iterator_options = dict() if iterator_options is None else iterator_options

    # "physical_units" materializes the traces in microvolts (gains and offsets folded in);
    # "digital_counts" keeps the raw sample values.
    return_in_uV = data_representation == "physical_units"

    if iterator_type is None:
        _check_if_recording_traces_fit_into_memory(recording=recording, segment_index=segment_index)
        traces_as_iterator = recording.get_traces(return_in_uV=return_in_uV, segment_index=segment_index)
    elif iterator_type == "v2":
        traces_as_iterator = SpikeInterfaceRecordingDataChunkIterator(
            recording=recording,
            segment_index=segment_index,
            return_in_uV=return_in_uV,
            **iterator_options,
        )
    else:
        raise ValueError("iterator_type must be None or 'v2'.")

    return traces_as_iterator


def _describe_offset_groups(recording: BaseRecording) -> str:
    """
    Render which channel IDs carry each distinct offset, one line per offset.

    Which channels carry the odd offsets is what tells the user which fix applies: offsets spread
    over channels of the same kind are a per-channel scaling artifact of the exporter, while offsets
    that isolate a handful of channels usually mean those channels are not electrode channels at all.
    Both offset errors show this map for that reason.
    """
    channel_offsets = recording.get_channel_offsets()
    channel_ids = recording.get_channel_ids()

    # Group the different offsets per channel IDs
    offset_to_channel_ids = {}
    for offset, channel_id in zip(channel_offsets, channel_ids):
        offset = offset.item() if isinstance(offset, np.generic) else offset
        channel_id = channel_id.item() if isinstance(channel_id, np.generic) else channel_id
        if offset not in offset_to_channel_ids:
            offset_to_channel_ids[offset] = []
        offset_to_channel_ids[offset].append(channel_id)

    return "\n".join(f"  Offset {offset}: Channel IDs {ids}" for offset, ids in offset_to_channel_ids.items())


def _report_variable_offset(recording: BaseRecording) -> None:
    """
    Helper function to report variable offsets per channel IDs.
    Groups the different available offsets per channel IDs and raises a ValueError.
    """
    # Create a user-friendly message
    message_lines = ["Recording extractors with heterogeneous offsets are not supported."]
    message_lines.append("Multiple offsets were found per channel IDs:")
    message_lines.append(_describe_offset_groups(recording=recording))
    message_lines.append("")
    message_lines.append(
        "A single ElectricalSeries can store only one scalar offset. If these channels are all the same "
        "kind of signal and the offsets come from per-channel scaling, pass "
        "data_representation='physical_units' to add_recording_to_nwbfile to write them as one series "
        "(this folds each channel's offset into the data and writes float physical values). If the "
        "channels carrying the odd offsets are not electrode channels, drop them with "
        "recording.remove_channels(remove_channel_ids=[...]) and write them as TimeSeries instead. "
        "See https://neuroconv.readthedocs.io/en/main/how_to/handle_heterogeneous_offsets.html"
    )
    message = "\n".join(message_lines)

    raise ValueError(message)


def _get_default_time_series_metadata() -> dict:
    """
    Returns the default values for required TimeSeries fields.

    These are fallback values used when metadata doesn't specify required fields.

    Returns
    -------
    dict
        Dictionary with default values for required TimeSeries fields only.
    """
    return {
        "name": "TimeSeries",
        "description": "no description",
        "unit": "n.a.",
    }


def add_recording_as_time_series_to_nwbfile(
    recording: BaseRecording,
    nwbfile: pynwb.NWBFile,
    metadata: dict | None = None,
    *,
    iterator_type: str | None = "v2",
    iterator_options: dict | None = None,
    always_write_timestamps: bool = False,
    metadata_key: str | None = None,
    parent_container: Literal["acquisition", "stimulus"] = "acquisition",
):
    """
    Adds traces from recording object as TimeSeries to an NWBFile object.

    Parameters
    ----------
    recording : BaseRecording
        A recording extractor from spikeinterface
    nwbfile : NWBFile
        nwb file to which the recording information is to be added
    metadata : dict, optional
        metadata info for constructing the nwb file.
        Should be of the format::

            metadata['TimeSeries'] = {
                'my_time_series': {
                    "name": "TimeSeriesMyName",
                    'description': 'my_description',
                    'unit': 'my_unit',
                    "offset": offset_to_unit_value,
                    "conversion": gain_to_unit_value,
                    'comments': 'comments',
                    ...
                }
            }
        Where ``metadata_key`` (here ``'my_time_series'``) addresses the entry, and the entry's
        ``name`` names the written TimeSeries. The two are independent.
    metadata_key: str, optional
        The entry in ``metadata["TimeSeries"]`` to write. Required whenever the metadata carries a
        ``"TimeSeries"`` block, and the key must be present in it: an unresolvable key raises rather
        than silently writing defaults over the caller's edits. Pass no metadata at all to write the
        recording from its own properties with default naming.
        On a recording with several segments the entry applies to all of them, and an optional entry keyed
        ``{metadata_key}_{segment_index}`` overrides it field by field for that segment only, its ``name``
        used as given.
    iterator_type: {"v2",  None}, default: 'v2'
        The type of DataChunkIterator to use.
        'v2' is the locally developed SpikeInterfaceRecordingDataChunkIterator, which offers full control over chunking.
        None: write the TimeSeries with no memory chunking.
    iterator_options: dict, optional
        Dictionary of options for the iterator.
        See https://hdmf.readthedocs.io/en/stable/hdmf.data_utils.html#hdmf.data_utils.GenericDataChunkIterator
        for the full list of options.
    always_write_timestamps : bool, default: False
        Set to True to always write timestamps.
        By default (False), the function checks if the timestamps are uniformly sampled, and if so, stores the data
        using a regular sampling rate instead of explicit timestamps. If set to True, timestamps will be written
        explicitly, regardless of whether the sampling rate is uniform.
    parent_container : {"acquisition", "stimulus"}, default: "acquisition"
        The NWB container to add the TimeSeries to. Use "stimulus" for data that was
        applied to the system (e.g., electrical stimulation current).
    """

    # Each segment's set time vector where it has one, otherwise its start at the sampling frequency
    segment_timestamps, segment_starting_times = [], []
    for segment_index in range(recording.get_num_segments()):
        if recording.has_time_vector(segment_index=segment_index):
            segment_timestamps.append(recording.get_times(segment_index=segment_index))
            segment_starting_times.append(None)
        else:
            segment_timestamps.append(None)
            segment_starting_times.append(recording.get_start_time(segment_index=segment_index))

    _add_recording_as_time_series_to_nwbfile(
        recording=recording,
        nwbfile=nwbfile,
        metadata=metadata,
        segment_timestamps=segment_timestamps,
        segment_starting_times=segment_starting_times,
        iterator_type=iterator_type,
        iterator_options=iterator_options,
        always_write_timestamps=always_write_timestamps,
        metadata_key=metadata_key,
        parent_container=parent_container,
    )


def _add_recording_as_time_series_to_nwbfile(
    *,
    recording: BaseRecording,
    nwbfile: pynwb.NWBFile,
    metadata: dict | None,
    segment_timestamps: list[np.ndarray | None],
    segment_starting_times: list[float | None],
    iterator_type: str | None,
    iterator_options: dict | None,
    always_write_timestamps: bool,
    metadata_key: str | None,
    parent_container: Literal["acquisition", "stimulus"],
):
    """``add_recording_as_time_series_to_nwbfile`` with each segment's times given instead of read from the recording.

    For an interface, which holds the aligned times itself. A segment's times are its entry in
    ``segment_timestamps``, one time per sample, or, where that entry is None, its entry in
    ``segment_starting_times`` at the recording's sampling frequency.
    """
    # ``metadata_key`` addresses an entry, so it is only meaningful when there is a block to address.
    # Checked with ``in`` rather than ``[]`` because ``metadata`` is routinely a ``DeepDict``, whose
    # ``__getitem__`` would auto-create the block and make this guard pass on a dict that never had one.
    if metadata is not None and "TimeSeries" in metadata:
        if metadata_key is None:
            raise ValueError(
                "Metadata with a 'TimeSeries' block was passed but no `metadata_key` was provided. "
                "`metadata_key` selects which `metadata['TimeSeries']` entry to write, so it is required "
                "whenever that block is present. To write the recording with default metadata, pass no "
                "metadata at all."
            )
    if metadata_key is not None:
        _validate_metadata_key(metadata or {}, metadata_path=("TimeSeries",), metadata_key=metadata_key)

    num_segments = recording.get_num_segments()
    for segment_index in range(num_segments):
        _add_time_series_segment_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            segment_index=segment_index,
            iterator_type=iterator_type,
            iterator_options=iterator_options,
            always_write_timestamps=always_write_timestamps,
            metadata_key=metadata_key,
            parent_container=parent_container,
            timestamps=segment_timestamps[segment_index],
            starting_time=segment_starting_times[segment_index],
        )


def _add_time_series_segment_to_nwbfile(
    recording: BaseRecording,
    nwbfile: pynwb.NWBFile,
    metadata: dict | None = None,
    segment_index: int = 0,
    iterator_type: str | None = "v2",
    iterator_options: dict | None = None,
    always_write_timestamps: bool = False,
    metadata_key: str | None = None,
    parent_container: Literal["acquisition", "stimulus"] = "acquisition",
    *,
    timestamps: np.ndarray | None,
    starting_time: float | None,
):
    """
    Internal function to add a single recording segment as a TimeSeries to an NWBFile.

    See `add_recording_as_time_series_to_nwbfile` for public API details.
    All backward compatibility handling and metadata filtering should be done
    in the public function before calling this. The segment's times are ``timestamps``, one per sample, or, when
    they are None, ``starting_time`` at the recording's sampling frequency.
    """

    metadata = DeepDict() if metadata is None else metadata

    # Build TimeSeries kwargs from recording properties
    tseries_kwargs = {}

    # Get user-provided metadata. ``metadata_key`` is None only when no ``TimeSeries`` block was
    # passed (the public function raises otherwise), so there is nothing to look up.
    user_metadata = {} if metadata_key is None else metadata.get("TimeSeries", {}).get(metadata_key, {})

    # Extract unit, conversion, offset from recording properties if not in metadata
    if "unit" not in user_metadata:
        units = recording.get_property("physical_unit")
        gain_to_unit = recording.get_property("gain_to_physical_unit")
        offset_to_unit = recording.get_property("offset_to_physical_unit")

        channels_have_same_unit = len(set(units)) == 1 if units is not None else False
        channels_have_same_gain = len(set(gain_to_unit)) == 1 if gain_to_unit is not None else False
        channels_have_same_offest = len(set(offset_to_unit)) == 1 if offset_to_unit is not None else False

        save_scaling_info = channels_have_same_unit and channels_have_same_gain and channels_have_same_offest

        remedies = (
            "To fix this issue, either: "
            "1) Set the unit in the metadata['TimeSeries'][metadata_key]['unit'] field, or "
            "2) Set the `physical_unit`, `gain_to_physical_unit`, and `offset_to_physical_unit` properties "
            "on the recording object with consistent units across all channels, or "
            "3) Group the channels by unit and write each group as its own TimeSeries, selecting each "
            "group with recording.select_channels(channel_ids=[...]). "
            "See https://neuroconv.readthedocs.io/en/main/how_to/handle_heterogeneous_offsets.html"
        )

        # A ``TimeSeries`` states one unit for all of its channels, so channels that state different
        # units cannot be written as one. Falling back to 'n.a.' here would not be a lossy write but a
        # false one: it would assert that a percentage and a heart rate share a unit, and nothing
        # downstream could detect it. Missing scaling information is the opposite case and stays a
        # warning below, since 'n.a.' is then a true statement that the source named no unit.
        if units is not None and len(set(units)) > 1:
            units_to_channel_ids = defaultdict(list)
            for channel_id, unit in zip(recording.get_channel_ids(), units):
                units_to_channel_ids[unit].append(str(channel_id))
            unit_map = "\n".join(
                f"  Unit {unit!r}: {channel_ids}" for unit, channel_ids in units_to_channel_ids.items()
            )
            raise ValueError(
                "The channels of this recording state different units, which a single NWB TimeSeries "
                f"cannot represent.\nMultiple units were found per channel IDs:\n{unit_map}\n{remedies}"
            )

        if save_scaling_info:
            tseries_kwargs.update(unit=units[0], conversion=gain_to_unit[0], offset=offset_to_unit[0])
        else:
            warning_msg = (
                "The recording extractor is lacking scaling factors. "
                "The time series will be saved with unit 'n.a.' and the conversion factors will not be set, "
                f"so the physical values will not be recoverable from the file. {remedies} "
                f"Channel units: {units if units is not None else 'None'}, "
                f"gain available: {gain_to_unit is not None}, "
                f"offset available: {offset_to_unit is not None}"
            )
            warnings.warn(warning_msg, UserWarning, stacklevel=2)
            tseries_kwargs.update(unit="n.a.")

    # Add data iterator
    data_iterator = _recording_traces_to_hdmf_iterator(
        recording=recording,
        segment_index=segment_index,
        iterator_type=iterator_type,
        iterator_options=iterator_options,
    )
    tseries_kwargs["data"] = data_iterator

    # Add timestamps or rate
    if always_write_timestamps:
        if timestamps is None:
            number_of_samples = recording.get_num_samples(segment_index=segment_index)
            timestamps = starting_time + np.arange(number_of_samples) / recording.get_sampling_frequency()
        tseries_kwargs["timestamps"] = timestamps
    else:
        # By default we write the rate if the timestamps are regular
        if timestamps is not None:
            rate = calculate_regular_series_rate(series=timestamps)  # Returns None if it is not regular
            recording_t_start = timestamps[0]
        else:
            rate = recording.get_sampling_frequency()
            recording_t_start = starting_time

        if rate:
            starting_time = float(recording_t_start)
            tseries_kwargs["starting_time"] = starting_time
            tseries_kwargs["rate"] = rate
        else:
            tseries_kwargs["timestamps"] = timestamps

    # Update with user-provided metadata. An entry that sets the data or the timing still overrides them, with a
    # deprecation warning, until v0.13.0.
    _warn_on_computed_fields_in_series_entry(
        entry=user_metadata, metadata_location=f"metadata['TimeSeries']['{metadata_key}']"
    )
    tseries_kwargs.update(user_metadata)

    # Fill in required fields with defaults if missing, before the segment suffix so a default name gets it too
    required_fields = ["name", "description", "unit"]
    default_metadata = _get_default_time_series_metadata()
    for field in required_fields:
        if field not in tseries_kwargs:
            tseries_kwargs[field] = default_metadata[field]

    # Handle multi-segment naming
    if recording.get_num_segments() > 1 and "name" in tseries_kwargs:
        tseries_kwargs["name"] += f"Segment{segment_index}"

    # An entry keyed ``{metadata_key}_{segment_index}`` is optional and overrides the shared entry for this
    # segment only, its name used as given.
    segment_metadata_key = f"{metadata_key}_{segment_index}"
    has_segment_override = metadata_key is not None and segment_metadata_key in metadata.get("TimeSeries", {})
    if has_segment_override:
        segment_entry = metadata["TimeSeries"][segment_metadata_key]
        _warn_on_computed_fields_in_series_entry(
            entry=segment_entry, metadata_location=f"metadata['TimeSeries']['{segment_metadata_key}']"
        )
        tseries_kwargs.update(segment_entry)

    # Create TimeSeries object and add it to nwbfile
    time_series = pynwb.base.TimeSeries(**tseries_kwargs)

    if parent_container == "acquisition":
        nwbfile.add_acquisition(time_series)
    elif parent_container == "stimulus":
        nwbfile.add_stimulus(time_series)


def _get_default_spatial_series_metadata():
    """
    Returns fresh spatial series default metadata dictionary.

    Single source of truth for all spatial series default metadata.
    Structure matches the output of behavioral interfaces.
    Each call returns a new instance to prevent accidental mutation of global state.
    """
    from neuroconv.tools.nwb_helpers import get_default_nwbfile_metadata

    metadata = get_default_nwbfile_metadata()

    metadata["SpatialSeries"] = {
        "name": "SpatialSeries",
        "description": "Spatial or directional data",
        "unit": "n.a.",
    }

    return metadata


def add_recording_as_spatial_series_to_nwbfile(
    recording: BaseRecording,
    nwbfile: pynwb.NWBFile,
    metadata: dict | None = None,
    metadata_key: str | None = None,
    write_as: Literal["acquisition", "processing"] | None = None,
    iterator_type: str = "v2",
    iterator_options: dict | None = None,
    always_write_timestamps: bool = False,
    *,
    parent_container: Literal["acquisition", "processing"] = "acquisition",
):
    """
    Adds traces from recording object as SpatialSeries to an NWBFile object.

    This function is designed for behavioral tracking data where the recording represents spatial
    or directional information (e.g., position, head direction, gaze tracking).

    Parameters
    ----------
    recording : BaseRecording
        A recording extractor from spikeinterface containing behavioral tracking data.
    nwbfile : NWBFile
        NWB file to which the spatial series information is to be added.
    metadata : dict, optional
        Metadata info for constructing the NWB file.
        Should be of the format::

            metadata['SpatialSeries'] = {
                'metadata_key': {
                    'name': 'my_spatial_series',
                    'description': 'my_description',
                    'reference_frame': 'origin at top-left corner of arena...',
                    'unit': 'meters'
                }
            }

        Where the metadata_key is used to look up metadata in the metadata dictionary.
    metadata_key : str, optional
        The entry in SpatialSeries metadata to use.
        On a recording with several segments the entry applies to all of them, and an optional entry keyed
        ``{metadata_key}_{segment_index}`` overrides it field by field for that segment only, its ``name``
        used as given. Defaults to ``"SpatialSeries"``.
    parent_container : {'acquisition', 'processing'}, default: 'acquisition'
        Where to save the spatial series data:
        - 'acquisition': Save in nwbfile.acquisition
        - 'processing': Save in a processing module under 'behavior'
    iterator_type : {"v2", None}, default: 'v2'
        The type of DataChunkIterator to use.
        'v2' is the locally developed SpikeInterfaceRecordingDataChunkIterator.
        None: write the SpatialSeries with no memory chunking.
    iterator_options : dict, optional
        Dictionary of options for the iterator.
    always_write_timestamps : bool, default: False
        Set to True to always write timestamps explicitly.
        By default (False), the function checks if timestamps are uniformly sampled,
        and if so, stores data using a regular sampling rate.
    write_as : {'acquisition', 'processing'}, optional
        Deprecated. Use ``parent_container`` instead. Will be removed in v0.12.0.


    """
    if write_as is not None:
        warnings.warn(
            "The 'write_as' parameter of add_recording_as_spatial_series_to_nwbfile is deprecated and will be "
            "removed in v0.12.0. Use 'parent_container' instead.",
            FutureWarning,
            stacklevel=2,
        )
        parent_container = write_as

    # Validate parent_container parameter
    if parent_container not in ["acquisition", "processing"]:
        raise ValueError(f"parent_container must be 'acquisition' or 'processing', got '{parent_container}'")

    metadata_key = metadata_key or "SpatialSeries"

    # Handle multiple segments
    number_of_segments = recording.get_num_segments()
    for segment_index in range(number_of_segments):
        _add_spatial_series_segment_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            metadata_key=metadata_key,
            segment_index=segment_index,
            parent_container=parent_container,
            iterator_type=iterator_type,
            iterator_options=iterator_options,
            always_write_timestamps=always_write_timestamps,
        )


def _add_spatial_series_segment_to_nwbfile(
    recording: BaseRecording,
    nwbfile: pynwb.NWBFile,
    segment_index: int,
    metadata: dict | None = None,
    metadata_key: str | None = None,
    parent_container: Literal["acquisition", "processing"] = "acquisition",
    iterator_type: str | None = "v2",
    iterator_options: dict | None = None,
    always_write_timestamps: bool = False,
):
    """
    See add_recording_as_spatial_series_to_nwbfile for details.
    """
    # Validate recording dimensions for SpatialSeries
    num_channels = recording.get_num_channels()
    if num_channels > 3:
        channel_names = _get_channel_name(recording)
        raise ValueError(
            f"SpatialSeries only supports 1D, 2D, or 3D data (up to 3 channels). "
            f"This recording has {num_channels} channels: {channel_names}. "
            f"Use recording.select_channels(channel_ids) to select only the spatial data channels, "
            f"or verify you loaded the correct stream if working with multi-stream data."
        )

    metadata = metadata if metadata is not None else {}

    # Get user-provided metadata
    user_metadata = metadata.get("SpatialSeries", {}).get(metadata_key, {})

    # Build series_kwargs from recording properties
    series_kwargs = {}

    # Add data iterator
    data_iterator = _recording_traces_to_hdmf_iterator(
        recording=recording,
        segment_index=segment_index,
        iterator_type=iterator_type,
        iterator_options=iterator_options,
    )
    series_kwargs["data"] = data_iterator

    # Handle timestamps or rate
    if always_write_timestamps:
        timestamps = recording.get_times(segment_index=segment_index)
        series_kwargs["timestamps"] = timestamps
    else:
        # Check if timestamps are regular
        recording_has_timestamps = recording.has_time_vector(segment_index=segment_index)
        if recording_has_timestamps:
            timestamps = recording.get_times(segment_index=segment_index)
            rate = calculate_regular_series_rate(series=timestamps)
            recording_t_start = timestamps[0]
        else:
            rate = recording.get_sampling_frequency()
            recording_t_start = recording.get_start_time(segment_index=segment_index)

        if rate:
            starting_time = float(recording_t_start)
            series_kwargs["starting_time"] = starting_time
            series_kwargs["rate"] = rate
        else:
            series_kwargs["timestamps"] = timestamps

    # Update with user-provided metadata. An entry that sets the data or the timing still overrides them, with a
    # deprecation warning, until v0.13.0.
    _warn_on_computed_fields_in_series_entry(
        entry=user_metadata, metadata_location=f"metadata['SpatialSeries']['{metadata_key}']"
    )
    series_kwargs.update(user_metadata)

    # Fill in missing required fields with defaults, before the segment suffix so a default name gets it too
    # Note: 'description' has default='no description' and 'unit' has default='meters' in the schema
    if "name" not in series_kwargs:
        default_metadata = _get_default_spatial_series_metadata()
        series_kwargs["name"] = default_metadata["SpatialSeries"]["name"]

    # Handle multi-segment naming
    if recording.get_num_segments() > 1 and "name" in series_kwargs:
        series_kwargs["name"] += f"Segment{segment_index}"

    # An entry keyed ``{metadata_key}_{segment_index}`` is optional and overrides the shared entry for this
    # segment only, its name used as given.
    segment_metadata_key = f"{metadata_key}_{segment_index}"
    if segment_metadata_key in metadata.get("SpatialSeries", {}):
        segment_entry = metadata["SpatialSeries"][segment_metadata_key]
        _warn_on_computed_fields_in_series_entry(
            entry=segment_entry, metadata_location=f"metadata['SpatialSeries']['{segment_metadata_key}']"
        )
        series_kwargs.update(segment_entry)

    # Create the SpatialSeries instance
    spatial_series = pynwb.behavior.SpatialSeries(**series_kwargs)

    # Add to nwbfile
    if parent_container == "acquisition":
        nwbfile.add_acquisition(spatial_series)
    elif parent_container == "processing":
        # Create or get behavior processing module
        behavior_module = get_module(
            nwbfile=nwbfile,
            name="behavior",
            description="Processed behavioral data",
        )
        behavior_module.add(spatial_series)


def add_recording_metadata_to_nwbfile(
    recording: BaseRecording,
    nwbfile: pynwb.NWBFile,
    metadata: dict | None = None,
    *,
    null_values_for_properties: dict | None = None,
):
    """
    Add device, electrode_groups, and electrodes info to the nwbfile.

    Parameters
    ----------
    recording : SpikeInterfaceRecording
    nwbfile : NWBFile
        NWB file to which the recording information is to be added
    metadata : dict, optional
        metadata info for constructing the nwb file.
        Should be of the format::

            metadata['Ecephys']['Electrodes'] = [
                {
                    'name': my_name,
                    'description': my_description
                },
                ...
            ]

        Note that data intended to be added to the electrodes table of the ``NWBFile`` should be set as channel
        properties in the ``RecordingExtractor`` object.
        Missing keys in an element of ``metadata['Ecephys']['ElectrodeGroup']`` will be auto-populated with defaults
        whenever possible.
        If ``'my_name'`` is set to one of the required fields for nwbfile
        electrodes (id, x, y, z, imp, location, filtering, group_name),
        then the metadata will override their default values.
        Setting ``'my_name'`` to metadata field ``'group'`` is not supported as the linking to
        ``nwbfile.electrode_groups`` is handled automatically; please specify the string ``'group_name'`` in this case.
        If no group information is passed via metadata, automatic linking to existing electrode groups,
        possibly including the default, will occur.
    null_values_for_properties : dict of str to Any, optional
        A dictionary mapping properties to their respective default values. If a property is not found in this
        dictionary, a sensible default value based on the type of `sample_data` will be used.
    """
    # Old-shaped metadata is converted here as well, since this is public and reachable without going
    # through ``add_recording_to_nwbfile``. Nothing about the electrode groups needs the series names, so
    # no keys are passed.
    ecephys_metadata = (metadata or {}).get("Ecephys", {})
    if isinstance(ecephys_metadata, dict) and _ecephys_block_is_old(ecephys_metadata):
        metadata = _translate_old_metadata(metadata)

    # Decide on the block this function actually writes, the electrode groups, rather than on the
    # dictionary's overall shape: in a converter another interface's dict-based ``Devices`` (a NIDQ
    # board's, a camera's) can sit beside this recording's list-based ``Ecephys``, and routing on that
    # would send list-based groups down the dict path, where they resolve to nothing and the pipeline
    # writes a placeholder device instead of the one the metadata names.
    ecephys_metadata = (metadata or {}).get("Ecephys", {})
    electrical_series_metadata = ecephys_metadata.get("ElectricalSeries", {})
    ecephys_is_dict_based = isinstance(ecephys_metadata.get("ElectrodeGroups"), dict) or (
        isinstance(electrical_series_metadata, dict)
        and any(isinstance(entry, dict) for entry in electrical_series_metadata.values())
    )
    if metadata is not None and ecephys_is_dict_based:
        # Devices are created lazily inside _add_electrode_groups_to_nwbfile when a group
        # references them via device_metadata_key, mirroring the roiextractors imaging-plane pattern.
        _add_electrode_groups_to_nwbfile(recording=recording, nwbfile=nwbfile, metadata=metadata)
    else:
        # The old-format helper handles devices internally (creating defaults as needed)
        # via _add_devices_to_nwbfile_old_list_format, so no explicit device-creation call here.
        _add_electrode_groups_to_nwbfile_old_list_format(recording=recording, nwbfile=nwbfile, metadata=metadata)
    _add_electrodes_to_nwbfile(
        recording=recording, nwbfile=nwbfile, metadata=metadata, null_values_for_properties=null_values_for_properties
    )


def write_recording_to_nwbfile(
    recording: BaseRecording,
    nwbfile_path: FilePath,
    nwbfile: pynwb.NWBFile | None = None,
    metadata: dict | None = None,
    overwrite: bool = False,
    verbose: bool = False,
    parent_container: Literal["acquisition", "processing/LFP", "processing/FilteredEphys"] = "acquisition",
    write_as: Literal["raw", "processed", "lfp"] | None = None,
    es_key: str | None = None,
    *,
    iterator_type: str | None = "v2",
    iterator_options: dict | None = None,
    backend: Literal["hdf5", "zarr"] | None = None,
    backend_configuration: HDF5BackendConfiguration | ZarrBackendConfiguration | None = None,
    append_on_disk_nwbfile: bool = False,
    null_values_for_properties: dict | None = None,
) -> pynwb.NWBFile | None:
    """
    Primary method for writing a RecordingExtractor object to an NWBFile.

    Parameters
    ----------
    recording : spikeinterface.BaseRecording
    nwbfile_path : FilePath
        Path for where to write or load (if overwrite=False) the NWBFile.
    nwbfile : NWBFile, optional
        If passed, this function will fill the relevant fields within the NWBFile object.
        E.g., calling::

            write_recording(recording=my_recording_extractor, nwbfile=my_nwbfile)

        will result in the appropriate changes to the my_nwbfile object.
    metadata : dict
        Metadata dictionary for constructing the NWB file. Required when nwbfile is not provided.
        Must include at minimum the required NWBFile fields (session_description, identifier, session_start_time).
        Should be of the format::

            metadata['Ecephys'] = {
                'Device': [
                    {
                        'name': my_name,
                        'description': my_description
                    },
                    ...
                ]
                'ElectrodeGroup': [
                    {
                        'name': my_name,
                        'description': my_description,
                        'location': electrode_location,
                        'device': my_device_name
                    },
                    ...
                ]
                'Electrodes': [
                    {
                        'name': my_name,
                        'description': my_description
                    },
                    ...
                ]
                'ElectricalSeries' = {
                    'name': my_name,
                    'description': my_description
                }
        Note that data intended to be added to the electrodes table of the NWBFile should be set as channel
        properties in the RecordingExtractor object.
    overwrite : bool, default: False
        Whether to overwrite the NWBFile if one exists at the nwbfile_path.
    verbose : bool, default: False
        If 'nwbfile_path' is specified, informs user after a successful write operation.
    parent_container: {'acquisition', 'processing/LFP', 'processing/FilteredEphys'}, default: 'acquisition'
        Which NWB container to write the traces to.
        - 'acquisition' writes raw acquired data to ``nwbfile.acquisition``
        - 'processing/LFP' writes an ``LFP`` container in the ecephys processing module
        - 'processing/FilteredEphys' writes a ``FilteredEphys`` container in the ecephys processing module
    write_as: {'raw', 'processed', 'lfp'}, optional
        Deprecated. Use ``parent_container`` instead ('raw' -> 'acquisition', 'lfp' -> 'processing/LFP',
        'processed' -> 'processing/FilteredEphys'). Will be removed in v0.12.0.
    es_key: str, optional
        Key in metadata dictionary containing metadata info for the specific electrical series
    iterator_type: {"v2",  None}
        The type of DataChunkIterator to use.
        'v2' is the locally developed SpikeInterfaceRecordingDataChunkIterator, which offers full control over chunking.
        None: write the TimeSeries with no memory chunking.
    iterator_options: dict, optional
        Dictionary of options for the RecordingExtractorDataChunkIterator (iterator_type='v2').
        Valid options are:

        * buffer_gb : float, default: 1.0
            In units of GB. Recommended to be as much free RAM as available. Automatically calculates suitable
            buffer shape.
        * buffer_shape : tuple, optional
            Manual specification of buffer shape to return on each iteration.
            Must be a multiple of chunk_shape along each axis.
            Cannot be set if `buffer_gb` is specified.
        * chunk_mb : float. default: 1.0
            Should be below 1 MB. Automatically calculates suitable chunk shape.
        * chunk_shape : tuple, optional
            Manual specification of the internal chunk shape for the HDF5 dataset.
            Cannot be set if `chunk_mb` is also specified.
        * display_progress : bool, default: False
            Display a progress bar with iteration rate and estimated completion time.
        * progress_bar_options : dict, optional
            Dictionary of keyword arguments to be passed directly to tqdm.
            See https://github.com/tqdm/tqdm#parameters for options.
    backend : {"hdf5", "zarr"}, optional
        The type of backend to use when writing the file.
        If a `backend_configuration` is not specified, the default type will be "hdf5".
        If a `backend_configuration` is specified, then the type will be auto-detected.
    backend_configuration : HDF5BackendConfiguration or ZarrBackendConfiguration, optional
        The configuration model to use when configuring the datasets for this backend.
        To customize, call the `.get_default_backend_configuration(...)` method, modify the returned
        BackendConfiguration object, and pass that instead.
        Otherwise, all datasets will use default configuration settings.
    append_on_disk_nwbfile : bool, default: False
        Whether to append to an existing NWBFile on disk. If True, the `nwbfile` parameter must be None.
        This is useful for appending data to an existing file without overwriting it.
    null_values_for_properties : dict of str to Any, optional
        A dictionary mapping properties to their respective default values. If a property is not found in this
        dictionary, a sensible default value based on the type of `sample_data` will be used.

    Returns
    -------
    NWBFile or None
        The NWBFile object when writing a new file.
        Returns None when appending to an existing file on disk (append_on_disk_nwbfile=True).
    """

    appending_to_in_memory_nwbfile = nwbfile is not None
    file_initially_exists = nwbfile_path.exists()
    allowed_to_modify_existing = overwrite or append_on_disk_nwbfile

    if file_initially_exists and not allowed_to_modify_existing:
        raise ValueError(
            f"The file at '{nwbfile_path}' already exists. Set overwrite=True to overwrite the existing file "
            "or append_on_disk_nwbfile=True to append to the existing file."
        )

    if append_on_disk_nwbfile and appending_to_in_memory_nwbfile:
        raise ValueError(
            "Cannot append to an existing file while also providing an in-memory NWBFile. "
            "Either set overwrite=True to replace the existing file, or remove the nwbfile parameter to append to the existing file on disk."
        )

    # An append is bound to the backend of the file on disk; a new file gets its backend from the caller
    if append_on_disk_nwbfile:
        backend = _fetch_backend_from_nwbfile_on_disk(
            nwbfile_path=nwbfile_path, backend=backend, backend_configuration=backend_configuration
        )

    # Determine if we're writing a new file or appending
    writing_new_file = not append_on_disk_nwbfile

    if writing_new_file:
        # Writing mode: create or use provided nwbfile and write
        if nwbfile is None:
            # Create new nwbfile from metadata
            if metadata is None:
                raise ValueError(
                    "metadata is required when nwbfile is not provided. "
                    "Please provide metadata dictionary with at least the required NWBFile fields."
                )
            nwbfile = make_nwbfile_from_metadata(metadata=metadata)

        if write_as is not None:
            warnings.warn(
                "The 'write_as' parameter of write_recording_to_nwbfile is deprecated and will be removed "
                "in v0.12.0. Use 'parent_container' instead "
                "('raw' -> 'acquisition', 'lfp' -> 'processing/LFP', 'processed' -> 'processing/FilteredEphys').",
                FutureWarning,
                stacklevel=2,
            )
            parent_container = {"raw": "acquisition", "lfp": "processing/LFP", "processed": "processing/FilteredEphys"}[
                write_as
            ]
        add_recording_to_nwbfile(
            recording=recording,
            nwbfile=nwbfile,
            metadata=metadata,
            parent_container=parent_container,
            es_key=es_key,
            iterator_type=iterator_type,
            iterator_options=iterator_options,
            null_values_for_properties=null_values_for_properties,
        )

        configure_and_write_nwbfile(
            nwbfile=nwbfile,
            nwbfile_path=nwbfile_path,
            backend=backend,
            backend_configuration=backend_configuration,
        )

        if verbose:
            print(f"NWB file saved at {nwbfile_path}!")

        return nwbfile

    else:
        # Append mode: read existing file, add data, write back
        IO = BACKEND_NWB_IO[backend]

        with IO(path=str(nwbfile_path), mode="r+", load_namespaces=True) as io:
            nwbfile = io.read()

            if write_as is not None:
                warnings.warn(
                    "The 'write_as' parameter of write_recording_to_nwbfile is deprecated and will be removed "
                    "in v0.12.0. Use 'parent_container' instead "
                    "('raw' -> 'acquisition', 'lfp' -> 'processing/LFP', 'processed' -> 'processing/FilteredEphys').",
                    FutureWarning,
                    stacklevel=2,
                )
                parent_container = {
                    "raw": "acquisition",
                    "lfp": "processing/LFP",
                    "processed": "processing/FilteredEphys",
                }[write_as]
            add_recording_to_nwbfile(
                recording=recording,
                nwbfile=nwbfile,
                metadata=metadata,
                parent_container=parent_container,
                es_key=es_key,
                iterator_type=iterator_type,
                iterator_options=iterator_options,
                null_values_for_properties=null_values_for_properties,
            )

            if backend_configuration is None:
                backend_configuration = get_default_backend_configuration(nwbfile=nwbfile, backend=backend)

            configure_backend(nwbfile=nwbfile, backend_configuration=backend_configuration)

            io.write(nwbfile)

        if verbose:
            print(f"NWB file saved at {nwbfile_path}!")


def _add_units_table_to_nwbfile(
    sorting: BaseSorting,
    nwbfile: pynwb.NWBFile,
    unit_ids: list[str | int] | None = None,
    property_descriptions: dict | None = None,
    skip_properties: list[str] | None = None,
    extra_properties: dict | None = None,
    units_table_name: str = "units",
    unit_table_description: str | None = None,
    write_in_processing_module: bool = False,
    waveform_means: np.ndarray | None = None,
    waveform_sds: np.ndarray | None = None,
    unit_electrode_indices: list[list[int]] | None = None,
    *,
    unit_spike_times: dict,
    metadata: dict | None = None,
    metadata_key: str | None = None,
    waveform_rate: float | None = None,
    waveform_unit: str = "volts",
    waveform_time_before_peak_in_ms: float | None = None,
    resolution: float | None = None,
    null_values_for_properties: dict | None = None,
):
    """
    Add sorting data to a NWBFile object as a Units table.

    This function extracts unit properties from a SortingExtractor object and writes them
    to an NWBFile Units table, either in the primary units interface or the processing
    module (for intermediate/historical data). It handles unit selection, property customization,
    waveform data, and electrode mapping.

    Storage strategy
    ----------------
    Data that is not previously in the table is added as columns. Pre-existing columns
    require rows to be appended. This means that on first write, everything is added as
    columns. When appending to an existing table, rows are added first (for pre-existing
    columns, using null values where data is missing), then new properties are added as
    columns (which may require null values for previously existing rows).

    **First write (new table):**
    All data is added as columns. No row-by-row insertion needed.

    ::

        +-----------+-----------+-----------+
        | col_A     | col_B     | col_C     |
        |  (column) |  (column) |  (column) |
        +===========+===========+===========+
        |     .     |     .     |     .     |
        |     .     |     .     |     .     |
        |     .     |     .     |     .     |
        +-----------+-----------+-----------+

    **Second write (appending to existing table):**
    Pre-existing columns need values for each new row, so rows are appended
    via ``add_unit()``. Null values fill columns where data is missing. Then
    new properties are added as columns, with null values backfilled for
    previously existing rows.

    ::

        Existing table           data_to_add = {col_A, col_B, col_D}
        has: col_A, col_B, col_C     col_C missing, col_D is new

        Step 1: append rows for pre-existing columns
        +-----------+-----------+-----------+
        | col_A     | col_B     | col_C     |
        +===========+===========+===========+
        |  (old)    |  (old)    |  (old)    |   <- existing rows
        |     .     |     .     |     .     |
        +-----------+-----------+-----------+
        |  (new)    |  (new)    |   null    |   <- new rows added
        |     .     |     .     |   null    |      col_C has no data
        +-----------+-----------+-----------+

        Step 2: add new columns
        +-----------+-----------+-----------+-----------+
        | col_A     | col_B     | col_C     | col_D     |
        +===========+===========+===========+===========+
        |  (old)    |  (old)    |  (old)    |   null    |  <- old rows
        |     .     |     .     |     .     |   null    |     col_D backfilled
        +-----------+-----------+-----------+-----------+
        |  (new)    |  (new)    |   null    |  (new)    |  <- new rows
        |     .     |     .     |   null    |     .     |
        +-----------+-----------+-----------+-----------+

    In step 1, col_C is a pre-existing column whose data is not present in the new
    sorting's units, so null values are used (see ``_get_null_value_for_property``
    for how defaults are determined by data type). In step 2, col_D is a new property
    only present in the new units, so previously existing rows are backfilled with
    null values.

    Deduplication is handled by ``(sorting_name, unit_name)``: a unit whose pair already
    exists in the table reuses that row and keeps its existing values. Supplying a value
    that differs from one already written in an existing column raises. When
    ``unit_electrode_indices`` is given and the table has an ``electrodes`` column, a
    unit whose electrode indices differ from those of every matching row is added as a
    new row. A pair matching several rows raises when ``unit_electrode_indices`` is not
    given. A unit of an unnamed sorting that matches a row raises, since without a name
    the same sorting written again and a different sorting with the same unit names
    can't be told apart. A sorting with no name is unnamed (``""``), and the ``sorting_name`` column is
    written only once some unit in the table has a name: a table without it reads as
    unnamed, and naming a sorting later fills the earlier rows with ``""``. See
    ``_add_electrodes_to_nwbfile`` for how the electrode table itself
    handles deduplication via ``(group_name, electrode_name, channel_name)``.

    .. note::

        Avoid using ``units_table.to_dataframe()`` in this function. The DataFrame
        conversion materializes all column data (including ragged arrays like spike_times)
        into memory, which is prohibitively expensive for large tables. Instead, access
        columns directly via ``units_table["column_name"][:]``.

    Parameters
    ----------
    sorting : spikeinterface.BaseSorting
        The SortingExtractor object containing unit data.
    nwbfile : pynwb.NWBFile
        The NWBFile object to write the unit data into.
    unit_ids : list of int or str, optional
        The specific unit IDs to write. If None, all units are written.
    property_descriptions : dict, optional
        Custom descriptions for unit properties. Keys should match property names in `sorting`,
        and values will be used as descriptions in the Units table.
    skip_properties : list of str, optional
        Unit properties to exclude from writing.
    extra_properties : dict, optional
        Additional properties to add to the Units table that are not present in the SortingExtractor.
        Keys are property names and values are lists of property values for each unit
        (must match length of units being written).
    units_table_name : str, default: 'units'
        Name of the Units table. Must be 'units' if `write_in_processing_module` is False.
    unit_table_description : str, optional
        Description for the Units table (e.g., sorting method, curation details).
    write_in_processing_module : bool, default: False
        If True, write to the processing module (intermediate data). If False, write to
        the primary NWBFile.units table.
    waveform_means : np.ndarray, optional
        Waveform mean (template) for each unit. Shape: (num_units, num_samples, num_channels).
    waveform_sds : np.ndarray, optional
        Waveform standard deviation for each unit. Shape: (num_units, num_samples, num_channels).
    unit_electrode_indices : list of lists of int, optional
        A list of lists of integers indicating the indices of the electrodes that each unit is associated with.
        The length of the list must match the number of units in the sorting extractor.
    unit_spike_times : dict
        The spike times of every unit written, keyed by unit id, with the segments joined. The units table writes
        these and does not read spike times from ``sorting``.
    metadata : dict, optional
        Metadata containing the sorting name in ``metadata["Ecephys"]["Sortings"][metadata_key]["sorting_name"]``.
    metadata_key : str, optional
        Key selecting this sorting's entry in ``metadata["Ecephys"]["Sortings"]``.
    waveform_rate : float, optional
        Sampling rate of the waveform data in Hz. Sets Units.waveform_rate attribute.
    waveform_unit : str, default: "volts"
        Unit of measurement for waveform data. Sets Units.waveform_unit attribute.
    waveform_time_before_peak_in_ms : float, optional
        Time from the start of each waveform to the spike peak in milliseconds, which is the alignment
        point used during sorting. Sets Units.waveform_time_before_peak_in_ms attribute.
    resolution : float, optional
        The smallest possible difference between two spike times in seconds.
        Sets Units.resolution attribute.
    null_values_for_properties : dict of str to Any, optional
        A dictionary mapping properties to their respective default values. If a property is not found in this
        dictionary, a sensible default value based on the type of `sample_data` will be used.
    """
    unit_table_description = unit_table_description or "Autogenerated by neuroconv."

    assert isinstance(
        nwbfile, pynwb.NWBFile
    ), f"'nwbfile' should be of type pynwb.NWBFile but is of type {type(nwbfile)}"

    # A sorting holding no unit at all has nothing to put in a units table. A unit that holds no spike in
    # this session is a different thing and is written, since the unit itself is the result being recorded.
    # See https://github.com/catalystneuro/neuroconv/issues/422.
    if sorting.get_num_units() == 0:
        raise ValueError(
            f"{type(sorting).__name__} contains no units, so a units table built from it would have no "
            "rows. This is usually a source file that carries no spike events, or a file whose data is "
            "not where the format expected it. Writing it would produce an NWB file whose only spike "
            "content is an empty units table, indistinguishable from a successful conversion, and NWB "
            "Inspector reports such a table as a best practice violation."
        )

    if unit_electrode_indices is not None:
        electrodes_table = nwbfile.electrodes
        if electrodes_table is None:
            raise ValueError(
                "Electrodes table is required to map units to electrodes. Add an electrode table to the NWBFile first."
            )

    null_values_for_properties = dict() if null_values_for_properties is None else null_values_for_properties

    if not write_in_processing_module and units_table_name != "units":
        raise ValueError("When writing to the nwbfile.units table, the name of the table must be 'units'!")

    # Build Units table constructor kwargs for waveform and spike time metadata
    units_table_kwargs = dict(
        description=unit_table_description,
        waveform_rate=waveform_rate,
        waveform_unit=waveform_unit,
        waveform_time_before_peak_in_ms=waveform_time_before_peak_in_ms,
        resolution=resolution,
    )
    if unit_electrode_indices is not None:
        # `electrodes` is a predefined Units column. Binding its target table here
        # preserves its schema instead of redefining it through `add_column` below.
        units_table_kwargs["target_tables"] = {"electrodes": nwbfile.electrodes}

    if write_in_processing_module:
        ecephys_mod = get_module(
            nwbfile=nwbfile,
            name="ecephys",
            description="Intermediate data from extracellular electrophysiology recordings, e.g., LFP.",
        )
        write_table_first_time = units_table_name not in ecephys_mod.data_interfaces
        if write_table_first_time:
            units_table = pynwb.misc.Units(name=units_table_name, **units_table_kwargs)
            ecephys_mod.add(units_table)

        units_table = ecephys_mod[units_table_name]
    else:
        write_table_first_time = nwbfile.units is None
        if write_table_first_time:
            nwbfile.units = pynwb.misc.Units(name="units", **units_table_kwargs)
        units_table = nwbfile.units

    default_descriptions = dict(
        isi_violation="Quality metric that measures the ISI violation ratio as a proxy for the purity of the unit.",
        firing_rate="Number of spikes per unit of time.",
        template="The extracellular average waveform.",
        max_channel="The recording channel id with the largest amplitude.",
        trough_half_width="Duration at half the amplitude of the trough of the template.",
        peak_half_width="Duration at half the amplitude of the peak of the template.",
        peak_to_trough_duration="Duration between the trough and the next peak of the template.",
        snr="The signal-to-noise ratio of the unit.",
        quality="Quality of the unit as defined by phy (good, mua, noise).",
        spike_amplitude="Average amplitude of peaks detected on the channel.",
        spike_rate="Average rate of peaks detected on the channel.",
        unit_name="Unique reference for each unit.",
        sorting_name=(
            "Name identifying the sorting output that contains this unit: the set of units produced by a "
            "particular spike-sorting run or curation step. All units from that output share this value."
        ),
    )
    if property_descriptions is None:
        property_descriptions = dict()
    if skip_properties is None:
        skip_properties = list()

    property_descriptions = dict(default_descriptions, **property_descriptions)

    data_to_add = defaultdict(dict)
    sorting_properties = sorting.get_property_keys()
    excluded_properties = list(skip_properties) + ["contact_vector"]
    properties_to_extract = [property for property in sorting_properties if property not in excluded_properties]

    if unit_ids is not None:
        # The entries follow the units of the whole sorting, so they are selected before the sorting is
        if unit_electrode_indices is not None:
            unit_electrode_indices = [unit_electrode_indices[index] for index in sorting.ids_to_indices(unit_ids)]
        sorting = sorting.select_units(unit_ids=unit_ids)
    unit_ids = sorting.unit_ids

    # Extract properties
    for property in properties_to_extract:
        data = sorting.get_property(property)

        index = isinstance(data[0], (list, np.ndarray, tuple))
        if index and isinstance(data[0], np.ndarray):
            index = data[0].ndim

        description = property_descriptions.get(property, "No description.")
        data_to_add[property].update(description=description, data=data, index=index)
        if property in ["max_channel", "max_electrode"] and nwbfile.electrodes is not None:
            data_to_add[property].update(table=nwbfile.electrodes)

    # Extra properties
    extra_properties = extra_properties or {}
    for extra_property in extra_properties:
        if extra_property in data_to_add:
            warnings.warn(f"Extra property '{extra_property}' already exists as a property in the sorting extractor.")
            continue
        data = extra_properties[extra_property]
        description = property_descriptions.get(extra_property, "No description.")
        index = isinstance(data[0], (list, np.ndarray, tuple))
        if index and isinstance(data[0], np.ndarray):
            index = data[0].ndim
        data_to_add[extra_property].update(description=description, data=data, index=index)

    # Unit name logic
    if "unit_name" in data_to_add:
        # if 'unit_name' is set as a property, it is used to override default unit_ids (and "id")
        unit_name_array = data_to_add["unit_name"]["data"]
    else:
        unit_name_array = unit_ids.astype("str", copy=False)
        data_to_add["unit_name"].update(description="Unique reference for each unit.", data=unit_name_array)

    num_units = sorting.get_num_units()
    sorting_metadata = (metadata or {}).get("Ecephys", {}).get("Sortings", {}).get(metadata_key, {})
    sorting_name = sorting_metadata.get("sorting_name")
    if sorting_name is None:
        sorting_name = sorting.get_annotation("sorting_name")
    if sorting_name is None:
        sorting_name = ""
    if sorting_name != "" or "sorting_name" in units_table.colnames:
        data_to_add["sorting_name"] = dict(
            description=property_descriptions["sorting_name"],
            data=np.full(num_units, sorting_name),
            index=False,
        )

    # Add spike times to data_to_add alongside waveforms and electrodes.
    # This lets the shared column-adding loop below handle all data uniformly.
    all_spike_times = [unit_spike_times[unit_id] for unit_id in unit_ids]
    data_to_add["spike_times"].update(
        description="the spike times for each unit in seconds",
        data=all_spike_times,
        index=True,
    )

    if waveform_means is not None:
        data_to_add["waveform_mean"].update(
            description="the spike waveform mean for each spike unit",
            data=waveform_means,
            index=False,
        )
        if waveform_sds is not None:
            data_to_add["waveform_sd"].update(
                description="the spike waveform standard deviation for each spike unit",
                data=waveform_sds,
                index=False,
            )

    if unit_electrode_indices is not None:
        data_to_add["electrodes"].update(
            description="the electrodes that each spike unit came from",
            data=unit_electrode_indices,
            index=True,
            table=nwbfile.electrodes,
        )

    # A table constructed with `target_tables` already has the predefined
    # `electrodes` column, whose values must be added one row at a time.
    units_table_previous_columns = set(units_table.colnames)
    if write_table_first_time and not units_table_previous_columns:
        units_table.id.extend(list(range(num_units)))

    # Determine which properties already exist as columns and which are new.
    # Pre-existing columns must be provided per row via add_unit(); new properties are added as columns.
    properties_to_add = set(data_to_add)

    # Determine which units need per-row insertion via add_unit().
    # This is only needed when there are pre-existing columns (since add_unit() must provide
    # values for all existing columns). For new tables there are no pre-existing columns,
    # so all data is added as columns and no per-row insertion is needed.
    unit_identities = [(sorting_name, unit_name) for unit_name in unit_name_array]
    unit_identity_to_rows = defaultdict(list)
    if "unit_name" in units_table_previous_columns:
        existing_unit_names = units_table["unit_name"][:]
        if "sorting_name" in units_table_previous_columns:
            existing_sorting_names = units_table["sorting_name"][:]
        else:
            existing_sorting_names = [""] * len(existing_unit_names)
        for index, identity in enumerate(zip(existing_sorting_names, existing_unit_names)):
            unit_identity_to_rows[identity].append(index)

    rows_to_add = []
    indices_for_new_data = list(range(num_units))
    has_electrodes_column = "electrodes" in units_table_previous_columns and unit_electrode_indices is not None
    # Annotation columns this write supplies that the table already has. Identity and spike data are never compared.
    columns_not_compared = {"sorting_name", "unit_name", "spike_times", "electrodes", "waveform_mean", "waveform_sd"}
    annotation_columns_to_compare = [
        property
        for property in units_table_previous_columns
        if property not in columns_not_compared and "data" in data_to_add.get(property, {})
    ]
    if units_table_previous_columns:
        for index, identity in enumerate(unit_identities):
            matching_rows = unit_identity_to_rows.get(identity, [])
            if has_electrodes_column:
                matching_rows = [
                    row
                    for row in matching_rows
                    if list(units_table["electrodes"].get(row, index=True)) == list(unit_electrode_indices[index])
                ]
            elif unit_electrode_indices is None and len(matching_rows) > 1:
                raise ValueError(
                    f"Multiple rows in units table '{units_table.name}' match "
                    f"sorting_name={sorting_name!r} and unit_name={str(unit_name_array[index])!r}. "
                    "Supply 'unit_electrode_indices' to identify the unit."
                )

            if matching_rows:
                unit_name = str(unit_name_array[index])
                if sorting_name == "":
                    raise ValueError(
                        f"Units of an unnamed sorting match unnamed units already in units table "
                        f"'{units_table.name}', starting with unit_name={unit_name!r}. Without a sorting name the "
                        "writer can't tell the same sorting written again from a different sorting with the same "
                        "unit names. If it is a different sorting, name it with "
                        "metadata['Ecephys']['Sortings'][metadata_key]['sorting_name'] or the 'sorting_name' "
                        "annotation of the extractor. If it is the same sorting, give it the same name on both writes."
                    )
                row = matching_rows[0]
                for property in annotation_columns_to_compare:
                    written_value = units_table[property].get(row, index=True)
                    supplied_value = data_to_add[property]["data"][index]
                    if not _annotation_values_are_equal(written_value, supplied_value):
                        written_value = np.asarray(written_value).tolist()
                        supplied_value = np.asarray(supplied_value).tolist()
                        written_value_is_null = written_value in ("", []) or (
                            isinstance(written_value, float) and np.isnan(written_value)
                        )
                        placeholder_note = (
                            f" {property}={written_value!r} may be the placeholder the table filled in when another "
                            f"sorting added the {property!r} column."
                            if written_value_is_null
                            else ""
                        )
                        sorting_description = f"the sorting with sorting_name={sorting_name!r}" + (
                            f" (metadata key {metadata_key!r})" if metadata_key is not None else ""
                        )
                        raise ValueError(
                            f"Unit with sorting_name={sorting_name!r} and unit_name={unit_name!r} is already in "
                            f"units table '{units_table.name}' with {property}={written_value!r}, and this write "
                            f"supplies {property}={supplied_value!r}. When a unit is already in the table, a write "
                            "adds no new row for it and leaves the values in its existing row unchanged."
                            f"{placeholder_note} To resolve this, either:\n"
                            f"- Keep {property}={written_value!r} by passing skip_properties=[{property!r}].\n"
                            f"- Write {property}={supplied_value!r} by rebuilding the file, giving "
                            f"{sorting_description} its {property!r} values the first time it is written to the table."
                        )
                indices_for_new_data[index] = row
            else:
                indices_for_new_data[index] = len(units_table) + len(rows_to_add)
                rows_to_add.append(index)

    # Add rows for pre-existing columns. Each row needs values for all existing columns;
    # properties not present in the new data get null values.
    properties_requiring_null_values = units_table_previous_columns.difference(properties_to_add)
    null_values_for_row = {}
    # Only compute null values when new rows will actually be added, to avoid querying for null values for already existing properties
    # See https://github.com/catalystneuro/neuroconv/issues/1629
    if len(rows_to_add) > 0:
        for property in properties_requiring_null_values:
            # `electrodes` is one of these: units added without electrode indices to a table that
            # already has the column get an empty region, because passing no value at all makes
            # pynwb write `None` into the DynamicTableRegion and fail when hdmf checks its bounds.
            null_value = _get_null_value_for_column(
                column=units_table[property],
                property=property,
                null_values_for_properties=null_values_for_properties,
            )
            null_values_for_row[property] = null_value

    properties_with_data = {property for property in units_table_previous_columns if "data" in data_to_add[property]}

    for row in rows_to_add:
        unit_kwargs = null_values_for_row
        for property in properties_with_data:
            unit_kwargs[property] = data_to_add[property]["data"][row]

        units_table.add_unit(**unit_kwargs, enforce_unique_id=True)

    # Add properties as columns for any data not yet in the table.
    # For new tables this is everything; for existing tables this is only new properties.
    properties_with_extracted_data = {key for key, value in data_to_add.items() if "data" in value}
    properties_to_add_by_columns = properties_with_extracted_data - units_table_previous_columns

    unit_table_size = len(units_table.id[:])
    previous_table_size = len(units_table.id[:]) - len(unit_name_array)
    if "unit_name" in properties_to_add_by_columns:
        cols_args = data_to_add["unit_name"]
        data = cols_args["data"]

        # Rows that predate the column get "", never a value derived for them such as their id
        default_value = np.full(previous_table_size, "")

        extended_data = np.hstack([default_value, data])
        cols_args["data"] = extended_data
        units_table.add_column("unit_name", **cols_args)

    new_indices_set = set(indices_for_new_data)
    indices_for_null_values = [index for index in range(unit_table_size) if index not in new_indices_set]
    extending_column = len(indices_for_null_values) > 0

    # Add properties as columns.
    # Sorted for the same reason as the electrodes table above, see
    # https://github.com/catalystneuro/neuroconv/issues/792
    for property in natsorted(properties_to_add_by_columns - {"unit_name"}):
        cols_args = data_to_add[property]
        data = cols_args["data"]

        # This is the simple case, early return
        if indices_for_new_data == list(range(unit_table_size)):
            units_table.add_column(property, **cols_args)
            continue

        # Extending the columns is done differently for ragged arrays
        adding_ragged_array = cols_args["index"]
        if not adding_ragged_array:
            sample_data = data[0]
            dtype = data.dtype
            # Rows of a multi-dimensional property keep their own shape in the extended column.
            extended_data = np.empty(shape=(unit_table_size, *data.shape[1:]), dtype=dtype)
            extended_data[indices_for_new_data] = data

            if extending_column:
                null_value = _get_null_value_for_property(
                    property=property,
                    sample_data=sample_data,
                    null_values_for_properties=null_values_for_properties,
                )
                extended_data[indices_for_null_values] = null_value
        else:

            dtype = np.ndarray
            extended_data = np.empty(shape=unit_table_size, dtype=dtype)
            for index, value in enumerate(data):
                index_in_extended_data = indices_for_new_data[index]
                extended_data[index_in_extended_data] = value.tolist()

            for index in indices_for_null_values:
                null_value = []
                extended_data[index] = null_value

        # Add the data
        cols_args["data"] = extended_data
        units_table.add_column(property, **cols_args)


def write_sorting_to_nwbfile(
    sorting: BaseSorting,
    nwbfile_path: FilePath,
    nwbfile: pynwb.NWBFile | None = None,
    metadata: dict | None = None,
    overwrite: bool = False,
    verbose: bool = False,
    unit_ids: list[str | int] | None = None,
    property_descriptions: dict | None = None,
    skip_properties: list[str] | None = None,
    write_as: Literal["units", "processing"] | None = None,
    units_name: str | None = None,
    units_description: str | None = None,
    waveform_means: np.ndarray | None = None,
    waveform_sds: np.ndarray | None = None,
    unit_electrode_indices=None,
    *,
    parent_container: Literal["units", "processing"] | None = None,
    backend: Literal["hdf5", "zarr"] | None = None,
    backend_configuration: HDF5BackendConfiguration | ZarrBackendConfiguration | None = None,
    append_on_disk_nwbfile: bool = False,
    null_values_for_properties: dict | None = None,
    metadata_key: str | None = None,
) -> pynwb.NWBFile | None:
    """
    Primary method for writing a SortingExtractor object to an NWBFile.

    Parameters
    ----------
    sorting : spikeinterface.BaseSorting
    nwbfile_path : FilePath
        Path for where to write or load (if overwrite=False) the NWBFile.
    nwbfile : NWBFile, optional
        If passed, this function will fill the relevant fields within the NWBFile object.
        E.g., calling::

            write_recording(recording=my_recording_extractor, nwbfile=my_nwbfile)

        will result in the appropriate changes to the my_nwbfile object.
    metadata : dict
        Metadata dictionary for constructing the NWB file. Required when nwbfile is not provided.
        Must include at minimum the required NWBFile fields (session_description, identifier, session_start_time).
    overwrite : bool, default: False
        Whether to overwrite the NWBFile if one exists at the nwbfile_path.
        The default is False (append mode).
    verbose : bool, default: False
        If 'nwbfile_path' is specified, informs user after a successful write operation.
    unit_ids : list, optional
        Controls the unit_ids that will be written to the nwb file. If None (default), all
        units are written.
    property_descriptions : dict, optional
        For each key in this dictionary which matches the name of a unit
        property in sorting, adds the value as a description to that
        custom unit column.
    skip_properties : list of str, optional
        Each string in this list that matches a unit property will not be written to the NWBFile.
    parent_container : {'units', 'processing'}, optional
        Deprecated. A sorting whose entry in ``metadata["Ecephys"]["Sortings"]`` gives a ``name`` writes a table of its
        own in processing. Otherwise it writes ``nwbfile.units``, or the shared table its ``units_table_metadata_key``
        names in ``metadata["Ecephys"]["UnitsTables"]``. Will be removed in v0.13.0.
    units_name : str, optional
        Deprecated. Set ``name`` in the sorting's entry in ``metadata["Ecephys"]["Sortings"]`` instead, which writes the
        sorting into a table of its own in processing. Will be removed in v0.13.0.
    units_description : str, optional
        Deprecated. Set ``description`` in the sorting's entry in ``metadata["Ecephys"]["Sortings"]`` for a table of its
        own, or in ``metadata["Ecephys"]["UnitsTables"]`` for ``nwbfile.units`` and for a shared table. Will be removed
        in v0.13.0.
    waveform_means : np.ndarray, optional
        Waveform mean (template) for each unit. Shape: (num_units, num_samples, num_channels).
    waveform_sds : np.ndarray, optional
        Waveform standard deviation for each unit. Shape: (num_units, num_samples, num_channels).
    unit_electrode_indices : list of lists of int, optional
        For each unit, a list of electrode indices corresponding to waveform data.
    backend : {"hdf5", "zarr"}, optional
        The type of backend to use when writing the file.
        If a `backend_configuration` is not specified, the default type will be "hdf5".
        If a `backend_configuration` is specified, then the type will be auto-detected.
    backend_configuration : HDF5BackendConfiguration or ZarrBackendConfiguration, optional
        The configuration model to use when configuring the datasets for this backend.
        To customize, call the `.get_default_backend_configuration(...)` method, modify the returned
        BackendConfiguration object, and pass that instead.
        Otherwise, all datasets will use default configuration settings.
    append_on_disk_nwbfile : bool, default: False
        Whether to append to an existing NWBFile on disk. If True, the `nwbfile` parameter must be None.
        This is useful for appending data to an existing file without overwriting it.
    null_values_for_properties : dict of str to Any, optional
        A dictionary mapping properties to their respective default values. If a property is not found in this
        dictionary, a sensible default value based on the type of `sample_data` will be used.
    metadata_key : str, optional
        Key of this sorting's entry in ``metadata["Ecephys"]["Sortings"]``, which names the units table it writes
        into. See :func:`add_sorting_to_nwbfile`.
    write_as : {'units', 'processing'}, optional
        Deprecated. A sorting whose entry in ``metadata["Ecephys"]["Sortings"]`` gives a ``name`` writes a table of its
        own in processing. Otherwise it writes ``nwbfile.units``, or the shared table its ``units_table_metadata_key``
        names in ``metadata["Ecephys"]["UnitsTables"]``. Will be removed in v0.12.0.

    Returns
    -------
    NWBFile or None
        The NWBFile object when writing a new file.
        Returns None when appending to an existing file on disk (append_on_disk_nwbfile=True).
    """
    if write_as is not None:
        warnings.warn(
            "The 'write_as' parameter of write_sorting_to_nwbfile is deprecated and will be removed "
            "in v0.12.0. A sorting whose entry in metadata['Ecephys']['Sortings'] gives a 'name' writes a table of its "
            "own in processing. Otherwise it writes nwbfile.units, or the shared table its 'units_table_metadata_key' "
            "names in metadata['Ecephys']['UnitsTables'].",
            FutureWarning,
            stacklevel=2,
        )
        parent_container = write_as

    appending_to_in_memory_nwbfile = nwbfile is not None
    file_initially_exists = nwbfile_path.exists()
    allowed_to_modify_existing = overwrite or append_on_disk_nwbfile

    if file_initially_exists and not allowed_to_modify_existing:
        raise ValueError(
            f"The file at '{nwbfile_path}' already exists. Set overwrite=True to overwrite the existing file "
            "or append_on_disk_nwbfile=True to append to the existing file."
        )

    if append_on_disk_nwbfile and appending_to_in_memory_nwbfile:
        raise ValueError(
            "Cannot append to an existing file while also providing an in-memory NWBFile. "
            "Either set overwrite=True to replace the existing file, or remove the nwbfile parameter to append to the existing file on disk."
        )

    # An append is bound to the backend of the file on disk; a new file gets its backend from the caller
    if append_on_disk_nwbfile:
        backend = _fetch_backend_from_nwbfile_on_disk(
            nwbfile_path=nwbfile_path, backend=backend, backend_configuration=backend_configuration
        )

    # Determine if we're writing a new file or appending
    writing_new_file = not append_on_disk_nwbfile

    if writing_new_file:
        # Writing mode: create or use provided nwbfile and write
        if nwbfile is None:
            # Create new nwbfile from metadata
            if metadata is None:
                raise ValueError(
                    "metadata is required when nwbfile is not provided. "
                    "Please provide metadata dictionary with at least the required NWBFile fields."
                )
            nwbfile = make_nwbfile_from_metadata(metadata=metadata)

        add_sorting_to_nwbfile(
            sorting=sorting,
            nwbfile=nwbfile,
            unit_ids=unit_ids,
            property_descriptions=property_descriptions,
            skip_properties=skip_properties,
            parent_container=parent_container,
            units_name=units_name,
            units_description=units_description,
            waveform_means=waveform_means,
            waveform_sds=waveform_sds,
            unit_electrode_indices=unit_electrode_indices,
            null_values_for_properties=null_values_for_properties,
            metadata=metadata,
            metadata_key=metadata_key,
        )

        configure_and_write_nwbfile(
            nwbfile=nwbfile,
            nwbfile_path=nwbfile_path,
            backend=backend,
            backend_configuration=backend_configuration,
        )

        if verbose:
            print(f"NWB file saved at {nwbfile_path}!")

        return nwbfile

    else:
        # Append mode: read existing file, add data, write back
        IO = BACKEND_NWB_IO[backend]

        with IO(path=str(nwbfile_path), mode="r+", load_namespaces=True) as io:
            nwbfile = io.read()

            add_sorting_to_nwbfile(
                sorting=sorting,
                nwbfile=nwbfile,
                unit_ids=unit_ids,
                property_descriptions=property_descriptions,
                skip_properties=skip_properties,
                parent_container=parent_container,
                units_name=units_name,
                units_description=units_description,
                waveform_means=waveform_means,
                waveform_sds=waveform_sds,
                unit_electrode_indices=unit_electrode_indices,
                metadata=metadata,
                metadata_key=metadata_key,
            )

            if backend_configuration is None:
                backend_configuration = get_default_backend_configuration(nwbfile=nwbfile, backend=backend)

            configure_backend(nwbfile=nwbfile, backend_configuration=backend_configuration)

            io.write(nwbfile)

        if verbose:
            print(f"NWB file saved at {nwbfile_path}!")


def _ndx_spikesorting_unavailable_reason(sorting_analyzer: SortingAnalyzer) -> str | None:
    """Why the analyzer cannot be written with ndx-spikesorting, or None when it can."""
    if not is_package_installed("ndx_spikesorting"):
        return "ndx-spikesorting is not installed"
    if get_package_version("ndx-spikesorting") < Version("0.1.2"):
        return "ndx-spikesorting>=0.1.2 is required"
    if sorting_analyzer.get_num_segments() > 1:
        return "ndx-spikesorting only supports single-segment sorting analyzers"
    return None


def _get_electrical_series_in_nwbfile(nwbfile: pynwb.NWBFile) -> list[pynwb.ecephys.ElectricalSeries]:
    """Every ElectricalSeries in the file, in acquisition or in processing."""
    # `all_children` rather than `objects`, which is cached on first read and misses objects added later
    return [obj for obj in nwbfile.all_children() if isinstance(obj, pynwb.ecephys.ElectricalSeries)]


def _get_path_in_nwbfile(neurodata_object, nwbfile: pynwb.NWBFile) -> str:
    """Path of an acquisition or processing object in the file, e.g. 'processing/ecephys/LFP/ElectricalSeriesLFP'."""
    # Walked from the parents rather than read off the dataset's path in the file (as spikeinterface's NWB extractors
    # do), since the file is still in memory and its datasets have no path yet.
    names = []
    while neurodata_object.parent is not nwbfile:
        names.append(neurodata_object.name)
        neurodata_object = neurodata_object.parent
    top_level = "processing" if isinstance(neurodata_object, pynwb.ProcessingModule) else "acquisition"
    return "/".join([top_level, neurodata_object.name, *reversed(names)])


def add_sorting_analyzer_to_nwbfile(
    sorting_analyzer: SortingAnalyzer,
    nwbfile: pynwb.NWBFile | None = None,
    metadata: dict | None = None,
    recording: BaseRecording | None = None,
    unit_ids: list[str] | list[int] | None = None,
    skip_properties: list[str] | None = None,
    property_descriptions: dict | None = None,
    write_as: Literal["units", "processing"] | None = None,
    units_name: str | None = None,
    units_description: str | None = None,
    *,
    parent_container: Literal["units", "processing"] | None = None,
    null_values_for_properties: dict | None = None,
    metadata_key: str | None = None,
    use_ndx_spikesorting: bool | None = None,
    electrical_series_name: str | None = None,
):
    """
    Convenience function to write directly a sorting analyzer object to an nwbfile.

    The function adds the electrodes and the units table, with the spike times, the template mean and std, and
    the quality and template metrics of each unit. With ndx-spikesorting (see ``use_ndx_spikesorting``), every
    computed extension (waveforms, templates, principal components, correlograms, metrics, ...) is also written to
    a ``SpikeSortingContainer`` in ``processing/ecephys``, which ``ndx_spikesorting.read_sorting_analyzer_from_nwb``
    reads back into a ``SortingAnalyzer``.


    Parameters
    ----------
    sorting_analyzer : spikeinterface.SortingAnalyzer
        The sorting analyzer object to be written to the NWBFile.
    nwbfile : NWBFile, optional
        If passed, this function will fill the relevant fields within the NWBFile object.
        E.g., calling::

            write_recording(recording=my_recording_extractor, nwbfile=my_nwbfile)

        will result in the appropriate changes to the my_nwbfile object.
        If neither 'nwbfile_path' nor 'nwbfile' are specified, an NWBFile object will be automatically generated
        and returned by the function.
    metadata : dict, optional
        Metadata dictionary with information used to create the NWBFile when one does not exist or overwrite=True.
        The "Ecephys" section of metadata is also used to create electrodes and electrical series fields.
    recording : BaseRecording, optional
        If the sorting_analyzer is 'recordingless', this argument is required to save electrode info.
    unit_ids : list, optional
        Controls the unit_ids that will be written to the nwb file. If None (default), all
        units are written.
    property_descriptions : dict, optional
        For each key in this dictionary which matches the name of a unit
        property in sorting, adds the value as a description to that
        custom unit column.
    skip_properties : list of str, optional
        Each string in this list that matches a unit property will not be written to the NWBFile.
    parent_container : {'units', 'processing'}, optional
        Deprecated. A sorting whose entry in ``metadata["Ecephys"]["Sortings"]`` gives a ``name`` writes a table of its
        own in processing. Otherwise it writes ``nwbfile.units``, or the shared table its ``units_table_metadata_key``
        names in ``metadata["Ecephys"]["UnitsTables"]``. Will be removed in v0.13.0.
    units_name : str, optional
        Deprecated. Set ``name`` in the sorting's entry in ``metadata["Ecephys"]["Sortings"]`` instead, which writes the
        sorting into a table of its own in processing. Will be removed in v0.13.0.
    units_description : str, optional
        Deprecated. Set ``description`` in the sorting's entry in ``metadata["Ecephys"]["Sortings"]`` for a table of its
        own, or in ``metadata["Ecephys"]["UnitsTables"]`` for ``nwbfile.units`` and for a shared table. Will be removed
        in v0.13.0.
    null_values_for_properties : dict of str to Any, optional
        A dictionary mapping properties to their respective default values. If a property is not found in this
        dictionary, a sensible default value based on the type of `sample_data` will be used.
    metadata_key : str, optional
        Key of this sorting's entry in ``metadata["Ecephys"]["Sortings"]``, which names the units table it writes
        into. See :func:`add_sorting_to_nwbfile`.
    write_as : {'units', 'processing'}, optional
        Deprecated. A sorting whose entry in ``metadata["Ecephys"]["Sortings"]`` gives a ``name`` writes a table of its
        own in processing. Otherwise it writes ``nwbfile.units``, or the shared table its ``units_table_metadata_key``
        names in ``metadata["Ecephys"]["UnitsTables"]``. Will be removed in v0.12.0.
    use_ndx_spikesorting : bool, optional
        Whether to write the analyzer's extensions with ndx-spikesorting. If None (default), ndx-spikesorting is
        used when ndx-spikesorting>=0.1.2 is installed and the analyzer is single-segment, and a warning says why
        when it cannot be. If True, those conditions raise instead. If False, only the units table is written.
    electrical_series_name : str, optional
        Path in the file of the ElectricalSeries the analyzer was computed on, e.g. ``"acquisition/ElectricalSeries"``
        or ``"processing/ecephys/LFP/ElectricalSeriesLFP"`` (a bare name is looked up in acquisition), linked as the
        source recording of the ndx-spikesorting container. Linking is optional: if None (default), nothing is
        linked, and ``ndx_spikesorting.read_sorting_analyzer_from_nwb`` reads the analyzer back without a
        recording.
    """
    _warn_about_units_table_options(
        units_name=units_name,
        units_description=units_description,
        parent_container=parent_container,
        stacklevel=3,
    )
    if write_as is not None:
        warnings.warn(
            "The 'write_as' parameter of add_sorting_analyzer_to_nwbfile is deprecated and will be removed "
            "in v0.12.0. A sorting whose entry in metadata['Ecephys']['Sortings'] gives a 'name' writes a table of its "
            "own in processing. Otherwise it writes nwbfile.units, or the shared table its 'units_table_metadata_key' "
            "names in metadata['Ecephys']['UnitsTables'].",
            FutureWarning,
            stacklevel=2,
        )
        parent_container = write_as

    # TODO: move into add_units
    assert parent_container in [
        None,
        "units",
        "processing",
    ], f"Argument parent_container ({parent_container}) should be one of 'units' or 'processing'!"
    placement, metadata_units_name, metadata_units_description = _get_units_table_placement_name_and_description(
        metadata=metadata, metadata_key=metadata_key, parent_container=parent_container
    )
    units_name = units_name if units_name is not None else metadata_units_name
    units_description = units_description if units_description is not None else metadata_units_description
    if placement == "units":
        assert units_name == "units", "When writing to the nwbfile.units table, the name of the table must be 'units'!"
    write_in_processing_module = placement == "processing"

    ndx_spikesorting_unavailable_reason = _ndx_spikesorting_unavailable_reason(sorting_analyzer=sorting_analyzer)
    if use_ndx_spikesorting is None:
        use_ndx_spikesorting = ndx_spikesorting_unavailable_reason is None
        if not use_ndx_spikesorting and is_package_installed("ndx_spikesorting"):
            warnings.warn(
                f"The sorting analyzer is not written with ndx-spikesorting because "
                f"{ndx_spikesorting_unavailable_reason}. Only its metrics and templates are written, to the units "
                "table.",
                UserWarning,
                stacklevel=2,
            )
    elif use_ndx_spikesorting and ndx_spikesorting_unavailable_reason is not None:
        raise ValueError(
            f"use_ndx_spikesorting=True, but {ndx_spikesorting_unavailable_reason}. Set use_ndx_spikesorting=False "
            "to write the metrics and templates to the units table only."
        )

    # retrieve templates and stds
    template_extension = sorting_analyzer.get_extension("templates")
    if template_extension is None:
        raise ValueError("No templates found in the sorting analyzer.")
    template_means = template_extension.get_templates()
    template_stds = template_extension.get_templates(operator="std")

    # The analyzer knows the rate the templates were sampled at and where the spike peak sits inside each
    # of them. `ms_before` is backfilled from `nbefore` by the templates extension, so it is there even on
    # an analyzer computed before it was a parameter.
    waveform_rate = sorting_analyzer.sampling_frequency
    waveform_time_before_peak_in_ms = template_extension.params["ms_before"]
    # Scaled traces in spikeinterface are microvolts. An analyzer whose recording has no gains keeps the
    # digital counts, which carry no physical unit.
    waveform_unit = "microvolts" if sorting_analyzer.return_in_uV else "a.u."

    sorting = sorting_analyzer.sorting
    if unit_ids is not None:
        unit_indices = sorting.ids_to_indices(unit_ids)
        template_means = template_means[unit_indices]
        template_stds = template_stds[unit_indices]
    else:
        unit_ids = sorting_analyzer.unit_ids

    # metrics properties (quality, template) are added as properties to the sorting copy. With ndx-spikesorting,
    # the metrics it adds to the units table as typed columns (firing_rate, num_spikes) are left to it.
    metrics_written_by_ndx_spikesorting = set()
    if use_ndx_spikesorting:
        from ndx_spikesorting.utils import UNITS_TYPED_COLUMNS

        metrics_written_by_ndx_spikesorting = set(UNITS_TYPED_COLUMNS)
    property_descriptions = dict() if property_descriptions is None else property_descriptions
    extra_properties = dict()
    if sorting_analyzer.has_extension("quality_metrics"):
        qm_ext = sorting_analyzer.get_extension("quality_metrics")
        qm_df = qm_ext.get_data()
        qm_descriptions = qm_ext.get_metric_column_descriptions()

        for prop in qm_df.columns:
            if prop not in sorting.get_property_keys() and prop not in metrics_written_by_ndx_spikesorting:
                extra_properties[prop] = qm_df.loc[unit_ids, prop].values
                property_descriptions.update({prop: qm_descriptions.get(prop, "No description.")})
    if sorting_analyzer.has_extension("template_metrics"):
        tm_ext = sorting_analyzer.get_extension("template_metrics")
        tm_df = tm_ext.get_data()
        tm_descriptions = tm_ext.get_metric_column_descriptions()
        for prop in tm_df.columns:
            if prop not in sorting.get_property_keys() and prop not in metrics_written_by_ndx_spikesorting:
                extra_properties[prop] = tm_df.loc[unit_ids, prop].values
                property_descriptions.update({prop: tm_descriptions.get(prop, "No description.")})

    # if recording is given, it takes precedence over the recording in the sorting analyzer
    if recording is None:
        assert sorting_analyzer.has_recording(), (
            "recording not found. To add the electrode table, the sorting_analyzer "
            "needs to have a recording attached or the 'recording' argument needs to be used."
        )
        recording = sorting_analyzer.recording

    add_recording_metadata_to_nwbfile(
        recording, nwbfile=nwbfile, metadata=deepcopy(metadata), null_values_for_properties=null_values_for_properties
    )
    electrode_group_indices = _get_electrode_group_indices(recording, nwbfile=nwbfile)
    unit_electrode_indices = (
        [electrode_group_indices] * len(sorting.unit_ids) if electrode_group_indices is not None else None
    )

    _add_units_table_to_nwbfile(
        sorting=sorting,
        nwbfile=nwbfile,
        unit_ids=unit_ids,
        property_descriptions=property_descriptions,
        skip_properties=skip_properties,
        extra_properties=extra_properties,
        write_in_processing_module=write_in_processing_module,
        units_table_name=units_name,
        unit_table_description=units_description,
        waveform_means=template_means,
        waveform_sds=template_stds,
        waveform_rate=waveform_rate,
        waveform_unit=waveform_unit,
        waveform_time_before_peak_in_ms=waveform_time_before_peak_in_ms,
        unit_electrode_indices=unit_electrode_indices,
        unit_spike_times=_get_unit_spike_times(sorting=sorting, unit_ids=unit_ids),
        metadata=metadata,
        metadata_key=metadata_key,
        null_values_for_properties=null_values_for_properties,
    )

    if use_ndx_spikesorting:
        from ndx_spikesorting import add_sorting_analyzer_to_nwbfile as add_extensions_to_nwbfile

        channel_id_to_electrode_row = _build_channel_id_to_electrodes_table_map(recording=recording, nwbfile=nwbfile)
        electrode_indices = [channel_id_to_electrode_row.get(channel_id) for channel_id in sorting_analyzer.channel_ids]
        missing_channel_ids = [
            channel_id for channel_id, row in zip(sorting_analyzer.channel_ids, electrode_indices) if row is None
        ]
        if missing_channel_ids:
            raise ValueError(
                f"The sorting analyzer's channels {missing_channel_ids} are not in the electrodes table. The "
                "`recording` must contain all of the sorting analyzer's channels."
            )
        units_table = nwbfile.processing["ecephys"][units_name] if write_in_processing_module else nwbfile.units
        written_analyzer = (
            sorting_analyzer
            if list(unit_ids) == list(sorting_analyzer.unit_ids)
            else sorting_analyzer.select_units(unit_ids)
        )
        add_extensions_to_nwbfile(
            written_analyzer,
            nwbfile,
            electrical_series_name=electrical_series_name,
            units_table=units_table,
            electrode_indices=electrode_indices,
            container_name="spike_sorting" if units_table is nwbfile.units else f"spike_sorting_{units_table.name}",
        )


def write_sorting_analyzer_to_nwbfile(
    sorting_analyzer: SortingAnalyzer,
    nwbfile_path: FilePath,
    nwbfile: pynwb.NWBFile | None = None,
    metadata: dict | None = None,
    overwrite: bool = False,
    recording: BaseRecording | None = None,
    verbose: bool = False,
    unit_ids: list[str] | list[int] | None = None,
    write_electrical_series: bool = False,
    add_electrical_series_kwargs: dict | None = None,
    skip_properties: list[str] | None = None,
    property_descriptions: dict | None = None,
    write_as: Literal["units", "processing"] | None = None,
    units_name: str | None = None,
    units_description: str | None = None,
    *,
    parent_container: Literal["units", "processing"] | None = None,
    backend: Literal["hdf5", "zarr"] | None = None,
    backend_configuration: HDF5BackendConfiguration | ZarrBackendConfiguration | None = None,
    append_on_disk_nwbfile: bool = False,
    null_values_for_properties: dict | None = None,
    metadata_key: str | None = None,
    use_ndx_spikesorting: bool | None = None,
    electrical_series_name: str | None = None,
) -> pynwb.NWBFile | None:
    """
    Convenience function to write directly a sorting analyzer object to an nwbfile.

    The function adds the electrodes and the units table, with the spike times and the template mean and std of
    each unit, and the rest of the analyzer as described in :func:`add_sorting_analyzer_to_nwbfile`.

    Parameters
    ----------
    sorting_analyzer : spikeinterface.SortingAnalyzer
        The sorting analyzer object to be written to the NWBFile.
    nwbfile_path : FilePath
        Path for where to write or load (if overwrite=False) the NWBFile.
    nwbfile : NWBFile, optional
        If passed, this function will fill the relevant fields within the NWBFile object.
        E.g., calling::

            write_recording(recording=my_recording_extractor, nwbfile=my_nwbfile)

        will result in the appropriate changes to the my_nwbfile object.
    metadata : dict
        Metadata dictionary for constructing the NWB file. Required when nwbfile is not provided.
        Must include at minimum the required NWBFile fields (session_description, identifier, session_start_time).
        The "Ecephys" section of metadata is also used to create electrodes and electrical series fields.
    overwrite : bool, default: False
        Whether to overwrite the NWBFile if one exists at the nwbfile_path.
    recording : BaseRecording, optional
        If the sorting_analyzer is 'recordingless', this argument is required to be passed to save electrode info.
    verbose : bool, default: False
        If 'nwbfile_path' is specified, informs user after a successful write operation.
    unit_ids : list, optional
        Controls the unit_ids that will be written to the nwb file. If None (default), all
        units are written.
    write_electrical_series : bool, default: False
        If True, the recording object associated to the analyzer is written as an electrical series.
    add_electrical_series_kwargs: dict, optional
        Keyword arguments to control the `add_electrical_series()` function in case write_electrical_series=True
    property_descriptions: dict, optional
        For each key in this dictionary which matches the name of a unit
        property in sorting, adds the value as a description to that
        custom unit column.
    skip_properties: list of str, optional
        Each string in this list that matches a unit property will not be written to the NWBFile.
    parent_container : {'units', 'processing'}, optional
        Deprecated. A sorting whose entry in ``metadata["Ecephys"]["Sortings"]`` gives a ``name`` writes a table of its
        own in processing. Otherwise it writes ``nwbfile.units``, or the shared table its ``units_table_metadata_key``
        names in ``metadata["Ecephys"]["UnitsTables"]``. Will be removed in v0.13.0.
    units_name : str, optional
        Deprecated. Set ``name`` in the sorting's entry in ``metadata["Ecephys"]["Sortings"]`` instead, which writes the
        sorting into a table of its own in processing. Will be removed in v0.13.0.
    units_description : str, optional
        Deprecated. Set ``description`` in the sorting's entry in ``metadata["Ecephys"]["Sortings"]`` for a table of its
        own, or in ``metadata["Ecephys"]["UnitsTables"]`` for ``nwbfile.units`` and for a shared table. Will be removed
        in v0.13.0.
    backend : {"hdf5", "zarr"}, optional
        The type of backend to use when writing the file.
        If a `backend_configuration` is not specified, the default type will be "hdf5".
        If a `backend_configuration` is specified, then the type will be auto-detected.
    backend_configuration : HDF5BackendConfiguration or ZarrBackendConfiguration, optional
        The configuration model to use when configuring the datasets for this backend.
        To customize, call the `.get_default_backend_configuration(...)` method, modify the returned
        BackendConfiguration object, and pass that instead.
        Otherwise, all datasets will use default configuration settings.
    append_on_disk_nwbfile : bool, default: False
        Whether to append to an existing NWBFile on disk. If True, the `nwbfile` parameter must be None.
        This is useful for appending data to an existing file without overwriting it.
    null_values_for_properties : dict of str to Any, optional
        A dictionary mapping properties to their respective default values. If a property is not found in this
        dictionary, a sensible default value based on the type of `sample_data` will be used.
    metadata_key : str, optional
        Key of this sorting's entry in ``metadata["Ecephys"]["Sortings"]``, which names the units table it writes
        into. See :func:`add_sorting_to_nwbfile`.
    write_as : {'units', 'processing'}, optional
        Deprecated. A sorting whose entry in ``metadata["Ecephys"]["Sortings"]`` gives a ``name`` writes a table of its
        own in processing. Otherwise it writes ``nwbfile.units``, or the shared table its ``units_table_metadata_key``
        names in ``metadata["Ecephys"]["UnitsTables"]``. Will be removed in v0.12.0.
    use_ndx_spikesorting : bool, optional
        Whether to write the analyzer's extensions with ndx-spikesorting. See :func:`add_sorting_analyzer_to_nwbfile`.
    electrical_series_name : str, optional
        Path in the file of the ElectricalSeries the analyzer was computed on (see
        :func:`add_sorting_analyzer_to_nwbfile`), linked as the source recording of the ndx-spikesorting container. If None (default) and ``write_electrical_series=True``, the ElectricalSeries
        written here is linked; otherwise nothing is.

    Returns
    -------
    nwbfile : pynwb.NWBFile or None
        The NWBFile object when writing a new file.
        Returns None when appending to an existing file on disk (append_on_disk_nwbfile=True).
    """
    if write_as is not None:
        warnings.warn(
            "The 'write_as' parameter of write_sorting_analyzer_to_nwbfile is deprecated and will be removed "
            "in v0.12.0. A sorting whose entry in metadata['Ecephys']['Sortings'] gives a 'name' writes a table of its "
            "own in processing. Otherwise it writes nwbfile.units, or the shared table its 'units_table_metadata_key' "
            "names in metadata['Ecephys']['UnitsTables'].",
            FutureWarning,
            stacklevel=2,
        )
        parent_container = write_as

    # Ensure metadata exists
    if metadata is None:
        metadata = dict()

    # if recording is given, it takes precedence over the recording in the sorting analyzer
    if recording is None and sorting_analyzer.has_recording():
        recording = sorting_analyzer.recording
    assert recording is not None, (
        "recording not found. To add the electrode table, the sorting_analyzer "
        "needs to have a recording attached or the 'recording' argument needs to be used."
    )

    # An append is bound to the backend of the file on disk; a new file gets its backend from the caller
    if append_on_disk_nwbfile:
        backend = _fetch_backend_from_nwbfile_on_disk(
            nwbfile_path=nwbfile_path, backend=backend, backend_configuration=backend_configuration
        )

    appending_to_in_memory_nwbfile = nwbfile is not None
    file_initially_exists = nwbfile_path.exists()
    allowed_to_modify_existing = overwrite or append_on_disk_nwbfile

    if file_initially_exists and not allowed_to_modify_existing:
        raise ValueError(
            f"The file at '{nwbfile_path}' already exists. Set overwrite=True to overwrite the existing file "
            "or append_on_disk_nwbfile=True to append to the existing file."
        )

    if append_on_disk_nwbfile and appending_to_in_memory_nwbfile:
        raise ValueError(
            "Cannot append to an existing file while also providing an in-memory NWBFile. "
            "Either set overwrite=True to replace the existing file, or remove the nwbfile parameter to append to the existing file on disk."
        )

    # Determine if we're writing a new file or appending
    writing_new_file = not append_on_disk_nwbfile

    if writing_new_file:
        # Writing mode: create or use provided nwbfile and write
        if nwbfile is None:
            # Create new nwbfile from metadata
            if not metadata:
                raise ValueError(
                    "metadata is required when nwbfile is not provided. "
                    "Please provide metadata dictionary with at least the required NWBFile fields."
                )
            nwbfile = make_nwbfile_from_metadata(metadata=metadata)

        if write_electrical_series:
            add_electrical_series_kwargs = add_electrical_series_kwargs or dict()
            existing_series = _get_electrical_series_in_nwbfile(nwbfile)
            add_recording_to_nwbfile(
                recording=recording,
                nwbfile=nwbfile,
                metadata=metadata,
                null_values_for_properties=null_values_for_properties,
                **add_electrical_series_kwargs,
            )
            if electrical_series_name is None:
                written_series = [
                    series
                    for series in _get_electrical_series_in_nwbfile(nwbfile)
                    if not any(series is existing for existing in existing_series)
                ]
                if len(written_series) == 1:
                    electrical_series_name = _get_path_in_nwbfile(written_series[0], nwbfile)

        add_sorting_analyzer_to_nwbfile(
            sorting_analyzer=sorting_analyzer,
            nwbfile=nwbfile,
            metadata=metadata,
            recording=recording,
            unit_ids=unit_ids,
            skip_properties=skip_properties,
            property_descriptions=property_descriptions,
            parent_container=parent_container,
            units_name=units_name,
            units_description=units_description,
            null_values_for_properties=null_values_for_properties,
            metadata_key=metadata_key,
            use_ndx_spikesorting=use_ndx_spikesorting,
            electrical_series_name=electrical_series_name,
        )

        configure_and_write_nwbfile(
            nwbfile=nwbfile,
            nwbfile_path=nwbfile_path,
            backend=backend,
            backend_configuration=backend_configuration,
        )

        if verbose:
            print(f"NWB file saved at {nwbfile_path}!")

        return nwbfile

    else:
        # Append mode: read existing file, add data, write back
        IO = BACKEND_NWB_IO[backend]

        with IO(path=str(nwbfile_path), mode="r+", load_namespaces=True) as io:
            nwbfile = io.read()

            if write_electrical_series:
                add_electrical_series_kwargs = add_electrical_series_kwargs or dict()
                existing_series = _get_electrical_series_in_nwbfile(nwbfile)
                add_recording_to_nwbfile(
                    recording=recording,
                    nwbfile=nwbfile,
                    metadata=metadata,
                    null_values_for_properties=null_values_for_properties,
                    **add_electrical_series_kwargs,
                )
                if electrical_series_name is None:
                    written_series = [
                        series
                        for series in _get_electrical_series_in_nwbfile(nwbfile)
                        if not any(series is existing for existing in existing_series)
                    ]
                    if len(written_series) == 1:
                        electrical_series_name = _get_path_in_nwbfile(written_series[0], nwbfile)

            add_sorting_analyzer_to_nwbfile(
                sorting_analyzer=sorting_analyzer,
                nwbfile=nwbfile,
                metadata=metadata,
                recording=recording,
                unit_ids=unit_ids,
                skip_properties=skip_properties,
                property_descriptions=property_descriptions,
                parent_container=parent_container,
                units_name=units_name,
                units_description=units_description,
                null_values_for_properties=null_values_for_properties,
                metadata_key=metadata_key,
                use_ndx_spikesorting=use_ndx_spikesorting,
                electrical_series_name=electrical_series_name,
            )

            if backend_configuration is None:
                backend_configuration = get_default_backend_configuration(nwbfile=nwbfile, backend=backend)

            configure_backend(nwbfile=nwbfile, backend_configuration=backend_configuration)

            io.write(nwbfile)

        if verbose:
            print(f"NWB file saved at {nwbfile_path}!")


def _get_electrode_group_indices(recording, nwbfile):
    """ """
    if "group_name" in recording.get_property_keys():
        group_names = np.unique(recording.get_property("group_name"))
    elif "group" in recording.get_property_keys():
        group_names = np.unique(recording.get_property("group"))
    else:
        group_names = None

    if group_names is None:
        electrode_group_indices = None
    else:
        group_names_set = {str(group_name) for group_name in group_names}
        table_group_names = nwbfile.electrodes["group_name"][:]
        electrode_group_indices = np.array(
            [index for index, group_name in enumerate(table_group_names) if str(group_name) in group_names_set]
        )
    return electrode_group_indices


def _stub_recording(recording: BaseRecording, *, stub_samples: int = 100) -> BaseRecording:
    """
    Create a stub recording object for the NWBFile.

    Parameters
    ----------
    recording : BaseRecording
        The recording extractor object.
    stub_samples : int, default: 100
        The length of the stub recording in frames.
    """

    number_of_segments = recording.get_num_segments()
    recording_segments = [recording.select_segments([index]) for index in range(number_of_segments)]

    # We clip the stub_samples if they are more than the number of samples in the segment
    end_frame_list = [min(stub_samples, segment.get_num_samples()) for segment in recording_segments]
    recording_segments_stubbed = [
        segment.frame_slice(start_frame=0, end_frame=end_frame)
        for segment, end_frame in zip(recording_segments, end_frame_list)
    ]
    recording_stubbed = AppendSegmentRecording(recording_list=recording_segments_stubbed)

    # Appending keeps each segment's start but drops its time vector, so a segment that has one gets its cut times back
    for segment_index, segment in enumerate(recording_segments_stubbed):
        if segment.has_time_vector():
            recording_stubbed.set_times(times=segment.get_times(), segment_index=segment_index)

    return recording_stubbed

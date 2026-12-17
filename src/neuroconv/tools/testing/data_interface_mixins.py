import inspect
import json
import tempfile
from abc import abstractmethod
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from jsonschema.validators import Draft7Validator, validate
from numpy.testing import assert_allclose, assert_array_equal
from pynwb import TimeSeries, read_nwb
from pynwb.event import EventsTable
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv import BaseDataInterface, NWBConverter
from neuroconv.datainterfaces.ecephys.baserecordingextractorinterface import (
    BaseRecordingExtractorInterface,
)
from neuroconv.datainterfaces.ecephys.basesortingextractorinterface import (
    BaseSortingExtractorInterface,
)
from neuroconv.datainterfaces.ophys.baseimagingextractorinterface import (
    BaseImagingExtractorInterface,
)
from neuroconv.datainterfaces.ophys.basesegmentationextractorinterface import (
    BaseSegmentationExtractorInterface,
)
from neuroconv.tools.events import _to_events_table_name
from neuroconv.tools.fiber_photometry import get_fiber_photometry_table
from neuroconv.tools.testing._nwbfile_times import (
    _get_nwbfile_durations,
    _get_nwbfile_times,
)
from neuroconv.utils.json_schema import _NWBMetaDataEncoder


def _get_metadata_for_writing(interface) -> dict:
    """Return the interface's metadata in the format NeuroConv itself writes.

    The internal fills use the dict-based format, so the tests that write a file ask for the same thing
    rather than for the old list-based shape ``get_metadata()`` still hands users. Interfaces that never
    exposed the old format take no such argument and are asked plainly.
    """
    import inspect

    signature = inspect.signature(interface.get_metadata)
    if "use_new_metadata_format" in signature.parameters:
        return interface.get_metadata(use_new_metadata_format=True)

    return interface.get_metadata()


# Default of `expected_session_start_time`, so a test class that states nothing differs from one that states None
_UNSTATED = object()


class DataInterfaceTestMixin:
    """
    Generic class for testing DataInterfaces.


    Several of these tests are required to be run in a specific order. In this case,
    there is a `test_conversion_as_lone_interface` that calls the `check` functions in
    the appropriate order, after the `interface` has been created. Normally, you might
    expect the `interface` to be simply created in the `setUp` method, but this class
    allows you to specify multiple interface_kwargs.

    Class Attributes
    ----------------
    data_interface_cls : DataInterface
        class, not instance
    interface_kwargs : dict or list
        When it is a dictionary, take these as arguments to the constructor of the
        interface. When it is a list, each element of the list is a dictionary of
        arguments to the constructor. Each dictionary will be tested one at a time.
    save_directory : Path, optional
        Directory where test files should be saved.
    """

    data_interface_cls: type[BaseDataInterface]
    interface_kwargs: dict
    save_directory: Path = Path(tempfile.mkdtemp())
    conversion_options: dict | None = None
    maxDiff = None

    # Narrowed by mixins whose `check_read_nwb` cannot read every backend
    check_read_nwb_backends: tuple[str, ...] = ("hdf5", "zarr")

    @pytest.fixture
    def setup_interface(self, request):
        """Add this as a fixture when you want freshly created interface in the test."""
        self.test_name: str = ""
        self.interface = self.data_interface_cls(**self.interface_kwargs)

        return self.interface, self.test_name

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_default_conversion_options(cls):
        cls.conversion_options = cls.conversion_options or dict()
        return cls.conversion_options

    def test_source_schema_valid(self):
        schema = self.data_interface_cls.get_source_schema()
        Draft7Validator.check_schema(schema=schema)

    def test_conversion_options_schema_valid(self, setup_interface):
        schema = self.interface.get_conversion_options_schema()
        Draft7Validator.check_schema(schema=schema)

    def test_metadata_schema_valid(self, setup_interface):
        schema = self.interface.get_metadata_schema()
        Draft7Validator.check_schema(schema=schema)

    # Stated by each test class as a literal: the start time its fixture gives, or None when the format stores
    # none and the interface must not invent one.
    expected_session_start_time: datetime | None = _UNSTATED

    def test_metadata(self, setup_interface):
        """Test the dict-based metadata, which is the format every interface will emit.

        See https://github.com/catalystneuro/neuroconv/issues/1557 for discussion on
        what get_metadata() should return (provenance vs convenience).

        Dual-mode interfaces (those that still expose the old list-based format) opt
        into the dict format via ``use_new_metadata_format=True``. Dict-only interfaces
        return it unconditionally from ``get_metadata()``.
        """
        # When the default flips to the dict format this branch goes and the whole thing becomes a bare
        # ``self.interface.get_metadata()``, since that is what the argument would be asking for anyway.
        # The old-format tests keep stating ``use_new_metadata_format=False`` until they are removed.
        if "use_new_metadata_format" in inspect.signature(self.interface.get_metadata).parameters:
            metadata = self.interface.get_metadata(use_new_metadata_format=True)
        else:
            metadata = self.interface.get_metadata()

        metadata_for_validation = deepcopy(metadata)
        if "session_start_time" not in metadata_for_validation["NWBFile"]:
            metadata_for_validation["NWBFile"].update(session_start_time=datetime.now().astimezone())
        self.interface.validate_metadata(metadata=metadata_for_validation)

        assert self.expected_session_start_time is not _UNSTATED, (
            f"{type(self).__name__} must state `expected_session_start_time`: the start time its file gives, "
            "or None when the format stores none."
        )
        assert metadata["NWBFile"].get("session_start_time") == self.expected_session_start_time
        self.check_extracted_metadata(metadata)

    def check_extracted_metadata(self, metadata: dict):
        """Override this method to make assertions about specific extracted metadata values."""
        pass

    def check_session_start_time_in_nwbfile(self, nwbfile_path: str):
        written_session_start_time = read_nwb(nwbfile_path).session_start_time
        # NWB stores a timezone, so a start time that has none is written in the local one
        if self.expected_session_start_time.tzinfo is None:
            written_session_start_time = written_session_start_time.replace(tzinfo=None)
        assert written_session_start_time == self.expected_session_start_time

    def test_no_metadata_mutation(self, setup_interface):
        """Ensure the metadata object is not altered by `add_to_nwbfile` method."""

        nwbfile = mock_NWBFile()

        metadata = self.edit_metadata(_get_metadata_for_writing(self.interface))
        metadata_before_add_method = deepcopy(metadata)

        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata, **self.conversion_options)
        # Compared with `np.testing.assert_equal` rather than `==`: metadata may nest numpy arrays (e.g.
        # DANNCE's calibration matrices), and `dict.__eq__` recurses into `==` on every value, which raises
        # rather than returning a bool for an array with more than one element.
        np.testing.assert_equal(metadata, metadata_before_add_method)

    @pytest.mark.parametrize("backend", ["hdf5", "zarr"])
    def test_all_conversion_checks(self, setup_interface, tmp_path, backend):
        """Write the interface out and validate what lands on disk, once per backend.

        `run_conversion` resolves the default backend configuration internally, so passing one explicitly
        writes the same file; that equivalence is covered once on a mock interface in
        `tests/test_minimal/test_interfaces_run_conversion.py`.
        """
        metadata = self.edit_metadata(_get_metadata_for_writing(self.interface))
        if "session_start_time" not in metadata["NWBFile"]:
            metadata["NWBFile"].update(session_start_time=datetime.now().astimezone())

        nwbfile_path = str(tmp_path / f"{self.__class__.__name__}_{self.test_name}_{backend}.nwb")
        self.nwbfile_path = nwbfile_path
        self.backend = backend

        self.interface.run_conversion(
            nwbfile_path=nwbfile_path,
            overwrite=True,
            metadata=metadata,
            backend=backend,
            **self.conversion_options,
        )

        if self.expected_session_start_time is not _UNSTATED and self.expected_session_start_time is not None:
            self.check_session_start_time_in_nwbfile(nwbfile_path=nwbfile_path)

        if backend in self.check_read_nwb_backends:
            self.check_read_nwb(nwbfile_path=nwbfile_path)

        self.run_custom_checks()

    # Stated by each test class as a literal tuple of the keys its interface adds, in the order it adds them.
    # Keys are public API users type into ``alignment[key]``, so the expected value is never derived from the
    # interface under test, which could not fail.
    expected_temporal_alignment_keys: tuple[str, ...] | None = None

    def test_temporal_alignment_keys(self, setup_interface):
        is_alignment_undeclared = not hasattr(self.interface, "temporal_alignment")
        is_explicitly_unalignable = not is_alignment_undeclared and self.interface.temporal_alignment is None
        if is_alignment_undeclared or is_explicitly_unalignable:
            pytest.skip("The interface does not support temporal alignment.")

        assert self.expected_temporal_alignment_keys is not None, (
            f"{type(self).__name__} must state `expected_temporal_alignment_keys`, the literal tuple of keys that "
            f"{self.data_interface_cls.__name__} adds to `temporal_alignment`."
        )
        assert self.interface.temporal_alignment.keys() == tuple(self.expected_temporal_alignment_keys)

    def test_temporal_alignment_shift_times_reaches_the_nwbfile(self, setup_interface):
        """Every time an interface writes moves when the interface is shifted."""
        is_alignment_undeclared = not hasattr(self.interface, "temporal_alignment")
        is_explicitly_unalignable = not is_alignment_undeclared and self.interface.temporal_alignment is None
        if is_alignment_undeclared or is_explicitly_unalignable:
            pytest.skip("The interface does not support temporal alignment.")

        shift = 1.5

        metadata = _get_metadata_for_writing(self.interface)
        metadata["NWBFile"].setdefault("session_start_time", datetime.now().astimezone())

        original_nwbfile = self.interface.create_nwbfile(metadata=metadata, **self.conversion_options)
        original_times = {key: times.copy() for key, times in _get_nwbfile_times(original_nwbfile).items()}
        assert original_times, "The interface wrote no time-bearing object, so there is nothing to align."

        self.interface.temporal_alignment.shift_times(shift)
        shifted_times = _get_nwbfile_times(self.interface.create_nwbfile(metadata=metadata, **self.conversion_options))

        assert shifted_times.keys() == original_times.keys()
        for identifier, times in original_times.items():
            assert_allclose(
                shifted_times[identifier],
                times + shift,
                rtol=0,
                atol=1e-9,
                err_msg=f"{identifier} was written but did not move with the alignment",
            )

    def test_temporal_alignment_move_earliest_observation_to_reaches_the_nwbfile(self, setup_interface):
        is_alignment_undeclared = not hasattr(self.interface, "temporal_alignment")
        is_explicitly_unalignable = not is_alignment_undeclared and self.interface.temporal_alignment is None
        if is_alignment_undeclared or is_explicitly_unalignable:
            pytest.skip("The interface does not support temporal alignment.")

        starting_time = 10.0
        metadata = _get_metadata_for_writing(self.interface)
        metadata["NWBFile"].setdefault("session_start_time", datetime.now().astimezone())

        original_nwbfile = self.interface.create_nwbfile(metadata=metadata, **self.conversion_options)
        original_times = {key: times.copy() for key, times in _get_nwbfile_times(original_nwbfile).items()}
        assert original_times, "The interface wrote no time-bearing object, so there is nothing to align."
        earliest_time = min(np.min(times) for times in original_times.values() if times.size)

        self.interface.temporal_alignment.move_earliest_observation_to(starting_time)
        placed_times = _get_nwbfile_times(self.interface.create_nwbfile(metadata=metadata, **self.conversion_options))

        assert placed_times.keys() == original_times.keys()
        for identifier, times in original_times.items():
            assert_allclose(
                placed_times[identifier],
                times + (starting_time - earliest_time),
                rtol=0,
                atol=1e-9,
                err_msg=f"{identifier} was written but did not move with the placement",
            )

    def test_temporal_alignment_set_times_reaches_the_nwbfile(self, setup_interface):
        """Every time an interface writes is replaced when the times of each of its objects are replaced."""
        is_alignment_undeclared = not hasattr(self.interface, "temporal_alignment")
        is_explicitly_unalignable = not is_alignment_undeclared and self.interface.temporal_alignment is None
        if is_alignment_undeclared or is_explicitly_unalignable:
            pytest.skip("The interface does not support temporal alignment.")

        shift = 1.5
        # The spacing changes too, so a writer that keeps only the first replaced time cannot pass
        stretch = 2.0

        metadata = _get_metadata_for_writing(self.interface)
        metadata["NWBFile"].setdefault("session_start_time", datetime.now().astimezone())

        # Each build starts from a fresh interface because aligning changes its state
        original_nwbfile = self.interface.create_nwbfile(metadata=metadata, **self.conversion_options)
        original_times = _get_nwbfile_times(original_nwbfile)
        assert original_times, "The interface wrote no time-bearing object, so there is nothing to align."

        replaced_interface = self.data_interface_cls(**self.interface_kwargs)
        for key in replaced_interface.temporal_alignment.keys():
            time_bearing_object = replaced_interface.temporal_alignment[key]
            time_bearing_object.set_times(time_bearing_object.get_times() * stretch + shift)
        replaced_times = _get_nwbfile_times(
            replaced_interface.create_nwbfile(metadata=metadata, **self.conversion_options)
        )

        assert replaced_times.keys() == original_times.keys()
        for identifier, times in original_times.items():
            assert_allclose(
                replaced_times[identifier],
                times * stretch + shift,
                rtol=0,
                atol=1e-9,
                err_msg=f"{identifier} was written but did not move with the alignment",
            )

    def test_temporal_alignment_remap_times_reaches_the_nwbfile(self, setup_interface):
        """Every time and every duration an interface writes follows a remap of the interface."""
        is_alignment_undeclared = not hasattr(self.interface, "temporal_alignment")
        is_explicitly_unalignable = not is_alignment_undeclared and self.interface.temporal_alignment is None
        if is_alignment_undeclared or is_explicitly_unalignable:
            pytest.skip("The interface does not support temporal alignment.")

        shift = 1.5
        stretch = 2.0

        metadata = _get_metadata_for_writing(self.interface)
        metadata["NWBFile"].setdefault("session_start_time", datetime.now().astimezone())

        # Each build starts from a fresh interface because aligning changes its state
        original_nwbfile = self.interface.create_nwbfile(metadata=metadata, **self.conversion_options)
        original_times = _get_nwbfile_times(original_nwbfile)
        original_durations = _get_nwbfile_durations(original_nwbfile)
        assert original_times, "The interface wrote no time-bearing object, so there is nothing to align."
        # Without this an interface that drops its durations would pass the duration checks below on `{} == {}`.
        # The converse catches durations written from outside the alignment, which a remap would not reach.
        alignment = self.interface.temporal_alignment
        if any(alignment[key].has_durations for key in alignment.keys()):
            assert original_durations, "A time-bearing object has durations, but the interface wrote none."
        else:
            assert not original_durations, "The interface wrote durations, but no time-bearing object has any."

        # Two pulses beyond every written time and every interval end make the map the line
        # `times * stretch + shift`, which every time lands on and which stretches every duration by `stretch`
        all_times = np.concatenate([times.ravel() for times in original_times.values()])
        all_durations = np.concatenate([[0.0], *(durations.ravel() for durations in original_durations.values())])
        local_sync_times = np.array([np.nanmin(all_times) - 1.0, np.nanmax(all_times) + np.nanmax(all_durations) + 1.0])
        reference_sync_times = local_sync_times * stretch + shift
        remapped_interface = self.data_interface_cls(**self.interface_kwargs)
        remapped_interface.temporal_alignment.remap_times(
            local_sync_times=local_sync_times, reference_sync_times=reference_sync_times
        )
        remapped_nwbfile = remapped_interface.create_nwbfile(metadata=metadata, **self.conversion_options)
        remapped_times = _get_nwbfile_times(remapped_nwbfile)
        remapped_durations = _get_nwbfile_durations(remapped_nwbfile)

        assert remapped_times.keys() == original_times.keys()
        for identifier, times in original_times.items():
            assert_allclose(
                remapped_times[identifier],
                times * stretch + shift,
                rtol=0,
                atol=1e-9,
                err_msg=f"{identifier} was written but did not move with the alignment",
            )
        assert remapped_durations.keys() == original_durations.keys()
        for identifier, durations in original_durations.items():
            assert_allclose(
                remapped_durations[identifier],
                durations * stretch,
                rtol=0,
                atol=1e-9,
                err_msg=f"{identifier} was written but did not stretch with the alignment",
            )

    def edit_metadata(self, metadata: dict) -> dict:
        """Override this to edit the interface's metadata before it is written, the way a user would."""
        return metadata

    @abstractmethod
    def check_read_nwb(self, nwbfile_path: str):
        """Read the produced NWB file and compare it to the interface."""
        pass

    def run_custom_checks(self):
        """Check each conversion using ``self.nwbfile_path`` and ``self.backend`` for any additional writes."""
        pass


class TemporalAlignmentMixin:
    """
    Generic class for testing temporal alignment methods.
    """

    data_interface_cls: type[BaseDataInterface]
    interface_kwargs: dict
    save_directory: Path = Path(tempfile.mkdtemp())
    conversion_options: dict | None = None
    maxDiff = None

    @pytest.fixture
    def setup_interface(self, request):

        self.test_name: str = ""
        self.interface = self.data_interface_cls(**self.interface_kwargs)
        return self.interface, self.test_name

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def setup_default_conversion_options(cls):
        cls.conversion_options = cls.conversion_options or dict()
        return cls.conversion_options

    def setUpFreshInterface(self):
        """Protocol for creating a fresh instance of the interface."""
        self.interface = self.data_interface_cls(**self.interface_kwargs)

    def check_interface_get_original_timestamps(self):
        """
        Just to ensure each interface can call .get_original_timestamps() without an error raising.

        Also, that it always returns non-empty.
        """
        self.setUpFreshInterface()
        original_timestamps = self.interface.get_original_timestamps()

        assert len(original_timestamps) != 0

    def check_interface_get_timestamps(self):
        """
        Just to ensure each interface can call .get_timestamps() without an error raising.

        Also, that it always returns non-empty.
        """
        self.setUpFreshInterface()
        timestamps = self.interface.get_timestamps()

        assert len(timestamps) != 0

    def check_interface_set_aligned_timestamps(self):
        """Ensure that internal mechanisms for the timestamps getter/setter work as expected."""
        self.setUpFreshInterface()
        unaligned_timestamps = self.interface.get_timestamps()

        random_number_generator = np.random.default_rng(seed=0)
        aligned_timestamps = (
            unaligned_timestamps + 1.23 + random_number_generator.random(size=unaligned_timestamps.shape)
        )
        self.interface.set_aligned_timestamps(aligned_timestamps=aligned_timestamps)

        retrieved_aligned_timestamps = self.interface.get_timestamps()
        assert_array_equal(retrieved_aligned_timestamps, aligned_timestamps)

    def check_shift_timestamps_by_start_time(self):
        """Ensure that internal mechanisms for shifting timestamps by a starting time work as expected."""
        self.setUpFreshInterface()
        unaligned_timestamps = self.interface.get_timestamps()

        aligned_starting_time = 1.23
        self.interface.set_aligned_starting_time(aligned_starting_time=aligned_starting_time)

        aligned_timestamps = self.interface.get_timestamps()
        expected_timestamps = unaligned_timestamps + aligned_starting_time
        assert_array_equal(aligned_timestamps, expected_timestamps)

    def check_interface_original_timestamps_inmutability(self):
        """Check aligning the timestamps for the interface does not change the value of .get_original_timestamps()."""
        self.setUpFreshInterface()
        pre_alignment_original_timestamps = self.interface.get_original_timestamps()

        aligned_timestamps = pre_alignment_original_timestamps + 1.23
        self.interface.set_aligned_timestamps(aligned_timestamps=aligned_timestamps)

        post_alignment_original_timestamps = self.interface.get_original_timestamps()
        assert_array_equal(post_alignment_original_timestamps, pre_alignment_original_timestamps)

    def check_nwbfile_temporal_alignment(self):
        """Check the temporally aligned timing information makes it into the NWB file."""
        pass  # TODO: will be easier to add when interface have 'add' methods separate from .run_conversion()

    def test_interface_alignment(self, setup_interface):

        interface, test_name = setup_interface

        self.check_interface_get_original_timestamps()
        self.check_interface_get_timestamps()
        self.check_interface_set_aligned_timestamps()
        self.check_shift_timestamps_by_start_time()
        self.check_interface_original_timestamps_inmutability()

        self.check_nwbfile_temporal_alignment()


class ImagingExtractorInterfaceTestMixin(DataInterfaceTestMixin, TemporalAlignmentMixin):
    data_interface_cls: type[BaseImagingExtractorInterface]
    optical_series_name: str = "TwoPhotonSeries"

    # TODO: remove test_metadata_old_list_format and check_extracted_metadata_old_list_format
    # when old list-based metadata format is removed
    def test_metadata_old_list_format(self, setup_interface):
        # Dict-only interfaces no longer expose the old list-based format,
        # so there is nothing for check_extracted_metadata_old_list_format to assert.
        if "use_new_metadata_format" not in inspect.signature(self.interface.get_metadata).parameters:
            pytest.skip("Interface returns the new dict-based metadata format only")
        metadata = self.interface.get_metadata(use_new_metadata_format=False)
        self.check_extracted_metadata_old_list_format(metadata)

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        """Override this method to make assertions about extracted metadata in old list-based format."""
        pass

    def check_read_nwb(self, nwbfile_path: str):
        from roiextractors import NwbImagingExtractor
        from roiextractors.testing import check_imaging_equal

        imaging = self.interface.imaging_extractor
        nwb_imaging = NwbImagingExtractor(file_path=nwbfile_path, optical_series_name=self.optical_series_name)

        check_imaging_equal(imaging, nwb_imaging)

    def check_nwbfile_temporal_alignment(self):
        nwbfile_path = str(
            self.save_directory
            / f"{self.data_interface_cls.__name__}_{self.test_name}_test_starting_time_alignment.nwb"
        )

        interface = self.data_interface_cls(**self.interface_kwargs)
        original_first_timestamp = float(interface.get_original_timestamps()[0])

        aligned_starting_time = 1.23
        interface.set_aligned_starting_time(aligned_starting_time=aligned_starting_time)

        metadata = _get_metadata_for_writing(interface)
        metadata["NWBFile"].update(session_start_time=datetime.now().astimezone())

        # Use conversion_options if available
        conversion_options = getattr(self, "conversion_options", {})

        interface.run_conversion(nwbfile_path=nwbfile_path, overwrite=True, metadata=metadata, **conversion_options)

        nwbfile = read_nwb(nwbfile_path)

        # The series stores timing either as (starting_time, rate) for regularly-sampled
        # data, or as a full timestamps array for irregularly-sampled data. Verify the
        # shift landed in whichever representation was used.
        series = nwbfile.acquisition[self.optical_series_name]
        expected_first_timestamp = original_first_timestamp + aligned_starting_time
        if series.timestamps is not None:
            assert series.timestamps[0] == expected_first_timestamp
        else:
            assert series.starting_time == expected_first_timestamp
        nwbfile.read_io.close()


class SegmentationExtractorInterfaceTestMixin(DataInterfaceTestMixin, TemporalAlignmentMixin):
    data_interface_cls: BaseSegmentationExtractorInterface

    # TODO: remove test_metadata_old_list_format and check_extracted_metadata_old_list_format
    # when old list-based metadata format is removed
    def test_metadata_old_list_format(self, setup_interface):
        if "use_new_metadata_format" not in inspect.signature(self.interface.get_metadata).parameters:
            pytest.skip("Interface returns the new dict-based metadata format only")
        metadata = self.interface.get_metadata(use_new_metadata_format=False)
        self.check_extracted_metadata_old_list_format(metadata)

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        """Override this method to make assertions about extracted metadata in old list-based format."""
        pass

    def check_read(self, nwbfile_path: str):
        from roiextractors import NwbSegmentationExtractor
        from roiextractors.testing import check_segmentations_equal

        nwb_segmentation = NwbSegmentationExtractor(file_path=nwbfile_path)
        segmentation = self.interface.segmentation_extractor
        check_segmentations_equal(segmentation, nwb_segmentation)


class RecordingExtractorInterfaceTestMixin(DataInterfaceTestMixin, TemporalAlignmentMixin):
    """
    Generic class for testing any recording interface.
    """

    data_interface_cls: type[BaseRecordingExtractorInterface]
    is_lfp_interface: bool = False

    # TODO: remove test_metadata_old_list_format and check_extracted_metadata_old_list_format
    # when old list-based metadata format is removed
    def test_metadata_old_list_format(self, setup_interface):
        if "use_new_metadata_format" not in inspect.signature(self.interface.get_metadata).parameters:
            pytest.skip("Interface returns the new dict-based metadata format only")
        metadata = self.interface.get_metadata(use_new_metadata_format=False)
        self.check_extracted_metadata_old_list_format(metadata)

    def check_extracted_metadata_old_list_format(self, metadata: dict):
        """Override this method to make assertions about extracted metadata in old list-based format."""
        pass

    def test_channels_to_exclude(self, setup_interface):
        channel_ids = list(self.interface.channel_ids)
        if len(channel_ids) < 2:
            pytest.skip("Excluding the only channel leaves nothing to convert")

        last_channel_id = channel_ids[-1]
        interface = self.data_interface_cls(**self.interface_kwargs, channels_to_exclude=[last_channel_id])

        assert list(interface.channel_ids) == channel_ids[:-1]
        # Excluding replaces the recording with a channel slice, which does not carry the `neo_reader` some
        # interfaces read from, so the interface has to keep working on what is left
        metadata = _get_metadata_for_writing(interface)
        if self.expected_session_start_time is not _UNSTATED:
            assert metadata["NWBFile"].get("session_start_time") == self.expected_session_start_time
        if "session_start_time" not in metadata["NWBFile"]:
            metadata["NWBFile"].update(session_start_time=datetime.now().astimezone())
        interface.create_nwbfile(metadata=metadata, stub_test=True, **self.conversion_options)

    def check_read_nwb(self, nwbfile_path: str):
        from spikeinterface.core.testing import check_recordings_equal
        from spikeinterface.extractors.extractor_classes import NwbRecordingExtractor

        recording = self.interface.recording_extractor

        # The file was written from the metadata `_get_metadata_for_writing` returns, so the name is read
        # back from the same place: the keyed entry when the interface emits the dict format, the
        # `es_key` entry when it still emits the old one.
        # Read with `get` rather than `[]`: metadata is a `DeepDict`, whose `__getitem__` would create the
        # block being tested for.
        ecephys_metadata = _get_metadata_for_writing(self.interface)["Ecephys"]
        electrical_series_metadata = ecephys_metadata.get("ElectricalSeries", {})
        if self.interface.metadata_key in electrical_series_metadata:
            electrical_series_name = electrical_series_metadata[self.interface.metadata_key]["name"]
        else:
            electrical_series_name = ecephys_metadata[self.interface.es_key]["name"]

        if recording.get_num_segments() == 1:
            # Spikeinterface behavior is to load the electrode table channel_name property as a channel_id

            if self.is_lfp_interface:
                electrical_series_path = f"processing/ecephys/LFP/{electrical_series_name}"
            else:
                electrical_series_path = f"acquisition/{electrical_series_name}"

            nwb_recording = NwbRecordingExtractor(
                file_path=nwbfile_path,
                electrical_series_path=electrical_series_path,
                use_pynwb=True,
            )

            # Set channel_ids right for comparison
            # Neuroconv ALWAYS writes a string property `channel_name`` to the electrode table.
            # And the NwbRecordingExtractor always uses `channel_name` property as the channel_ids
            # `check_recordings_equal` compares ids so we need to rename the channels or the original recordings
            # So they match
            properties_in_the_recording = recording.get_property_keys()
            if "channel_name" in properties_in_the_recording:
                channel_name = recording.get_property("channel_name").astype("str", copy=False)
            else:
                channel_name = recording.get_channel_ids().astype("str", copy=False)

            recording = recording.rename_channels(new_channel_ids=channel_name)

            # Edge case that only occurs in testing, but should eventually be fixed nonetheless
            # The NwbRecordingExtractor on spikeinterface experiences an issue when duplicated channel_ids
            # are specified, which occurs during check_recordings_equal when there is only one channel
            if nwb_recording.get_channel_ids()[0] != nwb_recording.get_channel_ids()[-1]:
                # Only a file written as digital counts holds the raw samples; one written in physical units
                # holds them scaled, so it is compared on the scaled traces alone.
                data_representation_parameter = inspect.signature(self.interface.add_to_nwbfile).parameters.get(
                    "data_representation"
                )
                default_data_representation = (
                    data_representation_parameter.default if data_representation_parameter else "digital_counts"
                )
                data_representation = self.conversion_options.get("data_representation", default_data_representation)
                if data_representation == "digital_counts":
                    check_recordings_equal(RX1=recording, RX2=nwb_recording, return_in_uV=False)

                # This was added to test probe, we should just compare the probes
                for property_name in ["rel_x", "rel_y", "rel_z"]:
                    if (
                        property_name in properties_in_the_recording
                        or property_name in nwb_recording.get_property_keys()
                    ):
                        assert_array_equal(
                            recording.get_property(property_name), nwb_recording.get_property(property_name)
                        )
                if recording.has_scaleable_traces() and nwb_recording.has_scaleable_traces():
                    check_recordings_equal(RX1=recording, RX2=nwb_recording, return_in_uV=True)

            # Compare channel groups
            # Neuroconv ALWAYS writes a string property `group_name` to the electrode table.
            # The NwbRecordingExtractor takes the `group_name` from the electrode table and sets it `group` property
            if "group_name" in properties_in_the_recording:
                group_name_array = recording.get_property("group_name").astype("str", copy=False)
            elif "group" in properties_in_the_recording:
                group_name_array = recording.get_property("group").astype("str", copy=False)
            else:
                default_group_name = "ElectrodeGroup"
                group_name_array = np.full(channel_name.size, fill_value=default_group_name)

            group_names_in_nwb = nwb_recording.get_property("group")
            np.testing.assert_array_equal(group_name_array, group_names_in_nwb)

    def check_interface_set_aligned_timestamps(self):
        self.setUpFreshInterface()

        random_number_generator = np.random.default_rng(seed=0)
        if self.interface._number_of_segments == 1:
            unaligned_timestamps = self.interface.get_timestamps()

            aligned_timestamps = (
                unaligned_timestamps + 1.23 + random_number_generator.random(size=unaligned_timestamps.shape)
            )
            self.interface.set_aligned_timestamps(aligned_timestamps=aligned_timestamps)

            retrieved_aligned_timestamps = self.interface.get_timestamps()
            assert_array_equal(retrieved_aligned_timestamps, aligned_timestamps)
        else:
            with pytest.raises(
                AssertionError,
                match="This recording has multiple segments; please use 'align_segment_timestamps' instead.",
            ):
                all_unaligned_timestamps = self.interface.get_timestamps()

                all_aligned_segment_timestamps = [
                    unaligned_timestamps + 1.23 + random_number_generator.random(size=unaligned_timestamps.shape)
                    for unaligned_timestamps in all_unaligned_timestamps
                ]
                self.interface.set_aligned_timestamps(aligned_timestamps=all_aligned_segment_timestamps)

    def check_interface_set_aligned_segment_timestamps(self):
        self.setUpFreshInterface()

        random_number_generator = np.random.default_rng(seed=0)
        if self.interface._number_of_segments == 1:
            unaligned_timestamps = self.interface.get_timestamps()

            all_aligned_segment_timestamps = [
                unaligned_timestamps + 1.23 + random_number_generator.random(size=unaligned_timestamps.shape)
            ]
            self.interface.set_aligned_segment_timestamps(aligned_segment_timestamps=all_aligned_segment_timestamps)

            retrieved_aligned_timestamps = self.interface.get_timestamps()
            assert_array_equal(retrieved_aligned_timestamps, all_aligned_segment_timestamps[0])
        else:
            all_unaligned_timestamps = self.interface.get_timestamps()
            all_aligned_segment_timestamps = [
                unaligned_timestamps + 1.23 + random_number_generator.random(size=unaligned_timestamps.shape)
                for unaligned_timestamps in all_unaligned_timestamps
            ]
            self.interface.set_aligned_segment_timestamps(aligned_segment_timestamps=all_aligned_segment_timestamps)

            all_retrieved_aligned_timestamps = self.interface.get_timestamps()
            for retrieved_aligned_timestamps, aligned_segment_timestamps in zip(
                all_retrieved_aligned_timestamps, all_aligned_segment_timestamps
            ):
                assert_array_equal(retrieved_aligned_timestamps, aligned_segment_timestamps)

    def check_shift_timestamps_by_start_time(self):
        self.setUpFreshInterface()
        all_unaligned_timestamps = self.interface.get_timestamps()

        aligned_starting_time = 1.23
        self.interface.set_aligned_starting_time(aligned_starting_time=aligned_starting_time)

        if self.interface._number_of_segments == 1:
            retrieved_aligned_timestamps = self.interface.get_timestamps()
            expected_timestamps = all_unaligned_timestamps + aligned_starting_time
            assert_array_equal(retrieved_aligned_timestamps, expected_timestamps)
        else:
            all_retrieved_aligned_timestamps = self.interface.get_timestamps()
            all_expected_timestamps = [
                unaligned_timestamps + aligned_starting_time for unaligned_timestamps in all_unaligned_timestamps
            ]
            for retrieved_aligned_timestamps, expected_timestamps in zip(
                all_retrieved_aligned_timestamps, all_expected_timestamps
            ):
                assert_array_equal(retrieved_aligned_timestamps, expected_timestamps)

    def check_shift_segment_timestamps_by_starting_times(self):
        self.setUpFreshInterface()

        aligned_segment_starting_times = list(np.arange(float(self.interface._number_of_segments)) + 1.23)
        if self.interface._number_of_segments == 1:
            unaligned_timestamps = self.interface.get_timestamps()

            self.interface.set_aligned_segment_starting_times(
                aligned_segment_starting_times=aligned_segment_starting_times
            )

            retrieved_aligned_timestamps = self.interface.get_timestamps()
            expected_aligned_timestamps = unaligned_timestamps + aligned_segment_starting_times[0]
            assert_array_equal(retrieved_aligned_timestamps, expected_aligned_timestamps)
        else:
            all_unaligned_timestamps = self.interface.get_timestamps()

            self.interface.set_aligned_segment_starting_times(
                aligned_segment_starting_times=aligned_segment_starting_times
            )

            all_retrieved_aligned_timestamps = self.interface.get_timestamps()
            all_expected_aligned_timestamps = [
                timestamps + segment_starting_time
                for timestamps, segment_starting_time in zip(all_unaligned_timestamps, aligned_segment_starting_times)
            ]
            for retrieved_aligned_timestamps, expected_aligned_timestamps in zip(
                all_retrieved_aligned_timestamps, all_expected_aligned_timestamps
            ):
                assert_array_equal(retrieved_aligned_timestamps, expected_aligned_timestamps)

    def check_interface_original_timestamps_inmutability(self):
        """Check aligning the timestamps for the interface does not change the value of .get_original_timestamps()."""
        self.setUpFreshInterface()

        if self.interface._number_of_segments == 1:
            pre_alignment_original_timestamps = self.interface.get_original_timestamps()

            aligned_timestamps = pre_alignment_original_timestamps + 1.23
            self.interface.set_aligned_timestamps(aligned_timestamps=aligned_timestamps)

            post_alignment_original_timestamps = self.interface.get_original_timestamps()
            assert_array_equal(post_alignment_original_timestamps, pre_alignment_original_timestamps)
        else:
            with pytest.raises(
                AssertionError,
                match="This recording has multiple segments; please use 'align_segment_timestamps' instead.",
            ):
                all_pre_alignment_timestamps = self.interface.get_original_timestamps()

                all_aligned_timestamps = [
                    unaligned_timestamps + 1.23 for unaligned_timestamps in all_pre_alignment_timestamps
                ]
                self.interface.set_aligned_timestamps(aligned_timestamps=all_aligned_timestamps)

    def test_interface_alignment(self, setup_interface):

        interface, test_name = setup_interface

        self.check_interface_get_original_timestamps()
        self.check_interface_get_timestamps()
        self.check_interface_set_aligned_timestamps()
        self.check_shift_timestamps_by_start_time()
        self.check_interface_original_timestamps_inmutability()

        self.check_interface_set_aligned_segment_timestamps()
        self.check_shift_timestamps_by_start_time()
        self.check_shift_segment_timestamps_by_starting_times()

        self.check_nwbfile_temporal_alignment()


class SortingExtractorInterfaceTestMixin(DataInterfaceTestMixin, TemporalAlignmentMixin):
    data_interface_cls: type[BaseSortingExtractorInterface]
    associated_recording_cls: type[BaseRecordingExtractorInterface] | None = None
    associated_recording_kwargs: dict | None = None

    def setUpFreshInterface(self):
        self.interface = self.data_interface_cls(**self.interface_kwargs)

        recording_interface = self.associated_recording_cls(**self.associated_recording_kwargs)
        self.interface.register_recording(recording_interface=recording_interface)

    def test_temporal_alignment_set_times_reaches_the_nwbfile(self, setup_interface):
        pytest.skip("Sortings refuse `set_times`, which `TestSortingInterface` checks on the mock.")

    def check_read_nwb(self, nwbfile_path: str):
        from spikeinterface.core.testing import check_sortings_equal
        from spikeinterface.extractors.extractor_classes import NwbSortingExtractor

        sorting = self.interface.sorting_extractor
        sf = sorting.get_sampling_frequency()
        if sf is None:  # need to set dummy sampling frequency since no associated acquisition in file
            sorting.set_sampling_frequency(30_000.0)

        # NWBSortingExtractor on spikeinterface does not yet support loading data written from multiple segment.
        if sorting.get_num_segments() == 1:
            nwb_sorting = NwbSortingExtractor(file_path=nwbfile_path, sampling_frequency=sf, t_start=0.0)

            # In the NWBSortingExtractor, since unit_names could be not unique,
            # table "ids" are loaded as unit_ids. Here we rename the original sorting accordingly
            if "unit_name" in sorting.get_property_keys():
                renamed_unit_ids = sorting.get_property("unit_name")
                sorting_renamed = sorting.rename_units(new_unit_ids=renamed_unit_ids)

            else:
                nwb_has_ids_as_strings = all(isinstance(id, str) for id in nwb_sorting.unit_ids)
                if nwb_has_ids_as_strings:
                    renamed_unit_ids = [str(id) for id in sorting.get_unit_ids()]
                else:
                    renamed_unit_ids = np.arange(len(sorting.unit_ids))

                sorting_renamed = sorting.rename_units(new_unit_ids=renamed_unit_ids)
            check_sortings_equal(SX1=sorting_renamed, SX2=nwb_sorting)

    def check_interface_set_aligned_segment_timestamps(self):
        self.setUpFreshInterface()

        if self.interface.sorting_extractor.has_recording():
            random_number_generator = np.random.default_rng(seed=0)
            if self.interface._number_of_segments == 1:
                unaligned_timestamps = self.interface.get_timestamps()

                all_aligned_segment_timestamps = [
                    unaligned_timestamps + 1.23 + random_number_generator.random(size=unaligned_timestamps.shape)
                ]
                self.interface.set_aligned_segment_timestamps(aligned_segment_timestamps=all_aligned_segment_timestamps)

                retrieved_aligned_timestamps = self.interface.get_timestamps()
                assert_array_equal(retrieved_aligned_timestamps, all_aligned_segment_timestamps[0])
            else:
                all_unaligned_timestamps = self.interface.get_timestamps()
                all_aligned_segment_timestamps = [
                    unaligned_timestamps + 1.23 + random_number_generator.random(size=unaligned_timestamps.shape)
                    for unaligned_timestamps in all_unaligned_timestamps
                ]
                self.interface.set_aligned_segment_timestamps(aligned_segment_timestamps=all_aligned_segment_timestamps)

                all_retrieved_aligned_timestamps = self.interface.get_timestamps()
                for retrieved_aligned_timestamps, aligned_segment_timestamps in zip(
                    all_retrieved_aligned_timestamps, all_aligned_segment_timestamps
                ):
                    assert_array_equal(retrieved_aligned_timestamps, aligned_segment_timestamps)

    def check_shift_segment_timestamps_by_starting_times(self):
        self.setUpFreshInterface()

        aligned_segment_starting_times = list(np.arange(float(self.interface._number_of_segments)) + 1.23)
        if self.interface._number_of_segments == 1:
            unaligned_timestamps = self.interface.get_timestamps()

            self.interface.set_aligned_segment_starting_times(
                aligned_segment_starting_times=aligned_segment_starting_times
            )

            retrieved_aligned_timestamps = self.interface.get_timestamps()
            expected_aligned_timestamps = unaligned_timestamps + aligned_segment_starting_times[0]
            assert_array_equal(retrieved_aligned_timestamps, expected_aligned_timestamps)
        else:
            all_unaligned_timestamps = self.interface.get_timestamps()

            self.interface.set_aligned_segment_starting_times(
                aligned_segment_starting_times=aligned_segment_starting_times
            )

            all_retrieved_aligned_timestamps = self.interface.get_timestamps()
            all_expected_aligned_timestamps = [
                segment_timestamps + segment_starting_time
                for segment_timestamps, segment_starting_time in zip(
                    all_unaligned_timestamps, aligned_segment_starting_times
                )
            ]
            for retrieved_aligned_timestamps, expected_aligned_timestamps in zip(
                all_retrieved_aligned_timestamps, all_expected_aligned_timestamps
            ):
                assert_array_equal(retrieved_aligned_timestamps, expected_aligned_timestamps)

    def test_interface_alignment(self, setup_interface):

        # TODO sorting can have times without associated recordings, test this later
        if self.associated_recording_cls is None:
            return None

        # Skip get_original_timestamps() checks since unsupported
        self.check_interface_get_timestamps()
        self.check_interface_set_aligned_timestamps()
        self.check_interface_set_aligned_segment_timestamps()
        self.check_shift_timestamps_by_start_time()
        self.check_shift_segment_timestamps_by_starting_times()

        self.check_nwbfile_temporal_alignment()


class AudioInterfaceTestMixin(DataInterfaceTestMixin):
    """
    A mixin for testing Audio interfaces.
    """

    # Currently asserted in the downstream testing suite; could be refactored in future PR
    def check_read_nwb(self, nwbfile_path: str):
        pass


class VideoInterfaceMixin(DataInterfaceTestMixin, TemporalAlignmentMixin):
    """
    A mixin for testing Video interfaces.
    """

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)
        video_type = Path(self.interface_kwargs["file_paths"][0]).suffix[1:]
        assert f"Video video_{video_type}" in nwbfile.acquisition
        nwbfile.read_io.close()

    def check_interface_set_aligned_timestamps(self):
        all_unaligned_timestamps = self.interface.get_original_timestamps()

        random_number_generator = np.random.default_rng(seed=0)
        aligned_timestamps = [
            unaligned_timestamps + 1.23 + random_number_generator.random(size=unaligned_timestamps.shape)
            for unaligned_timestamps in all_unaligned_timestamps
        ]
        self.interface.set_aligned_timestamps(aligned_timestamps=aligned_timestamps)

        retrieved_aligned_timestamps = self.interface.get_timestamps()
        assert_array_equal(retrieved_aligned_timestamps, aligned_timestamps)

    def check_shift_timestamps_by_start_time(self):
        self.setUpFreshInterface()

        aligned_starting_time = 1.23
        self.interface.set_aligned_timestamps(aligned_timestamps=self.interface.get_original_timestamps())
        self.interface.set_aligned_starting_time(aligned_starting_time=aligned_starting_time)
        all_aligned_timestamps = self.interface.get_timestamps()

        unaligned_timestamps = self.interface.get_original_timestamps()
        all_expected_timestamps = [timestamps + aligned_starting_time for timestamps in unaligned_timestamps]
        [
            assert_array_equal(aligned_timestamps, expected_timestamps)
            for aligned_timestamps, expected_timestamps in zip(all_aligned_timestamps, all_expected_timestamps)
        ]

    def check_set_aligned_segment_starting_times(self):
        self.setUpFreshInterface()

        aligned_segment_starting_times = [
            1.23 * file_path_index for file_path_index in range(len(self.interface_kwargs))
        ]
        self.interface.set_aligned_segment_starting_times(aligned_segment_starting_times=aligned_segment_starting_times)
        all_aligned_timestamps = self.interface.get_timestamps()

        unaligned_timestamps = self.interface.get_original_timestamps()
        all_expected_timestamps = [
            timestamps + segment_starting_time
            for timestamps, segment_starting_time in zip(unaligned_timestamps, aligned_segment_starting_times)
        ]
        for aligned_timestamps, expected_timestamps in zip(all_aligned_timestamps, all_expected_timestamps):
            assert_array_equal(aligned_timestamps, expected_timestamps)

    def check_interface_original_timestamps_inmutability(self):
        self.setUpFreshInterface()

        all_pre_alignment_original_timestamps = self.interface.get_original_timestamps()

        all_aligned_timestamps = [
            pre_alignment_original_timestamps + 1.23
            for pre_alignment_original_timestamps in all_pre_alignment_original_timestamps
        ]
        self.interface.set_aligned_timestamps(aligned_timestamps=all_aligned_timestamps)

        all_post_alignment_original_timestamps = self.interface.get_original_timestamps()
        for post_alignment_original_timestamps, pre_alignment_original_timestamps in zip(
            all_post_alignment_original_timestamps, all_pre_alignment_original_timestamps
        ):
            assert_array_equal(post_alignment_original_timestamps, pre_alignment_original_timestamps)


class MedPCInterfaceMixin(DataInterfaceTestMixin, TemporalAlignmentMixin):
    """
    A mixin for testing MedPC interfaces.
    """

    def test_temporal_alignment_keys(self):
        pass

    def test_temporal_alignment_shift_times_reaches_the_nwbfile(self):
        pass

    def test_temporal_alignment_move_earliest_observation_to_reaches_the_nwbfile(self):
        pass

    def test_temporal_alignment_set_times_reaches_the_nwbfile(self):
        pass

    def test_temporal_alignment_remap_times_reaches_the_nwbfile(self):
        pass

    def test_metadata(self):
        pass

    def test_conversion_options_schema_valid(self):
        pass

    def test_metadata_schema_valid(self):
        pass

    def test_no_metadata_mutation(self):
        pass

    def check_metadata_schema_valid(self):
        schema = self.interface.get_metadata_schema()
        Draft7Validator.check_schema(schema=schema)

    def check_conversion_options_schema_valid(self):
        schema = self.interface.get_conversion_options_schema()
        Draft7Validator.check_schema(schema=schema)

    def check_metadata(self):
        schema = self.interface.get_metadata_schema()
        metadata = self.interface.get_metadata()
        if "session_start_time" not in metadata["NWBFile"]:
            metadata["NWBFile"].update(session_start_time=datetime.now().astimezone())
        # handle json encoding of datetimes and other tricky types
        metadata_for_validation = json.loads(json.dumps(metadata, cls=_NWBMetaDataEncoder))
        validate(metadata_for_validation, schema)
        self.check_extracted_metadata(metadata)

    def check_no_metadata_mutation(self, metadata: dict):
        """Ensure the metadata object was not altered by `add_to_nwbfile` method."""

        metadata_in = deepcopy(metadata)

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata, **self.conversion_options)

        assert metadata == metadata_in

    def check_run_conversion_with_backend_configuration(
        self, nwbfile_path: str, metadata: dict, backend: Literal["hdf5", "zarr"] = "hdf5"
    ):
        nwbfile = self.interface.create_nwbfile(metadata=metadata, **self.conversion_options)
        backend_configuration = self.interface.get_default_backend_configuration(nwbfile=nwbfile, backend=backend)
        self.interface.run_conversion(
            nwbfile_path=nwbfile_path,
            overwrite=True,
            metadata=metadata,
            backend_configuration=backend_configuration,
            **self.conversion_options,
        )

    def check_conversion_in_nwbconverter(self, metadata: dict):
        """Build through an `NWBConverter` without writing; the written file is checked from the interface path."""

        class TestNWBConverter(NWBConverter):
            data_interface_classes = dict(Test=type(self.interface))

        test_kwargs = self.test_kwargs[0] if isinstance(self.test_kwargs, list) else self.test_kwargs
        converter = TestNWBConverter(source_data=dict(Test=test_kwargs))

        converter.create_nwbfile(metadata=metadata, conversion_options=dict(Test=self.conversion_options))

    def test_all_conversion_checks(self, metadata: dict):
        interface_kwargs = self.interface_kwargs
        if isinstance(interface_kwargs, dict):
            interface_kwargs = [interface_kwargs]
        for num, kwargs in enumerate(interface_kwargs):
            with self.subTest(str(num)):
                self.case = num
                self.test_kwargs = kwargs
                self.interface = self.data_interface_cls(**self.test_kwargs)

                self.check_metadata_schema_valid()
                self.check_conversion_options_schema_valid()
                self.check_metadata()
                self.nwbfile_path = str(self.save_directory / f"{self.__class__.__name__}_{num}.nwb")

                self.check_no_metadata_mutation(metadata=metadata)

                self.check_conversion_in_nwbconverter(metadata=metadata)

                self.check_run_conversion_with_backend_configuration(
                    nwbfile_path=self.nwbfile_path, metadata=metadata, backend="hdf5"
                )

                self.check_read_nwb(nwbfile_path=self.nwbfile_path)

                # TODO: write and check the zarr file here too, once all H5DataIO prewraps are gone

                # Any extra custom checks to run
                self.run_custom_checks()

    def check_interface_get_original_timestamps(self, medpc_name_to_info_dict: dict):
        """
        Just to ensure each interface can call .get_original_timestamps() without an error raising.

        Also, that it always returns non-empty.
        """
        self.setUpFreshInterface()
        original_timestamps_dict = self.interface.get_original_timestamps(
            medpc_name_to_info_dict=medpc_name_to_info_dict
        )
        for name in self.interface.source_data["aligned_timestamp_names"]:
            original_timestamps = original_timestamps_dict[name]
            assert len(original_timestamps) != 0, f"Timestamps for {name} are empty."

    def check_interface_get_timestamps(self):
        """
        Just to ensure each interface can call .get_timestamps() without an error raising.

        Also, that it always returns non-empty.
        """
        self.setUpFreshInterface()
        timestamps_dict = self.interface.get_timestamps()
        for timestamps in timestamps_dict.values():
            assert len(timestamps) != 0

    def check_interface_set_aligned_timestamps(self, medpc_name_to_info_dict: dict):
        """Ensure that internal mechanisms for the timestamps getter/setter work as expected."""
        self.setUpFreshInterface()
        unaligned_timestamps_dict = self.interface.get_original_timestamps(
            medpc_name_to_info_dict=medpc_name_to_info_dict
        )

        random_number_generator = np.random.default_rng(seed=0)
        aligned_timestamps_dict = {}
        for name, unaligned_timestamps in unaligned_timestamps_dict.items():
            aligned_timestamps = (
                unaligned_timestamps + 1.23 + random_number_generator.random(size=unaligned_timestamps.shape)
            )
            aligned_timestamps_dict[name] = aligned_timestamps
        self.interface.set_aligned_timestamps(aligned_timestamps_dict=aligned_timestamps_dict)

        retrieved_aligned_timestamps = self.interface.get_timestamps()
        for name, aligned_timestamps in aligned_timestamps_dict.items():
            assert_array_equal(retrieved_aligned_timestamps[name], aligned_timestamps)

    def check_shift_timestamps_by_start_time(self, medpc_name_to_info_dict: dict):
        """Ensure that internal mechanisms for shifting timestamps by a starting time work as expected."""
        self.setUpFreshInterface()
        unaligned_timestamps_dict = self.interface.get_original_timestamps(
            medpc_name_to_info_dict=medpc_name_to_info_dict
        )

        aligned_starting_time = 1.23
        self.interface.set_aligned_starting_time(
            aligned_starting_time=aligned_starting_time,
            medpc_name_to_info_dict=medpc_name_to_info_dict,
        )

        aligned_timestamps = self.interface.get_timestamps()
        expected_timestamps_dict = {
            name: unaligned_timestamps + aligned_starting_time
            for name, unaligned_timestamps in unaligned_timestamps_dict.items()
        }
        for name, expected_timestamps in expected_timestamps_dict.items():
            assert_array_equal(aligned_timestamps[name], expected_timestamps)

    def check_interface_original_timestamps_inmutability(self, medpc_name_to_info_dict: dict):
        """Check aligning the timestamps for the interface does not change the value of .get_original_timestamps()."""
        self.setUpFreshInterface()
        pre_alignment_original_timestamps_dict = self.interface.get_original_timestamps(
            medpc_name_to_info_dict=medpc_name_to_info_dict
        )

        aligned_timestamps_dict = {
            name: pre_alignment_og_timestamps + 1.23
            for name, pre_alignment_og_timestamps in pre_alignment_original_timestamps_dict.items()
        }
        self.interface.set_aligned_timestamps(aligned_timestamps_dict=aligned_timestamps_dict)

        post_alignment_original_timestamps_dict = self.interface.get_original_timestamps(
            medpc_name_to_info_dict=medpc_name_to_info_dict
        )
        for name, post_alignment_original_timestamps_dict in post_alignment_original_timestamps_dict.items():
            assert_array_equal(post_alignment_original_timestamps_dict, pre_alignment_original_timestamps_dict[name])

    def test_interface_alignment(self, medpc_name_to_info_dict: dict):
        interface_kwargs = self.interface_kwargs
        if isinstance(interface_kwargs, dict):
            interface_kwargs = [interface_kwargs]
        for num, kwargs in enumerate(interface_kwargs):
            with self.subTest(str(num)):
                self.case = num
                self.test_kwargs = kwargs

                self.check_interface_get_original_timestamps(medpc_name_to_info_dict=medpc_name_to_info_dict)
                self.check_interface_get_timestamps()
                self.check_interface_set_aligned_timestamps(medpc_name_to_info_dict=medpc_name_to_info_dict)
                self.check_shift_timestamps_by_start_time(medpc_name_to_info_dict=medpc_name_to_info_dict)
                self.check_interface_original_timestamps_inmutability(medpc_name_to_info_dict=medpc_name_to_info_dict)

                self.check_nwbfile_temporal_alignment()


class MiniscopeImagingInterfaceMixin(ImagingExtractorInterfaceTestMixin):
    """
    A mixin for testing Miniscope Imaging interfaces.
    """

    optical_series_name = "OnePhotonSeries"

    def check_read_nwb(self, nwbfile_path: str):
        from ndx_miniscope import Miniscope

        nwbfile = read_nwb(nwbfile_path)

        assert self.device_name in nwbfile.devices
        device = nwbfile.devices[self.device_name]
        assert isinstance(device, Miniscope)
        imaging_plane = nwbfile.imaging_planes[self.imaging_plane_name]
        assert imaging_plane.device.name == self.device_name

        # Check OnePhotonSeries
        assert self.photon_series_name in nwbfile.acquisition
        one_photon_series = nwbfile.acquisition[self.photon_series_name]
        assert one_photon_series.unit == "px"
        assert one_photon_series.data.shape == (15, 752, 480)
        assert one_photon_series.data.dtype == np.uint8
        assert one_photon_series.rate is None
        assert one_photon_series.starting_frame is None
        assert one_photon_series.timestamps.shape == (15,)

        interface_times = self.interface.get_original_timestamps()
        assert_array_equal(one_photon_series.timestamps, interface_times)
        nwbfile.read_io.close()


class TDTFiberPhotometryInterfaceMixin(DataInterfaceTestMixin, TemporalAlignmentMixin):
    """Mixin for testing TDT Fiber Photometry interfaces."""

    def test_temporal_alignment_keys(self):
        pass

    def test_temporal_alignment_shift_times_reaches_the_nwbfile(self):
        pass

    def test_temporal_alignment_move_earliest_observation_to_reaches_the_nwbfile(self):
        pass

    def test_temporal_alignment_set_times_reaches_the_nwbfile(self):
        pass

    def test_temporal_alignment_remap_times_reaches_the_nwbfile(self):
        pass

    def test_metadata(self):
        pass

    def test_metadata_schema_valid(self):
        pass

    def test_no_metadata_mutation(self):
        pass

    def test_conversion_options_schema_valid(self):
        pass

    def test_no_metadata_mutation(self):
        pass

    def check_metadata(self):
        # Validate metadata now happens on the class itself
        metadata = self.interface.get_metadata()
        self.check_extracted_metadata(metadata)

    def check_metadata_schema_valid(self):
        schema = self.interface.get_metadata_schema()
        Draft7Validator.check_schema(schema=schema)

    def check_conversion_options_schema_valid(self):
        schema = self.interface.get_conversion_options_schema()
        Draft7Validator.check_schema(schema=schema)

    def check_no_metadata_mutation(self, metadata: dict):
        """Ensure the metadata object was not altered by `add_to_nwbfile` method."""

        metadata_in = deepcopy(metadata)

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata, **self.conversion_options)

        assert metadata == metadata_in

    def check_run_conversion_with_backend_configuration(
        self, nwbfile_path: str, metadata: dict, backend: Literal["hdf5", "zarr"] = "hdf5"
    ):
        nwbfile = self.interface.create_nwbfile(metadata=metadata, **self.conversion_options)
        backend_configuration = self.interface.get_default_backend_configuration(nwbfile=nwbfile, backend=backend)
        self.interface.run_conversion(
            nwbfile_path=nwbfile_path,
            metadata=metadata,
            overwrite=True,
            backend_configuration=backend_configuration,
            **self.conversion_options,
        )

    def check_conversion_in_nwbconverter(self, metadata: dict):
        """Build through an `NWBConverter` without writing; the written file is checked from the interface path."""

        class TestNWBConverter(NWBConverter):
            data_interface_classes = dict(Test=type(self.interface))

        test_kwargs = self.test_kwargs[0] if isinstance(self.test_kwargs, list) else self.test_kwargs
        converter = TestNWBConverter(source_data=dict(Test=test_kwargs))

        converter.create_nwbfile(metadata=metadata, conversion_options=dict(Test=self.conversion_options))

    def test_all_conversion_checks(self, metadata: dict):
        interface_kwargs = self.interface_kwargs
        if isinstance(interface_kwargs, dict):
            interface_kwargs = [interface_kwargs]
        for num, kwargs in enumerate(interface_kwargs):
            with self.subTest(str(num)):
                self.case = num
                self.test_kwargs = kwargs
                self.interface = self.data_interface_cls(**self.test_kwargs)

                self.check_metadata_schema_valid()
                self.check_conversion_options_schema_valid()
                self.check_metadata()
                self.nwbfile_path = str(self.save_directory / f"{self.__class__.__name__}_{num}.nwb")

                self.check_no_metadata_mutation(metadata=metadata)

                self.check_conversion_in_nwbconverter(metadata=metadata)

                self.check_run_conversion_with_backend_configuration(
                    nwbfile_path=self.nwbfile_path, metadata=metadata, backend="hdf5"
                )

                self.check_read_nwb(nwbfile_path=self.nwbfile_path)

                # TODO: write and check the zarr file here too, once all H5DataIO prewraps are gone

                # Any extra custom checks to run
                self.run_custom_checks()

    def check_interface_get_original_timestamps(self):
        """
        Just to ensure each interface can call .get_original_timestamps() without an error raising.

        Also, that it always returns non-empty.
        """
        self.setUpFreshInterface()
        t1 = self.conversion_options.get("t1", 0.0)
        t2 = self.conversion_options.get("t2", 0.0)
        stream_name_to_timestamps = self.interface.get_original_timestamps(t1=t1, t2=t2)
        for stream_name, timestamps in stream_name_to_timestamps.items():
            assert len(timestamps) != 0, f"Timestamps for {stream_name} are empty."

    def check_interface_get_timestamps(self):
        """
        Just to ensure each interface can call .get_timestamps() without an error raising.

        Also, that it always returns non-empty.
        """
        self.setUpFreshInterface()
        t1 = self.conversion_options.get("t1", 0.0)
        t2 = self.conversion_options.get("t2", 0.0)
        stream_name_to_timestamps = self.interface.get_timestamps(t1=t1, t2=t2)
        for stream_name, timestamps in stream_name_to_timestamps.items():
            assert len(timestamps) != 0, f"Timestamps for {stream_name} are empty."

    def check_interface_set_aligned_timestamps(self):
        """Ensure that internal mechanisms for the timestamps getter/setter work as expected."""
        t1 = self.conversion_options.get("t1", 0.0)
        t2 = self.conversion_options.get("t2", 0.0)
        self.setUpFreshInterface()
        unaligned_stream_name_to_timestamps = self.interface.get_original_timestamps(t1=t1, t2=t2)

        random_number_generator = np.random.default_rng(seed=0)
        aligned_stream_name_to_timestamps = {}
        for stream_name, unaligned_timestamps in unaligned_stream_name_to_timestamps.items():
            aligned_timestamps = (
                unaligned_timestamps + 1.23 + random_number_generator.random(size=unaligned_timestamps.shape)
            )
            aligned_stream_name_to_timestamps[stream_name] = aligned_timestamps
        self.interface.set_aligned_timestamps(stream_name_to_aligned_timestamps=aligned_stream_name_to_timestamps)
        t1 += 1.23 if t1 != 0.0 else 0.0
        t2 += 2.23 if t2 != 0.0 else 0.0

        retrieved_aligned_stream_name_to_timestamps = self.interface.get_timestamps(t1=t1, t2=t2)
        for stream_name, aligned_timestamps in aligned_stream_name_to_timestamps.items():
            retrieved_aligned_timestamps = retrieved_aligned_stream_name_to_timestamps[stream_name]
            assert_array_equal(retrieved_aligned_timestamps, aligned_timestamps)

    def check_shift_timestamps_by_start_time(self):
        """Ensure that internal mechanisms for shifting timestamps by a starting time work as expected."""
        t1 = self.conversion_options.get("t1", 0.0)
        t2 = self.conversion_options.get("t2", 0.0)
        self.setUpFreshInterface()
        unaligned_stream_name_to_timestamps = self.interface.get_original_timestamps(t1=t1, t2=t2)

        aligned_starting_time = 1.23
        self.interface.set_aligned_starting_time(aligned_starting_time=aligned_starting_time, t1=t1, t2=t2)
        t1 += aligned_starting_time if t1 != 0.0 else 0.0
        t2 += aligned_starting_time if t2 != 0.0 else 0.0

        aligned_stream_name_to_timestamps = self.interface.get_timestamps(t1=t1, t2=t2)
        expected_timestamps_dict = {
            name: unaligned_timestamps + aligned_starting_time
            for name, unaligned_timestamps in unaligned_stream_name_to_timestamps.items()
        }
        for name, expected_timestamps in expected_timestamps_dict.items():
            timestamps = aligned_stream_name_to_timestamps[name]
            assert_array_equal(timestamps, expected_timestamps)

    def check_interface_original_timestamps_inmutability(self):
        """Check aligning the timestamps for the interface does not change the value of .get_original_timestamps()."""
        t1 = self.conversion_options.get("t1", 0.0)
        t2 = self.conversion_options.get("t2", 0.0)
        self.setUpFreshInterface()
        pre_alignment_stream_name_to_timestamps = self.interface.get_original_timestamps(t1=t1, t2=t2)

        aligned_stream_name_to_timestamps = {
            name: pre_alignment_timestamps + 1.23
            for name, pre_alignment_timestamps in pre_alignment_stream_name_to_timestamps.items()
        }
        self.interface.set_aligned_timestamps(stream_name_to_aligned_timestamps=aligned_stream_name_to_timestamps)

        post_alignment_stream_name_to_timestamps = self.interface.get_original_timestamps(t1=t1, t2=t2)
        for name, post_alignment_timestamps in post_alignment_stream_name_to_timestamps.items():
            pre_alignment_timestamps = pre_alignment_stream_name_to_timestamps[name]
            assert_array_equal(post_alignment_timestamps, pre_alignment_timestamps)

    def test_interface_alignment(self):
        interface_kwargs = self.interface_kwargs
        if isinstance(interface_kwargs, dict):
            interface_kwargs = [interface_kwargs]
        for num, kwargs in enumerate(interface_kwargs):
            with self.subTest(str(num)):
                self.case = num
                self.test_kwargs = kwargs

                self.check_interface_get_original_timestamps()
                self.check_interface_get_timestamps()
                self.check_interface_set_aligned_timestamps()
                self.check_shift_timestamps_by_start_time()
                self.check_interface_original_timestamps_inmutability()
                self.check_nwbfile_temporal_alignment()


class PoseEstimationInterfaceTestMixin(DataInterfaceTestMixin):
    """
    Generic class for testing any pose estimation interface that writes ``PoseEstimation`` containers.

    ``check_read_nwb`` checks that the file agrees with the interface's metadata, then compares the interface's
    container with the ``expected_*`` values each test class states from its source file. Format-specific
    assertions belong in ``run_custom_checks``. ``TemporalAlignmentMixin`` is not a base because the pose
    interfaces' alignment methods are on the way out; a child that wants them adds it.
    """

    # Stated by each test class as literals read from its source file, so a reader that reads wrong values fails.
    # They describe the container under the interface's ``metadata_key``, and the ``expected_first_*`` values the
    # series of its first keypoint.
    expected_keypoint_names: list[str]
    expected_number_of_frames: int
    # ``None`` for a series written with timestamps
    expected_rate: float | None
    expected_starting_time: float
    expected_first_series_name: str
    # Frame 0 of the first keypoint, with as many coordinates as the series has dimensions
    expected_first_position: list[float]
    expected_first_confidence: float
    expected_reference_frame: str

    def check_read_nwb(self, nwbfile_path: str):
        """Every container the metadata declares is in the file, and the interface's container holds the source's
        values."""
        metadata = _get_metadata_for_writing(self.interface)
        nwbfile = read_nwb(nwbfile_path)

        assert "behavior" in nwbfile.processing
        behavior_module = nwbfile.processing["behavior"]

        container_entries = self._get_container_entries(pose_metadata=metadata["Pose"])
        assert len(container_entries) > 0, "The interface declares no pose estimation container."
        for container_entry in container_entries.values():
            self._check_container(
                nwbfile=nwbfile,
                behavior_module=behavior_module,
                metadata=metadata,
                container_entry=container_entry,
            )

        container_name = container_entries[self.interface.metadata_key]["name"]
        container = behavior_module[container_name]

        keypoint_names = container.skeleton.nodes[:].tolist()
        assert keypoint_names == self.expected_keypoint_names

        # One series per keypoint
        number_of_series = len(container.pose_estimation_series)
        assert number_of_series == len(self.expected_keypoint_names)

        series = container.pose_estimation_series[self.expected_first_series_name]

        data_shape = series.data.shape
        assert data_shape == (self.expected_number_of_frames, len(self.expected_first_position))

        rate = series.rate
        assert rate == self.expected_rate

        starting_time = series.get_starting_time()
        assert starting_time == self.expected_starting_time

        first_position = series.data[0]
        assert_array_equal(first_position, self.expected_first_position)

        first_confidence = series.confidence[0]
        assert first_confidence == self.expected_first_confidence

        # Every keypoint is in the same frame
        reference_frames = {
            keypoint_series.reference_frame for keypoint_series in container.pose_estimation_series.values()
        }
        assert reference_frames == {self.expected_reference_frame}
        nwbfile.read_io.close()

    def test_metadata_propagation(self, setup_interface):
        """Every editable name and description under ``metadata["Pose"]`` reaches the written objects.

        The interface's own metadata is edited and handed back, so this covers the whole addressing chain:
        ``metadata_key`` to the container entry, its two cross-references to the skeleton and the device,
        and each keypoint to its series entry.
        """
        metadata = _get_metadata_for_writing(self.interface)
        pose_metadata = metadata["Pose"]

        container_entries = self._get_container_entries(pose_metadata=pose_metadata)
        for metadata_key, container_entry in container_entries.items():
            container_entry["name"] = f"Custom{container_entry['name']}"
            container_entry["description"] = f"Custom description for {metadata_key}."
            skeleton_metadata_key = container_entry.get("skeleton_metadata_key")
            if skeleton_metadata_key is not None:
                skeleton_entry = pose_metadata["Skeletons"][skeleton_metadata_key]
                skeleton_entry["name"] = f"Custom{skeleton_entry['name']}"
            for keypoint_name, series_entry in container_entry["PoseEstimationSeries"].items():
                series_entry["name"] = f"Custom{series_entry['name']}"
                series_entry["description"] = f"Custom description for {keypoint_name}."
                series_entry["unit"] = "custom_units"
                series_entry["reference_frame"] = "Custom reference frame."

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        behavior_module = nwbfile.processing["behavior"]
        for container_entry in container_entries.values():
            container = behavior_module.data_interfaces[container_entry["name"]]
            assert container.description == container_entry["description"]

            skeleton_metadata_key = container_entry.get("skeleton_metadata_key")
            if skeleton_metadata_key is not None:
                assert container.skeleton.name == pose_metadata["Skeletons"][skeleton_metadata_key]["name"]

            for series_entry in container_entry["PoseEstimationSeries"].values():
                series = container.pose_estimation_series[series_entry["name"]]
                assert series.description == series_entry["description"]
                assert series.unit == series_entry["unit"]
                assert series.reference_frame == series_entry["reference_frame"]

    @staticmethod
    def _get_container_entries(pose_metadata: dict) -> dict:
        """The metadata entries of the containers that carry the series."""
        return pose_metadata["PoseEstimations"]

    def _check_container(self, nwbfile, behavior_module, metadata: dict, container_entry: dict):
        """One container entry, its cross-referenced device and skeleton, and one series per keypoint."""
        from ndx_pose import PoseEstimation

        container_name = container_entry["name"]
        assert container_name in behavior_module.data_interfaces
        container = behavior_module.data_interfaces[container_name]
        assert isinstance(container, PoseEstimation)

        device_metadata_key = container_entry.get("device_metadata_key")
        if device_metadata_key is not None:
            assert metadata["Devices"][device_metadata_key]["name"] in nwbfile.devices

        self._check_container_fields_skeleton_and_series(
            behavior_module=behavior_module, metadata=metadata, container_entry=container_entry, container=container
        )

    def _check_container_fields_skeleton_and_series(
        self, behavior_module, metadata: dict, container_entry: dict, container
    ):
        """The fields, the skeleton and the series a ``PoseEstimation`` and a ``MultiCameraPoseEstimation`` share."""
        from ndx_pose import PoseEstimationSeries

        # Only fields the metadata actually carries are checked: the rest are left to ndx-pose's defaults
        # by the writer, so asserting on them here would be asserting on the extension.
        for field in ("description", "scorer", "source_software"):
            if container_entry.get(field) is not None:
                assert getattr(container, field) == container_entry[field]

        skeleton_metadata_key = container_entry.get("skeleton_metadata_key")
        if skeleton_metadata_key is not None:
            skeleton_entry = metadata["Pose"]["Skeletons"][skeleton_metadata_key]
            assert "Skeletons" in behavior_module.data_interfaces
            assert skeleton_entry["name"] in behavior_module["Skeletons"].skeletons
            assert container.skeleton.name == skeleton_entry["name"]
            assert container.skeleton.nodes[:].tolist() == list(skeleton_entry["nodes"])

        series_entries = container_entry["PoseEstimationSeries"]
        assert len(container.pose_estimation_series) == len(series_entries)
        for series_entry in series_entries.values():
            series_name = series_entry["name"]
            assert series_name in container.pose_estimation_series
            series = container.pose_estimation_series[series_name]
            assert isinstance(series, PoseEstimationSeries)

            # A regularly sampled series carries a rate and a starting time instead of an explicit
            # timestamps vector, so ask for the times either way.
            timestamps = series.get_timestamps()
            assert len(timestamps) > 0
            assert series.data.ndim == 2
            assert series.data.shape[0] == len(timestamps)


class MultiCameraPoseEstimationInterfaceTestMixin(PoseEstimationInterfaceTestMixin):
    """
    Generic class for testing any pose estimation interface that writes a ``MultiCameraPoseEstimation``.

    The series sit on the ``MultiCameraPoseEstimations`` entry, and each ``PoseEstimations`` entry it lists only
    links one camera, written inside the container without series.
    """

    # The acquisition setup the source records: each camera by name, with the ``CalibratedCamera`` fields of its
    # calibration (``intrinsic_matrix``, ``rotation_matrix``, ``translation_vector``, ``distortion_coefficients``),
    # ``{}`` for a camera without one. ``None`` for a source that records no cameras. NeuroConv writes the matrices in
    # the column-vector convention of OpenCV: a point ``X`` maps to camera coordinates as
    # ``rotation_matrix @ X + translation_vector``, and the last column of ``intrinsic_matrix`` holds the principal
    # point.
    expected_camera_setup: dict[str, dict] | None

    def check_read_nwb(self, nwbfile_path: str):
        """The parent's checks, and the interface's container links the cameras of the source, each with its
        calibration."""
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        metadata = _get_metadata_for_writing(self.interface)
        container_name = metadata["Pose"]["MultiCameraPoseEstimations"][self.interface.metadata_key]["name"]
        nwbfile = read_nwb(nwbfile_path)
        container = nwbfile.processing["behavior"][container_name]

        devices = {
            camera_pose_estimation.device.name: camera_pose_estimation.device
            for camera_pose_estimation in container.pose_estimations.values()
        }
        expected_camera_setup = self.expected_camera_setup if self.expected_camera_setup is not None else {}
        # The file keeps no order among the cameras, so they are compared as sets
        assert set(devices) == set(expected_camera_setup)
        for camera_name, expected_calibration in expected_camera_setup.items():
            device = devices[camera_name]
            # In the column-vector convention the last row of the intrinsic matrix is [0, 0, 1], while a matrix in
            # the row-vector convention carries the principal point there
            intrinsic_matrix = getattr(device, "intrinsic_matrix", None)
            if intrinsic_matrix is not None:
                assert_array_equal(intrinsic_matrix[2, :], [0.0, 0.0, 1.0])
            for field in ("intrinsic_matrix", "rotation_matrix", "translation_vector", "distortion_coefficients"):
                value = getattr(device, field, None)
                if field in expected_calibration:
                    # A calibration is estimated far more coarsely than one part in a billion, so this tolerance
                    # only absorbs the last-digit differences of values the interface computes, such as a rotation
                    # matrix from a rotation vector, and still fails on a wrong camera, field or transpose
                    assert_allclose(value[:], expected_calibration[field], rtol=1e-9, atol=1e-12)
                else:
                    # A field the source does not record is not written
                    assert value is None
        nwbfile.read_io.close()

    @staticmethod
    def _get_container_entries(pose_metadata: dict) -> dict:
        """The metadata entries of the containers that carry the series."""
        return pose_metadata["MultiCameraPoseEstimations"]

    def _check_container(self, nwbfile, behavior_module, metadata: dict, container_entry: dict):
        """One multi-camera container entry, its skeleton and series, and one per-camera ``PoseEstimation`` per
        listed camera, linking the camera's device with the calibration the metadata gives it."""
        from ndx_pose import MultiCameraPoseEstimation

        container_name = container_entry["name"]
        assert container_name in behavior_module.data_interfaces
        container = behavior_module.data_interfaces[container_name]
        assert isinstance(container, MultiCameraPoseEstimation)

        self._check_container_fields_skeleton_and_series(
            behavior_module=behavior_module, metadata=metadata, container_entry=container_entry, container=container
        )

        camera_metadata_keys = container_entry.get("pose_estimation_metadata_keys", [])
        assert len(container.pose_estimations) == len(camera_metadata_keys)
        for camera_metadata_key in camera_metadata_keys:
            camera_entry = metadata["Pose"]["PoseEstimations"][camera_metadata_key]
            device_entry = metadata["Devices"][camera_entry["device_metadata_key"]]
            device = container.pose_estimations[camera_entry["name"]].device
            assert device.name == device_entry["name"]
            assert device.name in nwbfile.devices
            if device_entry.get("type") is not None:
                assert type(device).__name__ == device_entry["type"]
            # Only the calibration fields the metadata carries are checked, as for the container fields
            for field in ("intrinsic_matrix", "rotation_matrix", "translation_vector"):
                if device_entry.get(field) is not None:
                    assert_array_equal(getattr(device, field)[:], device_entry[field])


class EthogramInterfaceTestMixin(DataInterfaceTestMixin):
    """Shared tests for the interfaces that write ``ndx-ethogram`` bouts described by an ``EthogramBouts`` entry.

    The interface's bouts entry is ``metadata["Behavior"]["EthogramBouts"][interface.metadata_key]``, and its
    ``ethogram_metadata_key`` names the catalogue's entry in ``metadata["Behavior"]["Ethograms"]``.
    ``check_read_nwb`` asserts that the written bouts and catalogue carry what those entries say. The links to a
    pose estimation and a video need another interface's object in the file, so each writer tests them in its
    own test file.
    """

    def check_read_nwb(self, nwbfile_path: str):
        """The bouts and their catalogue are written under the names and descriptions of their entries."""
        metadata = _get_metadata_for_writing(self.interface)
        bouts_entry = metadata["Behavior"]["EthogramBouts"][self.interface.metadata_key]
        catalogue_entry = metadata["Behavior"]["Ethograms"][bouts_entry["ethogram_metadata_key"]]
        # Bouts written into a shared table take its name and description from the table's entry.
        table_entry = bouts_entry
        if "bouts_table_metadata_key" in bouts_entry:
            table_entry = metadata["Behavior"]["BoutsTables"][bouts_entry["bouts_table_metadata_key"]]
        nwbfile = read_nwb(nwbfile_path)
        behavior_module = nwbfile.processing["behavior"]

        bouts = behavior_module[table_entry["name"]]
        catalogue = behavior_module[catalogue_entry["name"]]
        assert bouts.description == table_entry["description"]
        assert bouts.labeling_method == bouts_entry["labeling_method"]
        assert bouts.ethogram.name == catalogue_entry["name"]
        assert catalogue.description == catalogue_entry["description"]
        assert set(bouts["label"][:]) <= set(catalogue["behavior"][:])
        nwbfile.read_io.close()

    def test_metadata_propagation(self, setup_interface):
        """The names, descriptions, annotator and labeling method of the two entries reach the written objects."""
        metadata = _get_metadata_for_writing(self.interface)
        bouts_entry = metadata["Behavior"]["EthogramBouts"][self.interface.metadata_key]
        catalogue_entry = metadata["Behavior"]["Ethograms"][bouts_entry["ethogram_metadata_key"]]
        # Bouts written into a shared table take its name and description from the table's entry.
        table_entry = bouts_entry
        if "bouts_table_metadata_key" in bouts_entry:
            table_entry = metadata["Behavior"]["BoutsTables"][bouts_entry["bouts_table_metadata_key"]]
        table_entry.update(name="CustomBouts", description="Custom bouts description.")
        bouts_entry.update(annotator="A. Scorer", labeling_method="curated")
        catalogue_entry.update(name="CustomEthogram", description="Custom catalogue description.")

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        bouts = nwbfile.processing["behavior"]["CustomBouts"]
        assert bouts.description == "Custom bouts description."
        assert bouts.annotator == "A. Scorer"
        assert bouts.labeling_method == "curated"
        assert bouts.ethogram.name == "CustomEthogram"
        assert bouts.ethogram.description == "Custom catalogue description."


class FiberPhotometryInterfaceTestMixin(DataInterfaceTestMixin, TemporalAlignmentMixin):
    """Shared tests for single-series fiber photometry interfaces.

    This mixin is the contract between the *expected* values a child supplies by hand — the
    response-series data and its timing, which every child determines independently for its own
    format/file — and *how those values surface in the NWB file*, which is uniform across all
    interfaces built on ``BaseFiberPhotometryInterface`` and therefore lives here. A child only
    declares ``expected_response_series_data`` and the expected timing (``expected_rate`` +
    ``expected_starting_time`` for a regular series, or ``expected_timestamps`` for an irregular one);
    it does not reimplement ``check_read_nwb``. The response-series expectations are deliberately *not*
    derived from the interface's own reading methods (that would be circular); they are hand-supplied
    literals. The ``FiberPhotometryTable`` / device / indicator assertions instead validate the
    metadata → NWB mapping, and only run when the metadata actually carries a ``FiberPhotometryTable`` —
    with the bare default an interface writes a lone response series and nothing else. Format
    idiosyncrasies (e.g. where a session start time comes from) belong in a small dedicated override or
    unit test.
    """

    #: Hand-supplied expected samples of the written ``FiberPhotometryResponseSeries``. With a small
    #: ``stub_samples`` in ``conversion_options`` this is a short, readable literal.
    expected_response_series_data: np.ndarray
    #: Expected timing: set ``expected_rate`` + ``expected_starting_time`` for a regularly sampled
    #: series, or ``expected_timestamps`` for an irregular one.
    expected_starting_time: float | None = None
    expected_rate: float | None = None
    expected_timestamps: np.ndarray | None = None
    #: Expected ``unit`` of the written series. Unit is a property of the data (not editable metadata), set
    #: when the series is built; uncalibrated fiber photometry defaults to "a.u.".
    expected_unit: str = "a.u."

    def check_read_nwb(self, nwbfile_path: str):
        metadata = self.interface.get_metadata()
        fiber_photometry_metadata = metadata["FiberPhotometry"]
        nwbfile = read_nwb(nwbfile_path)
        self._check_response_series(nwbfile, fiber_photometry_metadata)
        # The provenance chain (table, devices, indicators) is only written when the metadata supplies
        # it; with the bare default a lone response series is a legal file, so only check what was asked.
        if "FiberPhotometryTable" in fiber_photometry_metadata:
            self._check_fiber_photometry_table(nwbfile, fiber_photometry_metadata)
            self._check_devices(nwbfile, metadata)
            self._check_indicators(nwbfile, fiber_photometry_metadata)
        nwbfile.read_io.close()

    def _check_response_series(self, nwbfile, fiber_photometry_metadata: dict):
        """The written response series must match the child's hand-supplied expected data and timing."""
        series_metadata = fiber_photometry_metadata[self.interface.metadata_key]
        series_name = series_metadata["name"]
        assert series_name in nwbfile.acquisition, f"'{series_name}' missing from acquisition."
        response_series = nwbfile.acquisition[series_name]

        assert response_series.unit == self.expected_unit
        assert_array_equal(response_series.data[:], self.expected_response_series_data)

        # A regular series is written as rate + starting_time; an irregular one as explicit timestamps.
        if self.expected_rate is not None:
            assert response_series.rate == pytest.approx(self.expected_rate)
            assert response_series.starting_time == pytest.approx(self.expected_starting_time)
        else:
            assert_array_equal(response_series.timestamps[:], self.expected_timestamps)

    def _check_fiber_photometry_table(self, nwbfile, fiber_photometry_metadata: dict):
        """One table row per metadata row, with the per-row scalar fields matching the metadata."""
        table = get_fiber_photometry_table(nwbfile)
        assert table is not None
        rows_metadata = list(fiber_photometry_metadata["FiberPhotometryTable"]["rows"].values())
        assert len(table) == len(rows_metadata)
        for row_index, row_metadata in enumerate(rows_metadata):
            assert table["location"][row_index] == row_metadata["location"]
            for wavelength_field in ("excitation_wavelength_in_nm", "emission_wavelength_in_nm"):
                assert_array_equal(table[wavelength_field][row_index], row_metadata[wavelength_field])

    def _check_devices(self, nwbfile, metadata: dict):
        """Every device model and device instance named in the top-level registry must be in the NWBFile."""
        for device_model_metadata in metadata.get("DeviceModels", {}).values():
            assert device_model_metadata["name"] in nwbfile.device_models
        for device_metadata in metadata.get("Devices", {}).values():
            assert device_metadata["name"] in nwbfile.devices

    def _check_indicators(self, nwbfile, fiber_photometry_metadata: dict):
        """Every indicator named in the metadata must be written to the FiberPhotometry lab metadata."""
        indicators = nwbfile.lab_meta_data["fiber_photometry"].fiber_photometry_indicators
        for indicator_metadata in fiber_photometry_metadata["FiberPhotometryIndicators"].values():
            assert indicator_metadata["name"] in indicators.indicators


class EventsInterfaceTestMixin(DataInterfaceTestMixin):
    """Shared tests for the interfaces built on ``BaseEventsInterface``.

    A subclass sets ``data_interface_cls`` and ``interface_kwargs`` and inherits the schema, metadata and
    round-trip tests of ``DataInterfaceTestMixin``. For each written table, ``expected_tables`` gives the
    ``row_count``, the ordered ``columns`` and the ``rows`` to check as tuples keyed by zero-based row index.
    List the first five rows, or all rows if there are fewer. Include a later row only when it shows
    something the first five miss, such as a pulse left open at a recording boundary.
    A subclass may also set ``event_names`` to write and check the tables under user-supplied names.
    """

    expected_event_sources: tuple[str, ...] | None = None

    expected_tables: dict[str, dict] | None = None

    #: ``event_type_id`` to ``event_name``. Empty means the interface's own names are written.
    event_names: dict[str, str] = {}

    def edit_metadata(self, metadata: dict) -> dict:
        event_types = metadata["Events"][self.interface.metadata_key]["event_types"]
        for event_type_id, event_name in self.event_names.items():
            event_types[event_type_id]["event_name"] = event_name
        return metadata

    def check_read_nwb(self, nwbfile_path: str):
        """The file holds the expected tables, and each type's rows carry the times ``get_event_times`` reports."""
        events_metadata = self.edit_metadata(_get_metadata_for_writing(self.interface))["Events"]
        event_types = events_metadata[self.interface.metadata_key]["event_types"]
        nwbfile = read_nwb(nwbfile_path)

        assert self.expected_tables is not None, f"{type(self).__name__} must set `expected_tables`."
        np.testing.assert_equal(set(nwbfile.events), set(self.expected_tables))
        for table_name, expected in self.expected_tables.items():
            table = nwbfile.events[table_name]
            assert isinstance(table, EventsTable), f"{table_name} is a {type(table).__name__}, expected EventsTable."
            np.testing.assert_equal(len(table), expected["row_count"], err_msg=f"{table_name} row count")
            np.testing.assert_equal(table.colnames, expected["columns"], err_msg=f"{table_name} columns")
            for row_index, expected_row in expected["rows"].items():
                written_row = tuple(table[column][row_index] for column in table.colnames)
                np.testing.assert_equal(written_row, expected_row, err_msg=f"{table_name} row {row_index}")

        for event_type_id in self.interface.get_event_type_ids():
            entry = event_types[event_type_id]

            # The table this type routes into, named the way the writer names it: a declared EventTables
            # entry, else the event_name of a type alone on its table, else the shared table_metadata_key.
            table_metadata_key = entry.get("table_metadata_key", event_type_id)
            declared_entry = events_metadata.get("EventTables", {}).get(table_metadata_key)
            sharing_the_table = [
                source_id
                for source_id, other_entry in event_types.items()
                if other_entry.get("table_metadata_key", source_id) == table_metadata_key
            ]
            if declared_entry is not None:
                table_name = declared_entry["table_name"]
            elif len(sharing_the_table) == 1:
                table_name = _to_events_table_name(entry["event_name"])
            else:
                table_name = _to_events_table_name(table_metadata_key)
            table = nwbfile.get_events_table(table_name)

            # In a shared table this type's rows are the ones labelled with its event_name, in the `label`
            # column of an EthogramEvents and the `event_type` column of any other table.
            type_column_name = "label" if type(table).__name__ == "EthogramEvents" else "event_type"
            rows = np.arange(len(table))
            if type_column_name in table.colnames:
                rows = np.flatnonzero(np.asarray(table[type_column_name][:]) == entry["event_name"])
            written_timestamps = np.asarray(table["timestamp"][:])[rows]

            assert_allclose(written_timestamps, self.interface.get_event_times(event_type_id))

        nwbfile.read_io.close()

    def test_event_source_discovery(self):
        assert self.expected_event_sources is not None, (
            f"{type(self).__name__} must set `expected_event_sources` to the source names in discovery order. "
            "Use () when the input declares no sources."
        )
        discover_sources = self.data_interface_cls.get_available_event_sources
        discovery_parameters = inspect.signature(discover_sources).parameters
        source_data = {key: value for key, value in self.interface_kwargs.items() if key in discovery_parameters}
        sources = discover_sources(**source_data)
        assert sources == list(self.expected_event_sources)


class EthogramEventsInterfaceTestMixin(EthogramInterfaceTestMixin, EventsInterfaceTestMixin):
    """Shared tests for the interfaces built on ``BaseEthogramEventsInterface``.

    Runs the checks of both mixins on the written file: the catalogue and the bouts as their entries describe them,
    and the ``EthogramEvents`` record with the times ``get_event_times`` reports.
    """

    def check_read_nwb(self, nwbfile_path: str):
        """The catalogue and the bouts carry what their entries say, and the events the times the interface reports."""
        EthogramInterfaceTestMixin.check_read_nwb(self, nwbfile_path=nwbfile_path)
        EventsInterfaceTestMixin.check_read_nwb(self, nwbfile_path=nwbfile_path)

    def test_temporal_alignment_set_times_reaches_the_nwbfile(self, setup_interface):
        """Every time the interface writes is replaced, except that a bout derived from events ends its kept
        duration after its new start.

        Overrides the shared check, which expects every written time to take the replacement. ``set_times`` keeps
        the durations of events, and the bouts of a manual scorer are the closed states of its events (linked
        through ``source_events``), so such a bout's ``stop_time`` is its replaced ``start_time`` plus the
        duration it had.
        """
        from ndx_ethogram import EthogramBouts

        shift = 1.5
        stretch = 2.0

        metadata = _get_metadata_for_writing(self.interface)
        metadata["NWBFile"].setdefault("session_start_time", datetime.now().astimezone())

        original_nwbfile = self.interface.create_nwbfile(metadata=metadata, **self.conversion_options)
        original_times = _get_nwbfile_times(original_nwbfile)
        original_durations = _get_nwbfile_durations(original_nwbfile)
        derived_stop_time_identifiers = {
            f"{table.parent.name}/{table.name}/stop_time"
            for table in original_nwbfile.objects.values()
            if isinstance(table, EthogramBouts) and table.source_events is not None
        }

        replaced_interface = self.data_interface_cls(**self.interface_kwargs)
        for key in replaced_interface.temporal_alignment.keys():
            time_bearing_object = replaced_interface.temporal_alignment[key]
            time_bearing_object.set_times(time_bearing_object.get_times() * stretch + shift)
        replaced_nwbfile = replaced_interface.create_nwbfile(metadata=metadata, **self.conversion_options)
        replaced_times = _get_nwbfile_times(replaced_nwbfile)
        replaced_durations = _get_nwbfile_durations(replaced_nwbfile)

        assert replaced_times.keys() == original_times.keys()
        for identifier, times in original_times.items():
            if identifier in derived_stop_time_identifiers:
                start_identifier = identifier.removesuffix("stop_time") + "start_time"
                bout_durations = times - original_times[start_identifier]
                expected_times = replaced_times[start_identifier] + bout_durations
            else:
                expected_times = times * stretch + shift
            assert_allclose(
                replaced_times[identifier],
                expected_times,
                rtol=0,
                atol=1e-9,
                err_msg=f"{identifier} was written but did not follow `set_times`",
            )

        assert replaced_durations.keys() == original_durations.keys()
        for identifier, durations in original_durations.items():
            assert_allclose(
                replaced_durations[identifier],
                durations,
                rtol=0,
                atol=1e-9,
                err_msg=f"{identifier} changed under `set_times`, which keeps the durations",
            )


class TimeSeriesInterfaceTestMixin(DataInterfaceTestMixin):
    """Shared tests for the interfaces that write their channels as ``TimeSeries``.

    A subclass sets ``data_interface_cls``, ``interface_kwargs`` and ``expected_time_series_names`` and inherits the
    schema, metadata and round-trip tests of ``DataInterfaceTestMixin``, with ``check_read_nwb`` asserting what is
    true of every such interface whatever it reads from: the series it writes carry the stated names, sit in the
    container the interface writes to, and hold data whose timing matches it. Nothing here reads the source, so a
    subclass that wants to pin the values of its fixture states them in its own ``check_read_nwb``, calling
    ``super().check_read_nwb`` first.
    """

    # Stated by each test class as a literal tuple. The names are what a user finds in the file, so the expected
    # value is never derived from the interface under test, which could not fail.
    expected_time_series_names: tuple[str, ...]

    def test_channels_to_include(self, setup_interface):
        channel_names = self.interface.get_channel_names()
        if len(channel_names) < 2:
            pytest.skip("An interface holding one channel has nothing to select")

        # Listed out of the source's order, since the written columns follow the list
        selected_channel_names = [channel_names[-1], channel_names[0]]
        interface_kwargs = {**self.interface_kwargs, "channels_to_include": selected_channel_names}
        interface = self.data_interface_cls(**interface_kwargs)

        assert interface.get_channel_names() == selected_channel_names
        metadata = _get_metadata_for_writing(interface)
        if "session_start_time" not in metadata["NWBFile"]:
            metadata["NWBFile"].update(session_start_time=datetime.now().astimezone())
        interface.create_nwbfile(metadata=metadata, stub_test=True, **self.conversion_options)

    def check_read_nwb(self, nwbfile_path: str):
        """The written series carry the expected names, in the interface's container, with data and timing."""
        nwbfile = read_nwb(nwbfile_path)

        # An interface that does not say where it writes writes to acquisition.
        parent_container = getattr(self.interface, "parent_container", "acquisition")
        container = getattr(nwbfile, parent_container)
        written_names = [
            name for name, neurodata_object in container.items() if isinstance(neurodata_object, TimeSeries)
        ]
        expected_names = sorted(self.expected_time_series_names)
        assert (
            sorted(written_names) == expected_names
        ), f"Wrote {sorted(written_names)} to {parent_container}, expected {expected_names}."

        for name in self.expected_time_series_names:
            time_series = container[name]
            number_of_samples = time_series.data.shape[0]
            assert number_of_samples > 0, f"{name} was written without data."
            if time_series.timestamps is not None:
                assert len(time_series.timestamps) == number_of_samples
            else:
                assert time_series.rate is not None, f"{name} has neither timestamps nor a rate."

        nwbfile.read_io.close()

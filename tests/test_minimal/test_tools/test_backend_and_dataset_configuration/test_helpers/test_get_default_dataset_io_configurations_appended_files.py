"""
Unit tests for `get_default_dataset_io_configurations` operating on already written files open in append mode.
Mostly testing that the right objects are skipped from identification as candidates for configuration.
"""

from pathlib import Path

import numpy as np
import pytest
from hdmf.common import VectorData
from hdmf.data_utils import DataChunkIterator
from pynwb import NWBHDF5IO, NWBFile
from pynwb.base import DynamicTable
from pynwb.testing.mock.base import mock_TimeSeries
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.tools.hdmf import SliceableDataChunkIterator
from neuroconv.tools.nwb_helpers import (
    HDF5DatasetIOConfiguration,
    ZarrDatasetIOConfiguration,
    configure_backend,
    get_default_backend_configuration,
    get_default_dataset_io_configurations,
)

# hdmf_zarr installs only on Python 3.12 and newer.
pytest.importorskip("hdmf_zarr")
from hdmf_zarr import NWBZarrIO


def generate_nwbfile_with_existing_time_series() -> NWBFile:
    nwbfile = mock_NWBFile()
    array = np.array([[1, 2, 3], [4, 5, 6]])
    time_series = mock_TimeSeries(name="ExistingTimeSeries", data=array)
    nwbfile.add_acquisition(time_series)
    return nwbfile


@pytest.fixture(scope="session")
def hdf5_nwbfile_path(tmpdir_factory):
    nwbfile_path = tmpdir_factory.mktemp("data").join("test_default_dataset_configurations_hdf5_nwbfile_.nwb")
    if not Path(nwbfile_path).exists():
        nwbfile = generate_nwbfile_with_existing_time_series()
        with NWBHDF5IO(path=str(nwbfile_path), mode="w") as io:
            io.write(nwbfile)
    return str(nwbfile_path)


@pytest.fixture(scope="session")
def zarr_nwbfile_path(tmpdir_factory):
    nwbfile_path = tmpdir_factory.mktemp("data").join("test_default_dataset_configurations_zarr_nwbfile.nwb.zarr")
    if not Path(nwbfile_path).exists():
        nwbfile = generate_nwbfile_with_existing_time_series()
        with NWBZarrIO(path=str(nwbfile_path), mode="w") as io:
            io.write(nwbfile)
    return str(nwbfile_path)


def test_unwrapped_time_series_hdf5(hdf5_nwbfile_path):
    array = np.array([[1, 2, 3], [4, 5, 6]])

    with NWBHDF5IO(path=hdf5_nwbfile_path, mode="a") as io:
        nwbfile = io.read()
        new_time_series = mock_TimeSeries(name="NewTimeSeries", data=array)
        nwbfile.add_acquisition(new_time_series)
        dataset_configurations = list(get_default_dataset_io_configurations(nwbfile=nwbfile, backend="hdf5"))

    assert len(dataset_configurations) == 1

    dataset_configuration = dataset_configurations[0]
    assert isinstance(dataset_configuration, HDF5DatasetIOConfiguration)
    assert dataset_configuration.object_id == new_time_series.object_id
    assert dataset_configuration.location_in_file == "acquisition/NewTimeSeries/data"
    assert dataset_configuration.full_shape == array.shape
    assert dataset_configuration.dtype == array.dtype
    assert dataset_configuration.chunk_shape == array.shape
    assert dataset_configuration.buffer_shape == array.shape
    assert dataset_configuration.compressors == ["gzip"]
    assert dataset_configuration.compressor_options is None


def test_unwrapped_time_series_zarr(zarr_nwbfile_path):
    array = np.array([[1, 2, 3], [4, 5, 6]])

    with NWBZarrIO(path=zarr_nwbfile_path, mode="a") as io:
        nwbfile = io.read()
        new_time_series = mock_TimeSeries(name="NewTimeSeries", data=array)
        nwbfile.add_acquisition(new_time_series)
        dataset_configurations = list(get_default_dataset_io_configurations(nwbfile=nwbfile, backend="zarr"))

    assert len(dataset_configurations) == 1

    dataset_configuration = dataset_configurations[0]
    assert isinstance(dataset_configuration, ZarrDatasetIOConfiguration)
    assert dataset_configuration.object_id == new_time_series.object_id
    assert dataset_configuration.location_in_file == "acquisition/NewTimeSeries/data"
    assert dataset_configuration.full_shape == array.shape
    assert dataset_configuration.dtype == array.dtype
    assert dataset_configuration.chunk_shape == array.shape
    assert dataset_configuration.buffer_shape == array.shape
    assert dataset_configuration.compressors == ["gzip"]
    assert dataset_configuration.compressor_options is None
    assert dataset_configuration.filters is None
    assert dataset_configuration.filter_options is None


def test_unwrapped_dynamic_table_hdf5(hdf5_nwbfile_path):
    array = np.array([0.1, 0.2, 0.3])

    with NWBHDF5IO(path=hdf5_nwbfile_path, mode="a") as io:
        nwbfile = io.read()
        column = VectorData(name="TestColumn", description="", data=array.squeeze())
        dynamic_table = DynamicTable(name="TestDynamicTable", description="", columns=[column])
        nwbfile.add_acquisition(dynamic_table)
        dataset_configurations = list(get_default_dataset_io_configurations(nwbfile=nwbfile, backend="hdf5"))

    assert len(dataset_configurations) == 1

    dataset_configuration = dataset_configurations[0]
    assert isinstance(dataset_configuration, HDF5DatasetIOConfiguration)
    assert dataset_configuration.object_id == column.object_id
    assert dataset_configuration.location_in_file == "acquisition/TestDynamicTable/TestColumn/data"
    assert dataset_configuration.full_shape == array.shape
    assert dataset_configuration.dtype == array.dtype
    assert dataset_configuration.chunk_shape == array.shape
    assert dataset_configuration.buffer_shape == array.shape
    assert dataset_configuration.compressors == ["gzip"]
    assert dataset_configuration.compressor_options is None


def test_unwrapped_dynamic_table_zarr(zarr_nwbfile_path):
    array = np.array([0.1, 0.2, 0.3])

    with NWBZarrIO(path=zarr_nwbfile_path, mode="a") as io:
        nwbfile = io.read()
        column = VectorData(name="TestColumn", description="", data=array.squeeze())
        dynamic_table = DynamicTable(name="TestDynamicTable", description="", columns=[column])
        nwbfile.add_acquisition(dynamic_table)
        dataset_configurations = list(get_default_dataset_io_configurations(nwbfile=nwbfile, backend="zarr"))

    assert len(dataset_configurations) == 1

    dataset_configuration = dataset_configurations[0]
    assert isinstance(dataset_configuration, ZarrDatasetIOConfiguration)
    assert dataset_configuration.object_id == column.object_id
    assert dataset_configuration.location_in_file == "acquisition/TestDynamicTable/TestColumn/data"
    assert dataset_configuration.full_shape == array.shape
    assert dataset_configuration.dtype == array.dtype
    assert dataset_configuration.chunk_shape == array.shape
    assert dataset_configuration.buffer_shape == array.shape
    assert dataset_configuration.compressors == ["gzip"]
    assert dataset_configuration.compressor_options is None
    assert dataset_configuration.filters is None
    assert dataset_configuration.filter_options is None


@pytest.mark.parametrize("iterator", [SliceableDataChunkIterator, DataChunkIterator])
@pytest.mark.parametrize("io_class, backend", [(NWBHDF5IO, "hdf5"), (NWBZarrIO, "zarr")])
def test_iterator_table_column_is_appended_with_its_values(tmp_path, iterator, io_class, backend):
    """See https://github.com/catalystneuro/neuroconv/issues/2415."""
    array = np.arange(1.0, 101.0)
    nwbfile_path = str(tmp_path / "test_append_iterator_table_column.nwb")
    with io_class(path=nwbfile_path, mode="w") as io:
        io.write(generate_nwbfile_with_existing_time_series())

    with io_class(path=nwbfile_path, mode="a") as io:
        nwbfile = io.read()
        column = VectorData(name="TestColumn", description="", data=iterator(data=array))
        nwbfile.add_acquisition(
            DynamicTable(name="TestDynamicTable", description="", columns=[column], id=list(range(len(array))))
        )
        backend_configuration = get_default_backend_configuration(nwbfile=nwbfile, backend=backend)
        configure_backend(nwbfile=nwbfile, backend_configuration=backend_configuration)
        io.write(nwbfile)

    with io_class(path=nwbfile_path, mode="r") as io:
        written_values = io.read().acquisition["TestDynamicTable"]["TestColumn"].data[:]
    np.testing.assert_array_equal(written_values, array)


def test_backend_auto_detected_from_appended_hdf5_file(hdf5_nwbfile_path):
    with NWBHDF5IO(path=hdf5_nwbfile_path, mode="a") as io:
        nwbfile = io.read()
        nwbfile.add_acquisition(mock_TimeSeries(name="AutoDetectedTimeSeries", data=np.array([[1, 2, 3]])))
        dataset_configurations = list(get_default_dataset_io_configurations(nwbfile=nwbfile, backend=None))

    assert len(dataset_configurations) == 1
    assert isinstance(dataset_configurations[0], HDF5DatasetIOConfiguration)


def test_backend_auto_detected_from_appended_zarr_file(zarr_nwbfile_path):
    with NWBZarrIO(path=zarr_nwbfile_path, mode="a") as io:
        nwbfile = io.read()
        nwbfile.add_acquisition(mock_TimeSeries(name="AutoDetectedTimeSeries", data=np.array([[1, 2, 3]])))
        dataset_configurations = list(get_default_dataset_io_configurations(nwbfile=nwbfile, backend=None))

    assert len(dataset_configurations) == 1
    assert isinstance(dataset_configurations[0], ZarrDatasetIOConfiguration)


def test_backend_required_for_in_memory_nwbfile():
    with pytest.raises(ValueError, match="was not read from an existing file"):
        list(get_default_dataset_io_configurations(nwbfile=mock_NWBFile(), backend=None))


@pytest.mark.parametrize("io_class, fixture_name", [(NWBHDF5IO, "hdf5_nwbfile_path"), (NWBZarrIO, "zarr_nwbfile_path")])
def test_backend_required_for_file_read_without_appending(io_class, fixture_name, request):
    nwbfile_path = request.getfixturevalue(fixture_name)
    with io_class(path=nwbfile_path, mode="r") as io:
        nwbfile = io.read()
        with pytest.raises(ValueError, match="without opening it for appending"):
            list(get_default_dataset_io_configurations(nwbfile=nwbfile, backend=None))

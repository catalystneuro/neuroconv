"""Contains core class definitions for the NWBConverter and ConverterPipe."""

import inspect
import json
from collections import Counter
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from jsonschema import validate
from pydantic import FilePath, validate_call
from pynwb import NWBFile

from ._temporal_alignment import _ConverterTemporalAlignment
from .basedatainterface import BaseDataInterface
from .tools.external_resources import add_external_resources_to_nwbfile
from .tools.nwb_helpers import (
    BACKEND_NWB_IO,
    HDF5BackendConfiguration,
    ZarrBackendConfiguration,
    configure_and_write_nwbfile,
    configure_backend,
    get_default_backend_configuration,
    get_default_nwbfile_metadata,
    make_nwbfile_from_metadata,
)
from .tools.nwb_helpers._metadata_and_file_helpers import (
    _fetch_backend_from_nwbfile_on_disk,
    _make_image_series_paths_relative_to_nwbfile,
)
from .utils import (
    dict_deep_update,
    fill_defaults,
    get_base_schema,
    load_dict_from_file,
    unroot_schema,
)
from .utils._metadata_translation import _translate_old_metadata
from .utils.dict import DeepDict
from .utils.json_schema import (
    _metadata_uses_old_list_format,
    _NWBConversionOptionsEncoder,
    _NWBSourceDataEncoder,
    validate_metadata,
)


def _embed_interface_schema(schema: dict, interface_name: str) -> dict:
    """Embed a source/options schema without losing its local reference scope."""
    embedded = unroot_schema(schema)
    # Pydantic emits local references to $defs. Keep definitions and give each
    # embedded resource its own URI so equal definition names cannot collide.
    # A nested converter is also a resource: its child URIs must resolve relative
    # to its own directory, not to the outer converter's directory.
    if any(key in schema for key in ("$defs", "definitions", "$id")):
        for key in ("$defs", "definitions"):
            if key in schema:
                embedded[key] = schema[key]
        embedded["$id"] = f"interface-{quote(interface_name, safe='')}/schema.json"
    return embedded


class NWBConverter:
    """Primary class for all NWB conversion classes."""

    display_name: str | None = None
    keywords: tuple[str] = tuple()
    associated_suffixes: tuple[str] = tuple()
    info: str | None = None

    data_interface_classes: dict[str, type[BaseDataInterface]] = {}

    @classmethod
    def get_source_schema(cls) -> dict:
        """
        Compile input schemas from each of the data interface classes.

        Returns
        -------
        dict
            The compiled source schema from all data interface classes.
        """
        source_schema = get_base_schema(
            root=True,
            id_="source.schema.json",
            title="Source data schema",
            description="Schema for the source data, files and directories",
            version="0.1.0",
        )
        for interface_name, data_interface in cls.data_interface_classes.items():
            source_schema["properties"].update(
                {interface_name: _embed_interface_schema(data_interface.get_source_schema(), interface_name)}
            )
        return source_schema

    @classmethod
    def validate_source(cls, source_data: dict[str, dict], verbose: bool = False):
        """Validate source_data against Converter source_schema."""
        cls._validate_source_data(source_data=source_data, verbose=verbose)

    def _validate_source_data(self, source_data: dict[str, dict], verbose: bool = False):

        # We do this to ensure that python objects are in string format for the JSON schema
        encoder = _NWBSourceDataEncoder()
        encoded_source_data = encoder.encode(source_data)
        decoded_source_data = json.loads(encoded_source_data)

        validate(instance=decoded_source_data, schema=self.get_source_schema())
        if verbose:
            print("Source data is valid!")

    @validate_call
    def __init__(self, source_data: dict[str, dict], verbose: bool = False):
        """
        Initialize an NWBConverter instance by validating the provided source data and
        dynamically instantiating the data interfaces on the source_data dictionary.

        Parameters
        ----------
        source_data : dict[str, dict]
            A dictionary where keys are interface names and values are the corresponding
            parameters required to initialize each data interface.
        verbose : bool, optional
            If True, enables verbose mode, by default False.
            This is propagated to the data interfaces.

        """
        self.verbose = verbose

        # Only initialize interfaces that are present in the source_data dictionary.
        # This enables the NWBConverter class to flexibly handle multi-session scenarios
        # by dynamically selecting only the interface names that are present in the source_data.
        available_interfaces = {name: cls for name, cls in self.data_interface_classes.items() if name in source_data}

        self.data_interface_objects: dict[str, BaseDataInterface] = {}
        for interface_name, interface_class in available_interfaces.items():
            interface_kwargs = source_data[interface_name]

            # Pass the verbose argument if the interface's constructor supports it.
            if "verbose" in inspect.signature(interface_class.__init__).parameters:
                interface_kwargs["verbose"] = verbose

            interface_instance = interface_class(**interface_kwargs)
            self.data_interface_objects[interface_name] = interface_instance

    @property
    def temporal_alignment(self) -> _ConverterTemporalAlignment:
        """The temporal alignment of this converter's children, indexed by their names in ``data_interface_objects``.

        ``converter.temporal_alignment[name]`` is that child's own ``temporal_alignment``, so indexing again reaches
        one time-bearing object of an interface, or a child of a nested converter. Children without temporal
        alignment are left out of ``keys()``.
        """
        return _ConverterTemporalAlignment(data_interface_objects=self.data_interface_objects)

    def get_metadata_schema(self) -> dict:
        """
        Compile metadata schemas from each of the data interface objects.

        Returns
        -------
        dict
            The compiled metadata schema from all data interface objects.
        """
        metadata_schema = load_dict_from_file(Path(__file__).parent / "schemas" / "base_metadata_schema.json")
        for data_interface in self.data_interface_objects.values():
            interface_schema = unroot_schema(data_interface.get_metadata_schema())
            metadata_schema = dict_deep_update(metadata_schema, interface_schema)

        default_values = self.get_metadata()
        fill_defaults(metadata_schema, default_values)
        return metadata_schema

    def get_metadata(self, *, use_new_metadata_format: bool = True) -> DeepDict:
        """
        Auto-fill as much of the metadata as possible. Must comply with metadata schema.

        Parameters
        ----------
        use_new_metadata_format : bool, default: True
            Ask each interface for the dict-based format. Interfaces that emit only that format ignore the
            argument, so a converter mixing the two kinds returns one consistently dict-based dictionary.

        Returns
        -------
        DeepDict
            The metadata dictionary containing auto-filled metadata from all interfaces.
        """
        metadata = get_default_nwbfile_metadata()
        for interface in self.data_interface_objects.values():
            interface_metadata = self._get_interface_metadata(
                interface=interface, use_new_metadata_format=use_new_metadata_format
            )
            metadata = dict_deep_update(metadata, interface_metadata)
        return metadata

    @staticmethod
    def _get_interface_metadata(interface, *, use_new_metadata_format: bool) -> DeepDict:
        """Ask an interface for a format it understands: only some of them take the argument."""
        takes_the_argument = "use_new_metadata_format" in inspect.signature(interface.get_metadata).parameters
        if takes_the_argument:
            return interface.get_metadata(use_new_metadata_format=use_new_metadata_format)
        return interface.get_metadata()

    def _get_metadata_for_writing(self) -> DeepDict:
        """
        Return the metadata used when the caller passes none.

        Transitional, and the converter twin of ``BaseDataInterface._get_metadata_for_writing``: converters
        that override ``get_metadata`` without the argument (``MiniscopeConverter``, for one) are asked
        plainly.

        Remove this method, and the signature check in ``_get_interface_metadata``, when the old
        list-based format is removed: every ``get_metadata`` returns the dict format by then and the
        callers go back to ``metadata or self.get_metadata()``.
        """
        return self._get_interface_metadata(interface=self, use_new_metadata_format=True)

    def _get_metadata_schema_for_old_list_format(self) -> dict:
        """Merge the schemas the interfaces use for the old list-based format (see ``BaseDataInterface``)."""
        metadata_schema = load_dict_from_file(Path(__file__).parent / "schemas" / "base_metadata_schema.json")
        for data_interface in self.data_interface_objects.values():
            interface_schema = unroot_schema(data_interface._get_metadata_schema_for_old_list_format())
            metadata_schema = dict_deep_update(metadata_schema, interface_schema)
        return metadata_schema

    def validate_metadata(self, metadata: dict[str, dict], append_mode: bool = False):
        """Validate metadata against Converter metadata_schema."""
        # See ``BaseDataInterface.validate_metadata``: converted before checking, so validation sees one
        # shape, and the conversion is thrown away rather than passed on.
        metadata = _translate_old_metadata(metadata)

        if _metadata_uses_old_list_format(metadata):
            metadata_schema = self._get_metadata_schema_for_old_list_format()
        else:
            metadata_schema = self.get_metadata_schema()

        if append_mode:
            # Eliminate required from NWBFile
            nwbfile_schema = metadata_schema["properties"]["NWBFile"]
            nwbfile_schema.pop("required", None)

        validate_metadata(metadata=metadata, schema=metadata_schema)
        if self.verbose:
            print("Metadata is valid!")

    def get_conversion_options_schema(self) -> dict:
        """
        Compile conversion option schemas from each of the data interface classes.

        Returns
        -------
        dict
            The compiled conversion options schema from all data interface classes.
        """
        conversion_options_schema = get_base_schema(
            root=True,
            id_="conversion_options.schema.json",
            title="Conversion options schema",
            description="Schema for the conversion options",
            version="0.1.0",
        )
        for interface_name, data_interface in self.data_interface_objects.items():
            conversion_options_schema["properties"].update(
                {
                    interface_name: _embed_interface_schema(
                        data_interface.get_conversion_options_schema(), interface_name
                    )
                }
            )

        return conversion_options_schema

    def validate_conversion_options(self, conversion_options: dict[str, dict]):
        """Validate conversion_options against Converter conversion_options_schema."""

        conversion_options = conversion_options or dict()

        # We do this to ensure that python objects are in string format for the JSON schema
        encoded_conversion_options = _NWBConversionOptionsEncoder().encode(conversion_options)
        decoded_conversion_options = json.loads(encoded_conversion_options)

        validate(instance=decoded_conversion_options, schema=self.get_conversion_options_schema())
        if self.verbose:
            print("conversion_options is valid!")

    def create_nwbfile(self, metadata: dict | None = None, conversion_options: dict | None = None) -> NWBFile:
        """
        Create and return an in-memory pynwb.NWBFile object with the conversion data added to it.

        Parameters
        ----------
        metadata : dict, optional
            Metadata dictionary with information used to create the NWBFile.
        conversion_options : dict, optional
            Similar to source_data, a dictionary containing keywords for each interface for which non-default
            conversion specification is requested.

        Returns
        -------
        nwbfile : pynwb.NWBFile
            The in-memory object with this interface's data added to it.
        """
        if metadata is None:
            metadata = self.get_metadata()

        nwbfile = make_nwbfile_from_metadata(metadata=metadata)
        self.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata, conversion_options=conversion_options)
        return nwbfile

    def add_to_nwbfile(self, nwbfile: NWBFile, metadata: dict | None = None, conversion_options: dict | None = None):
        """
        Add data from the instantiated data interfaces to the given NWBFile.

        Parameters
        ----------
        nwbfile : NWBFile
            The NWB file object to which the data from the data interfaces will be added.
        metadata : dict
            The metadata dictionary that contains information used to describe the data.
        conversion_options : dict, optional
            A dictionary containing conversion options for each interface, where non-default behavior is requested.
            Each key corresponds to a data interface name, and the values are dictionaries with options for that interface.
            By default, None.
        """

        metadata = metadata or self._get_metadata_for_writing()

        conversion_options = conversion_options or dict()

        def add_commanded_voltages(converter, options):
            for child_name, child in converter.data_interface_objects.items():
                child_options = options.get(child_name, {})
                if isinstance(child, NWBConverter):
                    add_commanded_voltages(child, child_options)
                elif (write_drives := getattr(child, "_add_commanded_voltage_series", None)) is not None:
                    drive_options = {
                        key: child_options[key]
                        for key in ("stub_test", "stub_samples", "always_write_timestamps")
                        if key in child_options
                    }
                    write_drives(nwbfile=nwbfile, metadata=metadata, **drive_options)

        add_commanded_voltages(self, conversion_options)
        for child_name, child in self.data_interface_objects.items():
            child_options = conversion_options.get(child_name, dict())
            if isinstance(child, NWBConverter):
                # A nested converter takes its options as one mapping keyed by its own children's names,
                # not unpacked into keyword arguments the way a data interface does.
                child.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata, conversion_options=child_options)
            else:
                child.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata, **child_options)

    def run_conversion(
        self,
        nwbfile_path: FilePath,
        nwbfile: NWBFile | None = None,
        metadata: dict | None = None,
        overwrite: bool = False,
        backend: Literal["hdf5", "zarr"] | None = None,
        backend_configuration: HDF5BackendConfiguration | ZarrBackendConfiguration | None = None,
        conversion_options: dict | None = None,
        append_on_disk_nwbfile: bool = False,
    ) -> None:
        """
        Run the NWB conversion over all the instantiated data interfaces.

        Parameters
        ----------
        nwbfile_path : FilePath
            Path for where to write or load (if overwrite=False) the NWBFile.
            If specified, the context will always write to this location.
        nwbfile : NWBFile, optional
            An in-memory NWBFile object. If provided, this conversion's interfaces add their data to
            it rather than a new file being created; the file still needs `nwbfile_path` to be written.
        metadata : dict, optional
            Metadata dictionary with information used to create the NWBFile when one does not exist or overwrite=True.
        overwrite : bool, default: False
            Whether to overwrite the NWBFile if one exists at the nwbfile_path.
            The default is False (append mode).
        backend : {"hdf5", "zarr"}, optional
            The type of backend to use when writing the file.
            If a `backend_configuration` is not specified, the default type will be "hdf5".
            If a `backend_configuration` is specified, then the type will be auto-detected.
        backend_configuration : HDF5BackendConfiguration or ZarrBackendConfiguration, optional
            The configuration model to use when configuring the datasets for this backend.
            To customize, call the `.get_default_backend_configuration(...)` method, modify the returned
            BackendConfiguration object, and pass that instead.
            Otherwise, all datasets will use default configuration settings.
            Cannot be combined with `nwbfile` or `append_on_disk_nwbfile=True`.
        conversion_options : dict, optional
            Similar to source_data, a dictionary containing keywords for each interface for which non-default
            conversion specification is requested.
        append_on_disk_nwbfile : bool, default: False
            Whether to append to an existing NWBFile on disk. If True, the `nwbfile` parameter must be None.
            This is useful for appending data to an existing file without overwriting it.
        """

        appending_to_in_memory_nwbfile = nwbfile is not None
        file_initially_exists = Path(nwbfile_path).exists() if nwbfile_path is not None else False
        allowed_to_modify_existing = overwrite or append_on_disk_nwbfile

        if file_initially_exists and not allowed_to_modify_existing:
            raise ValueError(
                f"The file at {nwbfile_path} already exists. Set overwrite=True to overwrite the existing file "
                "or append_on_disk_nwbfile=True to append to the existing file."
            )

        if append_on_disk_nwbfile and appending_to_in_memory_nwbfile:
            raise ValueError(
                "Cannot append to an existing file while also providing an in-memory NWBFile. "
                "Either set overwrite=True to replace the existing file, or remove the nwbfile parameter to append to the existing file on disk."
            )

        if backend_configuration is not None and appending_to_in_memory_nwbfile:
            raise ValueError(
                "Cannot provide a backend_configuration while also providing an in-memory NWBFile. This "
                "conversion's data is added to that file before it is written, so a configuration built from "
                "it beforehand does not describe the file being written. Add this conversion with "
                "add_to_nwbfile, derive the configuration from the result, and write it with "
                "configure_and_write_nwbfile."
            )

        if backend_configuration is not None and append_on_disk_nwbfile:
            raise ValueError(
                "Cannot provide a backend_configuration while also appending to an existing file on disk. "
                "The file is read and this conversion's data added to it before it is configured, so a "
                "configuration built beforehand does not describe the file being written. Specify `backend` "
                "instead, which derives the configuration after the data is added."
            )

        if metadata is None:
            metadata = self._get_metadata_for_writing()

        self.validate_metadata(metadata=metadata, append_mode=append_on_disk_nwbfile)
        self.validate_conversion_options(conversion_options=conversion_options)
        self.temporally_align_data_interfaces(metadata=metadata, conversion_options=conversion_options)

        writing_new_file = not append_on_disk_nwbfile

        if writing_new_file:
            self._write_nwbfile(
                nwbfile_path=nwbfile_path,
                nwbfile=nwbfile,
                metadata=metadata,
                backend=backend,
                backend_configuration=backend_configuration,
                conversion_options=conversion_options,
            )
        else:
            self._append_nwbfile(
                nwbfile_path=nwbfile_path,
                metadata=metadata,
                backend=backend,
                backend_configuration=backend_configuration,
                conversion_options=conversion_options,
            )

    def _write_nwbfile(
        self,
        nwbfile_path: FilePath,
        nwbfile: NWBFile | None,
        metadata: dict,
        backend: Literal["hdf5", "zarr"],
        backend_configuration: dict,
        conversion_options: dict,
    ) -> None:
        """
        Write NWBFile to a file path on disk.

        Private helper method for run_conversion in write mode.
        Creates a new NWBFile or uses provided one, annotates it with the HERD terms in the metadata,
        then writes to disk.
        """
        if nwbfile is not None:
            self.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata, conversion_options=conversion_options)
        else:
            nwbfile = self.create_nwbfile(metadata=metadata, conversion_options=conversion_options)

        configure_and_write_nwbfile(
            nwbfile=nwbfile,
            nwbfile_path=nwbfile_path,
            backend=backend,
            backend_configuration=backend_configuration,
            metadata=metadata,
        )

    def _append_nwbfile(
        self,
        nwbfile_path: FilePath,
        metadata: dict,
        backend: Literal["hdf5", "zarr"],
        backend_configuration: dict,
        conversion_options: dict,
    ) -> None:
        """
        Append data to an existing NWB file.

        Private helper method for run_conversion in append mode.
        Reads existing file, adds interface data, annotates it with the HERD terms in the metadata,
        and writes back.
        """
        backend = _fetch_backend_from_nwbfile_on_disk(
            nwbfile_path=nwbfile_path, backend=backend, backend_configuration=backend_configuration
        )
        IO = BACKEND_NWB_IO[backend]

        with IO(path=str(nwbfile_path), mode="r+", load_namespaces=True) as io:
            nwbfile = io.read()

            self.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata, conversion_options=conversion_options)

            # Before the backend configuration, so the HERD tables are configured like everything else.
            add_external_resources_to_nwbfile(nwbfile, metadata=metadata)

            if backend_configuration is None:
                backend_configuration = self.get_default_backend_configuration(nwbfile=nwbfile, backend=backend)

            configure_backend(nwbfile=nwbfile, backend_configuration=backend_configuration)
            _make_image_series_paths_relative_to_nwbfile(nwbfile=nwbfile, nwbfile_path=nwbfile_path)

            io.write(nwbfile)

    def temporally_align_data_interfaces(self, metadata: dict | None = None, conversion_options: dict | None = None):
        """Override this method to implement custom alignment."""
        pass

    @staticmethod
    def get_default_backend_configuration(
        nwbfile: NWBFile,
        backend: Literal["hdf5", "zarr"] = "hdf5",
    ) -> HDF5BackendConfiguration | ZarrBackendConfiguration:
        """
        Fill and return a default backend configuration to serve as a starting point for further customization.

        Parameters
        ----------
        nwbfile : pynwb.NWBFile
            The in-memory object with this interface's data already added to it.
        backend : "hdf5" or "zarr", default: "hdf5"
            The type of backend to use when creating the file.

        Returns
        -------
        HDF5BackendConfiguration | ZarrBackendConfiguration
            The default configuration for the specified backend type.
        """
        return get_default_backend_configuration(nwbfile=nwbfile, backend=backend)


class ConverterPipe(NWBConverter):
    """Takes a list or dict of pre-initialized interfaces as arguments to build an NWBConverter class."""

    @classmethod
    def get_source_schema(cls) -> dict:
        raise NotImplementedError("Source data not available with previously initialized classes.")

    @classmethod
    def validate_source(cls):
        raise NotImplementedError("Source data not available with previously initialized classes.")

    def __init__(self, data_interfaces: list[BaseDataInterface] | dict[str, BaseDataInterface], verbose=False):
        self.verbose = verbose
        if isinstance(data_interfaces, (list, tuple)):
            # Create unique names for each interface
            counter = {interface.__class__.__name__: 0 for interface in data_interfaces}
            total_counts = Counter([interface.__class__.__name__ for interface in data_interfaces])
            self.data_interface_objects = dict()
            for interface in data_interfaces:
                class_name = interface.__class__.__name__
                counter[class_name] += 1
                unique_signature = f"{counter[class_name]:03}" if total_counts[class_name] > 1 else ""
                interface_name = f"{class_name}{unique_signature}"
                self.data_interface_objects[interface_name] = interface
        elif isinstance(data_interfaces, dict):
            self.data_interface_objects = data_interfaces
        else:
            raise TypeError(
                "`data_interfaces` must be a list of interfaces, or a dict mapping names to interfaces, "
                f"not {type(data_interfaces).__name__}."
            )

        self.data_interface_classes = {
            name: interface.__class__ for name, interface in self.data_interface_objects.items()
        }

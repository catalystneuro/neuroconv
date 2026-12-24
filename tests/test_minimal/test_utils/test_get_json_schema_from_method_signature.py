import inspect
import types
from pathlib import Path
from typing import Literal

import pytest
from jsonschema import validate
from pydantic import DirectoryPath, FilePath
from pynwb import NWBFile

from neuroconv.datainterfaces import AlphaOmegaRecordingInterface
from neuroconv.tools.importing import get_package_version
from neuroconv.utils import ArrayType, DeepDict, get_json_schema_from_method_signature


def test_get_json_schema_from_method_signature_basic():
    def basic_method(
        integer: int,
        floating: float,
        string_or_path: Path | str,
        boolean: bool,
        literal: Literal["a", "b", "c"],
        dictionary: dict[str, str],
        string_with_default: str = "hi",
        optional_dictionary: dict[str, str] | None = None,
    ):
        pass

    test_json_schema = get_json_schema_from_method_signature(method=basic_method)
    expected_json_schema = {
        "additionalProperties": False,
        "properties": {
            "boolean": {"type": "boolean"},
            "dictionary": {"additionalProperties": {"type": "string"}, "type": "object"},
            "floating": {"type": "number"},
            "integer": {"type": "integer"},
            "literal": {"enum": ["a", "b", "c"], "type": "string"},
            "optional_dictionary": {
                "anyOf": [{"additionalProperties": {"type": "string"}, "type": "object"}, {"type": "null"}],
                "default": None,
            },
            "string_or_path": {"anyOf": [{"format": "path", "type": "string"}, {"type": "string"}]},
            "string_with_default": {"default": "hi", "type": "string"},
        },
        "required": ["integer", "floating", "string_or_path", "boolean", "literal", "dictionary"],
        "type": "object",
    }

    assert test_json_schema == expected_json_schema


def test_get_json_schema_from_method_signature_advanced():
    """
    These are annotations newly supported by the Pydantic-based inference.

    They should also be compatible with __future__.annotations for SpikeInterface.
    """

    # Using Python 3.10 syntax for type annotations
    def advanced_method(
        old_list_of_strings: list[str],
        new_list_of_strings: list[str],
        old_dict_of_ints: dict[str, int],
        new_dict_of_ints: dict[str, int],
        nested_list_of_strings: list[list[str]],
        array_type: ArrayType,
        # more_nested_list_of_strings: list[list[list[str]]],
        # pathalogical_case: list[dict[str | int | None, list[dict[str, list[Literal["a", "b"] | None]] | None]]],],
    ):
        pass

    test_json_schema = get_json_schema_from_method_signature(method=advanced_method)
    expected_json_schema = {
        "additionalProperties": False,
        "properties": {
            "array_type": {"items": {}, "type": "array"},
            "nested_list_of_strings": {"items": {"items": {"type": "string"}, "type": "array"}, "type": "array"},
            "new_dict_of_ints": {"additionalProperties": {"type": "integer"}, "type": "object"},
            "new_list_of_strings": {"items": {"type": "string"}, "type": "array"},
            "old_dict_of_ints": {"additionalProperties": {"type": "integer"}, "type": "object"},
            "old_list_of_strings": {"items": {"type": "string"}, "type": "array"},
        },
        "required": [
            "old_list_of_strings",
            "new_list_of_strings",
            "old_dict_of_ints",
            "new_dict_of_ints",
            "nested_list_of_strings",
            "array_type",
        ],
        "type": "object",
    }

    assert test_json_schema == expected_json_schema


def test_get_json_schema_from_method_signature_exclude():
    def basic_method(
        integer_to_keep: int,
        floating_to_ignore: float,
    ):
        pass

    test_exclude = ["string_with_default", "floating"]
    test_json_schema = get_json_schema_from_method_signature(method=basic_method, exclude=test_exclude)
    expected_json_schema = {
        "additionalProperties": False,
        "properties": {"floating_to_ignore": {"type": "number"}, "integer_to_keep": {"type": "integer"}},
        "required": ["integer_to_keep", "floating_to_ignore"],
        "type": "object",
    }

    assert test_json_schema == expected_json_schema


def test_get_json_schema_from_method_signature_leaves_exclude_alone():
    def basic_method(integer_to_keep: int, floating_to_ignore: float):
        pass

    test_exclude = ["floating_to_ignore"]
    get_json_schema_from_method_signature(method=basic_method, exclude=test_exclude)

    assert test_exclude == ["floating_to_ignore"]


def test_get_json_schema_from_method_signature_init():
    """Test that 'self' is automatically skipped."""

    class TestClass:
        def __init__(
            self,
            file_path: FilePath,
            folder_path: DirectoryPath,
            old_annotation_1: str,
            old_annotation_2: Path,
            old_annotation_3: str | Path,
        ):
            pass

    test_json_schema = get_json_schema_from_method_signature(method=TestClass.__init__)
    expected_json_schema = {
        "additionalProperties": False,
        "properties": {
            "file_path": {"format": "file-path", "type": "string"},
            "folder_path": {"format": "directory-path", "type": "string"},
            "old_annotation_1": {"type": "string"},
            "old_annotation_2": {"format": "path", "type": "string"},
            "old_annotation_3": {"anyOf": [{"type": "string"}, {"format": "path", "type": "string"}]},
        },
        "required": ["file_path", "folder_path", "old_annotation_1", "old_annotation_2", "old_annotation_3"],
        "type": "object",
    }

    assert test_json_schema == expected_json_schema


def test_get_json_schema_from_method_signature_class_static():
    """Ensuring that signature assembly prior to passing to Pydantic is not affected by bound or static methods."""

    class TestClass:

        @staticmethod
        def test_static_method(integer: int, string: str, boolean: bool):
            pass

    test_json_schema = get_json_schema_from_method_signature(method=TestClass.test_static_method)
    expected_json_schema = {
        "additionalProperties": False,
        "properties": {
            "boolean": {"type": "boolean"},
            "integer": {"type": "integer"},
            "string": {"type": "string"},
        },
        "required": ["integer", "string", "boolean"],
        "type": "object",
    }

    assert test_json_schema == expected_json_schema


def test_get_json_schema_from_method_signature_class_method():
    """Test that 'cls' is automatically skipped."""

    class TestClass:

        @classmethod
        def some_class_method(cls, integer: int, string: str, boolean: bool):
            pass

    test_json_schema = get_json_schema_from_method_signature(method=TestClass.some_class_method)
    expected_json_schema = {
        "additionalProperties": False,
        "properties": {
            "boolean": {"type": "boolean"},
            "integer": {"type": "integer"},
            "string": {"type": "string"},
        },
        "required": ["integer", "string", "boolean"],
        "type": "object",
    }

    assert test_json_schema == expected_json_schema


def test_get_json_schema_from_method_signature_with_kwargs():
    def method_with_kwargs(integer: int, **kwargs):
        pass

    test_json_schema = get_json_schema_from_method_signature(method=method_with_kwargs)
    expected_json_schema = {
        "additionalProperties": True,
        "properties": {"integer": {"type": "integer"}},
        "required": ["integer"],
        "type": "object",
    }

    assert test_json_schema == expected_json_schema


def test_get_json_schema_from_example_data_interface():
    test_json_schema = get_json_schema_from_method_signature(AlphaOmegaRecordingInterface.__init__)
    expected_json_schema = {
        "properties": {
            "folder_path": {
                "format": "directory-path",
                "type": "string",
                "description": "Path to the folder of .mpx files.",
            },
            "verbose": {"default": False, "type": "boolean", "description": "Allows verbose.\nDefault is False."},
            "es_key": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
            "metadata_key": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "description": (
                    "Key that indexes this interface's entries in the dict-based metadata. Defaults to\n"
                    '``"alpha_omega_recording"``.'
                ),
            },
            "channels_to_exclude": {
                "anyOf": [{"items": {}, "type": "array"}, {"type": "null"}],
                "default": None,
                "description": (
                    "Channels to leave out, by the ids in ``channel_ids``. Every other channel is converted. A name "
                    "that\nis not one of the interface's channels raises."
                ),
            },
        },
        "required": ["folder_path"],
        "type": "object",
        "additionalProperties": False,
    }

    assert test_json_schema == expected_json_schema


def test_fix_to_358():
    """Testing a fix to problem in https://github.com/catalystneuro/neuroconv/issues/358."""

    class Test358:
        def add_to_nwbfile(
            self,
            metadata: dict | None = None,
            tag: str = "trials",
            column_name_mapping: dict[str, str] | None = None,
            column_descriptions: dict[str, str] | None = None,
        ):
            pass

    test_conversion_options_schema = get_json_schema_from_method_signature(method=Test358.add_to_nwbfile)

    from packaging import version

    pydantic_version = get_package_version("pydantic")

    if pydantic_version >= version.parse("2.11"):

        expected_conversion_options_schema = {
            "properties": {
                "metadata": {
                    "anyOf": [{"additionalProperties": True, "type": "object"}, {"type": "null"}],
                    "default": None,
                },
                "tag": {"default": "trials", "type": "string"},
                "column_name_mapping": {
                    "anyOf": [{"additionalProperties": {"type": "string"}, "type": "object"}, {"type": "null"}],
                    "default": None,
                },
                "column_descriptions": {
                    "anyOf": [{"additionalProperties": {"type": "string"}, "type": "object"}, {"type": "null"}],
                    "default": None,
                },
            },
            "type": "object",
            "additionalProperties": False,
        }

    else:
        expected_conversion_options_schema = {
            "properties": {
                "metadata": {"anyOf": [{"type": "object"}, {"type": "null"}], "default": None},
                "tag": {"default": "trials", "type": "string"},
                "column_name_mapping": {
                    "anyOf": [{"additionalProperties": {"type": "string"}, "type": "object"}, {"type": "null"}],
                    "default": None,
                },
                "column_descriptions": {
                    "anyOf": [{"additionalProperties": {"type": "string"}, "type": "object"}, {"type": "null"}],
                    "default": None,
                },
            },
            "type": "object",
            "additionalProperties": False,
        }

    assert test_conversion_options_schema == expected_conversion_options_schema

    # Validation used to fail due to lack of Dict[str, str] support
    test_conversion_options = dict(column_name_mapping=dict(condition="cond"))
    validate(instance=test_conversion_options, schema=test_conversion_options_schema)


def test_get_json_schema_from_method_signature_simple_docstring():
    def method_with_docstring(integer: int):
        """
        This is a simple docstring.

        Parameters
        ----------
        integer : int
            This is an integer.
        """
        pass

    test_json_schema = get_json_schema_from_method_signature(method=method_with_docstring)
    expected_json_schema = {
        "additionalProperties": False,
        "properties": {"integer": {"description": "This is an integer.", "type": "integer"}},
        "required": ["integer"],
        "type": "object",
    }

    assert test_json_schema == expected_json_schema


def test_get_json_schema_from_method_signature_docstring_warning():
    def method_with_typo_in_docstring(integer: int):
        """
        This is a docstring with a typo in the argument name.

        Parameters
        ----------
        integ : int
            This is an integer.
        """
        pass

    with pytest.warns(expected_warning=UserWarning) as warning_info:
        test_json_schema = get_json_schema_from_method_signature(method=method_with_typo_in_docstring)

    expected_warning_message = (
        "The argument_name 'integ' from the docstring of method 'method_with_typo_in_docstring' does not occur in "
        "the signature, possibly due to a typo."
    )
    # pytest.warns records every warning raised in the block, including unrelated ones from other tests
    warning_messages = [str(record.message) for record in warning_info]
    assert warning_messages.count(expected_warning_message) == 1

    expected_json_schema = {
        "properties": {"integer": {"type": "integer"}},
        "required": ["integer"],
        "type": "object",
        "additionalProperties": False,
    }

    assert test_json_schema == expected_json_schema


def test_get_json_schema_from_method_signature_docstring_warning_with_exclusions():
    def method_with_typo_in_docstring_and_exclusions(integer: int, nwbfile: NWBFile, metadata: DeepDict):
        """
        This is a docstring with a typo in the argument name.

        Parameters
        ----------
        integ : int
            This is an integer.
        nwbfile : pynwb.NWBFile
            An in-memory NWBFile object.
        metadata : neuroconv.utils.DeepDict
            A dictionary-like object that allows for deep access and modification.
        """
        pass

    with pytest.warns(expected_warning=UserWarning) as warning_info:
        test_json_schema = get_json_schema_from_method_signature(
            method=method_with_typo_in_docstring_and_exclusions, exclude=["nwbfile", "metadata"]
        )

    expected_warning_message = (
        "The argument_name 'integ' from the docstring of method 'method_with_typo_in_docstring_and_exclusions' "
        "does not occur in the signature, possibly due to a typo."
    )
    warning_messages = [str(record.message) for record in warning_info]
    assert warning_messages.count(expected_warning_message) == 1

    expected_json_schema = {
        "properties": {"integer": {"type": "integer"}},
        "required": ["integer"],
        "type": "object",
        "additionalProperties": False,
    }

    assert test_json_schema == expected_json_schema


def test_get_json_schema_from_method_signature_docstring_warning_from_bound_method():
    class TestClass:
        def test_bound_method(self, integer: int):
            """
            This is a docstring with a typo in the argument name.

            Parameters
            ----------
            integ : int
                This is an integer.
            """
            pass

    with pytest.warns(expected_warning=UserWarning) as warning_info:
        test_json_schema = get_json_schema_from_method_signature(method=TestClass.test_bound_method)

    expected_warning_message = (
        "The argument_name 'integ' from the docstring of method 'TestClass.test_bound_method' does not occur in the "
        "signature, possibly due to a typo."
    )
    warning_messages = [str(record.message) for record in warning_info]
    assert warning_messages.count(expected_warning_message) == 1

    expected_json_schema = {
        "properties": {"integer": {"type": "integer"}},
        "required": ["integer"],
        "type": "object",
        "additionalProperties": False,
    }

    assert test_json_schema == expected_json_schema


def test_get_json_schema_from_method_signature_docstring_warning_from_class_method():
    class TestClass:
        @classmethod
        def test_class_method(self, integer: int):
            """
            This is a docstring with a typo in the argument name.

            Parameters
            ----------
            integ : int
                This is an integer.
            """
            pass

    with pytest.warns(expected_warning=UserWarning) as warning_info:
        test_json_schema = get_json_schema_from_method_signature(method=TestClass.test_class_method)

    expected_warning_message = (
        "The argument_name 'integ' from the docstring of method 'TestClass.test_class_method' does not occur in the "
        "signature, possibly due to a typo."
    )
    warning_messages = [str(record.message) for record in warning_info]
    assert warning_messages.count(expected_warning_message) == 1

    expected_json_schema = {
        "properties": {"integer": {"type": "integer"}},
        "required": ["integer"],
        "type": "object",
        "additionalProperties": False,
    }

    assert test_json_schema == expected_json_schema


def test_json_schema_raises_error_for_missing_type_annotations():
    """Test that attempting to generate a JSON schema for a method with missing type annotations raises a TypeError."""
    # https://github.com/catalystneuro/neuroconv/pull/1157

    def test_method(param_with_type: int, param_without_type, param_with_default="default_value"):
        pass

    with pytest.raises(
        TypeError,
        match=(
            "Parameter 'param_without_type' in method 'test_method' is missing a type annotation. "
            "Either add a type annotation for 'param_without_type' or add it to the exclude list."
        ),
    ):
        get_json_schema_from_method_signature(method=test_method)


def test_get_json_schema_from_method_signature_with_args():
    """Test that *args is skipped and keyword-only params after *args are included in schema."""

    def method_with_args_and_keyword_only(
        required_param: str,
        *args,
        keyword_only_param: int = 10,
        another_keyword_only: bool = False,
    ):
        pass

    test_json_schema = get_json_schema_from_method_signature(method=method_with_args_and_keyword_only)
    expected_json_schema = {
        "additionalProperties": False,
        "properties": {
            "required_param": {"type": "string"},
            "keyword_only_param": {"default": 10, "type": "integer"},
            "another_keyword_only": {"default": False, "type": "boolean"},
        },
        "required": ["required_param"],
        "type": "object",
    }

    assert test_json_schema == expected_json_schema


def test_get_json_schema_from_method_signature_with_args_and_kwargs():
    """Test that both *args and **kwargs are handled correctly."""

    def method_with_args_and_kwargs(
        required_param: str,
        *args,
        keyword_only_param: int = 10,
        **kwargs,
    ):
        pass

    test_json_schema = get_json_schema_from_method_signature(method=method_with_args_and_kwargs)
    expected_json_schema = {
        "additionalProperties": True,  # True because of **kwargs
        "properties": {
            "required_param": {"type": "string"},
            "keyword_only_param": {"default": 10, "type": "integer"},
        },
        "required": ["required_param"],
        "type": "object",
    }

    assert test_json_schema == expected_json_schema


def test_mock_imaging_interface_schema_with_args_pattern():
    """Test that MockImagingInterface with *args pattern generates correct schema.

    TODO: Remove this test in June 2026 or after when positional arguments are no longer supported
    and the *args pattern is removed from MockImagingInterface.
    """
    from neuroconv.tools.testing import MockImagingInterface

    test_json_schema = get_json_schema_from_method_signature(
        method=MockImagingInterface.add_to_nwbfile,
        exclude=["nwbfile", "metadata"],
    )

    expected_json_schema = {
        "additionalProperties": False,
        "properties": {
            "always_write_timestamps": {
                "default": False,
                "description": "Whether to always write timestamps, by default False.",
                "type": "boolean",
            },
            "iterator_options": {
                "anyOf": [{"additionalProperties": True, "type": "object"}, {"type": "null"}],
                "default": None,
                "description": "Options for controlling the iterative write process.",
            },
            "iterator_type": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": "v2",
                "description": "The type of iterator for chunked data writing.",
            },
            "parent_container": {
                "default": "acquisition",
                "description": "Specifies the parent container to which the photon series should be added.",
                "enum": ["acquisition", "processing/ophys"],
                "type": "string",
            },
            "photon_series_index": {
                "default": 0,
                "description": "The index of the photon series in the provided imaging data, by default 0.",
                "type": "integer",
            },
            "photon_series_type": {
                "default": "TwoPhotonSeries",
                "description": 'The type of photon series to be added, by default "TwoPhotonSeries".',
                "enum": ["TwoPhotonSeries", "OnePhotonSeries"],
                "type": "string",
            },
            "stub_test": {
                "default": False,
                "description": "If True, only writes a small subset of frames for testing purposes, by default False.",
                "type": "boolean",
            },
        },
        "type": "object",
    }

    assert test_json_schema == expected_json_schema


class TestPEP563Annotations:
    """Tests for PEP 563 (from __future__ import annotations) support.

    When an external package (e.g. SpikeInterface) defines a BaseDataInterface subclass
    in a module with ``from __future__ import annotations``, all type annotations on
    ``__init__`` become strings at runtime. ``get_source_schema()`` then passes those
    strings to pydantic, which cannot resolve them.

    PEP 563 is a module-level directive, so we dynamically create a module
    with it enabled to keep the tests self-contained.
    """

    @pytest.fixture()
    def pep563_interface(self):
        """Simulate an external interface defined in a module with PEP 563."""
        source = (
            "from __future__ import annotations\n"
            "from pydantic import DirectoryPath\n"
            "from neuroconv import BaseDataInterface\n"
            "\n"
            "class ExternalInterface(BaseDataInterface):\n"
            "    display_name = 'External'\n"
            "    def __init__(self, folder_path: DirectoryPath, verbose: bool = False):\n"
            "        pass\n"
            "    def add_to_nwbfile(self, nwbfile, metadata):\n"
            "        pass\n"
        )
        code = compile(source, "<external_pep563_module>", "exec")
        module = types.ModuleType("_external_pep563_module")
        exec(code, module.__dict__)
        return module.ExternalInterface

    def test_pep563_annotations_are_strings(self, pep563_interface):
        """Verify that PEP 563 stores annotations as strings on the external interface."""
        signature = inspect.signature(pep563_interface.__init__)
        annotation = signature.parameters["folder_path"].annotation
        assert isinstance(annotation, str), "Expected string annotation under PEP 563"
        assert annotation == "DirectoryPath"

    def test_get_source_schema_from_pep563_interface(self, pep563_interface):
        """Test that get_source_schema works for an external interface using PEP 563."""
        source_schema = pep563_interface.get_source_schema()
        assert source_schema["properties"]["folder_path"] == {"format": "directory-path", "type": "string"}
        assert source_schema["properties"]["verbose"] == {"default": False, "type": "boolean"}


def test_get_json_schema_from_method_signature_argument_named_title():
    """An argument named 'title' is kept, only the titles that Pydantic generates are removed."""

    def method_with_title(title: str, size: int = 10):
        """
        Method with an argument named 'title'.

        Parameters
        ----------
        title : str
            The title of the figure.
        size : int, default: 10
            The font size.
        """

    test_json_schema = get_json_schema_from_method_signature(method=method_with_title)
    expected_json_schema = {
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string", "description": "The title of the figure."},
            "size": {"default": 10, "type": "integer", "description": "The font size."},
        },
        "required": ["title"],
        "type": "object",
    }

    assert test_json_schema == expected_json_schema

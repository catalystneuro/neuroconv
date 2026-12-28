"""Embedded interface schemas must retain their reference scope."""

from enum import Enum

import pytest
from jsonschema import ValidationError, validate

from neuroconv import BaseDataInterface, NWBConverter
from neuroconv.datainterfaces.fiber_photometry.csv.csvfiberphotometrydatainterface import CSVFiberPhotometryInterface


class CSVConverter(NWBConverter):
    data_interface_classes = {"signal": CSVFiberPhotometryInterface}


@pytest.mark.parametrize(
    "demux",
    [
        {"by": "column", "column": "LedState", "values": 1},
        {"by": "stride", "channels": 2, "index": 0},
        None,
    ],
)
def test_csv_demux_source_schema_in_converter(demux):
    source = {"file_path": "signal.csv", "data_columns": "value", "timestamps_column": "time"}
    source["demux_configuration"] = demux
    validate(source, CSVFiberPhotometryInterface.get_source_schema())
    schema = CSVConverter.get_source_schema()
    validate({"signal": source}, schema)
    source["demux_configuration"] = {"by": "stride", "channels": 0, "index": 0}
    with pytest.raises(ValidationError):
        validate({"signal": source}, schema)


def test_conversion_options_reference_scopes_are_independent():
    first = Enum("Mode", {"FIRST": "first"}, type=str)
    second = Enum("Mode", {"SECOND": "second"}, type=str)

    class FirstInterface(BaseDataInterface):
        def add_to_nwbfile(self, nwbfile, metadata, mode: first):
            pass

    class SecondInterface(BaseDataInterface):
        def add_to_nwbfile(self, nwbfile, metadata, mode: second):
            pass

    class Converter(NWBConverter):
        data_interface_classes = {"first/name": FirstInterface, "second": SecondInterface}

    converter = Converter(source_data={"first/name": {}, "second": {}})
    options = {"first/name": {"mode": "first"}, "second": {"mode": "second"}}
    converter.validate_conversion_options(options)
    options["second"]["mode"] = "first"
    with pytest.raises(ValidationError):
        converter.validate_conversion_options(options)


def test_nested_converters_with_equal_child_names_keep_reference_scopes():
    first = Enum("Mode", {"FIRST": "first"}, type=str)
    second = Enum("Mode", {"SECOND": "second"}, type=str)

    class FirstInterface(BaseDataInterface):
        def __init__(self, mode: first):
            super().__init__(mode=mode)

        def add_to_nwbfile(self, nwbfile, metadata):
            pass

    class SecondInterface(BaseDataInterface):
        def __init__(self, mode: second):
            super().__init__(mode=mode)

        def add_to_nwbfile(self, nwbfile, metadata):
            pass

    class FirstConverter(NWBConverter):
        data_interface_classes = {"child": FirstInterface}

    class SecondConverter(NWBConverter):
        data_interface_classes = {"child": SecondInterface}

    class OuterConverter(NWBConverter):
        data_interface_classes = {"first": FirstConverter, "second": SecondConverter}

    source = {"first": {"child": {"mode": "first"}}, "second": {"child": {"mode": "second"}}}
    schema = OuterConverter.get_source_schema()
    validate(source, schema)
    source["second"]["child"]["mode"] = "first"
    with pytest.raises(ValidationError):
        validate(source, schema)

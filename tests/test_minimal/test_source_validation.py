"""Regression tests for the public source-validation API."""

import pytest
from jsonschema import ValidationError

from neuroconv import BaseDataInterface, NWBConverter


class ExampleInterface(BaseDataInterface):
    def __init__(self, value: int):
        super().__init__(value=value)

    def add_to_nwbfile(self, nwbfile, metadata):
        pass


class ExampleConverter(NWBConverter):
    data_interface_classes = {"example": ExampleInterface}


@pytest.mark.parametrize(
    "validator, valid, invalid",
    [
        (ExampleInterface.validate_source, {"value": 1}, {"value": "invalid"}),
        (ExampleConverter.validate_source, {"example": {"value": 1}}, {"example": {"value": "invalid"}}),
    ],
)
def test_validate_source_is_callable_on_class(validator, valid, invalid):
    validator(valid)
    with pytest.raises(ValidationError):
        validator(invalid)

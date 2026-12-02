"""Verify series selection without reading acquisition files."""

import pytest

from neuroconv.datainterfaces.fiber_photometry.guppy.guppyconverter import GuppyConverter
from neuroconv.datainterfaces.fiber_photometry.guppy.guppydatainterface import GuppyInterface


@pytest.mark.parametrize("isosbestic_control", [False, True, None])
def test_synthetic_control_is_not_an_acquisition_store(isosbestic_control):
    guppy = GuppyInterface.__new__(GuppyInterface)
    guppy._recording_sites = ["a", "b"]
    guppy._recording_site_to_store_ids = {
        "a": {"signal": "SignalA", "control": "cntrl0"},
        "b": {"signal": "SignalB", "control": "RecordedControl"},
    }
    guppy._guppy_parameters = {"isosbestic_control": isosbestic_control} if isosbestic_control is not None else {}

    converter = GuppyConverter.__new__(GuppyConverter)
    specs = {spec["metadata_key"]: spec for spec in converter._build_series_specs(guppy_interface=guppy)}

    assert specs["signal"]["store_ids"] == ["SignalA", "SignalB"]
    if isosbestic_control is False:
        assert specs["control"]["recording_sites"] == ["b"]
        assert specs["control"]["store_ids"] == ["RecordedControl"]
    else:
        assert specs["control"]["store_ids"] == ["cntrl0", "RecordedControl"]
    assert guppy.recording_site_to_store_ids["a"]["control"] == "cntrl0"

"""Verify GuPPy acquisition store selection with synthetic inputs."""

import json
from types import SimpleNamespace

import pytest

from neuroconv.datainterfaces.fiber_photometry.guppy.guppyconverter import GuppyConverter
from neuroconv.datainterfaces.fiber_photometry.guppy.guppydatainterface import GuppyInterface


@pytest.mark.parametrize("isosbestic_control", [False, True, None])
def test_synthetic_control_is_not_an_acquisition_store(tmp_path, isosbestic_control):
    (tmp_path / "storesList.csv").write_text(
        "SignalA,SignalB,cntrl0,RecordedControl\nsignal_a,signal_b,control_a,control_b\n", encoding="utf-8"
    )
    parameters = {"isosbestic_control": isosbestic_control} if isosbestic_control is not None else {}
    (tmp_path / "GuPPyParamtersUsed.json").write_text(json.dumps(parameters), encoding="utf-8")
    guppy = GuppyInterface(folder_path=tmp_path)

    converter = GuppyConverter.__new__(GuppyConverter)
    specs = {spec["metadata_key"]: spec for spec in converter._build_series_specs(guppy_interface=guppy)}

    assert specs["signal"]["store_ids"] == ["SignalA", "SignalB"]
    if isosbestic_control is False:
        assert specs["control"]["recording_sites"] == ["b"]
        assert specs["control"]["store_ids"] == ["RecordedControl"]
    else:
        assert specs["control"]["store_ids"] == ["cntrl0", "RecordedControl"]
    assert guppy.recording_site_to_store_ids["a"]["control"] == "cntrl0"


@pytest.fixture
def guppy_folder_with_synthetic_controls(tmp_path):
    folder = tmp_path / "synthetic_output_1"
    folder.mkdir()
    (folder / "storesList.csv").write_text(
        "SignalA,SignalB,cntrl0,cntrl1\nsignal_a,signal_b,control_a,control_b\n", encoding="utf-8"
    )
    (folder / "GuPPyParamtersUsed.json").write_text('{"isosbestic_control": false}', encoding="utf-8")
    return folder


def test_csv_converter_with_only_synthetic_controls(tmp_path, guppy_folder_with_synthetic_controls):
    pytest.importorskip("ndx_fiber_photometry")
    for store_id in ("SignalA", "SignalB"):
        (tmp_path / f"{store_id}.csv").write_text("timestamps,data\n0.0,0.25\n1.0,0.5\n", encoding="utf-8")

    converter = GuppyConverter(
        fiber_photometry_folder_path=tmp_path,
        events_folder_path=tmp_path,
        guppy_folder_path=guppy_folder_with_synthetic_controls,
        acquisition_format="csv",
    )

    assert [spec["metadata_key"] for spec in converter._series_specs] == ["signal"]
    assert converter._series_specs[0]["store_ids"] == ["SignalA", "SignalB"]


def test_recording_site_links_need_only_recorded_stores(guppy_folder_with_synthetic_controls):
    guppy = GuppyInterface(folder_path=guppy_folder_with_synthetic_controls)
    nwbfile = SimpleNamespace(
        lab_meta_data={"photometry": SimpleNamespace(fiber_photometry_table=object())},
        all_children=lambda: [
            SimpleNamespace(
                name=store_id,
                neurodata_type="FiberPhotometryResponseSeries",
                fiber_photometry_table_region=SimpleNamespace(data=[row]),
            )
            for store_id, row in [("SignalA", 1), ("SignalB", 3)]
        ],
    )

    assert guppy._resolve_recording_site_rows(nwbfile=nwbfile) == {"a": [1], "b": [3]}

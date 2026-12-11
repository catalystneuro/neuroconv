from pathlib import Path

import pytest
from jsonschema import ValidationError
from pynwb import NWBHDF5IO

from neuroconv import run_conversion_from_yaml


def _write_spec(specification_path, file_pattern):
    specification_path.write_text(
        f"""
data_interfaces:
  intervals: CsvTimeIntervalsInterface
metadata:
  NWBFile:
    session_start_time: "2020-10-09T21:19:09+00:00"
experiments:
  recording:
    path_expansion:
      intervals:
        base_directory: recordings
        {file_pattern}
"""
    )


def test_yaml_path_expansion_from_relative_data_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_path = Path("data/recordings")
    data_path.mkdir(parents=True)
    (data_path / "sub-01_ses-02_device-A.csv").write_text("start_time,stop_time\n0,1\n")
    specification_path = Path("specification.yml")
    _write_spec(specification_path, 'file_path: "sub-{subject_id}_ses-{session_id}_device-{device}.csv"')

    run_conversion_from_yaml(specification_path, data_folder_path="data", output_folder_path="output")

    [nwb_path] = Path("output").glob("*.nwb")
    with NWBHDF5IO(nwb_path, mode="r") as io:
        nwbfile = io.read()
        assert (nwbfile.subject.subject_id, nwbfile.session_id) == ("01", "02")


@pytest.mark.parametrize(
    ("file_pattern", "exception", "message"),
    [
        ('file_path: "sub-{subject_id}.csv"', ValueError, "No source paths matched"),
        ("unsupported_path: sample.csv", ValidationError, "file_path"),
    ],
)
def test_yaml_path_expansion_reports_invalid_spec(tmp_path, file_pattern, exception, message):
    (tmp_path / "recordings").mkdir()
    specification_path = tmp_path / "specification.yml"
    _write_spec(specification_path, file_pattern)

    with pytest.raises(exception, match=message):
        run_conversion_from_yaml(specification_path)

import platform
import re
import shutil
import sys
import uuid
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from neuroconv.datainterfaces import InscopixGpioEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import OPHYS_DATA_PATH
except ImportError:
    from setup_paths import OPHYS_DATA_PATH


# `isx`, which reads the file, resolves on neither of these, so the tests below have nothing to read.
# Mirrors the guards on the other Inscopix classes in `test_imaging_interfaces.py` and
# `test_segmentation_interfaces.py`, and the equivalent skip the gallery conftest applies to the page.
skip_on_darwin_arm64 = pytest.mark.skipif(
    platform.system() == "Darwin" and platform.machine() == "arm64",
    reason="The isx package is currently not natively supported on macOS with Apple Silicon. "
    "Installation instructions can be found at: "
    "https://github.com/inscopix/pyisx?tab=readme-ov-file#install",
)
skip_on_python_313 = pytest.mark.skipif(
    sys.version_info >= (3, 13),
    reason="Tests are skipped on Python 3.13 because of incompatibility with the 'isx' module "
    "Requires: Python <3.13, >=3.9)"
    "See:https://github.com/inscopix/pyisx/issues",
)


@skip_on_darwin_arm64
@skip_on_python_313
class TestInscopixGpioOdorConcentrationStimulus(EventsInterfaceTestMixin):
    """InscopixGpioEventsInterface derives events from the channels of an Inscopix ``.gpio`` file.

    ``odor_concentration_stimulus.gpio`` is a four-level odor-concentration code on ``GPIO-2``
    (amplitudes 128/144/160/224, 164 change points) recorded beside ``BNC Sync Output``, a 0/1 frame
    clock with 9 rising edges. The conditioning grammar these specs are written in is exercised against
    a mock in ``tests/test_minimal/test_signal_encoded_events.py``; what is checked here is that this
    recording is read and written correctly.
    """

    FILE_PATH = str(OPHYS_DATA_PATH / "analog_datasets" / "inscopix" / "gpio" / "odor_concentration_stimulus.gpio")

    # ``BNC Sync Output`` is a 0/1 line, so its cut is the derived midpoint. ``GPIO-2`` is cut at the
    # lowest odor boundary, which reads the span above it.
    EVENT_EXTRACTION_CONFIGURATION = {
        "BNC Sync Output": {
            "event_source": "BNC Sync Output",
            "signal_conditioning": {"binarize": "midpoint"},
            "event_detection": {"on_change": {"onset": "rising"}},
        },
        "GPIO-2": {
            "event_source": "GPIO-2",
            "signal_conditioning": {"binarize": {"stored_value": 136}},
            "event_detection": {"on_change": {"onset": "rising", "end": "falling"}},
        },
    }

    data_interface_cls = InscopixGpioEventsInterface
    interface_kwargs = dict(file_path=FILE_PATH, event_extraction_configuration=EVENT_EXTRACTION_CONFIGURATION)
    expected_temporal_alignment_keys = ("BNC Sync Output", "GPIO-2")
    expected_event_sources = (
        "GPIO-1",
        "GPIO-2",
        "GPIO-3",
        "GPIO-4",
        "EX-LED",
        "OG-LED",
        "DI-LED",
        "e-focus",
        "BNC Sync Output",
        "BNC Trigger Input",
    )
    # The sync output gives frame clock rises. GPIO-2 gives the intervals above the lowest odor threshold.
    expected_tables = {
        "BncSyncOutput": {
            "row_count": 9,
            "columns": ("timestamp", "line_change"),
            "rows": {
                0: (0.171, "rising"),
                1: (0.271, "rising"),
                2: (0.371, "rising"),
                3: (0.471, "rising"),
                4: (0.571, "rising"),
            },
        },
        "Gpio2": {
            "row_count": 164,
            "columns": ("timestamp", "line_change", "duration"),
            "rows": {
                0: (0.002, "rising", 0.003 - 0.002),
                1: (0.005, "rising", 0.006 - 0.005),
                2: (0.023, "rising", 0.024 - 0.023),
                3: (0.028, "rising", 0.029 - 0.028),
                4: (0.032, "rising", 0.033 - 0.032),
            },
        },
    }

    @pytest.fixture(autouse=True)
    def _read_a_uniquely_named_copy(self, tmp_path):
        """Point each test at its own, uniquely named copy of the ``.gpio`` fixture.

        ``isx`` does not read a ``.gpio`` file directly. ``isx.GpioSet.read`` first converts it into an
        intermediate ``.isxd`` file in the system temporary directory, and every later call, including
        ``get_channel_data``, reads that intermediate file rather than the original. The intermediate file
        is named after the input's stem alone (``odor_concentration_stimulus.gpio`` becomes
        ``odor_concentration_stimulus_gpio.isxd``, in ``/tmp`` on Linux) and is truncated when it is
        written, so every process reading a file of that stem shares it.

        The suite runs on xdist workers under ``--dist=loadscope``, which keeps a test class on one worker
        but places different classes on different ones. This class and the one in
        ``tests/test_on_data/ophys/test_inscopix_gpio_interface.py``
        both read this fixture, so two workers can read it at the same moment: one truncates and rewrites
        the intermediate file while the other is still reading it, and the reader fails with
        ``Error reading file`` or ``Error parsing header``, depending on where the rewrite caught it. Run
        one after the other, the same tests pass, which is why the failure depends on timing.

        A copy under a random name gets an intermediate file of its own, so no two tests share one. The
        copy is 76 KB. ``isx`` never deletes its intermediate files, so each test leaves one small
        ``<random>_gpio.isxd`` behind in the temporary directory.

        Assigning ``self.FILE_PATH`` and ``self.interface_kwargs`` here shadows the class attributes for the
        current test only, because pytest builds a new instance of the class for every test.
        """
        copy_path = tmp_path / f"{uuid.uuid4().hex}.gpio"
        shutil.copy(self.FILE_PATH, copy_path)
        self.FILE_PATH = str(copy_path)
        self.interface_kwargs = {**self.interface_kwargs, "file_path": self.FILE_PATH}

    def test_requires_event_extraction_configuration(self):
        # Selection is explicit: the file records no analog-versus-digital flag, so there is no lossless
        # default to derive and the configuration is a required keyword.
        with pytest.raises(ValidationError, match="event_extraction_configuration"):
            InscopixGpioEventsInterface(file_path=self.FILE_PATH)

    def test_get_available_channels(self):
        inventory = InscopixGpioEventsInterface.get_available_channels(self.FILE_PATH)
        by_name = {entry["name"]: entry for entry in inventory}
        assert by_name["BNC Sync Output"]["unique_values"] == [0.0, 1.0]  # a 0/1 line
        assert by_name["GPIO-2"]["unique_values"] == [128.0, 144.0, 160.0, 224.0]  # four levels, one cut each

    def test_get_metadata(self):
        interface = InscopixGpioEventsInterface(
            file_path=self.FILE_PATH, event_extraction_configuration=self.EVENT_EXTRACTION_CONFIGURATION
        )

        metadata = interface.get_metadata()

        assert metadata["NWBFile"]["session_start_time"] == datetime(
            2025, 2, 27, 11, 25, 28, 935000, tzinfo=timezone.utc
        )

        event_types = metadata["Events"]["inscopix_gpio_events"]["event_types"]
        assert set(event_types) == {"BNC Sync Output", "GPIO-2"}
        # The channel name carries a space and a hyphen, neither of which survives as an NWB object name.
        assert event_types["BNC Sync Output"]["event_name"] == "bnc_sync_output"
        assert event_types["GPIO-2"]["event_name"] == "gpio_2"

    def test_metadata_key_overrides_the_block_name(self):
        interface = InscopixGpioEventsInterface(
            file_path=self.FILE_PATH,
            event_extraction_configuration=self.EVENT_EXTRACTION_CONFIGURATION,
            metadata_key="odor_session",
        )

        assert set(interface.get_metadata()["Events"]) == {"odor_session"}

    def test_unknown_channel_raises_at_construction(self):
        # The channel inventory is known at construction, so naming a channel the file does not have fails
        # there rather than at read time.
        configuration = {
            "events": {"event_source": "NotAChannel", "event_detection": {"on_change": {"onset": "rising"}}}
        }
        with pytest.raises(ValueError, match="requests missing source 'NotAChannel'"):
            InscopixGpioEventsInterface(file_path=self.FILE_PATH, event_extraction_configuration=configuration)

    def test_digital_channel_raises(self):
        configuration = {
            "camera": {
                "event_source": "Digital GPI 3",
                "signal_conditioning": {"binarize": "midpoint"},
                "event_detection": {"on_change": {"onset": "rising"}},
            }
        }
        expected_error = (
            "Event extraction entry 'camera' cannot read 'Digital GPI 3': events from the digital inputs and "
            "outputs of the DAQ box are not supported yet. If you need them, see "
            "https://github.com/catalystneuro/neuroconv/issues/2280"
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            InscopixGpioEventsInterface(file_path=self.FILE_PATH, event_extraction_configuration=configuration)

    def test_timestamp_estimate_raises(self):
        # The stored point before a change is the previous change, which can be seconds earlier, so reading
        # the sample before a change would move an event to the wrong time.
        configuration = {
            "frames": {
                "event_source": "BNC Sync Output",
                "signal_conditioning": {"binarize": "midpoint"},
                "event_detection": {
                    "on_change": {"onset": "rising"},
                    "timestamp_estimate": "last_sample_before_change",
                },
            },
        }
        expected_error = (
            "Event extraction entry 'frames' sets 'timestamp_estimate', which does not apply to an Inscopix .gpio "
            "file. The file records the time of each change, so each event takes that time."
        )
        with pytest.raises(ValueError, match=rf"\A{re.escape(expected_error)}\Z"):
            InscopixGpioEventsInterface(file_path=self.FILE_PATH, event_extraction_configuration=configuration)

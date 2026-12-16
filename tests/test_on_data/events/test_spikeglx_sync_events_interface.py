from datetime import datetime

from neuroconv.datainterfaces import SpikeGLXSyncEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH

SPIKEGLX_PATH = ECEPHY_DATA_PATH / "spikeglx"
THREE_PROBES_PATH = SPIKEGLX_PATH / "multi_probe_multi_dock_multi_shank_filename_without_info"
ONEBOX_PATH = SPIKEGLX_PATH / "onebox" / "quad_base_multi_sync"


class TestSyncLineChangesOfProbe(EventsInterfaceTestMixin):
    """The sync line of a probe is written with one row per change, in a table named after the probe.

    A 100-sample excerpt of a recording with three probes, where the sync line of each probe rises once.
    """

    data_interface_cls = SpikeGLXSyncEventsInterface
    interface_kwargs = dict(folder_path=THREE_PROBES_PATH, stream_id="imec0.ap-SYNC")
    expected_temporal_alignment_keys = ("sync",)
    expected_event_sources = ("SY0",)
    # The file starts at sample 22 of the run (firstSample in the .meta) and line 6 of the SY word is first high at
    # sample 19 of the file, at 30 kHz.
    expected_tables = {
        "Imec0Sync": {
            "row_count": 1,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {0: ((22 + 19) / 30_000, 6, "rising")},
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        # fileCreateTime in the .meta of the stream.
        expected_session_start_time = datetime(2021, 7, 2, 14, 43, 2)
        session_start_time = metadata["NWBFile"]["session_start_time"]
        assert session_start_time == expected_session_start_time

        # The key is named after the stream and the word. The description comes from one place in the interface,
        # so it is checked once, here.
        expected_event_types = {
            "sync": {
                "event_name": "Imec0Sync",
                "event_description": (
                    "Changes of the sync line of Neuropixels probe 0, read from line 6 of the SY0 word of its AP "
                    "stream (imec0.ap). SpikeGLX records the sync square wave, 1 Hz by default, in the SY word of "
                    "every imec and OneBox stream, and its edges are used to align the streams of a run."
                ),
                "columns": {
                    "line_index": {
                        "column_name": "line_index",
                        "description": "The position of the line that changed, counted from 0.",
                    },
                    "line_change": {
                        "column_name": "line_change",
                        "description": "The direction of the change of the line at the event's timestamp.",
                        "column_categories": {"labels": {"rising": "rising", "falling": "falling"}},
                    },
                },
            },
        }
        event_types = metadata["Events"]["spikeglx_imec0_sy"]["event_types"]
        assert event_types == expected_event_types


class TestSyncLineChangesOfSecondProbe(EventsInterfaceTestMixin):
    """The sync line of a second probe gets its own table and metadata key, named after that probe.

    The same recording with three probes. The sync line of this probe rises one sample before that of the first.
    """

    data_interface_cls = SpikeGLXSyncEventsInterface
    interface_kwargs = dict(folder_path=THREE_PROBES_PATH, stream_id="imec1.ap-SYNC")
    expected_temporal_alignment_keys = ("sync",)
    expected_event_sources = ("SY0",)
    # The file starts at sample 22 of the run (firstSample in the .meta) and line 6 of the SY word is first high at
    # sample 18 of the file, at 30 kHz.
    expected_tables = {
        "Imec1Sync": {
            "row_count": 1,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {0: ((22 + 18) / 30_000, 6, "rising")},
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        expected_event_name = "Imec1Sync"
        event_name = metadata["Events"]["spikeglx_imec1_sy"]["event_types"]["sync"]["event_name"]
        assert event_name == expected_event_name


class TestSyncLineChangesOfOneBox(EventsInterfaceTestMixin):
    """The sync line of a OneBox stream is written as that of a probe, in a table named after the box.

    A 200-sample excerpt around the first rise of the sync line in a recording with a OneBox.
    """

    data_interface_cls = SpikeGLXSyncEventsInterface
    interface_kwargs = dict(folder_path=ONEBOX_PATH, stream_id="obx0-SYNC")
    expected_temporal_alignment_keys = ("sync",)
    expected_event_sources = ("SY0",)
    # The file starts at sample 103961 of the run (firstSample in the .meta) and line 6 of the SY word is first
    # high at sample 79 of the file. The sampling rate is obSampRate in the .meta.
    expected_tables = {
        "Obx0Sync": {
            "row_count": 1,
            "columns": ("timestamp", "line_index", "line_change"),
            "rows": {0: ((103961 + 79) / 30303.030167597764, 6, "rising")},
        },
    }

    def check_extracted_metadata(self, metadata: dict):
        expected_event_name = "Obx0Sync"
        event_name = metadata["Events"]["spikeglx_obx0_sy"]["event_types"]["sync"]["event_name"]
        assert event_name == expected_event_name

        expected_event_description = (
            "Changes of the sync line of OneBox 0, read from line 6 of the SY0 word of its stream (obx0). SpikeGLX "
            "records the sync square wave, 1 Hz by default, in the SY word of every imec and OneBox stream, and its "
            "edges are used to align the streams of a run."
        )
        event_description = metadata["Events"]["spikeglx_obx0_sy"]["event_types"]["sync"]["event_description"]
        assert event_description == expected_event_description

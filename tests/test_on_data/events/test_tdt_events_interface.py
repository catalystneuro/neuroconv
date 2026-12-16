from datetime import datetime, timezone

import pytest
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.datainterfaces import TDTEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import ECEPHY_DATA_PATH
except ImportError:
    from setup_paths import ECEPHY_DATA_PATH

TDT_DATA_PATH = ECEPHY_DATA_PATH / "tdt"


def test_exclude_events():
    # exclude_events drops the named event types from the discovered set.
    folder_path = TDT_DATA_PATH / "epocs_with_offsets_1"
    interface = TDTEventsInterface(folder_path=folder_path, exclude_events=["Tick", "s4s_", "sms_"])
    event_types = interface.get_metadata()["Events"]["tdt_events"]["event_types"]
    assert set(event_types) == {"s1s_"}


class TDTEventsInterfaceMixin(EventsInterfaceTestMixin):
    """Builds ``self.interface`` from ``data_interface_cls`` and ``interface_kwargs`` set on the subclass."""

    data_interface_cls = TDTEventsInterface

    @pytest.fixture
    def interface(self):
        return self.data_interface_cls(**self.interface_kwargs)


class TestTimestampOnlyEventType(TDTEventsInterfaceMixin):
    """A timestamp-only event type: ``Tick`` in the durations dataset, with the event types that have
    durations excluded so only the timestamp-only one remains."""

    expected_session_start_time = datetime(1970, 1, 12, 13, 46, 40, tzinfo=timezone.utc)
    expected_event_sources = ("s1s_", "s4s_", "sms_", "Tick")
    # The Tick store records timestamps without offsets.
    expected_tables = {
        "Tick": {
            "row_count": 235,
            "columns": ("timestamp",),
            "rows": {0: (0.00016384,), 1: (1.0002432,), 2: (2.00032256,), 3: (3.00040192,), 4: (4.00048128,)},
        },
    }
    expected_temporal_alignment_keys = ("Tick",)
    interface_kwargs = dict(
        folder_path=TDT_DATA_PATH / "epocs_with_offsets_1",
        exclude_events=["s1s_", "s4s_", "sms_"],
    )

    def test_get_metadata(self, interface):
        expected_metadata = {
            "tdt_events": {
                "event_types": {
                    # A tank carries no prose of its own, so no description is reported at all.
                    "Tick": {"event_name": "Tick"},
                },
            },
        }
        assert interface.get_metadata()["Events"] == expected_metadata


class TestEventTypeWithValueColumn(TDTEventsInterfaceMixin):
    """An event type carrying a categorical value column: ``PAB_`` in the payload dataset, 30 events
    whose codes cycle [16, 2064, 0]."""

    expected_session_start_time = datetime(1970, 1, 12, 13, 46, 40, tzinfo=timezone.utc)
    expected_event_sources = ("PAB_",)
    # The thirty raw strobe values cycle through 16, 2064 and 0.
    expected_tables = {
        "PAB": {
            "row_count": 30,
            "columns": ("timestamp", "strobe"),
            "rows": {
                0: (160.71573504, 16),
                1: (165.71416576, 2064),
                2: (165.81574656, 0),
                3: (210.81587712, 16),
                4: (215.81430784, 2064),
            },
        },
    }
    expected_temporal_alignment_keys = ("PAB_",)
    interface_kwargs = dict(folder_path=TDT_DATA_PATH / "epocs_with_payload")

    def test_get_metadata(self, interface):
        expected_metadata = {
            "tdt_events": {
                "event_types": {
                    # The strobe column is seeded bare: a tank ships no codebook, so the labels and the
                    # descriptions are the user's to add rather than invented from the codes themselves.
                    "PAB_": {
                        "event_name": "PAB_",
                        "columns": {"strobe": {"column_name": "strobe"}},
                    },
                },
            },
        }
        assert interface.get_metadata()["Events"] == expected_metadata

    def test_add_to_nwbfile(self, interface):
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=interface.get_metadata())

        pab_events = nwbfile.get_events_table("PAB")  # "PAB_", trailing padding "_" dropped
        assert (pab_events.meanings_tables or {}) == {}


class TestEventTypeWithDurations(TDTEventsInterfaceMixin):
    """Event types whose events have durations: ``s1s_``/``s4s_``/``sms_`` in the durations dataset,
    written as a per-event duration in the table's ``duration`` column."""

    expected_session_start_time = datetime(1970, 1, 12, 13, 46, 40, tzinfo=timezone.utc)
    expected_event_sources = ("s1s_", "s4s_", "sms_", "Tick")
    # Each duration is the difference between the recorded offset and onset in seconds.
    expected_tables = {
        "S1s": {
            "row_count": 5,
            "columns": ("timestamp", "duration"),
            "rows": {
                0: (54.62949888, 55.62892288 - 54.62949888),
                1: (90.6780672, 91.67880192 - 90.6780672),
                2: (126.72925696, 127.72933632 - 126.72925696),
                3: (162.82370048, 163.82328832 - 162.82370048),
                4: (198.87816704, 199.87808256 - 198.87816704),
            },
        },
        "S4s": {
            "row_count": 5,
            "columns": ("timestamp", "duration"),
            "rows": {
                0: (65.6293888, 69.6303616 - 65.6293888),
                1: (101.679104, 105.6800768 - 101.679104),
                2: (137.77829888, 141.7781248 - 137.77829888),
                3: (173.82899712, 177.82816768 - 173.82899712),
                4: (209.928192, 213.92850944 - 209.928192),
            },
        },
        "Sms": {
            "row_count": 5,
            "columns": ("timestamp", "duration"),
            "rows": {
                0: (43.5806208, 43.83162368 - 43.5806208),
                1: (79.6295168, 79.87920896 - 79.6295168),
                2: (115.67857664, 115.92843264 - 115.67857664),
                3: (151.77859072, 152.02844672 - 151.77859072),
                4: (187.858944, 188.10929152 - 187.858944),
            },
        },
    }
    expected_temporal_alignment_keys = ("s1s_", "s4s_", "sms_")
    interface_kwargs = dict(
        folder_path=TDT_DATA_PATH / "epocs_with_offsets_1",
        exclude_events=["Tick"],
    )

    def test_get_metadata(self, interface):
        expected_metadata = {
            "tdt_events": {
                "event_types": {
                    "s1s_": {"event_name": "s1s_"},
                    "s4s_": {"event_name": "s4s_"},
                    "sms_": {"event_name": "sms_"},
                },
            },
        }
        assert interface.get_metadata()["Events"] == expected_metadata

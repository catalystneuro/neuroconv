"""Tests of the two MedPC events interfaces, over both layouts and both labs whose array output is on gin."""

import re
from datetime import datetime

import numpy as np
import pytest
from pynwb import read_nwb
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.datainterfaces import MedPCArrayEventsInterface, MedPCPackedEventsInterface
from neuroconv.tools.testing.data_interface_mixins import EventsInterfaceTestMixin

try:
    from ..setup_paths import BEHAVIOR_DATA_PATH
except ImportError:
    from setup_paths import BEHAVIOR_DATA_PATH

MEDPC_DATA_PATH = BEHAVIOR_DATA_PATH / "medpc"


class TestPerArrayLernerLab(EventsInterfaceTestMixin):
    """A per-array file from the Lerner lab: one lettered array per event type, plus an interval type
    pairing the port-entry onsets in G with the durations in E."""

    data_interface_cls = MedPCArrayEventsInterface
    expected_event_sources = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "N", "T", "U", "X", "Y")
    expected_rows_per_table = {
        "LeftNosePokeTimes": 114,
        "LeftRewardTimes": 49,
        "PortEntries": 175,
        "RightNosePokeTimes": 27,
        "RightRewardTimes": 0,
    }
    expected_columns_per_table = {
        "LeftNosePokeTimes": ("timestamp",),
        "LeftRewardTimes": ("timestamp",),
        "PortEntries": ("timestamp", "duration"),
        "RightNosePokeTimes": ("timestamp",),
        "RightRewardTimes": ("timestamp",),
    }
    expected_temporal_alignment_keys = ("A", "B", "C", "D", "G")

    event_names = {
        "A": "left_nose_poke_times",
        "B": "left_reward_times",
        "C": "right_nose_poke_times",
        "D": "right_reward_times",
        "G": "port_entries",
    }
    interface_kwargs = dict(
        file_path=MEDPC_DATA_PATH / "example_medpc_file_06_06_2024.txt",
        session_header={"Start Date": "04/10/19", "Start Time": "12:36:13"},
        event_extraction_configuration={
            "A": {"event_source": "A"},
            "B": {"event_source": "B"},
            "C": {"event_source": "C"},
            "D": {"event_source": "D"},
            "G": {"event_source": "G", "event_source_options": {"duration": "E"}},
        },
    )

    def test_get_metadata(self, setup_interface):
        expected_metadata = {
            "medpc": {
                "event_types": {
                    # Each event type is keyed by the MedPC variable that holds it, and its editable
                    # event_name starts as that variable, since a MedPC variable is a slot rather than a
                    # label. A MedPC file carries no prose, so no description is reported either.
                    "A": {"event_name": "A"},
                    "B": {"event_name": "B"},
                    "C": {"event_name": "C"},
                    "D": {"event_name": "D"},
                    "G": {"event_name": "G"},
                },
            },
        }
        assert self.interface.get_metadata()["Events"] == expected_metadata

    def test_get_metadata_reads_the_session_header(self, setup_interface):
        metadata = self.interface.get_metadata()

        # The header states no timezone, so this is the session's own wall clock, left naive for pynwb to
        # localize at write.
        assert metadata["NWBFile"]["session_start_time"] == datetime(2019, 4, 10, 12, 36, 13)
        assert metadata["Subject"]["subject_id"] == "95.259"
        # The MSN is the program that ran the session, so it is what gives every array its meaning.
        assert metadata["NWBFile"]["protocol"] == "FOOD_FR1 TTL Left"
        # This file's Experiment line is blank, so nothing is reported for it.
        assert "experiment_description" not in metadata["NWBFile"]

    def test_add_to_nwbfile(self, setup_interface):
        metadata = self.edit_metadata(self.interface.get_metadata())
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        assert set(nwbfile.events) == {
            "LeftNosePokeTimes",
            "LeftRewardTimes",
            "RightNosePokeTimes",
            "RightRewardTimes",
            "PortEntries",
        }
        left_nose_pokes = nwbfile.get_events_table("LeftNosePokeTimes")
        assert left_nose_pokes.colnames == ("timestamp",)
        assert len(left_nose_pokes) == 114
        assert np.allclose(left_nose_pokes["timestamp"][:3], [12.35, 13.0, 13.85])
        assert len(nwbfile.get_events_table("LeftRewardTimes")) == 49
        assert len(nwbfile.get_events_table("RightNosePokeTimes")) == 27

    def test_event_type_that_never_fired(self, setup_interface):
        metadata = self.edit_metadata(self.interface.get_metadata())
        # D is declared by the program and holds nothing in this session, which is a recorded event type that
        # never fired rather than an absent one, so it is written as a zero-row table.
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        assert len(nwbfile.get_events_table("RightRewardTimes")) == 0

    def test_interval_event_type(self, setup_interface):
        metadata = self.edit_metadata(self.interface.get_metadata())
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        # The onsets in G and the durations in E become one durative event type, rather than the transition
        # points of an IntervalSeries.
        port_entries = nwbfile.get_events_table("PortEntries")
        assert port_entries.colnames == ("timestamp", "duration")
        assert len(port_entries) == 175
        assert np.allclose(port_entries["timestamp"][:3], [58.05, 105.9, 106.65])
        assert np.allclose(port_entries["duration"][:3], [0.8, 0.7, 0.19])
        # The session stopped while the animal was in the port, so E holds 174 durations for 175 onsets and
        # the last event's offset is missing rather than the onset being dropped.
        assert np.isnan(port_entries["duration"][-1])

    def test_alignment_shifts_the_written_times(self, setup_interface):
        metadata = self.edit_metadata(self.interface.get_metadata())
        original_timestamps = self.interface.get_event_times("A")
        self.interface.temporal_alignment.shift_times(delta=1.23)

        assert np.allclose(self.interface.get_event_times("A"), original_timestamps + 1.23)

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        written = nwbfile.get_events_table("LeftNosePokeTimes")["timestamp"][:]
        assert np.allclose(written, original_timestamps + 1.23)

    def test_externally_aligned_timestamps(self, setup_interface):
        metadata = self.edit_metadata(self.interface.get_metadata())
        # Times recovered from another device, such as the TTL pulse a photometry rig recorded for each event, are
        # not the source's times shifted, so they are substituted per event type rather than offset.
        original_timestamps = self.interface.get_event_times("A")
        aligned_timestamps = original_timestamps + np.linspace(0.0, 0.5, len(original_timestamps))
        self.interface.set_aligned_timestamps(aligned_timestamps_dict={"A": aligned_timestamps})

        assert np.allclose(self.interface.get_event_times("A"), aligned_timestamps)
        # An event type left out keeps the times read from the file.
        assert np.allclose(self.interface.get_event_times("B")[:3], [12.35, 89.0, 174.45])

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        assert np.allclose(nwbfile.get_events_table("LeftNosePokeTimes")["timestamp"][:], aligned_timestamps)

    def test_externally_aligned_timestamps_of_the_wrong_length_raise(self, setup_interface):
        with pytest.raises(ValueError, match="has 114 events but 3 aligned timestamps were given"):
            self.interface.set_aligned_timestamps(aligned_timestamps_dict={"A": np.array([1.0, 2.0, 3.0])})

    def test_externally_aligned_timestamps_for_an_unknown_event_type_raise(self, setup_interface):
        with pytest.raises(KeyError, match="No event type 'Z'"):
            self.interface.set_aligned_timestamps(aligned_timestamps_dict={"Z": np.array([1.0])})

    def test_round_trip(self, setup_interface, tmp_path):
        metadata = self.edit_metadata(self.interface.get_metadata())
        metadata["Events"]["medpc"]["event_types"]["G"]["event_description"] = "Time spent in the reward port."
        nwbfile_path = tmp_path / "test_medpc_lerner_lab.nwb"

        self.interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

        nwbfile = read_nwb(nwbfile_path)
        port_entries = nwbfile.get_events_table("PortEntries")
        assert port_entries.description == "Time spent in the reward port."
        assert len(port_entries) == 175
        assert np.allclose(port_entries["timestamp"][:3], [58.05, 105.9, 106.65])
        nwbfile.read_io.close()


class TestPerArrayTyeLab(EventsInterfaceTestMixin):
    """A per-array file from a second lab, whose program writes one value per index line rather than five,
    and whose `.MPC` source names what each array holds."""

    data_interface_cls = MedPCArrayEventsInterface
    expected_event_sources = ("A", "C", "G", "H", "I", "K", "M", "N", "P", "Q", "R", "S", "V", "W")
    expected_rows_per_table = {
        "CsPresentation": 30,
        "EthanolLaserTriggerOff": 0,
        "LickEndEthanol": 906,
        "LickEndWater": 12,
        "LickStartEthanol": 906,
        "LickStartWater": 12,
    }
    expected_columns_per_table = {
        "CsPresentation": ("timestamp", "cs_type"),
        "EthanolLaserTriggerOff": ("timestamp",),
        "LickEndEthanol": ("timestamp",),
        "LickEndWater": ("timestamp",),
        "LickStartEthanol": ("timestamp",),
        "LickStartWater": ("timestamp",),
    }
    expected_temporal_alignment_keys = ("P", "N", "Q", "R", "S", "H")
    event_names = {
        "P": "lick_start_ethanol",
        "N": "lick_end_ethanol",
        "Q": "lick_start_water",
        "R": "lick_end_water",
        "S": "cs_presentation",
        "H": "ethanol_laser_trigger_off",
    }

    interface_kwargs = dict(
        file_path=MEDPC_DATA_PATH / "medpc_tye_lab" / "!2022-10-06_14h12m.Subject cohort10-M3.3",
        session_header={"Start Date": "10/06/22", "Subject": "cohort10-M3.3"},
        event_extraction_configuration={
            # The lick start/end arrays are onset/offset pairs rather than onset/duration ones, so each is
            # its own point event type.
            "P": {"event_source": "P"},
            "N": {"event_source": "N"},
            "Q": {"event_source": "Q"},
            "R": {"event_source": "R"},
            # K holds the type of each CS presentation in S, one value per event, so it rides along as a column
            # of that event type's table rather than becoming a table of its own.
            "S": {"event_source": "S", "event_source_options": {"payload": ["K"]}},
            "H": {"event_source": "H"},
        },
    )

    def edit_metadata(self, metadata):
        metadata = super().edit_metadata(metadata)
        metadata["Events"]["medpc"]["event_types"]["S"]["columns"]["K"]["column_name"] = "cs_type"
        return metadata

    def test_get_metadata(self, setup_interface):
        metadata = self.interface.get_metadata()
        event_types = metadata["Events"]["medpc"]["event_types"]

        # 10/06/22 is October 6, as the recording's own filename states.
        assert metadata["NWBFile"]["session_start_time"] == datetime(2022, 10, 6, 14, 12, 35)
        assert metadata["Subject"]["subject_id"] == "cohort10-M3.3"
        assert metadata["NWBFile"]["protocol"] == "HL_CS_lickometer_retract_recording_box 6"
        assert metadata["NWBFile"]["experiment_description"] == "cued2bc-sucrose"

        assert list(event_types) == ["P", "N", "Q", "R", "S", "H"]
        # The column is seeded bare: the program's `.MPC` source says 1 is water, 2 ethanol and 3 both, but the
        # output file carries none of that, so labelling the codes is left to the metadata.
        assert event_types["S"] == {
            "event_name": "S",
            "columns": {"K": {"column_name": "K"}},
        }

    def test_add_to_nwbfile(self, setup_interface):
        metadata = self.edit_metadata(self.interface.get_metadata())
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        lick_start = nwbfile.get_events_table("LickStartEthanol")
        assert len(lick_start) == 906
        assert np.allclose(lick_start["timestamp"][:3], [259.20, 259.32, 259.42])
        assert len(nwbfile.get_events_table("LickEndEthanol")) == 906
        assert len(nwbfile.get_events_table("LickStartWater")) == 12
        assert len(nwbfile.get_events_table("LickEndWater")) == 12

        cs_presentation = nwbfile.get_events_table("CsPresentation")
        assert len(cs_presentation) == 30
        assert np.allclose(cs_presentation["timestamp"][:3], [245.01, 368.01, 491.01])
        # The value array rides along as a column of the same table, written as the integer codes the program
        # wrote rather than as the decimals every MedPC array is printed as.
        assert cs_presentation.colnames == ("timestamp", "cs_type")
        assert list(cs_presentation["cs_type"][:5]) == [3, 1, 3, 3, 2]

        # The laser was never triggered off in this session, so its array is dimensioned and empty.
        assert len(nwbfile.get_events_table("EthanolLaserTriggerOff")) == 0

    def test_value_column_with_labelled_codes(self, setup_interface):
        metadata = self.edit_metadata(self.interface.get_metadata())
        # What the codes mean lives in the `.MPC` program, so it reaches the file through the metadata.
        metadata["Events"]["medpc"]["event_types"]["S"]["columns"]["K"] = {
            "column_name": "cs_type",
            "description": "Which reward the conditioned stimulus signalled.",
            "column_categories": {
                "labels": {1: "water", 2: "ethanol", 3: "both"},
                "meanings": {
                    1: "The water bottle was extended.",
                    2: "The ethanol bottle was extended.",
                    3: "Both bottles were extended.",
                },
            },
        }

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        cs_presentation = nwbfile.get_events_table("CsPresentation")
        assert list(cs_presentation["cs_type"][:5]) == ["both", "water", "both", "both", "ethanol"]
        meanings_table = next(iter(cs_presentation.meanings_tables.values()))
        assert list(meanings_table["value"][:]) == ["water", "ethanol", "both"]

    def test_value_array_of_the_wrong_length_raises(self):
        # N holds the 906 ethanol lick ends, which is not one value per CS presentation.
        interface_kwargs = dict(self.interface_kwargs)
        interface_kwargs["event_extraction_configuration"] = {
            "S": {"event_source": "S", "event_source_options": {"payload": ["N"]}}
        }
        interface = MedPCArrayEventsInterface(**interface_kwargs)

        # Listing the event types reads only the configuration now, so the arrays are checked on the first read.
        with pytest.raises(ValueError, match="has 30 events but its value array 'N' holds 906 values"):
            interface.add_to_nwbfile(nwbfile=mock_NWBFile())

    def test_round_trip(self, setup_interface, tmp_path):
        metadata = self.edit_metadata(self.interface.get_metadata())
        nwbfile_path = tmp_path / "test_medpc_tye_lab.nwb"

        self.interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

        nwbfile = read_nwb(nwbfile_path)
        assert len(nwbfile.get_events_table("LickStartEthanol")) == 906
        nwbfile.read_io.close()


class TestPackedWithLegend(EventsInterfaceTestMixin):
    """A packed-code file whose event codes are known: every event is a TIME.EVENTCODE value in array A,
    and the legend of `ExampleFile2` names each code."""

    data_interface_cls = MedPCPackedEventsInterface
    expected_event_sources = ("A", "B", "T")
    expected_rows_per_table = {
        "ConcentrationHigh": 6,
        "ConcentrationLow": 6,
        "Lick": 1127,
        "PumpAOff": 117,
        "PumpAOn": 113,
        "PumpBOff": 211,
        "PumpBOn": 208,
        "Shift": 12,
    }
    expected_columns_per_table = {
        "ConcentrationHigh": ("timestamp", "event_code"),
        "ConcentrationLow": ("timestamp", "event_code"),
        "Lick": ("timestamp", "event_code"),
        "PumpAOff": ("timestamp", "event_code"),
        "PumpAOn": ("timestamp", "event_code"),
        "PumpBOff": ("timestamp", "event_code"),
        "PumpBOn": ("timestamp", "event_code"),
        "Shift": ("timestamp", "event_code"),
    }
    expected_temporal_alignment_keys = (
        "event_1",
        "event_11",
        "event_21",
        "event_12",
        "event_22",
        "event_50",
        "event_51",
        "event_52",
    )
    event_names = {
        "event_1": "lick",
        "event_11": "pump_a_on",
        "event_21": "pump_a_off",
        "event_12": "pump_b_on",
        "event_22": "pump_b_off",
        "event_50": "concentration_low",
        "event_51": "concentration_high",
        "event_52": "shift",
    }

    interface_kwargs = dict(
        file_path=MEDPC_DATA_PATH / "event_type_in_column_laubach_lab" / "ExampleFile2",
        session_header={"Start Date": "09/25/15", "Subject": "ML03"},
        # The codes the legend names, in the legend's order.
        event_extraction_configuration={
            "event": {
                "event_source": "A",
                "separation": {"by_payload_fields": ["event_code"], "select": [1, 11, 21, 12, 22, 50, 51, 52]},
            }
        },
        # The program clocks at 2 ms, so the integer part of each value is in 500ths of a second.
        time_unit=0.002,
    )

    def test_get_metadata(self, setup_interface):
        metadata = self.interface.get_metadata()
        event_types = metadata["Events"]["medpc"]["event_types"]

        # One event type per selected code, keyed by the entry name and the code, in the order of `select`.
        assert metadata["NWBFile"]["session_start_time"] == datetime(2015, 9, 25, 10, 38, 46)
        assert metadata["Subject"]["subject_id"] == "ML03"
        assert metadata["NWBFile"]["protocol"] == "Lick_CShift_FI30_Box123"
        assert metadata["NWBFile"]["experiment_description"] == "value switching"

        assert list(event_types) == [
            "event_1",
            "event_11",
            "event_21",
            "event_12",
            "event_22",
            "event_50",
            "event_51",
            "event_52",
        ]
        assert event_types["event_11"] == {
            "event_name": "event_11",
            "columns": {"event_code": {"column_name": "event_code"}},
        }

    def test_add_to_nwbfile(self, setup_interface):
        metadata = self.edit_metadata(self.interface.get_metadata())
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        # 1800 events split over the eight codes, each its own table.
        counts = {name: len(table) for name, table in nwbfile.events.items()}
        assert counts == {
            "Lick": 1127,
            "PumpAOn": 113,
            "PumpAOff": 117,
            "PumpBOn": 208,
            "PumpBOff": 211,
            "ConcentrationLow": 6,
            "ConcentrationHigh": 6,
            "Shift": 12,
        }

        # The first line of the array is 10602.001, which is code 1 at tick 10602, i.e. 21.204 s.
        licks = nwbfile.get_events_table("Lick")
        assert licks.colnames == ("timestamp", "event_code")
        assert list(licks["event_code"][:3]) == [1, 1, 1]
        assert np.allclose(licks["timestamp"][:3], [21.204, 21.8, 57.526])

    def test_the_wrong_resolution_is_caught_by_the_session_length(self):
        # The file states its times in raw clock ticks and not what a tick is worth, so the number the user
        # passes is what puts the events in seconds. Passing 0.005 where the box ran at 2 ms stretches every
        # time by two and a half, which pushes the last event past the end the header states.
        interface_kwargs = dict(self.interface_kwargs)
        interface_kwargs["time_unit"] = 0.005
        expected_message = (
            "The last event read from the MedPC variable 'A' is at 3369.73 s, but the header says the "
            "session ran 1812 s, from '10:38:46' to '11:08:58'. "
            "No event can happen after the session ended, so the values are coming out larger than the "
            "program wrote them. Check the MSN program that wrote the file: `time_unit` against what it "
            "divided by before storing, which for a program that stored the raw BTIME counter is the "
            "resolution MED-PC was installed at (0.002 on a 2 ms system, 0.005 on a 5 ms one), and, where "
            "`relative_mode` is on, that it really wrote intervals, since accumulating times that were "
            "already elapsed inflates them exactly this way. If the program shows the file is already being "
            "read as it was written, this is a layout NeuroConv does not support yet: please open an issue "
            "at https://github.com/catalystneuro/neuroconv/issues with the program and a sample file."
        )
        # The codes are listed in `select`, so the array is first read when the events are.
        interface = MedPCPackedEventsInterface(**interface_kwargs)
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            interface.get_event_times("event_1")

    def test_round_trip(self, setup_interface, tmp_path):
        metadata = self.edit_metadata(self.interface.get_metadata())
        nwbfile_path = tmp_path / "test_medpc_packed.nwb"

        self.interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

        nwbfile = read_nwb(nwbfile_path)
        assert np.allclose(nwbfile.get_events_table("Lick")["timestamp"][:3], [21.204, 21.8, 57.526])
        nwbfile.read_io.close()


class TestPackedWithoutLegend(EventsInterfaceTestMixin):
    """A packed-code file whose codes are not known: `ExampleFile1` ships no legend, and the MSN template
    beside it is a later version whose numbering disagrees with the file, so the codes cannot be named."""

    data_interface_cls = MedPCPackedEventsInterface
    expected_event_sources = ("A", "B")
    expected_rows_per_table = {
        "Code001": 1447,
        "Code002": 56,
        "Code004": 69,
        "Code012": 2,
        "Code029": 106,
        "Code030": 71,
        "Code032": 53,
        "Code034": 54,
        "Code036": 72,
        "Code041": 106,
    }
    expected_columns_per_table = {
        "Code001": ("timestamp", "event_code"),
        "Code002": ("timestamp", "event_code"),
        "Code004": ("timestamp", "event_code"),
        "Code012": ("timestamp", "event_code"),
        "Code029": ("timestamp", "event_code"),
        "Code030": ("timestamp", "event_code"),
        "Code032": ("timestamp", "event_code"),
        "Code034": ("timestamp", "event_code"),
        "Code036": ("timestamp", "event_code"),
        "Code041": ("timestamp", "event_code"),
    }
    expected_temporal_alignment_keys = (
        "event_36",
        "event_34",
        "event_4",
        "event_29",
        "event_41",
        "event_1",
        "event_30",
        "event_2",
        "event_12",
        "event_32",
    )
    event_names = {
        "event_36": "code_036",
        "event_34": "code_034",
        "event_4": "code_004",
        "event_29": "code_029",
        "event_41": "code_041",
        "event_1": "code_001",
        "event_30": "code_030",
        "event_2": "code_002",
        "event_12": "code_012",
        "event_32": "code_032",
    }

    interface_kwargs = dict(
        file_path=MEDPC_DATA_PATH / "event_type_in_column_laubach_lab" / "ExampleFile1",
        session_header={"Start Date": "09/17/15", "Subject": "EX01"},
        # No legend names the codes, so every code found is written.
        event_extraction_configuration={
            "event": {"event_source": "A", "separation": {"by_payload_fields": ["event_code"], "select": "all"}}
        },
        time_unit=0.002,
    )

    def test_get_metadata(self, setup_interface):
        metadata = self.interface.get_metadata()
        event_types = metadata["Events"]["medpc"]["event_types"]

        # A code the legend does not name is still read, so the file is read completely and the user renames
        # what they recognize.
        assert metadata["NWBFile"]["session_start_time"] == datetime(2015, 9, 17, 14, 23, 8)
        assert metadata["Subject"]["subject_id"] == "EX01"
        assert metadata["NWBFile"]["protocol"] == "Switch30-l(8-2)"
        assert metadata["NWBFile"]["experiment_description"] == "MedParse Ex"

        assert set(event_types) == {
            "event_36",
            "event_34",
            "event_4",
            "event_29",
            "event_41",
            "event_1",
            "event_30",
            "event_32",
            "event_2",
            "event_12",
        }
        assert event_types["event_29"]["event_name"] == "event_29"

    def test_add_to_nwbfile(self, setup_interface):
        metadata = self.edit_metadata(self.interface.get_metadata())
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        assert len(nwbfile.get_events_table("Code001")) == 1447
        assert len(nwbfile.get_events_table("Code029")) == 106
        assert sum(len(table) for table in nwbfile.events.values()) == 2036

        # The file opens with 2500.036, i.e. code 36 at tick 2500, which is 5 s in.
        assert np.allclose(nwbfile.get_events_table("Code036")["timestamp"][:2], [5.0, 19.198])


def test_metadata_of_the_deprecated_interface_raises():
    # A script moved over from MedPCInterface brings its metadata["MedPC"] block, which this interface does not
    # read, so the events it describes would go unwritten.
    interface = MedPCArrayEventsInterface(
        file_path=MEDPC_DATA_PATH / "example_medpc_file_06_06_2024.txt",
        session_header={"Start Date": "04/10/19", "Start Time": "12:36:13"},
        event_extraction_configuration={"A": {"event_source": "A"}},
    )
    metadata = interface.get_metadata()
    metadata["MedPC"] = {"Events": [{"name": "left_nose_poke_times", "description": "Left nose poke times"}]}

    with pytest.raises(ValueError, match=r"metadata\['MedPC'\] is not read by this interface"):
        interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=metadata)


def test_variable_missing_from_the_session_is_named():
    with pytest.raises(ValueError, match="requests missing source 'left_nose_poke_times'"):
        MedPCArrayEventsInterface(
            file_path=MEDPC_DATA_PATH / "example_medpc_file_06_06_2024.txt",
            session_header={"Start Date": "04/10/19", "Start Time": "12:36:13"},
            event_extraction_configuration={"left_nose_poke_times": {"event_source": "left_nose_poke_times"}},
        )


def test_unknown_format_option_raises():
    with pytest.raises(
        ValueError, match=re.escape("Event extraction entry 'G' sets ['durations'] in 'event_source_options'")
    ):
        MedPCArrayEventsInterface(
            file_path=MEDPC_DATA_PATH / "example_medpc_file_06_06_2024.txt",
            session_header={"Start Date": "04/10/19", "Start Time": "12:36:13"},
            event_extraction_configuration={"G": {"event_source": "G", "event_source_options": {"durations": "E"}}},
        )


def test_deprecated_event_configuration_keeps_its_identifiers():
    with pytest.warns(FutureWarning, match="'event_configuration' is deprecated and will be removed in v0.13.0"):
        interface = MedPCArrayEventsInterface(
            file_path=MEDPC_DATA_PATH / "example_medpc_file_06_06_2024.txt",
            session_header={"Start Date": "04/10/19", "Start Time": "12:36:13"},
            event_configuration={"A": None, "G": {"duration": "E"}},
        )
    nwbfile = mock_NWBFile()
    interface.add_to_nwbfile(nwbfile=nwbfile)

    assert list(nwbfile.events) == ["A", "G"]
    assert len(nwbfile.events["A"]) == 114
    assert nwbfile.events["G"].colnames == ("timestamp", "duration")


def test_both_configurations_raise():
    with pytest.raises(ValueError, match="not both"):
        MedPCArrayEventsInterface(
            file_path=MEDPC_DATA_PATH / "example_medpc_file_06_06_2024.txt",
            session_header={"Start Date": "04/10/19", "Start Time": "12:36:13"},
            event_extraction_configuration={"A": {"event_source": "A"}},
            event_configuration={"A": None},
        )


def test_deprecated_events_variable_keeps_the_code_identifiers():
    with pytest.warns(FutureWarning, match="'events_variable' is deprecated and will be removed in v0.13.0"):
        interface = MedPCPackedEventsInterface(
            file_path=MEDPC_DATA_PATH / "event_type_in_column_laubach_lab" / "ExampleFile2",
            session_header={"Start Date": "09/25/15", "Subject": "ML03"},
            events_variable="A",
            time_unit=0.002,
        )
    nwbfile = mock_NWBFile()
    interface.add_to_nwbfile(nwbfile=nwbfile)

    # One event type per code found, named by the code's digits as the file prints them.
    expected_event_type_source_ids = ["001", "011", "051", "021", "052", "012", "050", "022"]
    event_type_source_ids = interface.get_event_type_source_ids()
    assert event_type_source_ids == expected_event_type_source_ids

    expected_columns = ("timestamp",)
    columns = nwbfile.events["001"].colnames
    assert columns == expected_columns


def test_packed_separation_by_another_field_raises():
    with pytest.raises(ValueError, match="a packed MedPC event carries one field, 'event_code'"):
        MedPCPackedEventsInterface(
            file_path=MEDPC_DATA_PATH / "event_type_in_column_laubach_lab" / "ExampleFile2",
            session_header={"Start Date": "09/25/15", "Subject": "ML03"},
            event_extraction_configuration={
                "event": {"event_source": "A", "separation": {"by_payload_fields": ["code"], "select": "all"}}
            },
            time_unit=0.002,
        )


class TestPackedEventsInOneTable(EventsInterfaceTestMixin):
    """Every event of a packed array written as one table, with each event's code in an `event_code` column."""

    data_interface_cls = MedPCPackedEventsInterface
    expected_event_sources = ("A", "B", "T")
    expected_rows_per_table = {"Event": 1800}
    expected_columns_per_table = {"Event": ("timestamp", "event_code")}
    expected_temporal_alignment_keys = ("event",)

    interface_kwargs = dict(
        file_path=MEDPC_DATA_PATH / "event_type_in_column_laubach_lab" / "ExampleFile2",
        session_header={"Start Date": "09/25/15", "Subject": "ML03"},
        event_extraction_configuration={"event": {"event_source": "A"}},
        time_unit=0.002,
    )

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)
        events = nwbfile.events["Event"]

        # The first values of array A are 10602.001, 10602.011, 10602.051, 10852.021 and 10900.001: a tick of
        # 2 ms before the point and the code after it.
        expected_first_timestamps = [21.204, 21.204, 21.204, 21.704, 21.8]
        first_timestamps = events["timestamp"][:5]
        assert np.allclose(first_timestamps, expected_first_timestamps)

        expected_first_event_codes = [1, 11, 51, 21, 1]
        first_event_codes = list(events["event_code"][:5])
        assert first_event_codes == expected_first_event_codes

        nwbfile.read_io.close()


class TestPackedVariableWidthCodes(EventsInterfaceTestMixin):
    """A packed-code file whose codes are not all the same width: `.1`, `.11` and `.987` sit in one array and
    print as three decimals apiece. The deposited MSN program states the unit, so the times can be checked
    against it rather than inferred."""

    data_interface_cls = MedPCPackedEventsInterface
    expected_event_sources = ("A", "C", "J", "L", "M", "N", "O", "P", "V", "Y", "Z")
    expected_rows_per_table = {
        "ATrialOffset": 16,
        "AxTrialOffset": 16,
        "AxTrialOnset": 16,
        "DrlOnset": 1,
        "DrlReinforcer": 54,
        "FoodCupEntry": 170,
        "FoodCupExit": 170,
        "FoodDelivery": 32,
        "LeverPress": 121,
        "PciToDrlTransition": 1,
        "PreCsPeriod": 32,
        "SessionEnd": 1,
        "SessionStart": 1,
    }
    expected_columns_per_table = {
        "ATrialOffset": ("timestamp", "event_code"),
        "AxTrialOffset": ("timestamp", "event_code"),
        "AxTrialOnset": ("timestamp", "event_code"),
        "DrlOnset": ("timestamp", "event_code"),
        "DrlReinforcer": ("timestamp", "event_code"),
        "FoodCupEntry": ("timestamp", "event_code"),
        "FoodCupExit": ("timestamp", "event_code"),
        "FoodDelivery": ("timestamp", "event_code"),
        "LeverPress": ("timestamp", "event_code"),
        "PciToDrlTransition": ("timestamp", "event_code"),
        "PreCsPeriod": ("timestamp", "event_code"),
        "SessionEnd": ("timestamp", "event_code"),
        "SessionStart": ("timestamp", "event_code"),
    }
    expected_temporal_alignment_keys = (
        "event_999",
        "event_987",
        "event_100",
        "event_110",
        "event_400",
        "event_240",
        "event_300",
        "event_200",
        "event_998",
        "event_531",
        "event_307",
        "event_218",
        "event_155",
    )
    event_names = {
        "event_999": "session_start",
        "event_987": "pre_cs_period",
        "event_100": "food_cup_entry",
        "event_110": "food_cup_exit",
        "event_400": "ax_trial_offset",
        "event_240": "ax_trial_onset",
        "event_300": "a_trial_offset",
        "event_200": "food_delivery",
        "event_998": "pci_to_drl_transition",
        "event_531": "drl_onset",
        "event_307": "lever_press",
        "event_218": "drl_reinforcer",
        "event_155": "session_end",
    }

    interface_kwargs = dict(
        file_path=MEDPC_DATA_PATH / "variable_width_event_codes" / "R6_inh_s13.txt",
        session_header={"Start Date": "05/08/21", "Experiment": "D BOX 6 SUBJ 6"},
        event_extraction_configuration={
            "event": {"event_source": "J", "separation": {"by_payload_fields": ["event_code"], "select": "all"}}
        },
        # The program says so twice: `\H = TIME IN HUNDREDTHS OF A SECOND`, and `.02": ADD H; ADD H`, which
        # advances H by two every twentieth of a second.
        time_unit="centiseconds",
    )

    def test_get_metadata(self, setup_interface):
        metadata = self.interface.get_metadata()
        event_types = metadata["Events"]["medpc"]["event_types"]

        assert metadata["NWBFile"]["session_start_time"] == datetime(2021, 5, 8, 10, 33, 49)
        assert metadata["NWBFile"]["protocol"] == "A inhibicion"
        # This deposit leaves `Subject` empty and puts the animal's identity in `Experiment`, so there is no
        # subject_id to report and the experiment description carries the box and subject numbers instead.
        assert metadata["Subject"].get("subject_id") is None
        assert metadata["NWBFile"]["experiment_description"] == "D BOX 6 SUBJ 6"

        # Thirteen codes of one, two and three digits, in the order they first occur.
        assert list(event_types) == [
            "event_999",
            "event_987",
            "event_100",
            "event_110",
            "event_400",
            "event_240",
            "event_300",
            "event_200",
            "event_998",
            "event_531",
            "event_307",
            "event_218",
            "event_155",
        ]

    def test_add_to_nwbfile(self, setup_interface):
        metadata = self.edit_metadata(self.interface.get_metadata())
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        counts = {name: len(table) for name, table in nwbfile.events.items()}
        assert sum(counts.values()) == 631
        assert counts["FoodCupEntry"] == 170
        assert counts["FoodCupExit"] == 170
        assert counts["LeverPress"] == 121
        assert counts["DrlReinforcer"] == 54
        # Written once each, and a code is an event type whether it fires once or a hundred times.
        assert counts["SessionStart"] == 1
        assert counts["PciToDrlTransition"] == 1
        assert counts["SessionEnd"] == 1

        # `0.999` is code 999 at hundredth 0, so the session-start marker sits at t=0, and the first food cup
        # entry is `2432.100`, hundredth 2432.
        assert nwbfile.get_events_table("SessionStart")["timestamp"][:] == [0.0]
        entries = nwbfile.get_events_table("FoodCupEntry")
        assert np.allclose(entries["timestamp"][:3], [24.32, 24.38, 24.60])

    def test_a_ten_times_larger_unit_runs_past_the_session(self):
        # The header gives the session as 10:33:49 to 11:47:17, so 4408 s. Read as deciseconds the last event
        # lands at over twelve hours, which the session-length check refuses.
        interface_kwargs = dict(self.interface_kwargs)
        interface_kwargs["time_unit"] = "deciseconds"
        expected_message = (
            "The last event read from the MedPC variable 'J' is at 44078.4 s, but the header says the "
            "session ran 4408 s, from '10:33:49' to '11:47:17'. "
            "No event can happen after the session ended, so the values are coming out larger than the "
            "program wrote them. Check the MSN program that wrote the file: `time_unit` against what it "
            "divided by before storing, which for a program that stored the raw BTIME counter is the "
            "resolution MED-PC was installed at (0.002 on a 2 ms system, 0.005 on a 5 ms one), and, where "
            "`relative_mode` is on, that it really wrote intervals, since accumulating times that were "
            "already elapsed inflates them exactly this way. If the program shows the file is already being "
            "read as it was written, this is a layout NeuroConv does not support yet: please open an issue "
            "at https://github.com/catalystneuro/neuroconv/issues with the program and a sample file."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            MedPCPackedEventsInterface(**interface_kwargs)

    def test_round_trip(self, setup_interface, tmp_path):
        metadata = self.edit_metadata(self.interface.get_metadata())
        nwbfile_path = tmp_path / "test_medpc_variable_width.nwb"

        self.interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

        nwbfile = read_nwb(nwbfile_path)
        assert np.allclose(nwbfile.get_events_table("FoodCupEntry")["timestamp"][:3], [24.32, 24.38, 24.60])
        nwbfile.read_io.close()


class TestPackedRelativeMode(EventsInterfaceTestMixin):
    """A file written in Med Associates' Relative Mode, where each stored value is the interval since the
    previous event rather than the time since the session began, so the array does not increase and the
    values are times only once accumulated."""

    data_interface_cls = MedPCPackedEventsInterface
    expected_event_sources = ("C", "W", "Y")
    expected_rows_per_table = {"LeverPress": 141}
    expected_columns_per_table = {"LeverPress": ("timestamp", "event_code")}
    expected_temporal_alignment_keys = ("event_1",)
    event_names = {"event_1": "lever_press"}

    interface_kwargs = dict(
        file_path=MEDPC_DATA_PATH / "relative_mode" / "!2025-09-06_09h25m.Subject H4",
        # The hour is space-padded in the header, "Start Time:  9:25:32", which is how MED-PC writes a
        # single digit; the session is still selected by the value rather than by the whole line.
        session_header={"Start Date": "09/06/25", "Subject": "H4"},
        event_extraction_configuration={
            "event": {"event_source": "C", "separation": {"by_payload_fields": ["event_code"], "select": "all"}}
        },
        # No program was deposited, so the unit cannot be read from the source that wrote it. Seconds is ruled
        # out across the deposit, since the intervals would then span several times the session, and both
        # deciseconds and centiseconds fit. Nothing below turns on which of the two is right.
        time_unit="deciseconds",
        relative_mode=True,
    )

    def test_get_metadata(self, setup_interface):
        metadata = self.interface.get_metadata()

        assert metadata["NWBFile"]["session_start_time"] == datetime(2025, 9, 6, 9, 25, 32)
        assert metadata["Subject"]["subject_id"] == "H4"
        assert metadata["NWBFile"]["protocol"] == "SubFLI"
        # One code, `.1`, so the array holds a single event type.
        assert list(metadata["Events"]["medpc"]["event_types"]) == ["event_1"]

    def test_add_to_nwbfile(self, setup_interface):
        metadata = self.edit_metadata(self.interface.get_metadata())
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        table = nwbfile.get_events_table("LeverPress")
        assert len(table) == 141

        # The values are intervals, so accumulating them is what makes them times. Reading them as printed
        # would put later events before earlier ones.
        timestamps = np.asarray(table["timestamp"][:])
        assert np.allclose(timestamps[:3], [6.4, 7.6, 14.8])
        assert np.all(np.diff(timestamps) >= 0)

    def test_reading_the_intervals_as_elapsed_times_is_refused(self):
        # The whole point of the layout: without relative_mode the values decode without error and produce a
        # series that runs backwards, which is the only signal the file gives that it was misread.
        interface_kwargs = dict(self.interface_kwargs)
        interface_kwargs["relative_mode"] = False
        expected_message = (
            "The onsets read from the MedPC variable 'C' (event type '1') run backwards: event 0 is at "
            "6.4 s and event 1 is at 1.2 s. "
            "Onsets cannot go backwards. Check the MSN program that wrote the file. The likeliest cause is "
            "Med Associates' Relative Mode, where the program stored the time since the previous event "
            "rather than the time since the session began: pass `relative_mode=True` to accumulate them. "
            "Failing that, a `time_unit` other than the one the program divided by before storing. If the "
            "program shows the file is already being read as it was written, this is a layout NeuroConv "
            "does not support yet: please open an issue at "
            "https://github.com/catalystneuro/neuroconv/issues with the program and a sample file."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            MedPCPackedEventsInterface(**interface_kwargs)

    def test_round_trip(self, setup_interface, tmp_path):
        metadata = self.edit_metadata(self.interface.get_metadata())
        nwbfile_path = tmp_path / "test_medpc_relative_mode.nwb"

        self.interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata)

        nwbfile = read_nwb(nwbfile_path)
        assert np.allclose(nwbfile.get_events_table("LeverPress")["timestamp"][:3], [6.4, 7.6, 14.8])
        nwbfile.read_io.close()


class TestEncodingEdgeCases:
    """Encodings and error paths that no published file covers, so each is written here.

    MedPC records neither the unit the program divided by, the resolution of the box's clock, nor whether a
    stored value is elapsed or an interval, and every wrong reading of those decodes without error. The cases
    below are the ones the files on gin cannot exercise: units nothing published uses, a `DISKFORMAT` that
    prints no decimals, and both sides of the check that decides whether a pooled array's order is a time
    order.
    """

    SESSION_HEADER = {"Start Date": "04/10/19", "Start Time": "12:36:13"}

    @staticmethod
    def write_medpc_file(file_path, arrays: dict[str, list[float]], columns: int = 5, decimals: int = 3) -> None:
        """Write a MED-PC IV annotated file holding one session and the given arrays.

        ``decimals`` is `DISKFORMAT`'s second half, the digits printed after the decimal point. It is what fixes
        how many digits a fraction-packed event code occupies, so a test that wants two-digit codes writes two.
        """
        lines = [
            r"File: C:\MED-PC IV\DATA\!2019-04-10_12h36m.Subject TEST-01",
            "",
            "",
            "Start Date: 04/10/19",
            "End Date: 04/10/19",
            "Subject: TEST-01",
            "Experiment: ",
            "Group: 1",
            "Box: 1",
            "Start Time: 12:36:13",
            "End Time: 13:38:19",
            "MSN: TEST_PROGRAM",
        ]
        for name, values in sorted(arrays.items()):
            lines.append(f"{name}:")
            for start in range(0, len(values), columns):
                row = "".join(f"{value:13.{decimals}f}" for value in values[start : start + columns])
                lines.append(f"{start:6d}:{row}")
        file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @pytest.mark.parametrize(
        "time_unit, expected",
        [
            ("deciseconds", [15.0, 22.5, 30.0]),
            ("milliseconds", [0.15, 0.225, 0.3]),
        ],
    )
    def test_a_scaled_unit(self, tmp_path, time_unit, expected):
        # Neither unit appears in any file on gin, which between them cover seconds, centiseconds and raw ticks.
        path = tmp_path / "scaled.txt"
        self.write_medpc_file(path, {"A": [150.0, 225.0, 300.0]})

        interface = MedPCArrayEventsInterface(
            file_path=path,
            session_header=self.SESSION_HEADER,
            event_extraction_configuration={"A": {"event_source": "A"}},
            time_unit=time_unit,
        )

        assert np.allclose(interface.get_event_times("A"), expected)

    def test_durations_take_the_same_unit_as_the_onsets(self, tmp_path):
        # The only published onset-and-duration pair is in seconds, a scale factor of one, which cannot show
        # whether the durations are scaled at all.
        path = tmp_path / "durative.txt"
        self.write_medpc_file(path, {"G": [100.0, 300.0], "E": [50.0, 25.0]})

        interface = MedPCArrayEventsInterface(
            file_path=path,
            session_header=self.SESSION_HEADER,
            event_extraction_configuration={"G": {"event_source": "G", "event_source_options": {"duration": "E"}}},
            time_unit="centiseconds",
        )
        nwbfile = mock_NWBFile()
        metadata = interface.get_metadata()
        metadata["Events"]["medpc"]["event_types"]["G"]["event_name"] = "port_entries"
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        port_entries = nwbfile.get_events_table("PortEntries")
        assert np.allclose(port_entries["timestamp"][:], [1.0, 3.0])
        assert np.allclose(port_entries["duration"][:], [0.5, 0.25])

    def test_a_file_printing_no_decimals_cannot_hold_a_packed_code(self, tmp_path):
        # `DISKFORMAT = 13` prints no decimals at all, which is the commonest setting of the 361 programs
        # surveyed, and is why those programs pack the code into the leading digits instead. Without this the
        # file would read as a single event type holding every event.
        path = tmp_path / "no_decimals.txt"
        self.write_medpc_file(path, {"A": [10602.0, 10900.0]}, decimals=0)

        expected_message = (
            "The values of 'A' print no digits after the decimal point, so they cannot carry a packed "
            "code. A program whose `DISKFORMAT` leaves no decimals either writes the codes into a companion "
            "array or packs them into the leading digits instead, and NeuroConv reads neither layout yet. "
            "Please open an issue at https://github.com/catalystneuro/neuroconv/issues with the program and "
            "a sample file."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            MedPCPackedEventsInterface(
                file_path=path,
                session_header=self.SESSION_HEADER,
                event_extraction_configuration={"event": {"event_source": "A"}},
            ).get_event_times("event")

    def test_events_grouped_by_type_are_not_read_as_backwards(self, tmp_path):
        # A program may write every event of one type before the next, so the pooled array is not sorted even
        # though each type's own onsets climb. Every published packed file interleaves its types, so nothing on
        # gin covers this. The order check is per type for exactly this reason.
        path = tmp_path / "grouped.txt"
        self.write_medpc_file(path, {"B": [1.1, 2.1, 3.1, 1.2, 2.2]})

        interface = MedPCPackedEventsInterface(
            file_path=path,
            session_header=self.SESSION_HEADER,
            event_extraction_configuration={
                "event": {"event_source": "B", "separation": {"by_payload_fields": ["event_code"], "select": "all"}}
            },
        )

        assert np.allclose(interface.get_event_times("event_100"), [1.0, 2.0, 3.0])
        assert np.allclose(interface.get_event_times("event_200"), [1.0, 2.0])

    def test_interleaved_events_out_of_order_are_caught(self, tmp_path):
        # The counterpart of the grouped case. Here the types alternate, so the program was writing events as
        # they happened and the pooled order is a time order. A program that times two of its event types
        # differently and stores them in one array shows up exactly like this, and only the pooled check
        # catches it.
        path = tmp_path / "interleaved.txt"
        self.write_medpc_file(path, {"B": [1.003, 75.001, 78.001, 17.003]})

        expected_message = (
            "The onsets read from the MedPC variable 'B' run backwards: event 2 is at 78 s and event 3 is "
            "at 17 s. "
            "Onsets cannot go backwards. Check the MSN program that wrote the file. The likeliest cause is "
            "Med Associates' Relative Mode, where the program stored the time since the previous event "
            "rather than the time since the session began: pass `relative_mode=True` to accumulate them. "
            "Failing that, a `time_unit` other than the one the program divided by before storing. If the "
            "program shows the file is already being read as it was written, this is a layout NeuroConv "
            "does not support yet: please open an issue at "
            "https://github.com/catalystneuro/neuroconv/issues with the program and a sample file."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            MedPCPackedEventsInterface(
                file_path=path,
                session_header=self.SESSION_HEADER,
                event_extraction_configuration={"event": {"event_source": "B"}},
            ).get_event_times("event")

    def test_a_resolution_of_zero_raises(self, tmp_path):
        path = tmp_path / "zero_rate.txt"
        self.write_medpc_file(path, {"A": [1.0]})

        expected_message = (
            "`time_unit` is 0.0, which is not a length of time. A number states what one stored value is "
            "worth in seconds, so a raw BTIME counter takes the box's timing resolution: 0.002 on a 2 ms "
            "system, 0.005 on a 5 ms one."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            MedPCArrayEventsInterface(
                file_path=path,
                session_header=self.SESSION_HEADER,
                event_extraction_configuration={"A": {"event_source": "A"}},
                time_unit=0.0,
            )

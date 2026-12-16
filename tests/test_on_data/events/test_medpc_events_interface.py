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
    # Array D is empty. G holds the port entry times, and E lacks a duration for the final entry.
    expected_tables = {
        "LeftNosePokeTimes": {
            "row_count": 114,
            "columns": ("timestamp",),
            "rows": {0: (12.35,), 1: (13.0,), 2: (13.85,), 3: (89.0,), 4: (93.15,)},
        },
        "LeftRewardTimes": {
            "row_count": 49,
            "columns": ("timestamp",),
            "rows": {0: (12.35,), 1: (89.0,), 2: (174.45,), 3: (238.1,), 4: (282.85,)},
        },
        "PortEntries": {
            "row_count": 175,
            "columns": ("timestamp", "duration"),
            "rows": {
                0: (58.05, 0.8),
                1: (105.9, 0.7),
                2: (106.65, 0.19),
                3: (115.7, 0.55),
                4: (200.8, 2.54),
                174: (3593.0, np.nan),
            },
        },
        "RightNosePokeTimes": {
            "row_count": 27,
            "columns": ("timestamp",),
            "rows": {0: (190.5,), 1: (253.6,), 2: (255.5,), 3: (335.85,), 4: (475.5,)},
        },
        "RightRewardTimes": {"row_count": 0, "columns": ("timestamp",), "rows": {}},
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
        with pytest.warns(FutureWarning, match="`set_aligned_timestamps` is deprecated and will be removed in v0.13.0"):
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
        nwbfile.read_io.close()


class TestPerArrayTyeLab(EventsInterfaceTestMixin):
    """A per-array file from a second lab, whose program writes one value per index line rather than five,
    and whose `.MPC` source names what each array holds."""

    data_interface_cls = MedPCArrayEventsInterface
    expected_event_sources = ("A", "C", "G", "H", "I", "K", "M", "N", "P", "Q", "R", "S", "V", "W")
    # Each presentation in S has a code in K. The laser never switched off during this session.
    expected_tables = {
        "CsPresentation": {
            "row_count": 30,
            "columns": ("timestamp", "cs_type"),
            "rows": {
                0: (245.01, 3),
                1: (368.01, 1),
                2: (491.01, 3),
                3: (614.01, 3),
                4: (732.01, 2),
            },
        },
        "EthanolLaserTriggerOff": {"row_count": 0, "columns": ("timestamp",), "rows": {}},
        "LickEndEthanol": {
            "row_count": 906,
            "columns": ("timestamp",),
            "rows": {0: (259.23,), 1: (259.35,), 2: (259.46,), 3: (259.57,), 4: (259.67,)},
        },
        "LickEndWater": {
            "row_count": 12,
            "columns": ("timestamp",),
            "rows": {0: (494.34,), 1: (524.96,), 2: (617.46,), 3: (1222.41,), 4: (1223.0,)},
        },
        "LickStartEthanol": {
            "row_count": 906,
            "columns": ("timestamp",),
            "rows": {0: (259.2,), 1: (259.32,), 2: (259.42,), 3: (259.52,), 4: (259.62,)},
        },
        "LickStartWater": {
            "row_count": 12,
            "columns": ("timestamp",),
            "rows": {0: (494.3,), 1: (524.94,), 2: (617.38,), 3: (1222.29,), 4: (1222.89,)},
        },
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


class TestPackedWithLegend(EventsInterfaceTestMixin):
    """A packed-code file whose event codes are known: every event is a TIME.EVENTCODE value in array A,
    and the legend of `ExampleFile2` names each code."""

    data_interface_cls = MedPCPackedEventsInterface
    expected_event_sources = ("A", "B", "T")
    # The integer part counts 2 ms ticks. The fractional digits give the code in the legend.
    expected_tables = {
        "ConcentrationHigh": {
            "row_count": 6,
            "columns": ("timestamp", "event_code"),
            "rows": {
                0: (10602 * 0.002, 51),
                1: (43920 * 0.002, 51),
                2: (75454 * 0.002, 51),
                3: (105526 * 0.002, 51),
                4: (236902 * 0.002, 51),
            },
        },
        "ConcentrationLow": {
            "row_count": 6,
            "columns": ("timestamp", "event_code"),
            "rows": {
                0: (28763 * 0.002, 50),
                1: (60393 * 0.002, 50),
                2: (90519 * 0.002, 50),
                3: (207262 * 0.002, 50),
                4: (280458 * 0.002, 50),
            },
        },
        "Lick": {
            "row_count": 1127,
            "columns": ("timestamp", "event_code"),
            "rows": {
                0: (10602 * 0.002, 1),
                1: (10900 * 0.002, 1),
                2: (28763 * 0.002, 1),
                3: (28875 * 0.002, 1),
                4: (28947 * 0.002, 1),
            },
        },
        "PumpAOff": {
            "row_count": 117,
            "columns": ("timestamp", "event_code"),
            "rows": {
                0: (10852 * 0.002, 21),
                1: (11150 * 0.002, 21),
                2: (25602 * 0.002, 21),
                3: (44170 * 0.002, 21),
                4: (44488 * 0.002, 21),
            },
        },
        "PumpAOn": {
            "row_count": 113,
            "columns": ("timestamp", "event_code"),
            "rows": {
                0: (10602 * 0.002, 11),
                1: (10900 * 0.002, 11),
                2: (43920 * 0.002, 11),
                3: (44238 * 0.002, 11),
                4: (44734 * 0.002, 11),
            },
        },
        "PumpBOff": {
            "row_count": 211,
            "columns": ("timestamp", "event_code"),
            "rows": {
                0: (29013 * 0.002, 22),
                1: (29272 * 0.002, 22),
                2: (30072 * 0.002, 22),
                3: (30425 * 0.002, 22),
                4: (30691 * 0.002, 22),
            },
        },
        "PumpBOn": {
            "row_count": 208,
            "columns": ("timestamp", "event_code"),
            "rows": {
                0: (28763 * 0.002, 12),
                1: (29022 * 0.002, 12),
                2: (29822 * 0.002, 12),
                3: (30175 * 0.002, 12),
                4: (30441 * 0.002, 12),
            },
        },
        "Shift": {
            "row_count": 12,
            "columns": ("timestamp", "event_code"),
            "rows": {
                0: (25602 * 0.002, 52),
                1: (43763 * 0.002, 52),
                2: (58920 * 0.002, 52),
                3: (75393 * 0.002, 52),
                4: (90454 * 0.002, 52),
            },
        },
    }
    expected_temporal_alignment_keys = (
        "lick",
        "pump_a_on",
        "pump_a_off",
        "pump_b_on",
        "pump_b_off",
        "concentration_low",
        "concentration_high",
        "shift",
    )

    interface_kwargs = dict(
        file_path=MEDPC_DATA_PATH / "event_type_in_column_laubach_lab" / "ExampleFile2",
        session_header={"Start Date": "09/25/15", "Subject": "ML03"},
        # One entry per code the legend names, in the legend's order.
        event_extraction_configuration={
            "lick": {"event_source": "A", "event_selection": {"event_code": [1]}},
            "pump_a_on": {"event_source": "A", "event_selection": {"event_code": [11]}},
            "pump_a_off": {"event_source": "A", "event_selection": {"event_code": [21]}},
            "pump_b_on": {"event_source": "A", "event_selection": {"event_code": [12]}},
            "pump_b_off": {"event_source": "A", "event_selection": {"event_code": [22]}},
            "concentration_low": {"event_source": "A", "event_selection": {"event_code": [50]}},
            "concentration_high": {"event_source": "A", "event_selection": {"event_code": [51]}},
            "shift": {"event_source": "A", "event_selection": {"event_code": [52]}},
        },
        # The program clocks at 2 ms, so the integer part of each value is in 500ths of a second.
        time_unit=0.002,
    )

    def test_get_metadata(self, setup_interface):
        metadata = self.interface.get_metadata()
        event_types = metadata["Events"]["medpc"]["event_types"]

        # One event type per entry, in the order of the configuration.
        assert metadata["NWBFile"]["session_start_time"] == datetime(2015, 9, 25, 10, 38, 46)
        assert metadata["Subject"]["subject_id"] == "ML03"
        assert metadata["NWBFile"]["protocol"] == "Lick_CShift_FI30_Box123"
        assert metadata["NWBFile"]["experiment_description"] == "value switching"

        assert list(event_types) == [
            "lick",
            "pump_a_on",
            "pump_a_off",
            "pump_b_on",
            "pump_b_off",
            "concentration_low",
            "concentration_high",
            "shift",
        ]
        assert event_types["pump_a_on"] == {
            "event_name": "pump_a_on",
            "columns": {"event_code": {"column_name": "event_code"}},
        }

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
        # The event types are the keys of the configuration, so the array is first read when the events are.
        interface = MedPCPackedEventsInterface(**interface_kwargs)
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            interface.get_event_times("lick")


class TestPackedWithoutLegend(EventsInterfaceTestMixin):
    """A packed-code file whose codes are not known: `ExampleFile1` ships no legend, and the MSN template
    beside it is a later version whose numbering disagrees with the file, so the codes cannot be named."""

    data_interface_cls = MedPCPackedEventsInterface
    expected_event_sources = ("A", "B")
    # The integer part counts 2 ms ticks. With no legend the three fractional digits name each table.
    expected_tables = {
        "Code001": {
            "row_count": 1447,
            "columns": ("timestamp",),
            "rows": {
                0: (9544 * 0.002,),
                1: (9604 * 0.002,),
                2: (9671 * 0.002,),
                3: (9730 * 0.002,),
                4: (9792 * 0.002,),
            },
        },
        "Code002": {
            "row_count": 56,
            "columns": ("timestamp",),
            "rows": {
                0: (23194 * 0.002,),
                1: (57699 * 0.002,),
                2: (70908 * 0.002,),
                3: (73988 * 0.002,),
                4: (249954 * 0.002,),
            },
        },
        "Code004": {
            "row_count": 69,
            "columns": ("timestamp",),
            "rows": {
                0: (8575 * 0.002,),
                1: (16488 * 0.002,),
                2: (28060 * 0.002,),
                3: (34365 * 0.002,),
                4: (38485 * 0.002,),
            },
        },
        "Code012": {"row_count": 2, "columns": ("timestamp",), "rows": {0: (230623 * 0.002,), 1: (842686 * 0.002,)}},
        "Code029": {
            "row_count": 106,
            "columns": ("timestamp",),
            "rows": {
                0: (8590 * 0.002,),
                1: (16503 * 0.002,),
                2: (28075 * 0.002,),
                3: (34380 * 0.002,),
                4: (38500 * 0.002,),
            },
        },
        "Code030": {
            "row_count": 71,
            "columns": ("timestamp",),
            "rows": {
                0: (9599 * 0.002,),
                1: (17621 * 0.002,),
                2: (23912 * 0.002,),
                3: (29196 * 0.002,),
                4: (35412 * 0.002,),
            },
        },
        "Code032": {
            "row_count": 53,
            "columns": ("timestamp",),
            "rows": {
                0: (230624 * 0.002,),
                1: (245629 * 0.002,),
                2: (251579 * 0.002,),
                3: (256854 * 0.002,),
                4: (262834 * 0.002,),
            },
        },
        "Code034": {
            "row_count": 54,
            "columns": ("timestamp",),
            "rows": {
                0: (2500 * 0.002,),
                1: (230624 * 0.002,),
                2: (245629 * 0.002,),
                3: (251579 * 0.002,),
                4: (256854 * 0.002,),
            },
        },
        "Code036": {
            "row_count": 72,
            "columns": ("timestamp",),
            "rows": {
                0: (2500 * 0.002,),
                1: (9599 * 0.002,),
                2: (17621 * 0.002,),
                3: (23912 * 0.002,),
                4: (29196 * 0.002,),
            },
        },
        "Code041": {
            "row_count": 106,
            "columns": ("timestamp",),
            "rows": {
                0: (9090 * 0.002,),
                1: (17003 * 0.002,),
                2: (28575 * 0.002,),
                3: (34880 * 0.002,),
                4: (39000 * 0.002,),
            },
        },
    }
    expected_temporal_alignment_keys = ("036", "034", "004", "029", "041", "001", "030", "002", "012", "032")
    event_names = {
        "036": "code_036",
        "034": "code_034",
        "004": "code_004",
        "029": "code_029",
        "041": "code_041",
        "001": "code_001",
        "030": "code_030",
        "002": "code_002",
        "012": "code_012",
        "032": "code_032",
    }

    interface_kwargs = dict(
        file_path=MEDPC_DATA_PATH / "event_type_in_column_laubach_lab" / "ExampleFile1",
        session_header={"Start Date": "09/17/15", "Subject": "EX01"},
        # No legend names the codes, so every code found is written, one event type each.
        events_variable="A",
        time_unit=0.002,
    )

    def test_get_metadata(self, setup_interface):
        metadata = self.interface.get_metadata()
        event_types = metadata["Events"]["medpc"]["event_types"]

        # A code the legend does not name is still read; it takes its digits as both its identifier and its
        # name, so the file is read completely and the user renames what they recognize.
        assert metadata["NWBFile"]["session_start_time"] == datetime(2015, 9, 17, 14, 23, 8)
        assert metadata["Subject"]["subject_id"] == "EX01"
        assert metadata["NWBFile"]["protocol"] == "Switch30-l(8-2)"
        assert metadata["NWBFile"]["experiment_description"] == "MedParse Ex"

        assert set(event_types) == {"036", "034", "004", "029", "041", "001", "030", "032", "002", "012"}
        assert event_types["029"]["event_name"] == "029"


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


def test_packed_selection_by_another_field_raises():
    expected_message = (
        "Event extraction entry 'event' selects by ['code'], but a packed MedPC event carries one field, 'event_code'."
    )
    with pytest.raises(ValueError, match=re.escape(expected_message)):
        MedPCPackedEventsInterface(
            file_path=MEDPC_DATA_PATH / "event_type_in_column_laubach_lab" / "ExampleFile2",
            session_header={"Start Date": "09/25/15", "Subject": "ML03"},
            event_extraction_configuration={"event": {"event_source": "A", "event_selection": {"code": [1]}}},
            time_unit=0.002,
        )


class TestPackedEventsInOneTable(EventsInterfaceTestMixin):
    """Every event of a packed array written as one table, with each event's code in an `event_code` column."""

    data_interface_cls = MedPCPackedEventsInterface
    expected_event_sources = ("A", "B", "T")
    # Array A starts with 10602.001, 10602.011 and 10602.051, three codes at the same 2 ms tick.
    expected_tables = {
        "Event": {
            "row_count": 1800,
            "columns": ("timestamp", "event_code"),
            "rows": {
                0: (10602 * 0.002, 1),
                1: (10602 * 0.002, 11),
                2: (10602 * 0.002, 51),
                3: (10852 * 0.002, 21),
                4: (10900 * 0.002, 1),
            },
        },
    }
    expected_temporal_alignment_keys = ("event",)

    interface_kwargs = dict(
        file_path=MEDPC_DATA_PATH / "event_type_in_column_laubach_lab" / "ExampleFile2",
        session_header={"Start Date": "09/25/15", "Subject": "ML03"},
        event_extraction_configuration={"event": {"event_source": "A"}},
        time_unit=0.002,
    )


class TestPackedVariableWidthCodes(EventsInterfaceTestMixin):
    """A packed-code file whose codes are not all the same width: `.1`, `.11` and `.987` sit in one array and
    print as three decimals apiece. The deposited MSN program states the unit, so the times can be checked
    against it rather than inferred."""

    data_interface_cls = MedPCPackedEventsInterface
    expected_event_sources = ("A", "C", "J", "L", "M", "N", "O", "P", "V", "Y", "Z")
    # The program counts centiseconds and mixes codes of different widths in one array.
    expected_tables = {
        "ATrialOffset": {
            "row_count": 16,
            "columns": ("timestamp",),
            "rows": {
                0: (18044 * 0.01,),
                1: (24032 * 0.01,),
                2: (27732 * 0.01,),
                3: (59116 * 0.01,),
                4: (73502 * 0.01,),
            },
        },
        "AxTrialOffset": {
            "row_count": 16,
            "columns": ("timestamp",),
            "rows": {0: (2884 * 0.01,), 1: (15414 * 0.01,), 2: (36360 * 0.01,), 3: (47376 * 0.01,), 4: (79122 * 0.01,)},
        },
        "AxTrialOnset": {
            "row_count": 16,
            "columns": ("timestamp",),
            "rows": {0: (3684 * 0.01,), 1: (16216 * 0.01,), 2: (37162 * 0.01,), 3: (48178 * 0.01,), 4: (79924 * 0.01,)},
        },
        "DrlOnset": {"row_count": 1, "columns": ("timestamp",), "rows": {0: (320430 * 0.01,)}},
        "DrlReinforcer": {
            "row_count": 54,
            "columns": ("timestamp",),
            "rows": {
                0: (322300 * 0.01,),
                1: (327072 * 0.01,),
                2: (328958 * 0.01,),
                3: (331462 * 0.01,),
                4: (333916 * 0.01,),
            },
        },
        "FoodCupEntry": {
            "row_count": 170,
            "columns": ("timestamp",),
            "rows": {0: (2432 * 0.01,), 1: (2438 * 0.01,), 2: (2460 * 0.01,), 3: (3512 * 0.01,), 4: (13468 * 0.01,)},
        },
        "FoodCupExit": {
            "row_count": 170,
            "columns": ("timestamp",),
            "rows": {0: (2436 * 0.01,), 1: (2458 * 0.01,), 2: (2500 * 0.01,), 3: (3526 * 0.01,), 4: (13484 * 0.01,)},
        },
        "FoodDelivery": {
            "row_count": 32,
            "columns": ("timestamp",),
            "rows": {
                0: (18844 * 0.01,),
                1: (18946 * 0.01,),
                2: (24834 * 0.01,),
                3: (24936 * 0.01,),
                4: (28532 * 0.01,),
            },
        },
        "LeverPress": {
            "row_count": 121,
            "columns": ("timestamp",),
            "rows": {
                0: (320478 * 0.01,),
                1: (320506 * 0.01,),
                2: (320530 * 0.01,),
                3: (320560 * 0.01,),
                4: (320588 * 0.01,),
            },
        },
        "PciToDrlTransition": {"row_count": 1, "columns": ("timestamp",), "rows": {0: (308430 * 0.01,)}},
        "PreCsPeriod": {
            "row_count": 32,
            "columns": ("timestamp",),
            "rows": {0: (2082 * 0.01,), 1: (14614 * 0.01,), 2: (17242 * 0.01,), 3: (23232 * 0.01,), 4: (26930 * 0.01,)},
        },
        "SessionEnd": {"row_count": 1, "columns": ("timestamp",), "rows": {0: (440430 * 0.01,)}},
        "SessionStart": {"row_count": 1, "columns": ("timestamp",), "rows": {0: (0 * 0.01,)}},
    }
    expected_temporal_alignment_keys = (
        "999",
        "987",
        "100",
        "110",
        "400",
        "240",
        "300",
        "200",
        "998",
        "531",
        "307",
        "218",
        "155",
    )
    event_names = {
        "999": "session_start",
        "987": "pre_cs_period",
        "100": "food_cup_entry",
        "110": "food_cup_exit",
        "400": "ax_trial_offset",
        "240": "ax_trial_onset",
        "300": "a_trial_offset",
        "200": "food_delivery",
        "998": "pci_to_drl_transition",
        "531": "drl_onset",
        "307": "lever_press",
        "218": "drl_reinforcer",
        "155": "session_end",
    }

    interface_kwargs = dict(
        file_path=MEDPC_DATA_PATH / "variable_width_event_codes" / "R6_inh_s13.txt",
        session_header={"Start Date": "05/08/21", "Experiment": "D BOX 6 SUBJ 6"},
        events_variable="J",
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
            "999",
            "987",
            "100",
            "110",
            "400",
            "240",
            "300",
            "200",
            "998",
            "531",
            "307",
            "218",
            "155",
        ]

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


class TestPackedRelativeMode(EventsInterfaceTestMixin):
    """A file written in Med Associates' Relative Mode, where each stored value is the interval since the
    previous event rather than the time since the session began, so the array does not increase and the
    values are times only once accumulated."""

    data_interface_cls = MedPCPackedEventsInterface
    expected_event_sources = ("C", "W", "Y")
    # The program stores intervals in deciseconds. The rows give elapsed time from the first interval onward.
    expected_tables = {
        "LeverPress": {
            "row_count": 141,
            "columns": ("timestamp",),
            "rows": {0: (64 * 0.1,), 1: (76 * 0.1,), 2: (148 * 0.1,), 3: (159 * 0.1,), 4: (216 * 0.1,)},
        },
    }
    expected_temporal_alignment_keys = ("1",)
    event_names = {"1": "lever_press"}

    interface_kwargs = dict(
        file_path=MEDPC_DATA_PATH / "relative_mode" / "!2025-09-06_09h25m.Subject H4",
        # The hour is space-padded in the header, "Start Time:  9:25:32", which is how MED-PC writes a
        # single digit; the session is still selected by the value rather than by the whole line.
        session_header={"Start Date": "09/06/25", "Subject": "H4"},
        events_variable="C",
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
        assert list(metadata["Events"]["medpc"]["event_types"]) == ["1"]

    def check_read_nwb(self, nwbfile_path: str):
        super().check_read_nwb(nwbfile_path=nwbfile_path)
        nwbfile = read_nwb(nwbfile_path)

        timestamps = nwbfile.events["LeverPress"]["timestamp"][:]
        assert np.all(np.diff(timestamps) >= 0)

        nwbfile.read_io.close()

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
            events_variable="B",
        )

        assert np.allclose(interface.get_event_times("100"), [1.0, 2.0, 3.0])
        assert np.allclose(interface.get_event_times("200"), [1.0, 2.0])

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

from datetime import datetime, timezone

"""Data-free tests of the shared icephys tools, driven by ``MockIcephysInterface``.

These cover the format-independent machinery in ``neuroconv.tools.icephys``: the sweep ``TimeIntervals``
table and the hierarchy builder, both of which read back the per-sweep ``(start_index, count)`` rows any
icephys interface writes. No acquisition file is read. Format behaviour lives in the per-interface tests
on real data.
"""

import re

import numpy as np
import pytest
from pynwb import NWBHDF5IO, NWBFile, read_nwb
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv import ConverterPipe
from neuroconv.tools.icephys import (
    _add_patch_clamp_series_to_nwbfile,
    _add_sweep_time_intervals_to_nwbfile,
    _build_icephys_hierarchical_tables,
    _IcephysSeriesData,
    _IcephysStimulusTemplateData,
)
from neuroconv.tools.testing.data_interface_mixins import DataInterfaceTestMixin
from neuroconv.tools.testing.mock_interfaces import MockIcephysInterface

SAMPLING_FREQUENCY = 10_000.0
SWEEP_DURATION = 1.0
# A sweep stops at the time of its last sample, which is one sample period short of its full duration.
LAST_SAMPLE_OFFSET = SWEEP_DURATION - 1 / SAMPLING_FREQUENCY


def create_finalized_nwbfile(interfaces: list, metadata: dict | None = None) -> NWBFile:
    """Run several interfaces into one file and build the hierarchy, as an icephys converter does at the end."""
    converter = ConverterPipe(data_interfaces=interfaces)
    nwbfile = converter.create_nwbfile(metadata=metadata)
    _build_icephys_hierarchical_tables(nwbfile)
    return nwbfile


def create_runs(repetitions: list | None = None, conditions: list | None = None, num_runs: int = 4) -> list:
    """One mock interface per run, each its own protocol run and electrode, optionally labelled for grouping."""
    repetitions = repetitions or [None] * num_runs
    conditions = conditions or [None] * num_runs
    return [
        MockIcephysInterface(
            num_sweeps=2,
            starting_time=float(index * 10),
            protocol_run=f"run_{index}",
            repetition=repetition,
            condition=condition,
            metadata_key=f"run_{index}",
        )
        for index, (repetition, condition) in enumerate(zip(repetitions, conditions))
    ]


class TestMockIcephysInterfaceWithALongerStimulus(DataInterfaceTestMixin):
    """Two sweeps 10 s apart that stop recording after 10 samples, each against a command of 12 samples. The
    stimulus has times of its own, so the shared alignment tests replace and remap them as well."""

    data_interface_cls = MockIcephysInterface
    expected_session_start_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
    interface_kwargs = dict(
        num_sweeps=2, sweep_duration=1.0, sampling_frequency=10.0, inter_sweep_interval=9.0, stimulus_duration=1.2
    )
    expected_temporal_alignment_keys = ("mock", "mock_stimulus")

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)
        stimulus_timestamps = nwbfile.stimulus["CurrentClampStimulusSeriesMock"].get_timestamps()
        np.testing.assert_allclose(stimulus_timestamps[[0, 11, 12, 23]], [0.0, 1.1, 10.0, 11.1])
        nwbfile.read_io.close()


class TestMockIcephysInterfaceWithAStimulusTemplate(DataInterfaceTestMixin):
    """A template's times are relative to its own start, so the shared alignment tests leave it where it is."""

    data_interface_cls = MockIcephysInterface
    expected_session_start_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
    interface_kwargs = dict(num_sweeps=2, sampling_frequency=10.0, stimulus_template_duration=1.0)
    expected_temporal_alignment_keys = ("mock",)

    def check_read_nwb(self, nwbfile_path: str):
        nwbfile = read_nwb(nwbfile_path)
        template = nwbfile.stimulus_template["CurrentClampStimulusSeriesTemplateMock"]
        assert template.starting_time == 0.0
        nwbfile.read_io.close()


class TestSweepTimeIntervals:
    """The ``sweeps`` table: one row per distinct sweep interval, in time order, on either timing basis."""

    def test_series_written_with_a_rate(self):
        """Contiguous sweeps leave the samples regular, so the series carries a rate and no timestamps."""
        interface = MockIcephysInterface(
            num_sweeps=3, sweep_duration=SWEEP_DURATION, sampling_frequency=SAMPLING_FREQUENCY
        )
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        _add_sweep_time_intervals_to_nwbfile(nwbfile)

        sweeps = nwbfile.intervals["sweeps"]
        assert len(sweeps) == 3
        expected_starts = [0.0, 1.0, 2.0]
        assert list(sweeps.start_time[:]) == pytest.approx(expected_starts)
        assert list(sweeps.stop_time[:]) == pytest.approx([start + LAST_SAMPLE_OFFSET for start in expected_starts])

    def test_series_written_with_timestamps(self):
        """Inter-sweep gaps make the samples irregular, so the series carries explicit timestamps and no rate."""
        interface = MockIcephysInterface(
            num_sweeps=3,
            sweep_duration=SWEEP_DURATION,
            sampling_frequency=SAMPLING_FREQUENCY,
            inter_sweep_interval=0.5,
        )
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        _add_sweep_time_intervals_to_nwbfile(nwbfile)

        # The gap shows up between the sweeps, which each still span their own duration, and not inside them.
        sweeps = nwbfile.intervals["sweeps"]
        expected_starts = [0.0, 1.5, 3.0]
        assert list(sweeps.start_time[:]) == pytest.approx(expected_starts)
        assert list(sweeps.stop_time[:]) == pytest.approx([start + LAST_SAMPLE_OFFSET for start in expected_starts])

    def test_simultaneous_channels_are_one_row_each(self):
        """Two electrodes recorded together describe one sweep per range, not one per recordings row."""
        # Mirrors the real dual-patch fixture: one channel in current clamp, the other in voltage clamp.
        first_channel = MockIcephysInterface(num_sweeps=3, mode="current_clamp", metadata_key="a")
        second_channel = MockIcephysInterface(num_sweeps=3, mode="voltage_clamp", metadata_key="b")
        nwbfile = mock_NWBFile()
        first_channel.add_to_nwbfile(nwbfile=nwbfile)
        second_channel.add_to_nwbfile(nwbfile=nwbfile)

        _add_sweep_time_intervals_to_nwbfile(nwbfile)

        assert len(nwbfile.intracellular_recordings) == 6
        sweeps = nwbfile.intervals["sweeps"]
        assert len(sweeps) == 3
        assert list(sweeps.start_time[:]) == pytest.approx([0.0, 1.0, 2.0])

    def test_rows_are_sorted_and_keep_their_run(self):
        """Runs are written in interface order, so the intervals have to be sorted by time and labelled by run."""
        later_run = MockIcephysInterface(num_sweeps=2, starting_time=10.0, protocol_run="run_b", metadata_key="b")
        earlier_run = MockIcephysInterface(num_sweeps=2, starting_time=0.0, protocol_run="run_a", metadata_key="a")
        nwbfile = mock_NWBFile()
        # The later run is added first, so a table built in row order would come out unsorted.
        later_run.add_to_nwbfile(nwbfile=nwbfile)
        earlier_run.add_to_nwbfile(nwbfile=nwbfile)

        _add_sweep_time_intervals_to_nwbfile(nwbfile)

        sweeps = nwbfile.intervals["sweeps"]
        assert list(sweeps.start_time[:]) == pytest.approx([0.0, 1.0, 10.0, 11.0])
        assert list(sweeps.protocol_run[:]) == ["run_a", "run_a", "run_b", "run_b"]

    def test_round_trip(self, tmp_path):
        interface = MockIcephysInterface(num_sweeps=3)
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)
        _add_sweep_time_intervals_to_nwbfile(nwbfile)

        nwbfile_path = tmp_path / "test_sweep_intervals.nwb"
        with NWBHDF5IO(path=nwbfile_path, mode="w") as io:
            io.write(nwbfile)

        with NWBHDF5IO(path=nwbfile_path, mode="r") as io:
            read_nwbfile = io.read()
            sweeps = read_nwbfile.intervals["sweeps"]
            expected_starts = [0.0, 1.0, 2.0]
            assert list(sweeps.start_time[:]) == pytest.approx(expected_starts)
            assert list(sweeps.stop_time[:]) == pytest.approx([start + LAST_SAMPLE_OFFSET for start in expected_starts])
            assert list(sweeps.protocol_run[:]) == ["run", "run", "run"]

    def test_no_table_without_recordings(self):
        """A file with no intracellular recordings gets no table rather than an empty one."""
        nwbfile = mock_NWBFile()

        _add_sweep_time_intervals_to_nwbfile(nwbfile)

        assert nwbfile.intervals is None or "sweeps" not in nwbfile.intervals


class TestSimultaneityIsDecidedOnTime:
    """Which rows form one ``SimultaneousRecordings`` entry follows the sweep's resolved time, not its
    ``(start_index, count)`` range. The two cases below are indistinguishable by index alone (different series,
    both at index 0) and differ only in when they happened, so keying the grouping on the index range gets one
    of them wrong whichever way it is written."""

    def test_electrodes_recorded_together_are_one_entry(self):
        """A dual patch: two electrodes, two series, both sweeps at index 0 and at the same instant."""
        first = MockIcephysInterface(num_sweeps=1, starting_time=0.0, protocol_run="cell", metadata_key="a")
        second = MockIcephysInterface(num_sweeps=1, starting_time=0.0, protocol_run="cell", metadata_key="b")

        nwbfile = create_finalized_nwbfile([first, second])

        assert len(nwbfile.intracellular_recordings) == 2
        simultaneous_recordings = nwbfile.icephys_simultaneous_recordings
        assert len(simultaneous_recordings) == 1
        assert len(simultaneous_recordings["recordings"][0]) == 2

    def test_one_electrode_at_different_times_stays_separate(self):
        """Successive runs written as a series each, which is what an interface that does not concatenate its
        sweeps produces: both rows read index 0 of their own series, yet they are 47 seconds apart and did not
        happen at once."""
        first = MockIcephysInterface(num_sweeps=1, starting_time=0.0, protocol_run="cell", metadata_key="a")
        second = MockIcephysInterface(num_sweeps=1, starting_time=47.3, protocol_run="cell", metadata_key="b")

        nwbfile = create_finalized_nwbfile([first, second])

        assert len(nwbfile.icephys_simultaneous_recordings) == 2
        # One protocol run, so the two entries still belong to a single sequential recording.
        assert len(nwbfile.icephys_sequential_recordings) == 1
        # The sweeps table has always resolved through the series; the hierarchy now agrees with it rather
        # than describing the same two rows as one moment.
        _add_sweep_time_intervals_to_nwbfile(nwbfile)
        assert list(nwbfile.intervals["sweeps"].start_time[:]) == pytest.approx([0.0, 47.3])


class TestOptionalStimulusType:
    """NWB requires a stimulus type on every sequential recording, but a format that describes none should not
    put a column of repeated placeholders on the recordings table. The placeholder is supplied only where the
    schema insists on one."""

    def test_column_omitted_when_the_source_describes_no_stimulus(self):
        interface = MockIcephysInterface(num_sweeps=2, stimulus_type=None)

        nwbfile = create_finalized_nwbfile([interface])

        assert "stimulus_type" not in nwbfile.intracellular_recordings.colnames
        assert list(nwbfile.icephys_sequential_recordings["stimulus_type"][:]) == ["not described"]

    def test_column_written_when_the_source_states_one(self):
        interface = MockIcephysInterface(num_sweeps=2, stimulus_type="step")

        nwbfile = create_finalized_nwbfile([interface])

        assert list(nwbfile.intracellular_recordings["stimulus_type"][:]) == ["step", "step"]
        assert list(nwbfile.icephys_sequential_recordings["stimulus_type"][:]) == ["step"]


class TestMockIcephysInterface:
    """The mock's own contract, since the tools above are only as faithful as what it writes."""

    @pytest.mark.parametrize(
        "mode, expected_series_name",
        [
            ("current_clamp", "CurrentClampSeriesMock"),
            ("voltage_clamp", "VoltageClampSeriesMock"),
            ("izero", "IZeroClampSeriesMock"),
        ],
    )
    def test_clamp_mode_selects_the_series_class(self, mode, expected_series_name):
        interface = MockIcephysInterface(mode=mode, num_sweeps=1)
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile)

        response_series = nwbfile.acquisition[expected_series_name]
        assert type(response_series).__name__ == expected_series_name.removesuffix("Mock")
        assert len(nwbfile.intracellular_recordings) == 1


class TestGroupingLevels:
    """Aggregation of the ``repetition`` / ``condition`` labels into the ``Repetitions`` and
    ``ExperimentalConditions`` tables. Every method drives the same four runs, varying only the labels to exercise
    one branch of the aggregator each. Migrated off the Axon converter's gin tests, which used real files only as
    a carrier for these format-independent branches."""

    def test_repetitions_without_conditions(self):
        """A protocol repeated several times, tagged by ``repetition`` with no ``condition``: runs sharing a label
        become one ``Repetitions`` entry, and the aggregator stops below the conditions table."""
        nwbfile = create_finalized_nwbfile(create_runs(repetitions=["r1", "r1", "r2", "r2"]))

        assert len(nwbfile.icephys_sequential_recordings) == 4
        # Two repetitions, each grouping two of the four sequential recordings.
        repetitions = nwbfile.icephys_repetitions
        assert len(repetitions) == 2
        assert all(len(repetitions["sequential_recordings"][index]) == 2 for index in range(2))
        # No condition column -> the experimental-conditions table is not built.
        assert nwbfile.icephys_experimental_conditions is None

    def test_conditions_without_repetition(self):
        """Runs grouped by ``condition`` alone: the conditions table sits above the repetitions rung, so the
        aggregator fills that rung with identity repetitions, one per run, then groups those by condition."""
        nwbfile = create_finalized_nwbfile(create_runs(conditions=["A", "A", "B", "B"]))

        repetitions = nwbfile.icephys_repetitions
        assert len(repetitions) == 4
        assert all(len(repetitions["sequential_recordings"][index]) == 1 for index in range(4))
        conditions = nwbfile.icephys_experimental_conditions
        assert len(conditions) == 2
        assert all(len(conditions["repetitions"][index]) == 2 for index in range(2))

    def test_repetition_label_reused_across_conditions(self):
        """The natural labelling of "first repeat of A, first repeat of B" reuses the same repetition names, so
        repetitions are keyed by ``(condition, label)`` and stay distinct instead of collapsing into two."""
        nwbfile = create_finalized_nwbfile(
            create_runs(repetitions=["r1", "r2", "r1", "r2"], conditions=["A", "A", "B", "B"])
        )

        assert len(nwbfile.icephys_repetitions) == 4
        conditions = nwbfile.icephys_experimental_conditions
        assert len(conditions) == 2
        assert all(len(conditions["repetitions"][index]) == 2 for index in range(2))

    def test_repetition_groups_runs_within_condition(self):
        """Two runs of one condition sharing a repetition label mean "these two runs are one repeat", so they land
        in a single ``Repetitions`` entry holding both sequential recordings."""
        nwbfile = create_finalized_nwbfile(
            create_runs(repetitions=["r1", "r1", "r2", "r2"], conditions=["A", "A", "B", "B"])
        )

        repetitions = nwbfile.icephys_repetitions
        assert len(repetitions) == 2
        assert all(len(repetitions["sequential_recordings"][index]) == 2 for index in range(2))
        # Two conditions, each holding one repetition.
        conditions = nwbfile.icephys_experimental_conditions
        assert len(conditions) == 2
        assert all(len(conditions["repetitions"][index]) == 1 for index in range(2))


def test_sequential_recordings_carry_their_protocol_run_label():
    """Each sequential recording names its protocol run, so the label on the recordings and sweeps tables can be
    looked up on the row it refers to."""
    nwbfile = create_finalized_nwbfile(create_runs())

    assert list(nwbfile.icephys_sequential_recordings["protocol_run"][:]) == ["run_0", "run_1", "run_2", "run_3"]


class TestElectrodeSharingThroughMetadata:
    """Several runs of one cell each default to their own electrode, but the user knows they are the same physical
    pipette. Editing the metadata links collapses them onto one electrode without merging the runs. Migrated off
    the Axon converter's gin tests for the same reason as the class above."""

    def test_merge_electrodes_via_edited_links(self):
        interfaces = create_runs()
        converter = ConverterPipe(data_interfaces=interfaces)
        metadata = converter.get_metadata()

        # Default: one electrode entry per run.
        assert len(metadata["Icephys"]["IntracellularElectrodes"]) == len(interfaces)

        # Collapse to a single shared electrode and point every series at it.
        shared_key = "shared_cell"
        first_electrode = next(iter(metadata["Icephys"]["IntracellularElectrodes"].values()))
        metadata["Icephys"]["IntracellularElectrodes"] = {
            shared_key: {**first_electrode, "name": "IntracellularElectrodeSharedCell"}
        }
        for series_entry in metadata["Icephys"]["PatchClampSeries"].values():
            series_entry["electrode_metadata_key"] = shared_key

        nwbfile = create_finalized_nwbfile(interfaces, metadata=metadata)

        # The link edit took effect: the per-run electrodes collapsed onto the one shared electrode.
        assert len(nwbfile.icephys_electrodes) == 1
        # The invariant this test owns: merging electrodes does not merge runs. Run grouping follows the `protocol_run`
        # column, not electrode identity, so each run is still its own sequential recording.
        assert len(nwbfile.icephys_sequential_recordings) == len(interfaces)


class TestPlaceholderElectrode:
    """The formats record no electrode identity, so an electrode the metadata does not state is the single placeholder
    electrode, shared by every run, and a run that would put it on a second device raises."""

    def test_runs_naming_no_electrode_share_the_placeholder(self):
        interfaces = create_runs(num_runs=2)
        converter = ConverterPipe(data_interfaces=interfaces)
        metadata = converter.get_metadata()
        del metadata["Icephys"]["IntracellularElectrodes"]
        for series_entry in metadata["Icephys"]["PatchClampSeries"].values():
            del series_entry["electrode_metadata_key"]

        nwbfile = create_finalized_nwbfile(interfaces, metadata=metadata)

        # Both runs name no electrode, so both are on the placeholder electrode.
        expected_electrode_names = ["PlaceholderIntracellularElectrode"]
        assert list(nwbfile.icephys_electrodes) == expected_electrode_names

        # The placeholder electrode names no device either, so it is on the placeholder device.
        expected_device_name = "PlaceholderIntracellularDevice"
        assert nwbfile.icephys_electrodes["PlaceholderIntracellularElectrode"].device.name == expected_device_name

    def test_placeholder_on_two_devices_raises(self):
        interfaces = create_runs(num_runs=2)
        converter = ConverterPipe(data_interfaces=interfaces)
        metadata = converter.get_metadata()
        # Each run states only its amplifier, as an interface does when the source names the amplifier, and the two
        # amplifiers differ.
        metadata["Devices"] = {"amplifier_a": {"name": "AmplifierA"}, "amplifier_b": {"name": "AmplifierB"}}
        metadata["Icephys"]["IntracellularElectrodes"] = {
            "amplifier_a": {"device_metadata_key": "amplifier_a"},
            "amplifier_b": {"device_metadata_key": "amplifier_b"},
        }
        metadata["Icephys"]["PatchClampSeries"]["run_0"]["electrode_metadata_key"] = "amplifier_a"
        metadata["Icephys"]["PatchClampSeries"]["run_1"]["electrode_metadata_key"] = "amplifier_b"

        expected_message = (
            "The intracellular electrode 'PlaceholderIntracellularElectrode' was written with the device 'AmplifierA', "
            "and another series links it to the device 'AmplifierB'."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            converter.create_nwbfile(metadata=metadata)


# TODO: move these into the generic icephys interface tests once they exist, so they run through
# BaseIcephysInterface.add_to_nwbfile() instead of calling the writer directly.
class TestMetadataEntryFields:
    """Any NWB field set in a series entry reaches the file, and a key in an electrode entry that is not one raises
    instead of being dropped."""

    def test_series_entry_sets_clamp_settings(self):
        nwbfile = mock_NWBFile()
        device = nwbfile.create_device(name="Amplifier")
        electrode = nwbfile.create_icephys_electrode(name="IntracellularElectrode", description="", device=device)
        series_entry = {"name": "CurrentClampSeries", "electrode_metadata_key": "cell1", "bias_current": -5e-11}
        metadata = {"Icephys": {"PatchClampSeries": {"cell1": series_entry}}}
        series_data = _IcephysSeriesData(data=np.zeros(10), timestamps=np.arange(10) / 10.0, conversion=1.0)

        series = _add_patch_clamp_series_to_nwbfile(
            nwbfile=nwbfile,
            metadata=metadata,
            series_metadata_key="cell1",
            series_data=series_data,
            electrode=electrode,
            mode="current_clamp",
            is_stimulus=False,
        )

        assert series.bias_current == -5e-11

    def test_electrode_entry_rejects_a_key_that_is_not_a_field(self):
        interface = MockIcephysInterface(num_sweeps=2, metadata_key="cell1")
        metadata = interface.get_metadata()
        metadata["Icephys"]["IntracellularElectrodes"]["cell1"]["targeted_layer"] = "L5"

        with pytest.raises(TypeError, match="targeted_layer"):
            interface.create_nwbfile(metadata=metadata)


class TestStimulusLongerThanResponse:
    """A sweep can stop recording before its command ends, so each row addresses its own stretch of the stimulus."""

    def test_rows_address_the_whole_stimulus_of_each_sweep(self):
        # Two sweeps 10 s apart that stop recording after 10 samples, each against a command of 12 samples.
        interface = MockIcephysInterface(
            num_sweeps=2, sweep_duration=1.0, sampling_frequency=10.0, inter_sweep_interval=9.0, stimulus_duration=1.2
        )
        interface.temporal_alignment.shift_times(5.0)
        nwbfile = interface.create_nwbfile()

        responses = nwbfile.intracellular_recordings["responses"]["response"]
        stimuli = nwbfile.intracellular_recordings["stimuli"]["stimulus"]
        assert [(responses[row].idx_start, responses[row].count) for row in range(2)] == [(0, 10), (10, 10)]
        assert [(stimuli[row].idx_start, stimuli[row].count) for row in range(2)] == [(0, 12), (12, 12)]
        # Each stimulus sweep moves with its response sweep.
        stimulus_timestamps = nwbfile.stimulus["CurrentClampStimulusSeriesMock"].get_timestamps()
        np.testing.assert_allclose(stimulus_timestamps[[0, 11, 12, 23]], [5.0, 6.1, 15.0, 16.1])


class TestStimulusTemplate:
    """A stimulus template, the command the protocol specified, is written beside the response and any recorded
    stimulus, with each distinct sweep waveform in its own series and each row addressing the whole series."""

    def test_rows_address_the_stimulus_and_the_template(self):
        interface = MockIcephysInterface(
            num_sweeps=2, sampling_frequency=10.0, stimulus_duration=1.0, stimulus_template_duration=1.0
        )
        nwbfile = interface.create_nwbfile()

        stimuli = nwbfile.intracellular_recordings["stimuli"]
        stimulus_references = [(stimuli["stimulus"][row].idx_start, stimuli["stimulus"][row].count) for row in range(2)]
        template_references = [
            (stimuli["stimulus_template"][row].idx_start, stimuli["stimulus_template"][row].count) for row in range(2)
        ]
        assert stimulus_references == [(0, 10), (10, 10)]
        # Both sweeps play the same waveform, so the template stores it once.
        assert template_references == [(0, 10), (0, 10)]
        template = nwbfile.stimulus_template["CurrentClampStimulusSeriesTemplateMock"]
        assert stimuli["stimulus_template"][0].timeseries is template
        np.testing.assert_array_equal(template.data, np.full(10, 2.0, dtype="float32"))

    def test_template_without_a_recorded_stimulus(self):
        interface = MockIcephysInterface(num_sweeps=2, sampling_frequency=10.0, stimulus_template_duration=1.0)
        nwbfile = interface.create_nwbfile()

        stimuli = nwbfile.intracellular_recordings["stimuli"]
        assert [(stimuli["stimulus"][row].idx_start, stimuli["stimulus"][row].count) for row in range(2)] == [
            (None, None),
            (None, None),
        ]
        assert [
            (stimuli["stimulus_template"][row].idx_start, stimuli["stimulus_template"][row].count) for row in range(2)
        ] == [(0, 10), (0, 10)]
        assert len(nwbfile.stimulus) == 0

    def test_runs_without_a_template_before_and_after_one_with_a_template(self, tmp_path):
        # An I=0 run, a run with a template, then a run without one: the column appears with the second run, and
        # the first and third runs' rows hold empty references.
        interfaces = [
            MockIcephysInterface(
                mode="izero", num_sweeps=2, sampling_frequency=10.0, protocol_run="izero", metadata_key="izero"
            ),
            MockIcephysInterface(
                num_sweeps=2,
                sampling_frequency=10.0,
                starting_time=10.0,
                protocol_run="steps",
                metadata_key="steps",
                stimulus_template_duration=1.0,
            ),
            MockIcephysInterface(
                num_sweeps=2,
                sampling_frequency=10.0,
                starting_time=20.0,
                protocol_run="spontaneous",
                metadata_key="spontaneous",
            ),
        ]
        nwbfile = create_finalized_nwbfile(interfaces)
        file_path = tmp_path / "templates.nwb"
        with NWBHDF5IO(file_path, mode="w") as io:
            io.write(nwbfile)

        with NWBHDF5IO(file_path, mode="r") as io:
            read_nwbfile = io.read()
            template_column = read_nwbfile.intracellular_recordings["stimuli"]["stimulus_template"]
            references = [
                (reference.idx_start, reference.count, getattr(reference.timeseries, "name", None))
                for reference in template_column[:]
            ]
        assert references == [
            (None, None, None),
            (None, None, None),
            (0, 10, "CurrentClampStimulusSeriesTemplateSteps"),
            (0, 10, "CurrentClampStimulusSeriesTemplateSteps"),
            (None, None, None),
            (None, None, None),
        ]

    def test_template_stays_relative_when_the_response_is_shifted(self):
        # Two sweeps 10 s apart that stop recording after 10 samples, each against a template of 12 samples.
        interface = MockIcephysInterface(
            num_sweeps=2,
            sweep_duration=1.0,
            sampling_frequency=10.0,
            inter_sweep_interval=9.0,
            stimulus_template_duration=1.2,
        )
        interface.temporal_alignment.shift_times(5.0)
        nwbfile = interface.create_nwbfile()

        templates = nwbfile.intracellular_recordings["stimuli"]["stimulus_template"]
        assert [(templates[row].idx_start, templates[row].count) for row in range(2)] == [(0, 12), (0, 12)]
        template = nwbfile.stimulus_template["CurrentClampStimulusSeriesTemplateMock"]
        assert template.starting_time == 0.0
        assert template.rate == 10.0

    def test_each_waveform_is_its_own_series_named_by_the_pattern(self):
        # Three sweeps playing amplitudes 1.0, 2.0, 1.0: two waveforms, the first played twice.
        interface = MockIcephysInterface(
            num_sweeps=3,
            sampling_frequency=10.0,
            stimulus_template_duration=1.0,
            stimulus_template_amplitudes=(1.0, 2.0),
        )
        nwbfile = interface.create_nwbfile()

        assert list(nwbfile.stimulus_template) == [
            "CurrentClampStimulusSeriesTemplateMockWaveform0",
            "CurrentClampStimulusSeriesTemplateMockWaveform1",
        ]
        first_waveform = nwbfile.stimulus_template["CurrentClampStimulusSeriesTemplateMockWaveform0"]
        second_waveform = nwbfile.stimulus_template["CurrentClampStimulusSeriesTemplateMockWaveform1"]
        assert first_waveform.description == "Mock intracellular stimulus template (current_clamp). Waveform 0 of 2."
        assert second_waveform.description == "Mock intracellular stimulus template (current_clamp). Waveform 1 of 2."
        np.testing.assert_array_equal(first_waveform.data, np.full(10, 1.0, dtype="float32"))
        np.testing.assert_array_equal(second_waveform.data, np.full(10, 2.0, dtype="float32"))
        assert (first_waveform.starting_time, second_waveform.starting_time) == (0.0, 0.0)

        templates = nwbfile.intracellular_recordings["stimuli"]["stimulus_template"]
        assert [(templates[row].idx_start, templates[row].count) for row in range(3)] == [(0, 10)] * 3
        assert [templates[row].timeseries for row in range(3)] == [first_waveform, second_waveform, first_waveform]

    def test_waveform_entry_overrides_the_pattern_for_that_waveform(self):
        interface = MockIcephysInterface(
            num_sweeps=3,
            sampling_frequency=10.0,
            stimulus_template_duration=1.0,
            stimulus_template_amplitudes=(1.0, 2.0, 3.0),
        )
        metadata = interface.get_metadata()
        metadata["Icephys"]["PatchClampStimulusTemplateSeries"]["mock_1"] = {
            "name": "CurrentClampStimulusSeriesTemplateStepTo2",
            "description": "Step to 2.",
        }
        metadata["Icephys"]["PatchClampStimulusTemplateSeries"]["mock_2"] = {"description": "Step to 3."}
        nwbfile = interface.create_nwbfile(metadata=metadata)

        descriptions = {name: series.description for name, series in nwbfile.stimulus_template.items()}
        assert descriptions == {
            "CurrentClampStimulusSeriesTemplateMockWaveform0": (
                "Mock intracellular stimulus template (current_clamp). Waveform 0 of 3."
            ),
            "CurrentClampStimulusSeriesTemplateStepTo2": "Step to 2.",
            "CurrentClampStimulusSeriesTemplateMockWaveform2": "Step to 3.",
        }

    def test_partial_run_reuses_the_waveforms_of_a_full_run(self):
        # A full run of three steps, then a run of the same protocol stopped after two, on one electrode.
        interfaces = [
            MockIcephysInterface(
                num_sweeps=num_sweeps,
                sampling_frequency=10.0,
                starting_time=starting_time,
                protocol_run=metadata_key,
                metadata_key=metadata_key,
                stimulus_template_duration=1.0,
                stimulus_template_amplitudes=(1.0, 2.0, 3.0),
            )
            for num_sweeps, starting_time, metadata_key in [(3, 0.0, "full"), (2, 10.0, "partial")]
        ]
        metadata = ConverterPipe(data_interfaces=interfaces).get_metadata()
        metadata["Icephys"]["PatchClampSeries"]["partial"]["electrode_metadata_key"] = "full"
        nwbfile = create_finalized_nwbfile(interfaces, metadata=metadata)

        assert list(nwbfile.stimulus_template) == [
            "CurrentClampStimulusSeriesTemplateFullWaveform0",
            "CurrentClampStimulusSeriesTemplateFullWaveform1",
            "CurrentClampStimulusSeriesTemplateFullWaveform2",
        ]
        templates = nwbfile.intracellular_recordings["stimuli"]["stimulus_template"]
        assert [templates[row].timeseries.name for row in range(5)] == [
            "CurrentClampStimulusSeriesTemplateFullWaveform0",
            "CurrentClampStimulusSeriesTemplateFullWaveform1",
            "CurrentClampStimulusSeriesTemplateFullWaveform2",
            "CurrentClampStimulusSeriesTemplateFullWaveform0",
            "CurrentClampStimulusSeriesTemplateFullWaveform1",
        ]

    def test_repeated_run_on_one_electrode_reuses_its_waveform(self):
        interfaces = [
            MockIcephysInterface(
                num_sweeps=2,
                sampling_frequency=10.0,
                starting_time=starting_time,
                protocol_run=metadata_key,
                metadata_key=metadata_key,
                stimulus_template_duration=1.0,
            )
            for starting_time, metadata_key in [(0.0, "first"), (10.0, "second")]
        ]
        metadata = ConverterPipe(data_interfaces=interfaces).get_metadata()
        metadata["Icephys"]["PatchClampSeries"]["second"]["electrode_metadata_key"] = "first"
        nwbfile = create_finalized_nwbfile(interfaces, metadata=metadata)

        assert list(nwbfile.stimulus_template) == ["CurrentClampStimulusSeriesTemplateFirst"]
        template = nwbfile.stimulus_template["CurrentClampStimulusSeriesTemplateFirst"]
        templates = nwbfile.intracellular_recordings["stimuli"]["stimulus_template"]
        assert [(templates[row].idx_start, templates[row].count) for row in range(4)] == [(0, 10)] * 4
        assert all(templates[row].timeseries is template for row in range(4))

    def test_interfaces_naming_one_template_with_different_waveforms_raise(self):
        interfaces = [
            MockIcephysInterface(
                num_sweeps=2,
                sampling_frequency=10.0,
                protocol_run=metadata_key,
                metadata_key=metadata_key,
                stimulus_template_duration=stimulus_template_duration,
                stimulus_template_metadata_key="steps",
            )
            for stimulus_template_duration, metadata_key in [(1.0, "first"), (1.2, "second")]
        ]
        metadata = ConverterPipe(data_interfaces=interfaces).get_metadata()
        metadata["Icephys"]["PatchClampSeries"]["second"]["electrode_metadata_key"] = "first"

        expected_message = (
            "The stimulus template 'CurrentClampStimulusSeriesTemplateSteps' is already in the NWB file with a "
            "different waveform or electrode."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            create_finalized_nwbfile(interfaces, metadata=metadata)

    def test_interfaces_naming_one_template_on_different_electrodes_raise(self):
        interfaces = [
            MockIcephysInterface(
                num_sweeps=2,
                sampling_frequency=10.0,
                protocol_run=metadata_key,
                metadata_key=metadata_key,
                stimulus_template_duration=1.0,
                stimulus_template_metadata_key="steps",
            )
            for metadata_key in ["first", "second"]
        ]

        expected_message = (
            "The stimulus template 'CurrentClampStimulusSeriesTemplateSteps' is already in the NWB file with a "
            "different waveform or electrode."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            create_finalized_nwbfile(interfaces)

    def test_missing_template_entry_raises(self):
        interface = MockIcephysInterface(num_sweeps=1, metadata_key="cell1", stimulus_template_duration=1.0)
        metadata = interface.get_metadata()
        del metadata["Icephys"]["PatchClampStimulusTemplateSeries"]["cell1"]

        expected_message = (
            "metadata_key 'cell1' was not found in metadata['Icephys']['PatchClampStimulusTemplateSeries']. "
            "Available keys are:\n[]"
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            interface.create_nwbfile(metadata=metadata)


class TestIcephysStimulusTemplateData:
    """A stimulus template holds each distinct waveform once."""

    def test_repeated_waveform_raises(self):
        with pytest.raises(ValueError, match="A stimulus template must hold each distinct waveform once."):
            _IcephysStimulusTemplateData(
                waveforms=[np.array([1.0, 1.0]), np.array([1.0, 1.0])],
                sweep_waveform_indices=[0, 1],
                rate=10.0,
                conversion=1.0,
            )


class TestMissingMetadataEntries:
    """A response, stimulus or electrode entry the write looks up and cannot find raises, naming its key and registry."""

    def test_missing_response_entry_raises(self):
        interface = MockIcephysInterface(num_sweeps=1, metadata_key="cell1")
        metadata = interface.get_metadata()
        del metadata["Icephys"]["PatchClampSeries"]["cell1"]

        expected_message = (
            "metadata_key 'cell1' was not found in metadata['Icephys']['PatchClampSeries']. Available keys are:\n[]"
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            interface.create_nwbfile(metadata=metadata)

    def test_missing_stimulus_entry_raises(self):
        interface = MockIcephysInterface(num_sweeps=1, metadata_key="cell1", stimulus_duration=1.0)
        metadata = interface.get_metadata()
        del metadata["Icephys"]["PatchClampStimulusSeries"]["cell1"]

        expected_message = (
            "metadata_key 'cell1' was not found in metadata['Icephys']['PatchClampStimulusSeries']. "
            "Available keys are:\n[]"
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            interface.create_nwbfile(metadata=metadata)

    def test_missing_electrode_entry_raises(self):
        interface = MockIcephysInterface(num_sweeps=1, metadata_key="cell1")
        metadata = interface.get_metadata()
        del metadata["Icephys"]["IntracellularElectrodes"]["cell1"]

        expected_message = (
            "metadata_key 'cell1' was not found in metadata['Icephys']['IntracellularElectrodes']. "
            "Available keys are:\n[]"
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            interface.create_nwbfile(metadata=metadata)

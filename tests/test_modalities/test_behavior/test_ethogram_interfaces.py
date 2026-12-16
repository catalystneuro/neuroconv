import re
from datetime import datetime, timezone

import numpy as np
import pytest
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv.tools.testing import (
    MockBehavioralSegmentationInterface,
    MockEthogramInterface,
)
from neuroconv.tools.testing.data_interface_mixins import (
    EthogramEventsInterfaceTestMixin,
    EthogramInterfaceTestMixin,
    _get_metadata_for_writing,
)


class TestMockBehavioralSegmentationInterface(EthogramInterfaceTestMixin):
    data_interface_cls = MockBehavioralSegmentationInterface
    expected_session_start_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
    interface_kwargs = dict(num_samples=300, num_behaviors=4, seed=0)
    expected_temporal_alignment_keys = ("mock_behavioral_segmentation",)

    def test_bouts_tile_the_frames(self, setup_interface):
        labels = self.interface._get_labels()
        times = self.interface._get_native_times()
        expected_number_of_bouts = np.count_nonzero(np.diff(labels)) + 1
        expected_behaviors = [str(label) for label in np.unique(labels)]

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=_get_metadata_for_writing(self.interface))

        bouts = nwbfile.processing["behavior"]["MockEthogramBouts"]
        catalogue = nwbfile.processing["behavior"]["MockEthogram"]
        assert bouts.bout_concurrency == "partition"
        assert bouts.labeling_method == "automated"
        assert bouts.source_software == "MockSoftware"
        assert len(bouts) == expected_number_of_bouts
        assert bouts["start_time"][0] == times[0]
        np.testing.assert_allclose(bouts["stop_time"][:-1], bouts["start_time"][1:])
        assert list(catalogue["behavior"][:]) == expected_behaviors

    def test_bouts_without_ethogram_metadata_key_have_no_catalogue(self, setup_interface):
        metadata = _get_metadata_for_writing(self.interface)
        bouts_entry = metadata["Behavior"]["EthogramBouts"]["mock_behavioral_segmentation"]
        catalogue_entry = metadata["Behavior"]["Ethograms"]["mock_behavioral_segmentation"]
        del bouts_entry["ethogram_metadata_key"]

        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        behavior_module = nwbfile.processing["behavior"]
        assert behavior_module[bouts_entry["name"]].ethogram is None
        assert catalogue_entry["name"] not in behavior_module.data_interfaces

    def test_source_pose_metadata_key_that_names_no_entry_raises(self, setup_interface):
        metadata = _get_metadata_for_writing(self.interface)
        bouts_entry = metadata["Behavior"]["EthogramBouts"]["mock_behavioral_segmentation"]
        bouts_entry["source_pose_metadata_key"] = "not_a_pose_estimation"

        expected_message = "metadata_key 'not_a_pose_estimation' was not found in metadata['Pose']['PoseEstimations']."
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            self.interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=metadata)


class TestMockEthogramInterface(EthogramEventsInterfaceTestMixin):
    data_interface_cls = MockEthogramInterface
    expected_session_start_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
    interface_kwargs = dict()
    expected_temporal_alignment_keys = ("Walking", "Grooming", "Glancing")
    expected_event_sources = ()
    # Glances are point events. The last grooming bout never closes.
    expected_tables = {
        "MockEthogramEvents": {
            "row_count": 7,
            "columns": ("timestamp", "label", "duration"),
            "rows": {
                0: (0.5, "Glancing", np.nan),
                1: (1.0, "Walking", 2.0),
                2: (3.5, "Grooming", 1.0),
                3: (4.0, "Glancing", np.nan),
                4: (5.0, "Walking", 1.5),
                6: (8.0, "Grooming", np.nan),
            },
        },
    }

    def test_events_are_an_ethogram_record(self, setup_interface):
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=_get_metadata_for_writing(self.interface))

        record = nwbfile.events["MockEthogramEvents"]
        assert type(record).__name__ == "EthogramEvents"
        assert record.ethogram is nwbfile.processing["behavior"]["MockEthogram"]
        assert record.labeling_method == "manual"
        assert record.source_software == "MockScorer"

    def test_bouts_are_the_closed_states(self, setup_interface):
        nwbfile = mock_NWBFile()
        self.interface.add_to_nwbfile(nwbfile=nwbfile, metadata=_get_metadata_for_writing(self.interface))

        bouts = nwbfile.processing["behavior"]["MockEthogramBouts"]
        assert bouts.source_events is nwbfile.events["MockEthogramEvents"]
        assert list(bouts["start_time"][:]) == [1.0, 3.5, 5.0]
        assert list(bouts["stop_time"][:]) == [3.0, 4.5, 6.5]
        assert list(bouts["label"][:]) == ["Walking", "Grooming", "Walking"]

    def test_event_name_missing_from_the_catalogue_raises(self, setup_interface):
        metadata = _get_metadata_for_writing(self.interface)
        metadata["Events"]["mock_ethogram"]["event_types"]["Walking"]["event_name"] = "Running"

        expected_message = (
            "Event type 'Walking' writes the label 'Running' into 'MockEthogramEvents', but its catalogue "
            "'MockEthogram' has no behavior of that name."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            self.interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=metadata)

    def test_bouts_entry_without_name_or_bouts_table_raises(self, setup_interface):
        metadata = _get_metadata_for_writing(self.interface)
        del metadata["Behavior"]["EthogramBouts"]["mock_ethogram"]["name"]

        expected_message = (
            "metadata['Behavior']['EthogramBouts']['mock_ethogram'] gives neither a name nor a "
            "bouts_table_metadata_key.\n"
            "For a table of its own, name it:\n"
            "    metadata['Behavior']['EthogramBouts']['mock_ethogram']['name'] = '<name>'\n"
            "For a table shared by several interfaces, point the entry at its key in "
            "metadata['Behavior']['BoutsTables']:\n"
            "    metadata['Behavior']['EthogramBouts']['mock_ethogram']['bouts_table_metadata_key'] = '<table key>'"
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            self.interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=metadata)

    def test_two_bouts_tables_with_one_name_raise(self, setup_interface):
        metadata = _get_metadata_for_writing(self.interface)
        metadata["Behavior"]["BoutsTables"] = {"first": {"name": "Bouts"}, "second": {"name": "Bouts"}}
        metadata["Behavior"]["EthogramBouts"]["mock_ethogram"]["bouts_table_metadata_key"] = "first"

        expected_message = (
            "metadata['Behavior']['BoutsTables'] keys 'first' and 'second' both use the name 'Bouts'.\n"
            "For two tables, give each its own name:\n"
            "    metadata['Behavior']['BoutsTables']['second']['name'] = '<another name>'\n"
            "For one table shared by several interfaces, declare it under one key and point each interface's "
            "entry at that key:\n"
            "    metadata['Behavior']['BoutsTables'] = {'first': {'name': 'Bouts'}}\n"
            "    metadata['Behavior']['EthogramBouts']['<bouts key>']['bouts_table_metadata_key'] = 'first'"
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            self.interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=metadata)


class TestBoutsAcrossInterfaces:
    """Bouts written by two interfaces into one shared ``EthogramBouts``, the converter-pipeline pattern.

    Two ``MockEthogramInterface`` instances score into one catalogue and one ``EthogramEvents``, and their bouts
    entries point at one ``BoutsTables`` entry. The second interface appends to the table the first wrote.
    """

    def test_bouts_share_one_table_in_time_order(self):
        interface_a = MockEthogramInterface(metadata_key="scoring_a")
        interface_b = MockEthogramInterface(metadata_key="scoring_b")
        metadata = interface_a.get_metadata()
        metadata_b = interface_b.get_metadata()
        metadata["Events"]["scoring_b"] = metadata_b["Events"]["scoring_b"]
        for event_type in metadata["Events"]["scoring_b"]["event_types"].values():
            event_type["table_metadata_key"] = "scoring_a"
        metadata["Behavior"]["BoutsTables"] = {"shared": {"name": "SharedBouts", "description": "Two scorings."}}
        bouts_entries = metadata["Behavior"]["EthogramBouts"]
        bouts_entries["scoring_b"] = metadata_b["Behavior"]["EthogramBouts"]["scoring_b"]
        bouts_entries["scoring_b"]["ethogram_metadata_key"] = "scoring_a"
        for bouts_entry in bouts_entries.values():
            del bouts_entry["name"], bouts_entry["description"]
            bouts_entry["bouts_table_metadata_key"] = "shared"

        nwbfile = mock_NWBFile()
        interface_a.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        interface_b.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        behavior_module = nwbfile.processing["behavior"]
        assert sorted(behavior_module.data_interfaces) == ["MockEthogram", "SharedBouts"]
        bouts = behavior_module["SharedBouts"]
        assert bouts.description == "Two scorings."
        assert list(bouts["start_time"][:]) == [1.0, 1.0, 3.5, 3.5, 5.0, 5.0]
        assert list(bouts["label"][:]) == ["Walking", "Walking", "Grooming", "Grooming", "Walking", "Walking"]

    def test_bouts_labeled_another_way_raise(self):
        interface_a = MockEthogramInterface(metadata_key="scoring_a")
        interface_b = MockEthogramInterface(metadata_key="scoring_b")
        metadata = interface_a.get_metadata()
        metadata_b = interface_b.get_metadata()
        metadata["Events"]["scoring_b"] = metadata_b["Events"]["scoring_b"]
        for event_type in metadata["Events"]["scoring_b"]["event_types"].values():
            event_type["table_metadata_key"] = "scoring_a"
        metadata["Behavior"]["BoutsTables"] = {"shared": {"name": "SharedBouts", "description": "Two scorings."}}
        bouts_entries = metadata["Behavior"]["EthogramBouts"]
        bouts_entries["scoring_b"] = metadata_b["Behavior"]["EthogramBouts"]["scoring_b"]
        bouts_entries["scoring_b"]["ethogram_metadata_key"] = "scoring_a"
        for bouts_entry in bouts_entries.values():
            del bouts_entry["name"], bouts_entry["description"]
            bouts_entry["bouts_table_metadata_key"] = "shared"
        metadata["Behavior"]["EthogramBouts"]["scoring_b"]["labeling_method"] = "curated"

        nwbfile = mock_NWBFile()
        interface_a.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        expected_message = (
            "The EthogramBouts 'SharedBouts' has labeling_method='manual', but the bouts appended to it have "
            "labeling_method='curated'. The bouts that share a table must agree on it."
        )
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            interface_b.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

"""Old-shaped metadata still produces the file the user asked for, ecephys.

The contract these tests hold NeuroConv to: a script that passes list-based metadata gets the values it
stated written to the file, whatever NeuroConv does internally. That is the whole of what "the old format
is still supported" means, so it is asserted directly rather than inferred from the writers.

They exist because nothing else exercises it any more. NeuroConv fills its own metadata with the dict-based
format and the shared test mixins ask every interface for that format too, so no other test in the suite
converts from list-based metadata. Without this module the old format would be shipping code that nothing
runs, which is worse than not supporting it.

The assertions are about values the caller stated, a named and described device, per-group descriptions and
locations, a series name, rather than about defaults. The failure they are built to catch is not the old
writer computing something wrong; it is the format dispatch quietly sending old metadata down the dict path,
where those edits are ignored and defaults are written in their place.

They outlive the old writers. When old metadata is translated at the boundary of ``add_to_nwbfile`` and the
``_old_list_format`` writers are deleted, these assertions do not change: they become the proof that
translation preserves what the user stated. Delete this module only when the old shape stops being accepted
at all, together with ``use_new_metadata_format``.
"""

from datetime import datetime

import pytest
from pynwb import read_nwb
from pynwb.testing.mock.file import mock_NWBFile

from neuroconv import ConverterPipe
from neuroconv.tools.testing.mock_interfaces import MockRecordingInterface
from neuroconv.utils import dict_deep_update


class TestOldMetadataCompatibilityEcephys:
    """Write files from list-based `Ecephys` metadata the way a user's script still has it."""

    @pytest.fixture
    def interface(self):
        interface = MockRecordingInterface(num_channels=4, durations=[0.100])
        interface.recording_extractor.set_property(key="group_name", values=["s1", "s1", "s2", "s2"])
        return interface

    def _old_format_metadata(self, interface) -> dict:
        """The metadata a user has after editing what `get_metadata()` hands them.

        The format is asked for explicitly rather than taken from the default, so this keeps building
        old-shaped metadata when the default flips.
        """
        metadata = interface.get_metadata(use_new_metadata_format=False)
        metadata["NWBFile"].update(session_start_time=datetime(2020, 1, 1, 12, 30, 0).astimezone())
        metadata["Ecephys"]["Device"] = [dict(name="MyAcquisitionSystem", description="A system I described")]
        metadata["Ecephys"]["ElectrodeGroup"] = [
            dict(name="s1", description="Shank 1", location="CA1", device="MyAcquisitionSystem"),
            dict(name="s2", description="Shank 2", location="CA3", device="MyAcquisitionSystem"),
        ]
        metadata["Ecephys"]["ElectricalSeries"] = dict(name="ElectricalSeriesRaw", description="Raw traces I described")
        return metadata

    def test_run_conversion_writes_what_the_user_stated(self, interface, tmp_path):
        metadata = self._old_format_metadata(interface)
        nwbfile_path = tmp_path / "old_list_format_ecephys.nwb"

        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

        nwbfile = read_nwb(nwbfile_path)
        # No placeholder device alongside the stated one: the old path claimed it, the dict path would
        # have ignored these entries and written its own.
        assert list(nwbfile.devices) == ["MyAcquisitionSystem"]
        assert nwbfile.devices["MyAcquisitionSystem"].description == "A system I described"

        assert set(nwbfile.electrode_groups) == {"s1", "s2"}
        assert nwbfile.electrode_groups["s1"].description == "Shank 1"
        assert nwbfile.electrode_groups["s1"].location == "CA1"
        assert nwbfile.electrode_groups["s2"].location == "CA3"
        assert nwbfile.electrode_groups["s2"].device.name == "MyAcquisitionSystem"

        electrical_series = nwbfile.acquisition["ElectricalSeriesRaw"]
        assert electrical_series.description == "Raw traces I described"

    def test_add_to_nwbfile_writes_what_the_user_stated(self, interface):
        """The `run_conversion` path validates the metadata; this one does not, and dispatches alone."""
        metadata = self._old_format_metadata(interface)
        nwbfile = mock_NWBFile()

        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)

        assert list(nwbfile.devices) == ["MyAcquisitionSystem"]
        assert nwbfile.electrode_groups["s1"].description == "Shank 1"
        assert "ElectricalSeriesRaw" in nwbfile.acquisition

    def test_an_old_edit_beside_dict_metadata_leaves_the_dict_entries_alone(self, interface, tmp_path):
        """One old-format key does not cost the caller the rest of the block.

        After the switch this is how a script that was not updated meets the new format: `get_metadata()`
        hands back the dict shape and the script still writes `Ecephys["Device"]`. The guard on the moved
        keys warns and performs the write, on the promise that translation converts it, so what the block
        already held has to survive that conversion. The groups are stated here because the mock reads
        none from its source; `IntanRecordingInterface`, `SpikeGLXRecordingInterface` and
        `NeuralynxRecordingInterface` emit exactly this block, and it is what their users would lose.
        """
        metadata = interface.get_metadata(use_new_metadata_format=True)
        metadata["NWBFile"].update(session_start_time=datetime(2020, 1, 1, 12, 30, 0).astimezone())
        metadata["Devices"] = dict(probe=dict(name="Neuropixels", description="A probe read from the header"))
        metadata["Ecephys"]["ElectrodeGroups"] = {
            "s1": dict(name="s1", description="Shank 1", location="CA1", device_metadata_key="probe"),
            "s2": dict(name="s2", description="Shank 2", location="CA3", device_metadata_key="probe"),
        }
        metadata["Ecephys"]["Device"] = [dict(name="MyAcquisitionSystem", description="A system I described")]

        nwbfile_path = tmp_path / "old_edit_on_dict_metadata_ecephys.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

        nwbfile = read_nwb(nwbfile_path)
        assert nwbfile.electrode_groups["s1"].description == "Shank 1"
        assert nwbfile.electrode_groups["s1"].location == "CA1"
        assert nwbfile.electrode_groups["s2"].location == "CA3"
        assert nwbfile.electrode_groups["s1"].device.name == "Neuropixels"
        assert nwbfile.devices["Neuropixels"].description == "A probe read from the header"
        # The stated device reaches the registry but no group links to it, so nothing writes it. That is
        # the registry's own rule rather than anything translation does.
        assert "MyAcquisitionSystem" not in nwbfile.devices

    def test_run_conversion_through_a_converter(self, interface, tmp_path):
        """A converter merges its interfaces' metadata, so it is where the shape is easiest to lose."""
        converter = ConverterPipe(data_interfaces=dict(Recording=interface))

        metadata = converter.get_metadata(use_new_metadata_format=False)
        metadata["NWBFile"].update(session_start_time=datetime(2020, 1, 1, 12, 30, 0).astimezone())
        metadata["Ecephys"]["Device"] = [dict(name="MyAcquisitionSystem", description="A system I described")]
        metadata["Ecephys"]["ElectrodeGroup"] = [
            dict(name="s1", description="Shank 1", location="CA1", device="MyAcquisitionSystem"),
            dict(name="s2", description="Shank 2", location="CA3", device="MyAcquisitionSystem"),
        ]

        nwbfile_path = tmp_path / "old_list_format_ecephys_converter.nwb"
        converter.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

        nwbfile = read_nwb(nwbfile_path)
        assert list(nwbfile.devices) == ["MyAcquisitionSystem"]
        assert nwbfile.electrode_groups["s2"].location == "CA3"

    @pytest.mark.parametrize("use_new_metadata_format", [True, False])
    def test_electrical_series_list_with_one_entry(self, interface, tmp_path, use_new_metadata_format):
        metadata = interface.get_metadata(use_new_metadata_format=use_new_metadata_format)
        metadata["NWBFile"].update(session_start_time=datetime(2020, 1, 1, 12, 30, 0).astimezone())
        metadata["Ecephys"]["ElectricalSeries"] = [dict(name="Raw", description="Raw traces I described")]

        nwbfile_path = tmp_path / "electrical_series_list.nwb"
        interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

        nwbfile = read_nwb(nwbfile_path)
        assert list(nwbfile.acquisition) == ["Raw"]
        assert nwbfile.acquisition["Raw"].description == "Raw traces I described"

    def test_electrical_series_list_with_several_entries_fails_validation(self, interface):
        metadata = interface.get_metadata()
        metadata["Ecephys"]["ElectricalSeries"] = [dict(name="A"), dict(name="B")]

        with pytest.raises(ValueError, match="is a list with 2 entries"):
            interface.validate_metadata(metadata)

    def test_electrical_series_list_merged_over_default_metadata(self, interface):
        """The YAML conversion specification merges its metadata over the defaults this way."""
        entries = [dict(name="A", description="First"), dict(name="B", description="Second")]

        metadata = dict_deep_update(interface.get_metadata(), dict(Ecephys=dict(ElectricalSeries=entries[:1])))
        nwbfile = mock_NWBFile()
        interface.add_to_nwbfile(nwbfile=nwbfile, metadata=metadata)
        assert nwbfile.acquisition["A"].description == "First"

        metadata = dict_deep_update(interface.get_metadata(), dict(Ecephys=dict(ElectricalSeries=entries)))
        with pytest.raises(ValueError, match="is a list with 2 entries"):
            interface.add_to_nwbfile(nwbfile=mock_NWBFile(), metadata=metadata)

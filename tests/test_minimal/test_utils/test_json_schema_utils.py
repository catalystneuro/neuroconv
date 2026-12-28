import json
import os
from copy import deepcopy

import numpy as np
import pytest
from pynwb.image import ImageSeries
from pynwb.ophys import ImagingPlane, TwoPhotonSeries

from neuroconv.utils import (
    dict_deep_update,
    fill_defaults,
    get_schema_from_hdmf_class,
    load_dict_from_file,
)
from neuroconv.utils.json_schema import _NWBMetaDataEncoder, validate_metadata


def compare_dicts(a: dict, b: dict):
    a = sort_item(a)
    b = sort_item(b)
    assert json.dumps(a, indent=2) == json.dumps(b, indent=2)


def compare_dicts_2(a: dict, b: dict):
    a = sort_item(a)
    b = sort_item(b)
    assert json.dumps(a) == json.dumps(b)


def sort_item(item):
    if isinstance(item, list):
        return [sort_item(x) for x in sorted(item, key=str)]
    elif isinstance(item, dict):
        return {k: sort_item(item[k]) for k in sorted(item)}
    else:
        return item


def test_dict_deep_update_1():
    # 1. test the updating of two dicts with all keys and values as immutable elements
    a1 = dict(a=1, b="hello", c=23)
    b1 = dict(a=3, b="goodbye", d="compare")
    result1 = dict_deep_update(a1, b1)
    correct_result = dict(a=3, b="goodbye", c=23, d="compare")
    compare_dicts(result1, correct_result)


def test_dict_deep_update_2():
    # 2. test dict update with values as dictionaries themselves
    a1 = dict(a=1, b="hello", c=23)
    b1 = dict(a=3, b="goodbye", d="compare")

    a2 = dict(a=1, c=a1)
    b2 = dict(a=3, b="compare", c=b1)
    result2 = dict_deep_update(a2, b2)
    correct_result = dict(a=3, b="compare", c=dict_deep_update(a1, b1))
    compare_dicts(result2, correct_result)


def test_dict_deep_update_3():
    # 3.1 test merge of dicts with a key's value as a list of int/str
    a1 = dict(a=1, b="hello", c=23)
    b1 = dict(a=3, b="goodbye", d="compare")

    a2 = dict(a=1, c=a1)
    b2 = dict(a=3, b="compare", c=b1)

    a3 = dict(a2, ls1=[1, 2, "test"])
    b3 = dict(b2, ls1=[3, 1, "test2"], ls3=[2, 3, "test4"])
    # test whether repeated values are not removed
    result3_1 = dict_deep_update(a3, b3, remove_repeats=False)
    correct_result = dict(dict_deep_update(a2, b2), ls1=[1, 1, 2, 3, "test", "test2"], ls3=[2, 3, "test4"])
    compare_dicts(result3_1, correct_result)
    # test removing repeats
    result3_1 = dict_deep_update(a3, b3)
    correct_result = dict(dict_deep_update(a2, b2), ls1=[1, 2, 3, "test", "test2"], ls3=[2, 3, "test4"])
    compare_dicts(result3_1, correct_result)

    # 3.2 test without append: in this case ls1 would be overwritten
    result3_2 = dict_deep_update(a3, b3, append_list=False)
    correct_result = dict(dict_deep_update(a2, b2), ls1=b3["ls1"], ls3=[2, 3, "test4"])
    compare_dicts(result3_2, correct_result)


def test_dict_deep_update_4():
    # 4. case of dicts with key's values as a list of dicts.
    a1 = dict(a=1, b="hello", c=23)
    b1 = dict(a=3, b="goodbye", d="compare")

    a2 = dict(a=1, c=a1)
    b2 = dict(a=3, b="compare", c=b1)

    a3 = dict(a2, ls1=[1, 2, "test"])
    b3 = dict(b2, ls1=[3, 1, "test2"])

    c1 = dict(a1, b="world", e="string")
    a4 = dict(deepcopy(a3), ls1=[a1, b1])
    b4 = dict(b3, ls1=[c1])
    # compare key is common in both: if the compare key is found in any of the dicts
    #   in the list then those dicts are dict_deep_updated.
    result4 = dict_deep_update(a4, b4, compare_key="a")
    correct_result = dict(dict_deep_update(a3, b3), ls1=[dict_deep_update(a1, c1), b1])
    compare_dicts(result4, correct_result)
    # compare key missing: if compare key is missing then the list is appended always
    result4 = dict_deep_update(a4, b4, compare_key="b")
    correct_result = dict(dict_deep_update(a3, b3), ls1=[a1, c1, b1])
    compare_dicts(result4, correct_result)


def test_fill_defaults():
    schema = dict(
        additionalProperties=False,
        properties=dict(
            a=dict(type="number"),
            b=dict(type="number"),
            c=dict(type="string"),
            d=dict(type="boolean"),
            e=dict(default="hi", type="string"),
        ),
        required=[
            "a",
            "b",
            "c",
            "d",
        ],
        type="object",
    )

    defaults = dict(a=3, c="bye", e="new")

    fill_defaults(schema, defaults)

    correct_new_schema = dict(
        additionalProperties=False,
        properties=dict(
            a=dict(type="number", default=3),
            b=dict(type="number"),
            c=dict(type="string", default="bye"),
            d=dict(type="boolean"),
            e=dict(default="new", type="string"),
        ),
        required=[
            "a",
            "b",
            "c",
            "d",
        ],
        type="object",
    )

    compare_dicts(schema, correct_new_schema)


def test_fill_defaults_skips_additional_properties_node():
    """A node validated only by additionalProperties has no named properties to fill, so it is skipped.

    Regression test: such a node (produced e.g. by TDTEventsInterface, whose Events block is keyed by a
    dynamic metadata_key) used to raise ``KeyError: 'properties'`` when reached via a default value.
    """
    schema = dict(
        type="object",
        properties=dict(
            Events=dict(
                type="object",
                additionalProperties=dict(type="object"),
            ),
        ),
    )
    defaults = dict(Events=dict(tdt_events=dict(event_columns=dict())))

    fill_defaults(schema, defaults)

    # The additionalProperties node is left untouched (no "default" injected, no error).
    correct_new_schema = dict(
        type="object",
        properties=dict(
            Events=dict(
                type="object",
                additionalProperties=dict(type="object"),
            ),
        ),
    )
    compare_dicts(schema, correct_new_schema)


def test_load_metadata_from_file():
    m0 = dict(
        NWBFile=dict(
            experimenter="Mr Tester",
            identifier="abc123",
            institution="My University",
            lab="My lab",
            session_description="testing conversion tools software",
            session_start_time="2020-04-15T10:00:00+00:00",
        ),
        Subject=dict(
            description="ADDME",
            sex="M",
            species="ADDME",
            subject_id="sid000",
            weight="10g",
            date_of_birth="2020-04-07T00:15:00+00:00",
        ),
        Ecephys=dict(
            Device=[dict(name="device_ecephys")],
            ElectricalSeries=[
                dict(description="ADDME", name="ElectricalSeries", rate=10.0, starting_time=0.0, conversion=1.0)
            ],
            ElectrodeGroup=[
                dict(description="ADDME", device="device_ecephys", location="ADDME", name="ElectrodeGroup")
            ],
        ),
    )

    yaml_file_path = os.path.join(os.path.dirname(__file__), "metadata_tests.yaml")
    json_file_path = os.path.join(os.path.dirname(__file__), "metadata_tests.json")

    m1 = load_dict_from_file(file_path=yaml_file_path)
    compare_dicts_2(m0, m1)

    m2 = load_dict_from_file(file_path=json_file_path)
    compare_dicts_2(m0, m2)


def test_get_schema_from_ImagingPlane_array_type():
    imaging_plane_schema = get_schema_from_hdmf_class(ImagingPlane)
    assert "origin_coords" in imaging_plane_schema["properties"]
    assert "grid_spacing" in imaging_plane_schema["properties"]


def test_get_schema_from_TwoPhotonSeries_array_type():
    two_photon_series_schema = get_schema_from_hdmf_class(TwoPhotonSeries)
    assert "data" not in two_photon_series_schema["properties"]
    assert "timestamps" not in two_photon_series_schema["properties"]
    assert "external_file" not in two_photon_series_schema["properties"]


@pytest.mark.parametrize("hdmf_class", [ImageSeries, TwoPhotonSeries])
def test_array_valued_metadata_survives_a_widened_type_declaration(hdmf_class):
    """Small array-valued metadata stays in the schema even where pynwb declares it as `data` is declared.

    Whether an argument accepts a `DataIO` is the generator's proxy for it being a bulk dataset. pynwb's
    development branch widened these fields to the same declaration `data` carries, so the proxy stopped
    separating them and every conversion supplying one failed validation.
    """
    schema = get_schema_from_hdmf_class(hdmf_class)

    assert schema["properties"]["dimension"]["type"] == "array"
    if hdmf_class is TwoPhotonSeries:
        assert schema["properties"]["field_of_view"]["type"] == "array"


def test_np_array_encoding():
    np_array = np.array([1, 2, 3])
    encoded = json.dumps(np_array, cls=_NWBMetaDataEncoder)
    assert encoded == "[1, 2, 3]"


def test_validate_metadata_rejects_duplicate_device_names():
    metadata = {"Devices": {"a": {"name": "shared"}, "b": {"name": "shared"}}}

    with pytest.raises(ValueError, match="Use 1 key to share a device"):
        validate_metadata(metadata=metadata, schema={"type": "object"})


def test_dict_deep_update_forwards_compare_key_into_nested_mappings():
    # The list sits one level down, so the recursive call has to carry the compare_key with it.
    a = dict(Ecephys=dict(Electrodes=[dict(id=1, desc="old"), dict(id=2, desc="other")]))
    b = dict(Ecephys=dict(Electrodes=[dict(id=1, desc="new")]))
    result = dict_deep_update(a, b, compare_key="id")
    assert result == dict(Ecephys=dict(Electrodes=[dict(id=1, desc="new"), dict(id=2, desc="other")]))


def test_dict_deep_update_forwards_list_dict_deep_update_into_nested_mappings():
    a = dict(Ecephys=dict(Electrodes=[dict(name="x", desc="old", unit="V")]))
    b = dict(Ecephys=dict(Electrodes=[dict(name="x", desc="new")]))
    # Replacement, not a merge: the entry loses the field the update did not restate.
    result = dict_deep_update(a, b, list_dict_deep_update=False)
    assert result == dict(Ecephys=dict(Electrodes=[dict(name="x", desc="new")]))


def test_dict_deep_update_forwards_compare_key_into_merged_list_entries():
    # Two list entries matched on the compare_key are merged with dict_deep_update, and that merge has to
    # keep the compare_key too for any list nested inside the entry.
    a = dict(groups=[dict(id="g", channels=[dict(id=1, gain=1.0)])])
    b = dict(groups=[dict(id="g", channels=[dict(id=1, gain=2.0)])])
    result = dict_deep_update(a, b, compare_key="id")
    assert result == dict(groups=[dict(id="g", channels=[dict(id=1, gain=2.0)])])


def test_dict_deep_update_copy_false_updates_nested_dicts_in_place():
    inner = dict(x=1)
    a = dict(outer=inner)
    result = dict_deep_update(a, dict(outer=dict(y=2)), copy=False)
    assert result is a
    assert a["outer"] is inner
    assert inner == dict(x=1, y=2)


def test_dict_deep_update_list_replaces_mapping():
    entries = [{"name": "A"}, {"name": "B"}]
    updated = dict_deep_update({"series": {"key": {"name": "default"}}}, {"series": entries})

    assert updated == {"series": [{"name": "A"}, {"name": "B"}]}
    assert updated["series"] is not entries

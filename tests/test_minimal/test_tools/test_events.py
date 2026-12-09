"""Unit tests for the shared signal-encoded events configuration grammar.

These cover ``detection_configuration`` itself, not any one format: no file is read, no signal is
discovered, and no event is written. ``available_signals`` stands in for whatever an interface's
discovery produced, since the validator only reads its keys. Format behaviour lives in the per-interface
tests on real data.
"""

import pytest

from neuroconv.tools.events import (
    _get_event_type_source_ids,
    _on_change_columns,
    _resolve_detection_plan,
    _validate_detection_configuration,
)

AVAILABLE_SIGNALS = {"DI/O-1": {"column": ("Digital I/O", "DI/O-1")}, "DI/O-2": {"column": ("Digital I/O", "DI/O-2")}}


class TestValidateDetectionConfiguration:
    """The construction-time checks: a spec is all-or-nothing and a signal's value is always a list."""

    def test_valid_configuration_passes(self):
        _validate_detection_configuration(
            {
                "DI/O-1": [{"signal_conditioning": {"binarize": "midpoint"}, "detection": "high_period"}],
                "DI/O-2": [
                    {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising", "event_name": "Lick"}
                ],
            },
            AVAILABLE_SIGNALS,
        )

    def test_event_time_convention_is_a_recognized_key(self):
        _validate_detection_configuration(
            {
                "DI/O-1": [
                    {
                        "signal_conditioning": {"binarize": "midpoint"},
                        "detection": "rising",
                        "event_time_convention": "sample_before_transition",
                    }
                ]
            },
            AVAILABLE_SIGNALS,
        )

    def test_empty_configuration_raises(self):
        """``{}`` is distinct from ``None``: it selects nothing, which is always a mistake."""
        with pytest.raises(ValueError, match="detection_configuration is empty"):
            _validate_detection_configuration({}, AVAILABLE_SIGNALS)

    def test_unknown_signal_raises(self):
        with pytest.raises(ValueError, match="not one of the file's signals"):
            _validate_detection_configuration(
                {"DI/O-9": [{"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising"}]},
                AVAILABLE_SIGNALS,
            )

    def test_bare_dict_instead_of_list_raises(self):
        """A signal's value is always a list, since a signal may yield several event types."""
        with pytest.raises(ValueError, match="must be a list of detection specs"):
            _validate_detection_configuration(
                {"DI/O-1": {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising"}}, AVAILABLE_SIGNALS
            )

    def test_empty_spec_list_raises(self):
        """Drop the signal to skip it; an empty list says nothing."""
        with pytest.raises(ValueError, match="is an empty list"):
            _validate_detection_configuration({"DI/O-1": []}, AVAILABLE_SIGNALS)

    def test_spec_without_detection_raises(self):
        """A half-filled spec is an error rather than a silent fallback to the default reading."""
        with pytest.raises(ValueError, match="does not set 'detection'"):
            _validate_detection_configuration({"DI/O-1": [{}]}, AVAILABLE_SIGNALS)

    def test_unrecognized_spec_key_raises(self):
        """A stray or misspelled key fails loudly instead of being accepted and never read."""
        with pytest.raises(ValueError, match="unrecognized key"):
            _validate_detection_configuration(
                {
                    "DI/O-1": [
                        {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising", "threshold": 0.4}
                    ]
                },
                AVAILABLE_SIGNALS,
            )

    def test_identifiers_that_do_not_resolve_are_rejected_here_too(self):
        """The validator is the one construction-time check, so it covers derivation's rules as well.

        Rule 4 is invisible to a per-spec check: 'Lick' is a signal handle in one entry and an authored
        ``event_name`` in the other, so neither spec is malformed and nothing is textually duplicated.
        They collide only once rule 1 makes a single-spec signal adopt its own handle.
        """
        with pytest.raises(ValueError, match="same identifier"):
            _validate_detection_configuration(
                {
                    "DI/O-1": [{"signal_conditioning": {"binarize": "midpoint"}, "detection": "high_period"}],
                    "DI/O-2": [
                        {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising", "event_name": "DI/O-1"}
                    ],
                },
                AVAILABLE_SIGNALS,
            )

    def test_detection_value_is_not_checked_here(self):
        """``_detect_events`` owns the reading vocabulary and raises on an invalid one, so this does not."""
        _validate_detection_configuration(
            {"DI/O-1": [{"signal_conditioning": {"binarize": "midpoint"}, "detection": "not_a_reading"}]},
            AVAILABLE_SIGNALS,
        )

    def test_binarize_is_how_a_line_is_spelled(self):
        """A line takes ``{"binarize": "midpoint"}``, which is the whole of what omission used to mean.

        The cut falls strictly between two distinct values whatever they are, so it reads a 0/1 line and
        an Inscopix-style 48/64 line alike without the caller knowing either. It also rescues a line that
        is conceptually two-valued and numerically not, where a stray sample sits between the levels.
        """
        _validate_detection_configuration(
            {"DI/O-1": [{"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising"}]},
            {"DI/O-1": {"kind": "line"}},
        )

    def test_a_word_that_declares_no_inventory_admits_any_bit(self):
        """Declared means checked, absent means admitted, the same way an absent ``kind`` is admitted.

        Only reachable here: every interface with a word declares its positions, so a descriptor that
        omits ``bits`` is the shape a future format with no such declaration would take. Optional is
        the point, since the inventory is a header fact and not every header states one.
        """
        _validate_detection_configuration(
            {"XD0": [{"signal_conditioning": {"bits": [11]}, "detection": "rising"}]},
            {"XD0": {"kind": "word"}},
        )


class TestResolveDetectionPlan:
    """Identifier derivation: one spec keeps the signal's handle, several fan out."""

    def test_one_spec_keeps_the_signal_handle(self):
        """Rule 1 keeps a zero-configuration conversion's identifiers equal to the acquisition strings."""
        detection_plan = _resolve_detection_plan(
            {"DI/O-1": [{"signal_conditioning": {"binarize": "midpoint"}, "detection": "high_period"}]}
        )

        assert detection_plan == {
            "DI/O-1": [("DI/O-1", {"signal_conditioning": {"binarize": "midpoint"}, "detection": "high_period"})]
        }

    def test_several_specs_fan_out_on_the_reading(self):
        detection_plan = _resolve_detection_plan(
            {
                "DI/O-1": [
                    {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising"},
                    {"signal_conditioning": {"binarize": "midpoint"}, "detection": "falling"},
                ]
            }
        )

        assert detection_plan == {
            "DI/O-1": [
                ("DI/O-1_rising", {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising"}),
                ("DI/O-1_falling", {"signal_conditioning": {"binarize": "midpoint"}, "detection": "falling"}),
            ]
        }

    def test_event_name_replaces_the_derived_identifier(self):
        """Rule 3, which is also how a caller pins an identifier against later edits to that signal."""
        detection_configuration = {
            "DI/O-1": [
                {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising", "event_name": "Lick"},
                {"signal_conditioning": {"binarize": "midpoint"}, "detection": "falling"},
            ]
        }

        assert _get_event_type_source_ids(detection_configuration) == ["Lick", "DI/O-1_falling"]

    def test_derivation_is_content_based_not_positional(self):
        """Reordering a signal's specs renames nothing, so a list is order-insensitive."""
        forward = _get_event_type_source_ids(
            {
                "DI/O-1": [
                    {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising"},
                    {"signal_conditioning": {"binarize": "midpoint"}, "detection": "falling"},
                ]
            }
        )
        reversed_order = _get_event_type_source_ids(
            {
                "DI/O-1": [
                    {"signal_conditioning": {"binarize": "midpoint"}, "detection": "falling"},
                    {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising"},
                ]
            }
        )

        assert set(forward) == set(reversed_order)

    def test_identifiers_come_back_in_configuration_order(self):
        """Signals in their configured order, each signal's specs in list order.

        The order metadata presents event types in, and the only property here that spans signals: the
        per-signal rules above cannot see it.
        """
        detection_configuration = {
            "DI/O-1": [
                {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising"},
                {"signal_conditioning": {"binarize": "midpoint"}, "detection": "falling"},
            ],
            "DI/O-2": [{"signal_conditioning": {"binarize": "midpoint"}, "detection": "high_period"}],
        }

        assert _get_event_type_source_ids(detection_configuration) == [
            "DI/O-1_rising",
            "DI/O-1_falling",
            "DI/O-2",
        ]

    def test_timing_the_same_events_two_ways_needs_an_event_name(self):
        """The same transitions written twice need an event_name to tell them apart."""
        with pytest.raises(ValueError, match="same identifier 'DI/O-1_rising'"):
            _resolve_detection_plan(
                {
                    "DI/O-1": [
                        {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising"},
                        {
                            "signal_conditioning": {"binarize": "midpoint"},
                            "detection": "rising",
                            "event_time_convention": "sample_before_transition",
                        },
                    ]
                }
            )

    def test_duplicate_identifiers_raise(self):
        """Rule 4 is cross-signal, which is why it lives here rather than in the per-signal validator."""
        with pytest.raises(ValueError, match="same identifier"):
            _resolve_detection_plan(
                {
                    "DI/O-1": [
                        {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising", "event_name": "Pulse"}
                    ],
                    "DI/O-2": [
                        {"signal_conditioning": {"binarize": "midpoint"}, "detection": "rising", "event_name": "Pulse"}
                    ],
                }
            )


class TestOnChangeColumns:
    """The readers of sampled lines take the columns of an ``on_change`` entry from ``_on_change_columns``, so their
    descriptions are checked here, once, and the format tests check only the column names."""

    def test_a_line_of_a_port_has_its_position_and_its_change(self):
        entry = {"event_source": "digital_port", "event_detection": {"lines": [1], "on_change": {"onset": "rising"}}}

        expected_columns = {
            "line_index": {
                "column_name": "line_index",
                "description": "The position of the line that changed, counted from 0.",
            },
            "line_change": {
                "column_name": "line_change",
                "description": "The direction of the change of the line at the event's timestamp.",
                "column_categories": {"labels": {"rising": "rising", "falling": "falling"}},
            },
        }
        columns = _on_change_columns(entry)
        assert columns == expected_columns

    def test_a_line_cut_out_of_an_analog_signal_has_only_its_change(self):
        entry = {
            "event_source": "analog",
            "signal_conditioning": {"binarize": 2.5},
            "event_detection": {"on_change": {"onset": "rising"}},
        }

        expected_columns = {
            "line_change": {
                "column_name": "line_change",
                "description": "The direction of the change of the line at the event's timestamp.",
                "column_categories": {"labels": {"rising": "rising", "falling": "falling"}},
            },
        }
        columns = _on_change_columns(entry)
        assert columns == expected_columns

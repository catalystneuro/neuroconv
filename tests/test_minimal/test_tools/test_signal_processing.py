import numpy as np
import pytest
from hdmf.testing import TestCase
from numpy.testing import assert_array_equal

from neuroconv.tools.signal_processing import (
    _condition_signal,
    _detect_events,
    _samples_to_seconds,
    get_falling_frames_from_ttl,
    get_rising_frames_from_ttl,
)
from neuroconv.tools.testing import generate_mock_ttl_signal


class TestGetRisingAndFallingTimesFromTTL(TestCase):
    def test_input_dimensions_assertion(self):
        with self.assertRaisesWith(
            exc_type=ValueError, exc_msg="This function expects a one-dimensional array! Received shape of (2, 2)."
        ):
            get_rising_frames_from_ttl(trace=np.empty(shape=(2, 2)))

        with self.assertRaisesWith(
            exc_type=ValueError, exc_msg="This function expects a one-dimensional array! Received shape of (2, 2)."
        ):
            get_falling_frames_from_ttl(trace=np.empty(shape=(2, 2)))

    def test_current_defaults(self):
        ttl_signal = generate_mock_ttl_signal()

        rising_frames = get_rising_frames_from_ttl(trace=ttl_signal)
        falling_frames = get_falling_frames_from_ttl(trace=ttl_signal)

        expected_rising_frames = np.array([25_000, 75_000, 125_000])
        assert_array_equal(rising_frames, expected_rising_frames)

        expected_falling_frames = np.array([50_000, 100_000, 150_000])
        assert_array_equal(falling_frames, expected_falling_frames)

    def test_explicit_original_defaults(self):
        ttl_signal = generate_mock_ttl_signal(
            signal_duration=7.0,
            ttl_times=None,
            ttl_duration=1.0,
            sampling_frequency_hz=25_000.0,
            dtype="int16",
            baseline_mean=None,
            signal_mean=None,
            channel_noise=None,
            random_seed=0,
        )

        rising_frames = get_rising_frames_from_ttl(trace=ttl_signal)
        falling_frames = get_falling_frames_from_ttl(trace=ttl_signal)

        expected_rising_frames = np.array([25_000, 75_000, 125_000])
        assert_array_equal(rising_frames, expected_rising_frames)

        expected_falling_frames = np.array([50_000, 100_000, 150_000])
        assert_array_equal(falling_frames, expected_falling_frames)

    def test_integer_threshold_does_not_wrap_around(self):
        for dtype, low, high, threshold in [
            ("uint8", 0, 10, 5),
            ("uint16", 0, 10, 5),
            ("int16", -30_000, 30_000, 10_000),
        ]:
            with self.subTest(dtype=dtype):
                trace = np.array([low, low, high, high, low, low, high], dtype=dtype)

                rising_frames = get_rising_frames_from_ttl(trace=trace, threshold=threshold)
                falling_frames = get_falling_frames_from_ttl(trace=trace, threshold=threshold)

                assert_array_equal(rising_frames, [2, 6])
                assert_array_equal(falling_frames, [4])

    def test_start_during_on_pulse_int16(self):
        """
        Generate a single TTL pulse that is already in an 'on' condition when the signal starts.

        This means there is no detectable rising time but one detectable falling time.
        """
        ttl_signal = generate_mock_ttl_signal(ttl_times=[0.0])

        rising_frames = get_rising_frames_from_ttl(trace=ttl_signal)
        falling_frames = get_falling_frames_from_ttl(trace=ttl_signal)

        expected_rising_frames = np.empty(shape=0)
        assert_array_equal(rising_frames, expected_rising_frames)

        expected_falling_frames = np.array([25_000])
        assert_array_equal(falling_frames, expected_falling_frames)

    def test_end_during_on_pulse_int16(self):
        """
        Generate a single TTL pulse that does not end before the signal ends.

        This means there is only one detectable rising time and no detetectable falling times.
        """
        ttl_signal = generate_mock_ttl_signal(signal_duration=5.0, ttl_times=[2.5], ttl_duration=5.0)

        rising_frames = get_rising_frames_from_ttl(trace=ttl_signal)
        falling_frames = get_falling_frames_from_ttl(trace=ttl_signal)

        expected_rising_frames = np.array([62_500])
        assert_array_equal(rising_frames, expected_rising_frames)

        expected_falling_frames = np.empty(shape=0)
        assert_array_equal(falling_frames, expected_falling_frames)

    def test_end_during_off_pulse_int16(self):
        """A couple of normal TTL pulses at the specified time."""
        ttl_signal = generate_mock_ttl_signal(signal_duration=10.0, ttl_times=[1.1, 6.2], ttl_duration=2.0)

        rising_frames = get_rising_frames_from_ttl(trace=ttl_signal)
        falling_frames = get_falling_frames_from_ttl(trace=ttl_signal)

        expected_rising_frames = np.array([27_500, 155_000])
        assert_array_equal(rising_frames, expected_rising_frames)

        expected_falling_frames = np.array([77_500, 205_000])
        assert_array_equal(falling_frames, expected_falling_frames)

    def test_start_during_on_pulse_floats(self):
        """
        Generate a single TTL pulse that is already in an 'on' condition when the signal starts.

        This means there is no detectable rising time but one detectable falling time.
        """
        ttl_signal = generate_mock_ttl_signal(ttl_times=[0.0], dtype="float32")

        rising_frames = get_rising_frames_from_ttl(trace=ttl_signal)
        falling_frames = get_falling_frames_from_ttl(trace=ttl_signal)

        expected_rising_frames = np.empty(shape=0)
        assert_array_equal(rising_frames, expected_rising_frames)

        expected_falling_frames = np.array([25_000])
        assert_array_equal(falling_frames, expected_falling_frames)

    def test_end_during_on_pulse_floats(self):
        """
        Generate a single TTL pulse that does not end before the signal ends.

        This means there is only one detectable rising time and no detetectable falling times.
        """
        ttl_signal = generate_mock_ttl_signal(signal_duration=5.0, ttl_times=[2.5], ttl_duration=5.0, dtype="float32")

        rising_frames = get_rising_frames_from_ttl(trace=ttl_signal)
        falling_frames = get_falling_frames_from_ttl(trace=ttl_signal)

        expected_rising_frames = np.array([62_500])
        assert_array_equal(rising_frames, expected_rising_frames)

        expected_falling_frames = np.empty(shape=0)
        assert_array_equal(falling_frames, expected_falling_frames)

    def test_end_during_off_pulse_floats(self):
        """A couple of normal TTL pulses at the specified time."""
        ttl_signal = generate_mock_ttl_signal(
            signal_duration=10.0, ttl_times=[1.1, 6.2], ttl_duration=2.0, dtype="float32"
        )

        rising_frames = get_rising_frames_from_ttl(trace=ttl_signal)
        falling_frames = get_falling_frames_from_ttl(trace=ttl_signal)

        expected_rising_frames = np.array([27_500, 155_000])
        assert_array_equal(rising_frames, expected_rising_frames)

        expected_falling_frames = np.array([77_500, 205_000])
        assert_array_equal(falling_frames, expected_falling_frames)

    def test_custom_threshold_floats(self):
        ttl_signal = generate_mock_ttl_signal(
            signal_duration=10.0, ttl_times=[1.1, 6.2], ttl_duration=2.0, dtype="float32"
        )

        rising_frames = get_rising_frames_from_ttl(trace=ttl_signal, threshold=1.5)
        falling_frames = get_falling_frames_from_ttl(trace=ttl_signal, threshold=1.5)

        expected_rising_frames = np.array([27_500, 155_000])
        assert_array_equal(rising_frames, expected_rising_frames)

        expected_falling_frames = np.array([77_500, 205_000])
        assert_array_equal(falling_frames, expected_falling_frames)


class TestConditionSignal:
    """Conditioning is signal-to-signal: it returns a discrete-valued signal of the same length."""

    def test_a_signal_that_is_already_a_line_is_cut_at_its_midpoint(self):
        """There is no pass-through: every signal states how it becomes a line, and a line says midpoint.

        The cut falls strictly between the two levels whatever they are, so the caller needs to know
        neither the levels nor that they happen to be 0 and 1.
        """
        for line in (np.array([0, 0, 1, 1, 0], dtype="int16"), np.array([48, 48, 64, 64, 48], dtype="uint8")):
            assert_array_equal(_condition_signal(line, {"binarize": "midpoint"}), np.array([0, 0, 1, 1, 0]))

    def test_one_bit_gives_a_line_and_several_give_a_coded_value(self):
        word = np.array([0, 1, 3, 3, 2, 0], dtype="int64")
        assert_array_equal(_condition_signal(word, {"bits": [0]}), np.array([0, 1, 1, 1, 0, 0]))
        assert_array_equal(_condition_signal(word, {"bits": [1]}), np.array([0, 0, 1, 1, 1, 0]))
        # Least-significant first, so [0, 1] reconstructs the two-bit word itself.
        assert_array_equal(_condition_signal(word, {"bits": [0, 1]}), word)

    def test_a_given_cut_reads_an_analog_trace(self):
        """The other mode: a number, for a signal whose cut is a real experimental choice."""
        trace = np.array([0.1, 0.1, 2.0, 2.0, 4.0, 0.1])
        assert_array_equal(_condition_signal(trace, {"binarize": {"stored_value": 1.0}}), np.array([0, 0, 1, 1, 1, 0]))

    # A line at 48 and 64 carrying one sample at 55, between the levels. The slice keeps both levels, so
    # the midpoint derives the same cut from either while the mean does not, and the sample at 55 is
    # where the two methods disagree. Shared by the next two tests because the point is the comparison:
    # on a fixture where both methods happen to agree, either test passes under either method and
    # neither says anything about which should be the default.
    TWO_LEVEL_TRACE = np.array([48.0, 48.0, 48.0, 55.0, 64.0, 64.0])
    STUB_START = 2

    def test_binarize_midpoint_is_invariant_under_windowing(self):
        """The midpoint is unmoved by any sample between the two levels, so a stub cuts where the full run does.

        Both slices span 48 to 64, so both cut at 56 and the sample at 55 lands low either way. This is
        what makes a ``stub_test`` a check on the real conversion rather than on a different one.
        """
        full = self.TWO_LEVEL_TRACE
        stub = full[self.STUB_START :]
        assert_array_equal(
            _condition_signal(full, {"binarize": "midpoint"})[self.STUB_START :],
            _condition_signal(stub, {"binarize": "midpoint"}),
        )

    def test_a_sample_on_the_cut_goes_above_it(self):
        """The tie rule: bands are half-open, which is ``np.digitize``'s convention for a bin edge.

        Pinned because nothing else covers a tie, which is how the docstring came to say "exceeded"
        while the code did the opposite without anything catching it. 56.0 is exactly the midpoint of 48
        and 64, so the derived and the given cut land on the same number and must agree on that sample.
        """
        trace = np.array([48.0, 56.0, 64.0])

        assert_array_equal(_condition_signal(trace, {"binarize": {"stored_value": 56.0}}), np.array([0, 1, 1]))
        assert_array_equal(_condition_signal(trace, {"binarize": "midpoint"}), np.array([0, 1, 1]))
        assert_array_equal(np.digitize(trace, [56.0]), _condition_signal(trace, {"binarize": {"stored_value": 56.0}}))

    def test_conditioning_returns_a_narrow_signed_integer(self):
        """The output is bounded and tiny while the arrays are whole recordings, so width is chosen.

        Signed, so :func:`_detect_events` has nothing to promote. Never boolean: ``np.diff`` on a
        boolean array computes ``!=`` rather than a difference, which would report every transition as
        rising and none as falling, silently. Width follows the bound, so a coded read still fits.
        """
        word = np.array([0, 1, 3, 2], dtype="uint16")

        assert _condition_signal(word, {"bits": [0]}).dtype == np.int8
        assert _condition_signal(word, {"bits": list(range(8))}).dtype == np.int16  # 255 needs two bytes
        assert _condition_signal(word, {"binarize": {"stored_value": 1.0}}).dtype == np.int8
        assert _condition_signal(word, {"binarize": "midpoint"}).dtype == np.int8

    def test_a_derived_cut_does_not_overflow_the_signal_dtype(self):
        """``min + max`` taken in the native dtype wraps, and the failure is a silent empty table.

        A uint8 line at 128 and 224 sums to 352, which wraps to 96 and halves to a cut of 48; every
        sample is then at or above it, the line goes constant and no events are found. The cut is
        therefore computed from Python scalars, where integer arithmetic cannot overflow.
        """
        for dtype, low, high in (("uint8", 128, 224), ("int8", 100, 120), ("int16", 20000, 30000)):
            line = np.array([low, low, high, high, low], dtype=dtype)

            conditioned = _condition_signal(line, {"binarize": "midpoint"})

            assert_array_equal(conditioned, np.array([0, 0, 1, 1, 0]))
            assert_array_equal(_detect_events(conditioned, "rising")[0], np.array([2]))

    def test_a_derived_cut_refuses_a_trace_holding_nan(self):
        """The cut would be NaN, every sample would fall below it, and the table would be empty.

        A defect in the file rather than a choice the caller made (a blank cell in a Doric CSV digital
        column reads as NaN), and the one input where a derived cut cannot mean anything.
        """
        with pytest.raises(ValueError, match="cannot derive a cut from a signal containing NaN"):
            _condition_signal(np.array([0.0, 1.0, np.nan, 0.0]), {"binarize": "midpoint"})

    def test_conditioning_preserves_length(self):
        """The contract detection depends on: sample indices must still address the caller's timestamps."""
        trace = np.array([0.1, 2.0, 4.0, 0.1, 2.0])
        for conditioning in ({"binarize": {"stored_value": 1.0}}, {"binarize": "midpoint"}):
            assert _condition_signal(trace, conditioning).size == trace.size
        word = np.array([0, 1, 3, 2, 1], dtype="uint16")
        assert _condition_signal(word, {"bits": [0]}).size == word.size

    def test_conditioning_holds_exactly_one_cut(self):
        """Not zero, not two. A deferred-but-named setting (hysteresis, debounce) lands here as zero."""
        for conditioning in ({}, {"hysteresis": 0.1}, {"bits": [0], "binarize": 0.5}):
            with pytest.raises(ValueError, match="exactly one cut"):
                _condition_signal(np.array([0, 1]), conditioning)


class TestDetectEvents:
    """Detection is signal-to-events, in sample indices, and takes no threshold."""

    # A 0/1 line with two high pulses: rising at samples [2, 7], falling at samples [5, 8].
    LINE = np.array([0, 0, 1, 1, 1, 0, 0, 1, 0], dtype="int16")

    def test_takes_no_threshold(self):
        """The acceptance test for the split: if a threshold survived here, conditioning did not move."""
        import inspect

        assert "threshold" not in inspect.signature(_detect_events).parameters

    def test_rising_and_falling_are_point_events(self):
        onsets, offsets = _detect_events(self.LINE, detection="rising")
        assert_array_equal(onsets, np.array([2, 7]))
        assert offsets is None

        onsets, offsets = _detect_events(self.LINE, detection="falling")
        assert_array_equal(onsets, np.array([5, 8]))
        assert offsets is None

    def test_high_period_pairs_rising_to_next_falling(self):
        onsets, offsets = _detect_events(self.LINE, detection="high_period")
        assert_array_equal(onsets, np.array([2, 7]))
        assert_array_equal(offsets, np.array([5.0, 8.0]))

    def test_low_period_offset_is_nan_when_unclosed(self):
        onsets, offsets = _detect_events(self.LINE, detection="low_period")
        assert_array_equal(onsets, np.array([5, 8]))
        assert offsets[0] == 7.0
        assert np.isnan(offsets[1])  # the last low span never closes

    def test_value_change_is_the_reading_a_multi_valued_signal_admits(self):
        """Every transition is one event type, with nothing to tell them apart and so nothing carried.

        The four edge readings would be refused here by the backstop; distinguishing the bands is a
        conditioning job (one cut per distinction), not something this reading encodes.
        """
        banded = np.array([0, 0, 1, 1, 2, 0])
        onsets, offsets = _detect_events(banded, detection="value_change")
        assert_array_equal(onsets, np.array([2, 4, 5]))
        assert offsets is None

    def test_a_signal_that_never_toggles_yields_no_events(self):
        """One distinct value passes the backstop: it must convert to a zero-row table, not fail."""
        onsets, offsets = _detect_events(np.ones(10), detection="high_period")
        assert onsets.size == 0

    def test_an_unsigned_line_reads_the_same_as_a_signed_one(self):
        """Differencing an unsigned dtype wraps, which would turn every fall into a rise.

        Intan hands its digital lines over as uint16, so this is a real input rather than a synthetic
        one, and the failure it guards is silent: the line would report both its edges as rising, and a
        durative reading would give every event a NaN duration for want of a closing edge.
        """
        for dtype in ("uint8", "uint16", "uint32", "uint64"):
            unsigned = self.LINE.astype(dtype)
            assert_array_equal(_detect_events(unsigned, "rising")[0], np.array([2, 7]))
            assert_array_equal(_detect_events(unsigned, "falling")[0], np.array([5, 8]))
            onsets, offsets = _detect_events(unsigned, "high_period")
            assert_array_equal(onsets, np.array([2, 7]))
            assert_array_equal(offsets, np.array([5.0, 8.0]))
            # value_change on an unsigned trace is unaffected either way (it only asks whether the
            # difference is non-zero), but it shares the same diff, so it is checked with the rest.
            assert_array_equal(_detect_events(unsigned, "value_change")[0], np.array([2, 5, 7, 8]))

    def test_invalid_detection_raises(self):
        with pytest.raises(ValueError, match="Invalid detection"):
            _detect_events(self.LINE, detection="nope")


class TestSamplesToSeconds:
    """Durations come from reading the clock at both ends, which is exact on any clock.

    Which samples are read around each transition is set by ``event_time_convention``: the first sample at the
    new level, the last at the old, or halfway between them.
    """

    LINE = np.array([0, 0, 1, 1, 1, 0, 0, 1, 0], dtype="int16")
    REGULAR_CLOCK = np.arange(9) * 0.001

    def test_regular_clock(self):
        timestamps = np.arange(9) * 0.001
        onset_samples, offset_samples = _detect_events(self.LINE, "high_period")
        onsets, durations = _samples_to_seconds(
            onset_samples=onset_samples, offset_samples=offset_samples, timestamps=timestamps
        )
        assert_array_equal(onsets, np.array([0.002, 0.007]))
        assert_array_equal(durations, np.array([0.003, 0.001]))

    def test_irregular_clock_is_exact_where_a_median_period_would_not_be(self):
        """The reason durations are not a sample count times an estimated period."""
        # A one-second gap between samples 4 and 5; every other step is 1 ms.
        timestamps = np.array([0.0, 0.001, 0.002, 0.003, 0.004, 1.004, 1.005, 1.006, 1.007])
        onset_samples, offset_samples = _detect_events(self.LINE, "high_period")
        onsets, durations = _samples_to_seconds(
            onset_samples=onset_samples, offset_samples=offset_samples, timestamps=timestamps
        )

        assert_array_equal(onsets, np.array([0.002, 1.006]))
        # Samples 2 -> 5 really span the gap: 1.004 - 0.002. A median period of 1 ms would say 0.003.
        assert durations[0] == pytest.approx(1.002)
        assert durations[1] == pytest.approx(0.001)

    def test_point_reading_has_no_durations(self):
        timestamps = np.arange(9) * 0.001
        onset_samples, offset_samples = _detect_events(self.LINE, "rising")
        onsets, durations = _samples_to_seconds(
            onset_samples=onset_samples, offset_samples=offset_samples, timestamps=timestamps
        )
        assert_array_equal(onsets, np.array([0.002, 0.007]))
        assert durations is None

    def test_unclosed_event_keeps_a_nan_duration(self):
        """NaN marks a truncated interval, which is what NWB's DurationVectorData expects."""
        timestamps = np.arange(9) * 0.001
        onset_samples, offset_samples = _detect_events(self.LINE, "low_period")
        _, durations = _samples_to_seconds(
            onset_samples=onset_samples, offset_samples=offset_samples, timestamps=timestamps
        )
        assert durations[0] == pytest.approx(0.002)
        assert np.isnan(durations[1])

    def test_sample_after_transition_is_the_default(self):
        onset_samples, offset_samples = _detect_events(self.LINE, "rising")
        default_onsets, _ = _samples_to_seconds(
            onset_samples=onset_samples, offset_samples=offset_samples, timestamps=self.REGULAR_CLOCK
        )
        explicit_onsets, _ = _samples_to_seconds(
            onset_samples=onset_samples,
            offset_samples=offset_samples,
            timestamps=self.REGULAR_CLOCK,
            event_time_convention="sample_after_transition",
        )
        assert_array_equal(default_onsets, np.array([0.002, 0.007]))
        assert_array_equal(explicit_onsets, default_onsets)

    def test_sample_before_transition_reads_the_last_sample_at_the_old_level(self):
        onset_samples, offset_samples = _detect_events(self.LINE, "rising")
        onsets, _ = _samples_to_seconds(
            onset_samples=onset_samples,
            offset_samples=offset_samples,
            timestamps=self.REGULAR_CLOCK,
            event_time_convention="sample_before_transition",
        )
        assert_array_equal(onsets, np.array([0.001, 0.006]))

    def test_halfway_between_samples_lands_between_the_two_samples(self):
        onset_samples, offset_samples = _detect_events(self.LINE, "falling")
        onsets, _ = _samples_to_seconds(
            onset_samples=onset_samples,
            offset_samples=offset_samples,
            timestamps=self.REGULAR_CLOCK,
            event_time_convention="halfway_between_samples",
        )
        assert onsets == pytest.approx([0.0045, 0.0075])

    def test_halfway_between_samples_is_the_mean_of_two_clock_readings_on_an_irregular_clock(self):
        """Not a fixed half-period shift: a fall across a one-second gap lands in the middle of the gap."""
        # A one-second gap between frames 4 and 5; every other step is 1 ms.
        timestamps = np.array([0.0, 0.001, 0.002, 0.003, 0.004, 1.004, 1.005, 1.006, 1.007])
        onset_samples, offset_samples = _detect_events(self.LINE, "falling")
        onsets, _ = _samples_to_seconds(
            onset_samples=onset_samples,
            offset_samples=offset_samples,
            timestamps=timestamps,
            event_time_convention="halfway_between_samples",
        )
        # Half of a 1 ms median period before frame 5 would say 1.0035.
        assert onsets[0] == pytest.approx(0.504)

    def test_both_ends_of_a_durative_event_move_so_the_duration_does_not(self):
        onset_samples, offset_samples = _detect_events(self.LINE, "high_period")
        default_onsets, default_durations = _samples_to_seconds(
            onset_samples=onset_samples, offset_samples=offset_samples, timestamps=self.REGULAR_CLOCK
        )
        for event_time_convention, shift in (("sample_before_transition", 0.001), ("halfway_between_samples", 0.0005)):
            onsets, durations = _samples_to_seconds(
                onset_samples=onset_samples,
                offset_samples=offset_samples,
                timestamps=self.REGULAR_CLOCK,
                event_time_convention=event_time_convention,
            )
            assert onsets == pytest.approx(default_onsets - shift)
            assert durations == pytest.approx(default_durations)

    def test_an_unclosed_event_keeps_a_nan_duration_under_every_convention(self):
        onset_samples, offset_samples = _detect_events(self.LINE, "low_period")
        for event_time_convention in ("sample_after_transition", "sample_before_transition", "halfway_between_samples"):
            _, durations = _samples_to_seconds(
                onset_samples=onset_samples,
                offset_samples=offset_samples,
                timestamps=self.REGULAR_CLOCK,
                event_time_convention=event_time_convention,
            )
            assert durations[0] == pytest.approx(0.002)
            assert np.isnan(durations[1])

    def test_a_callable_clock_reads_the_same_times_as_an_array(self):
        """Intan and SpikeGLX NIDQ hand over a callable, so the earlier sample is read through it too."""
        onset_samples, offset_samples = _detect_events(self.LINE, "high_period")
        for event_time_convention in ("sample_after_transition", "sample_before_transition", "halfway_between_samples"):
            from_array = _samples_to_seconds(
                onset_samples=onset_samples,
                offset_samples=offset_samples,
                timestamps=self.REGULAR_CLOCK,
                event_time_convention=event_time_convention,
            )
            from_callable = _samples_to_seconds(
                onset_samples=onset_samples,
                offset_samples=offset_samples,
                timestamps=lambda frame_indices: frame_indices * 0.001,
                event_time_convention=event_time_convention,
            )
            assert from_callable[0] == pytest.approx(from_array[0])
            assert from_callable[1] == pytest.approx(from_array[1])

    def test_invalid_event_time_convention_raises(self):
        onset_samples, offset_samples = _detect_events(self.LINE, "rising")
        with pytest.raises(ValueError, match="Invalid event_time_convention 'midpoint'"):
            _samples_to_seconds(
                onset_samples=onset_samples,
                offset_samples=offset_samples,
                timestamps=self.REGULAR_CLOCK,
                event_time_convention="midpoint",
            )

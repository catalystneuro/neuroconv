import numpy as np
import pytest

from neuroconv.tools.testing.mock_interfaces import MockBehaviorEventInterface


@pytest.mark.parametrize(
    "event_times",
    [[0.5, 1.5, 2.5], np.array([0.5, 1.5, 2.5]), np.array([0.0])],
    ids=["list", "array", "array_of_one_zero"],
)
def test_event_times_are_used_as_given(event_times):
    interface = MockBehaviorEventInterface(event_times=event_times)

    np.testing.assert_array_equal(interface.get_original_timestamps(), event_times)
    np.testing.assert_array_equal(interface.get_timestamps(), event_times)


def test_default_event_times():
    interface = MockBehaviorEventInterface()

    np.testing.assert_array_equal(interface.get_original_timestamps(), [1.2, 2.3, 3.4])

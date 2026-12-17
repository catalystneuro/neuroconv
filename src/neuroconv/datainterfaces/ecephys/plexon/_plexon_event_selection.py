"""Native event names and captured-word selection shared by the Plexon readers."""

from collections import Counter
from collections.abc import Callable, Iterable
from functools import cache
from typing import Annotated, TypeVar

from pydantic import ConfigDict, Field, StrictInt, StrictStr
from typing_extensions import NotRequired, TypedDict

from ...events.baseeventsinterface import _EventsData
from ....tools.events import _separate_events

_STROBED_WORD = "strobed_word"
_SECOND_CARD_UNSUPPORTED_REASON = (
    "The strobed words of a second digital input card are unsupported because no recording with them was "
    "available when this was written. If you have such a file, please open an issue at "
    "https://github.com/catalystneuro/neuroconv/issues and support can be added."
)


class _EventSelection(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")

    strobed_word: Annotated[list[StrictInt | None], Field(min_length=1)]


class _ExtractionEntry(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")

    event_source: StrictStr
    event_selection: NotRequired[_EventSelection]


_Channel = TypeVar("_Channel", int, tuple)


def _get_native_source_names(
    names_by_channel: dict[_Channel, str], fallback_by_channel: dict[_Channel, str]
) -> dict[str, _Channel]:
    counts = Counter(names_by_channel.values())
    reserved = {name for name, count in counts.items() if name.strip() and count == 1}
    sources = {}
    for channel, name in names_by_channel.items():
        if name in reserved:
            sources[name] = channel
            continue
        fallback = fallback_by_channel[channel]
        source = f"{name}_{fallback}" if name.strip() else fallback
        while source in reserved or source in sources:
            source = f"{source}_{fallback}"
        sources[source] = channel
    return sources


def _select_plexon_events(
    populated_sources: Iterable[str],
    resolved_configuration: dict[str, _ExtractionEntry] | None,
    read_source: Callable[[str], _EventsData],
) -> dict[str, _EventsData]:
    if resolved_configuration is None:
        return {source: read_source(source) for source in populated_sources}

    read_source = cache(read_source)
    events_by_entry = {
        entry_name: read_source(entry["event_source"]) for entry_name, entry in resolved_configuration.items()
    }
    return _separate_events(resolved_configuration, events_by_entry)

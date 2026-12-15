"""Generate the diagrams for the "configure event extraction" how-to.

Run from the repository root::

    uv run --with matplotlib --with numpy python docs/_static/images/generate_events_figures.py

Produces twelve figures:

- ``events_storage_form_analog_signals.png``, ``events_storage_form_sampled_lines.png``,
  ``events_storage_form_change_triggered_events.png`` and ``events_storage_form_logged_events.png`` - one
  picture per storage form: what the file holds, with the terms of the page pointing at what they name.
- ``events_pipeline_model.png``          - the spine figure: the two stages, what the data is at each seam,
  and which settings each stage takes.
- ``events_two_stages.png``              - the same pipeline walked concretely on one analog trace. Kept as
  the alternative to the abstract spine figure; not currently used by the page.
- ``events_conditioning_binarize.png``   - the ``binarize`` cut: a magnitude cut at a level.
- ``events_conditioning_bits.png``       - ``detection.lines``: one line picked out of a digital word.
- ``events_five_readings.png``           - the five forms of ``on_change``: three with an onset only, two with an end.
- ``events_several_levels.png``          - one signal read at three cut points, giving three nested durative events.
- ``events_high_period_limit.png``       - where a duration reading breaks down: the grid, not the pulse.
- ``events_event_time_convention.png`` - which time an event gets: one edge with the legend, then each form of
  ``on_change`` under the three values of ``timestamp_estimate``.

One figure per conditioning cut, deliberately: a cut added later is a new builder and a new figure beside
its own paragraph, rather than a redraw of a comparison that has to grow a panel.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

BLACK = "black"
RED = "firebrick"
REF = "#2f6f9f"  # a distinct colour for the derived / secondary stream
GUIDE = "0.86"  # faint vertical guides marking the sampling instants
NOTE = "0.35"  # captions and asides
TICK_H = 0.16
OUTDIR = Path(__file__).parent


def clean(ax, *, xlim, ylim, title, title_loc="left"):
    """Apply the shared panel styling: a title (left-aligned by default), fixed limits, and no axes."""
    ax.set_title(title, fontsize=12, loc=title_loc, pad=6)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")


def timeline(ax, *, y, ticks, label, color=BLACK, label_x=None, tick_h=TICK_H, pad=0.4, fontsize=11):
    """Draw one stream: a baseline with vertical sample ticks and a right-aligned left label."""
    ticks = np.asarray(ticks, dtype=float)
    ax.hlines(y, ticks[0], ticks[-1] + pad, color=color, lw=2.6)
    ax.vlines(ticks, y, y + tick_h, color=color, lw=1.4)
    label_position = label_x if label_x is not None else ticks[0] - 0.3
    ax.text(label_position, y + tick_h / 2, label, ha="right", va="center", fontsize=fontsize, color=color)


def two_valued_line(ax, times, values, *, y_low, y_high, color=BLACK, lw=2.6):
    """Draw a two-valued signal as a square wave held between consecutive knots."""
    times = np.asarray(times, dtype=float)
    levels = np.where(np.asarray(values) > 0, y_high, y_low)
    ax.step(times, levels, where="post", color=color, lw=lw, solid_joinstyle="miter")


def point_events(ax, y, times, *, color=BLACK, size=10):
    """Draw a row of point events as upward triangles sitting on a baseline."""
    times = np.asarray(times, dtype=float)
    ax.plot(times, np.full(times.shape, y), linestyle="none", marker="^", markersize=size, color=color, clip_on=False)


def durative_event(ax, y, start, stop, *, color=RED, lw=2.6, cap=0.13):
    """Draw one durative event as a horizontal span with vertical end caps."""
    ax.hlines(y, start, stop, color=color, lw=lw)
    ax.vlines([start, stop], y - cap, y + cap, color=color, lw=lw)


def build_two_stages():
    """The spine figure: every event type is read in two stages, and the data type changes between them.

    One analog trace, cut at a level, becomes a two-valued line of the same length on the same timeline
    (conditioning, signal to signal), and that line's low-to-high transitions become event times
    (detection, signal to events). The three panels share one time axis so a sample in the top panel sits
    directly above the same sample below it.
    """
    samples = np.arange(6.0)
    values = np.array([480, 510, 700, 690, 505, 660], dtype=float)
    cut = 550.0
    line = (values > cut).astype(int)  # 0 0 1 1 0 1
    rising = samples[1:][(line[1:] == 1) & (line[:-1] == 0)]  # samples 2 and 5

    x_lim = (-2.7, 9.6)
    x_end = samples[-1] + 0.7
    right_column = 5.95

    fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), gridspec_kw={"height_ratios": [1.55, 1.05, 0.62]})

    # -- top: the file's signal, any values, any dtype ---------------------------------------------
    ax = axes[0]
    ax.vlines(samples, 170, 790, color=GUIDE, lw=0.9, zorder=0)
    timeline(ax, y=340, ticks=samples, label="XA3\n(analog input)", label_x=-0.45, tick_h=24, pad=0.7)
    ax.plot(samples, values, marker="o", markersize=6, color=BLACK, lw=1.7)
    for x, value in zip(samples, values):  # labels sit clear of the cut line, so they never sit on it
        above = value > cut
        ax.text(
            x, value + (34 if above else -34), f"{value:.0f}",
            ha="center", va="bottom" if above else "top", fontsize=10, color=BLACK,
        )
    ax.hlines(cut, -0.35, x_end, color=RED, lw=1.6, linestyles=(0, (6, 4)))
    ax.text(right_column, cut, '  {"binarize": 550.0}', ha="left", va="center", fontsize=11, color=RED)
    ax.annotate("", xy=(2.5, 155), xytext=(2.5, 295), arrowprops=dict(arrowstyle="-|>", color=NOTE, lw=1.6))
    ax.text(2.72, 225, "conditioning: signal to signal", ha="left", va="center", fontsize=11, color=NOTE)
    clean(ax, xlim=x_lim, ylim=(110, 830), title="the file's signal: any values, any dtype")

    # -- middle: the line, two values, same length, same timeline ----------------------------------
    ax = axes[1]
    ax.vlines(samples, -0.95, 1.45, color=GUIDE, lw=0.9, zorder=0)
    two_valued_line(ax, np.append(samples, x_end), np.append(line, line[-1]), y_low=0.0, y_high=1.0)
    ax.plot(samples, line, linestyle="none", marker="o", markersize=6, color=BLACK)
    for x, level in zip(samples, line):
        ax.text(x, -0.26, str(level), ha="center", va="top", fontsize=11, color=BLACK)
    ax.text(-0.45, 0.5, "line", ha="right", va="center", fontsize=11, color=BLACK)
    ax.text(right_column, 0.5, "  two values, same length,\n  same timeline", ha="left", va="center", fontsize=10.5, color=NOTE)
    ax.annotate("", xy=(2.5, -1.02), xytext=(2.5, -0.62), arrowprops=dict(arrowstyle="-|>", color=NOTE, lw=1.6))
    ax.text(2.72, -0.82, "detection: signal to events", ha="left", va="center", fontsize=11, color=NOTE)
    clean(ax, xlim=x_lim, ylim=(-1.35, 1.5), title='a line: the same trace after {"binarize": 550.0}')

    # -- bottom: the events ------------------------------------------------------------------------
    ax = axes[2]
    ax.vlines(rising, -0.05, 0.55, color=GUIDE, lw=0.9, zorder=0)
    ax.hlines(0.0, -0.35, x_end, color=BLACK, lw=2.6)
    point_events(ax, 0.11, rising)
    ax.text(-0.45, 0.11, '"detection": "rising"', ha="right", va="center", fontsize=11, color=BLACK)
    ax.text(right_column, 0.11, "  two rising edges: one time each", ha="left", va="center", fontsize=10.5, color=NOTE)
    clean(ax, xlim=x_lim, ylim=(-0.4, 0.66), title="events: a time at each low-to-high transition")

    fig.tight_layout(h_pad=1.4)
    fig.savefig(OUTDIR / "events_two_stages.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# -- the storage forms: one picture per form ---------------------------------------------------------------

_FORM_WIDTH = 16.0  # the width of the box of a picture, in the units the pictures are drawn in
_FORM_X_LIM = (-3.2, _FORM_WIDTH + 3.0)  # the same for every picture, so the boxes line up when concatenated
_FORM_LEFT, _FORM_RIGHT = -0.5, _FORM_WIDTH + 0.8  # where the terms in the two margins are written
_FORM_NAME_X, _FORM_CHILD_X, _FORM_TREE_X = 1.0, 1.75, 1.2
_FORM_RULE = "0.7"
_FORM_FIGURE_WIDTH = 11.0

# The lines of the digital port at eight samples: line 1 goes up and down, line 2 goes up and stays, and
# line 0 goes up and down while line 2 is up, so two samples read 101. The sampled lines and the
# change-triggered events are drawn from these same lines, so the two pictures can be compared.
_PORT_SAMPLE_X = 5.5 + 1.25 * np.arange(8)
_PORT_SAMPLE_PERIOD = 0.1
_PORT_LEVELS = {2: [0, 0, 0, 0, 1, 1, 1, 1], 1: [0, 1, 1, 0, 0, 0, 0, 0], 0: [0, 0, 0, 0, 0, 1, 1, 0]}


class _StorageFormPicture:
    """One picture of the glossary figure: the name of a storage form, a box, and a caption under it.

    The top of the box is at y = 0 and the box is ``height`` tall. Every picture has the same width and
    the same x limits and is saved without cropping, so the pictures line up when they are concatenated.
    The terms of the glossary are the blue labels, each one pointing at the thing it names.
    """

    def __init__(self, name, caption, height, name_family=None):
        self.y_lim = (-height - 1.0, 0.9)
        figure_height = (self.y_lim[1] - self.y_lim[0]) * _FORM_FIGURE_WIDTH / (_FORM_X_LIM[1] - _FORM_X_LIM[0])
        self.fig, self.ax = plt.subplots(figsize=(_FORM_FIGURE_WIDTH, figure_height))
        self.fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        self.ax.text(0, 0.42, name, ha="left", va="center", fontsize=12.5, fontweight="bold", color=BLACK, family=name_family)
        self.ax.text(0, -height - 0.33, caption, ha="left", va="center", fontsize=9.5, color=NOTE)
        self.ax.add_patch(
            mpatches.FancyBboxPatch(
                (0, -height), _FORM_WIDTH, height,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                facecolor="none", edgecolor=BLACK, lw=1.8,
            )
        )

    def term(self, label, xy_text, xy_target, ha):
        """Draw one glossary term with a thin pointer to the thing it names."""
        self.ax.annotate(
            label, xy=xy_target, xytext=xy_text, ha=ha, va="center",
            fontsize=10.5, fontweight="bold", color=REF,
            arrowprops=dict(arrowstyle="-", color=REF, lw=1.1, shrinkA=2, shrinkB=2),
        )

    def frame(self, x_left, x_right, y_bottom, y_top):
        """Frame one event of the picture, the thing the term points at."""
        self.ax.add_patch(
            mpatches.FancyBboxPatch(
                (x_left, y_bottom), x_right - x_left, y_top - y_bottom,
                boxstyle="round,pad=0.02,rounding_size=0.1",
                facecolor="none", edgecolor=REF, lw=1.3, linestyle=(0, (4, 3)),
            )
        )

    def event_source(self, text, y):
        """Name the event source of the picture and point the term at it."""
        self.ax.text(_FORM_NAME_X, y, text, ha="left", va="center", fontsize=10, fontweight="bold", color=BLACK)
        self.term("event source", (_FORM_LEFT, y), (_FORM_NAME_X - 0.1, y), "right")

    def row_label(self, y, text, monospace=False):
        """Label one row under the event source, indented under its name."""
        family = "monospace" if monospace else None
        self.ax.text(_FORM_CHILD_X, y, text, ha="left", va="center", fontsize=9.5, color=BLACK, family=family)

    def lines_of_port(self, y_name, line_y):
        """Name the three lines of a digital port, joined to the name of the port by a thin tree."""
        self.ax.vlines(_FORM_TREE_X, min(line_y.values()), y_name - 0.22, color=_FORM_RULE, lw=1.0)
        for line_index, y in line_y.items():
            self.ax.hlines(y, _FORM_TREE_X, _FORM_CHILD_X - 0.12, color=_FORM_RULE, lw=1.0)
            self.row_label(y, f"line {line_index}")

    def save(self, file_name):
        clean(self.ax, xlim=_FORM_X_LIM, ylim=self.y_lim, title="")
        self.fig.savefig(OUTDIR / file_name, dpi=200)
        plt.close(self.fig)


def build_storage_form_analog_signals():
    """Analog signals: an analog channel drawn as a trace with a dot at every sample, shaded where a lever was pressed."""
    picture = _StorageFormPicture(
        "Analog signals",
        "The file holds a voltage at every sample. The presses are in the signal, but nothing in the file marks them.",
        height=2.65,
    )
    ax = picture.ax
    times = np.arange(15) / 14
    trace_x = 5.5 + 8.75 * times
    presses = [(0.16, 0.38), (0.62, 0.86)]  # when the lever was pressed
    trace = 0.08 + 0.03 * np.sin(2 * np.pi * times / 0.31)
    for start, stop in presses:
        trace += 0.8 * (1 / (1 + np.exp(-(times - start) / 0.025)) - 1 / (1 + np.exp(-(times - stop) / 0.025)))
    trace_y = -2.3 + 1.5 * trace
    for start, stop in presses:
        x_start, x_stop = 5.5 + 8.75 * start, 5.5 + 8.75 * stop
        ax.add_patch(mpatches.Rectangle((x_start, -2.45), x_stop - x_start, 1.85, facecolor="#e3ecf4", edgecolor="none", zorder=0))
        ax.text((x_start + x_stop) / 2, -0.35, "lever pressed", ha="center", va="center", fontsize=8.5, color=NOTE)
    ax.vlines(trace_x, -2.45, -0.6, color=GUIDE, lw=0.8, zorder=1)
    ax.plot(trace_x, trace_y, color=BLACK, lw=1.3)
    ax.plot(trace_x, trace_y, linestyle="none", marker="o", markersize=4.5, color=BLACK)
    picture.event_source("analog channel", -1.5)
    picture.save("events_storage_form_analog_signals.png")


def build_storage_form_sampled_lines():
    """Sampled lines: the lines of a digital port, and the word the file holds at every sample."""
    picture = _StorageFormPicture(
        "Sampled lines",
        "The file holds one number at every sample, the lines of the port read together. No events yet.",
        height=3.85,
    )
    ax = picture.ax
    port_top = -0.3
    line_y = {2: port_top - 0.8, 1: port_top - 1.4, 0: port_top - 2.0}
    binary_y, number_y = port_top - 2.7, port_top - 3.15
    line_span = 0.3
    words = [_PORT_LEVELS[0][sample] + 2 * _PORT_LEVELS[1][sample] + 4 * _PORT_LEVELS[2][sample] for sample in range(8)]
    shaded = 6  # a sample where lines 2 and 0 are high: 101 in binary, 5 as a number
    ax.add_patch(
        mpatches.Rectangle(
            (_PORT_SAMPLE_X[shaded] - 0.38, number_y - 0.24), 0.76, line_y[2] + 0.3 - (number_y - 0.24),
            facecolor="#f3e2c3", edgecolor="none", zorder=0,
        )
    )
    for line_index, y in line_y.items():
        level_y = y - line_span / 2 + line_span * np.array(_PORT_LEVELS[line_index])
        ax.step(np.append(_PORT_SAMPLE_X, 14.9), np.append(level_y, level_y[-1]), where="post", color=BLACK, lw=1.3)
        ax.plot(_PORT_SAMPLE_X, level_y, linestyle="none", marker="o", markersize=3.5, color=BLACK)
    picture.lines_of_port(port_top - 0.15, line_y)
    ax.hlines(port_top - 2.38, _FORM_CHILD_X, 15.0, color=_FORM_RULE, lw=0.9)
    picture.row_label(binary_y, "in binary")
    picture.row_label(number_y, "as a number")
    for x, word in zip(_PORT_SAMPLE_X, words):
        ax.text(x, binary_y, f"{word:03b}", ha="center", va="center", fontsize=9.5, family="monospace", color=BLACK)
        ax.text(x, number_y, str(word), ha="center", va="center", fontsize=10, color=BLACK)
    ax.plot([15.25, 15.37, 15.37, 15.25], [binary_y + 0.15, binary_y + 0.15, number_y - 0.15, number_y - 0.15], color=REF, lw=1.1)
    picture.event_source("digital port", port_top - 0.15)
    picture.term("word", (_FORM_RIGHT, (binary_y + number_y) / 2), (15.37, (binary_y + number_y) / 2), "left")
    picture.term("line", (_FORM_RIGHT, line_y[1]), (14.95, line_y[1] - line_span / 2), "left")
    picture.save("events_storage_form_sampled_lines.png")


def build_storage_form_change_triggered_events():
    """Change-triggered events: an event at each change of the lines of the sampled port, and nothing in between.

    The signal of each line is drawn as a fine gray line, since the file does not hold it, and each event
    as a small black triangle on the change it reports, pointing up for rising and down for falling.
    """
    picture = _StorageFormPicture(
        "Change-triggered events",
        "The same port, but the hardware does not store the signal. The file holds an event at each change and nothing else.",
        height=4.7,
    )
    ax = picture.ax
    port_top = -0.3
    line_y = {2: port_top - 1.1, 1: port_top - 1.65, 0: port_top - 2.2}
    field_y = {"timestamp": port_top - 3.05, "line_index": port_top - 3.55, "line_change": port_top - 4.05}
    line_span = 0.36
    signal_color = "0.6"
    changes = []  # (sample, line_index, line_change), in the order of the file
    for line_index, y in line_y.items():
        levels = _PORT_LEVELS[line_index]
        knot_x, knot_levels = [5.0], [0]
        for sample in range(1, 8):
            if levels[sample] != levels[sample - 1]:
                knot_x.append(_PORT_SAMPLE_X[sample])
                knot_levels.append(levels[sample])
                changes.append((sample, line_index, "rising" if levels[sample] else "falling"))
        knot_x.append(14.9)
        knot_levels.append(knot_levels[-1])
        two_valued_line(ax, knot_x, knot_levels, y_low=y - line_span / 2, y_high=y + line_span / 2, color=signal_color, lw=0.8)
    changes.sort()
    picture.lines_of_port(port_top - 0.15, line_y)
    ax.hlines(port_top - 2.65, _FORM_CHILD_X, 15.0, color=_FORM_RULE, lw=0.9)
    for field in field_y:
        picture.row_label(field_y[field], field, monospace=True)

    def triangle(x, y, line_change):
        """Draw one event: a small triangle on the change it reports, pointing the way the line went."""
        ax.plot([x], [y], linestyle="none", marker="^" if line_change == "rising" else "v", markersize=5.5, color=BLACK)

    for sample, line_index, line_change in changes:
        x, y = _PORT_SAMPLE_X[sample], line_y[line_index]
        ax.vlines(x, field_y["timestamp"] + 0.25, y - line_span / 2 - 0.04, color=BLACK, lw=0.9, linestyles=(0, (1, 2)))
        triangle(x, y, line_change)
        values = {"timestamp": f"{sample * _PORT_SAMPLE_PERIOD:.2f}", "line_index": str(line_index), "line_change": line_change}
        for field, value in values.items():
            ax.text(x, field_y[field], value, ha="center", va="center", fontsize=10, color=BLACK)

    # The key: what the black triangles and the fine gray line are.
    key_y = port_top - 0.15
    ax.plot([9.75, 9.95, 9.95, 10.15], [key_y - 0.18, key_y - 0.18, key_y + 0.18, key_y + 0.18], color=signal_color, lw=0.8)
    triangle(9.95, key_y, "rising")
    ax.text(10.3, key_y, "a change the hardware captured", ha="left", va="center", fontsize=8.5, color=NOTE)
    ax.hlines(key_y - 0.45, 9.75, 10.15, color=signal_color, lw=0.8)
    ax.text(10.3, key_y - 0.45, "the signal, not in the file", ha="left", va="center", fontsize=8.5, color=NOTE)

    framed_sample, framed_line, _ = changes[1]
    frame_x, frame_top = _PORT_SAMPLE_X[framed_sample], line_y[framed_line] + line_span / 2 + 0.1
    picture.frame(frame_x - 0.55, frame_x + 0.55, field_y["line_change"] - 0.22, frame_top)
    picture.term("event", (frame_x, 0.42), (frame_x, frame_top), "center")
    picture.event_source("digital port", port_top - 0.15)
    picture.term("payload field", (_FORM_LEFT, field_y["line_change"]), (_FORM_CHILD_X - 0.1, field_y["line_change"]), "right")
    picture.save("events_storage_form_change_triggered_events.png")


def build_storage_form_logged_events():
    """Logged events: the table a task program wrote, with three payload fields."""
    picture = _StorageFormPicture(
        "Logged events",
        "The task program wrote each event itself, with its time and the values that go with it.",
        height=3.0,
    )
    ax = picture.ax
    headers = ["timestamp", "outcome", "amplitude", "side"]
    rows = [["0.1", "0", "0.0", "left"], ["0.2", "1", "1.0", "left"], ["0.3", "0", "2.0", "right"], ["0.4", "1", "3.0", "right"]]
    columns = [6.3, 8.3, 10.4, 12.5]
    table_left, table_right = 5.0, 13.7
    header_y = -0.5
    row_y = [header_y - 0.55 - index * 0.45 for index in range(len(rows))]
    ax.add_patch(
        mpatches.Rectangle(
            (table_left, row_y[-1] - 0.3), table_right - table_left, header_y + 0.3 - (row_y[-1] - 0.3),
            facecolor="0.965", edgecolor=_FORM_RULE, lw=0.9,
        )
    )
    ax.hlines(header_y - 0.27, table_left, table_right, color=_FORM_RULE, lw=0.9)
    for x, header in zip(columns, headers):
        ax.text(x, header_y, header, ha="center", va="center", fontsize=9.5, family="monospace", color=BLACK)
    for y, row in zip(row_y, rows):
        for x, value in zip(columns, row):
            ax.text(x, y, value, ha="center", va="center", fontsize=10, color=BLACK)
    picture.event_source("task program", header_y)
    picture.frame(table_left + 0.1, table_right - 0.1, row_y[1] - 0.19, row_y[1] + 0.19)
    picture.term("event", (_FORM_LEFT, row_y[1]), (table_left + 0.07, row_y[1]), "right")
    picture.term("payload field", (_FORM_RIGHT, header_y), (columns[3] + 0.4, header_y), "left")
    picture.save("events_storage_form_logged_events.png")


# -- the code methods: one picture per method, on the digital port of the synthetic recording of the how-to --

# The lines of ``digital_port`` as ``MockEventsInterface`` builds them, one sample every 0.1 s. Lines 0 and
# 1 hold the code and line 2 is the strobe of ``on_strobe``. The events of each picture are the output of its method on
# this port.
_CODE_LEVELS = {
    0: [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0],
    1: [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    2: [0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0],
}
_CODE_SAMPLE_PERIOD = 0.1
_CODE_SAMPLE_X = 5.9 + 0.8 * np.arange(12)
_CODE_SHADE = "#f3e2c3"
_CODE_SHADE_SECOND = "#d3e3f0"  # the tint of a second pattern
_CODE_LEFT_OUT = "0.6"  # a line of the port that the entry does not list in "lines"


def _build_code_method(method, caption, file_name, *, events, shaded=(), value_notes=(), line_2_is_strobe=False):
    """Draw one code method: the lines of the port, the code of lines 0 and 1 at every sample, and its events.

    ``events`` holds one ``(onset, end, code)`` per event, in seconds, with ``end`` set to ``None`` for an
    event with no duration. The code of an event is written at its onset. ``shaded`` holds one
    ``(samples, note, tint)`` per group of samples the method acts on, where ``note`` is written over the
    group, or is ``None``. ``value_notes`` holds ``(time, text)`` notes written in the row of the codes of
    the events. Line 2 is not in ``lines``, so it is drawn in gray, unless it is the strobe.
    """
    port_top = -0.3
    has_notes = any(note is not None for _, note, _ in shaded)
    line_y = {2: -1.1, 1: -2.0, 0: -2.6} if has_notes else {2: -1.1, 1: -1.7, 0: -2.3}
    lowest_line = line_y[0]
    code_y = lowest_line - 0.75
    value_y, events_y = code_y - 0.85, code_y - 1.35
    time_y = events_y - 0.6
    line_span = 0.3
    picture = _StorageFormPicture(method, caption, height=-(time_y - 0.35), name_family="monospace")
    ax = picture.ax

    def x_of(time):
        return _CODE_SAMPLE_X[0] + (_CODE_SAMPLE_X[1] - _CODE_SAMPLE_X[0]) * time / _CODE_SAMPLE_PERIOD

    # The shading covers line 2 only when the method reads it.
    shade_top = (line_y[2] if line_2_is_strobe else line_y[1]) + 0.32
    for samples, note, tint in shaded:
        for sample in samples:
            ax.add_patch(
                mpatches.Rectangle(
                    (_CODE_SAMPLE_X[sample] - 0.4, code_y - 0.25), 0.8, shade_top - (code_y - 0.25),
                    facecolor=tint, edgecolor="none", zorder=0,
                )
            )
        if note is not None:
            x_centre = np.mean([_CODE_SAMPLE_X[sample] for sample in samples])
            ax.text(x_centre, shade_top + 0.18, note, ha="center", va="center", fontsize=8.5, color=NOTE, family="monospace")
    ax.vlines(_CODE_SAMPLE_X, events_y - 0.12, code_y - 0.28, color=GUIDE, lw=0.8, zorder=1)

    # The three lines of the port, as a tree under its name.
    ax.vlines(_FORM_TREE_X, lowest_line, port_top - 0.37, color=_FORM_RULE, lw=1.0)
    for line_index, y in line_y.items():
        left_out = line_index == 2 and not line_2_is_strobe
        color = _CODE_LEFT_OUT if left_out else BLACK
        label = f"line {line_index}"
        if line_index == 2:
            label = "line 2, the strobe" if line_2_is_strobe else "line 2, not in lines"
        ax.hlines(y, _FORM_TREE_X, _FORM_CHILD_X - 0.12, color=_FORM_RULE, lw=1.0)
        ax.text(_FORM_CHILD_X, y, label, ha="left", va="center", fontsize=9.5, color=NOTE if left_out else BLACK)
        level_y = y - line_span / 2 + line_span * np.array(_CODE_LEVELS[line_index])
        ax.step(np.append(_CODE_SAMPLE_X, 15.2), np.append(level_y, level_y[-1]), where="post", color=color, lw=1.3)
        ax.plot(_CODE_SAMPLE_X, level_y, linestyle="none", marker="o", markersize=3.5, color=color)
    picture.event_source("digital port", port_top - 0.15)

    # A bracket on the lines that the entry lists in "lines".
    bracket_top, bracket_bottom = line_y[1] + 0.24, line_y[0] - 0.24
    ax.plot([5.2, 5.05, 5.05, 5.2], [bracket_top, bracket_top, bracket_bottom, bracket_bottom], color=BLACK, lw=1.0)
    ax.text(
        4.9, (bracket_top + bracket_bottom) / 2, '"lines": [0, 1]',
        ha="right", va="center", fontsize=8.5, color=BLACK, family="monospace",
    )

    # The code that lines 0 and 1 form at every sample.
    ax.hlines(lowest_line - 0.38, _FORM_CHILD_X, 15.3, color=_FORM_RULE, lw=0.9)
    picture.row_label(code_y, "code of lines 0 and 1")
    codes = np.array(_CODE_LEVELS[0]) + 2 * np.array(_CODE_LEVELS[1])
    for x, code in zip(_CODE_SAMPLE_X, codes):
        ax.text(x, code_y, str(code), ha="center", va="center", fontsize=10, color=BLACK)
    picture.term("code", (_FORM_RIGHT, code_y), (15.35, code_y), "left")

    # The events of the method, each with its code.
    ax.hlines(code_y - 0.38, _FORM_CHILD_X, 15.3, color=BLACK, lw=1.1)
    picture.row_label(value_y, "lines_code", monospace=True)
    picture.row_label(events_y, "events")
    ax.hlines(events_y - 0.12, _CODE_SAMPLE_X[0] - 0.3, 15.2, color=BLACK, lw=1.0)
    for onset, end, code in events:
        if end is None:
            ax.plot([x_of(onset)], [events_y - 0.02], linestyle="none", marker="^", markersize=7, color=BLACK)
            ax.text(x_of(onset), value_y, str(code), ha="center", va="center", fontsize=10, color=BLACK)
        else:
            durative_event(ax, events_y + 0.04, x_of(onset), x_of(end), color=BLACK, lw=2.2, cap=0.12)
            ax.text(x_of(onset), value_y, str(code), ha="center", va="center", fontsize=10, color=BLACK)
    for time, note in value_notes:
        ax.text(x_of(time), value_y, note, ha="left", va="center", fontsize=8.5, color=NOTE)

    ax.text(_FORM_CHILD_X, time_y, "time (s)", ha="left", va="center", fontsize=8.5, color=NOTE)
    for sample, x in enumerate(_CODE_SAMPLE_X):
        ax.text(x, time_y, f"{sample * _CODE_SAMPLE_PERIOD:.1f}", ha="center", va="center", fontsize=8.5, color=NOTE)
    picture.save(file_name)


def build_code_method_on_code_change():
    """``on_code_change``: an event at each sample where the code differs from the one before."""
    _build_code_method(
        "on_code_change",
        "An event each time the code of the lines changes, with the new code. Line 2 rises at 0.4 s and no event is written.",
        "events_code_method_on_code_change.png",
        events=[(0.1, None, 1), (0.3, None, 2), (0.5, None, 3), (0.7, None, 2), (0.8, None, 0), (0.9, None, 1), (1.1, None, 0)],
    )


def build_code_method_on_strobe():
    """``on_strobe``: an event at each rise of the strobe, with the code the lines hold at that sample."""
    _build_code_method(
        "on_strobe",
        "An event at each rise of the strobe, with the code the lines hold then. Two strobes can read the same code.",
        "events_code_method_on_strobe.png",
        events=[(0.2, None, 1), (0.4, None, 2), (0.7, None, 2), (1.0, None, 1)],
        shaded=[([2], None, _CODE_SHADE), ([4], None, _CODE_SHADE), ([7], None, _CODE_SHADE), ([10], None, _CODE_SHADE)],
        line_2_is_strobe=True,
    )


def build_code_method_on_pattern():
    """``on_pattern`` with the patterns ``[0]`` and ``[1]``: three events, the first with a move between them."""
    _build_code_method(
        "on_pattern",
        "An event from when the lines enter one of the patterns [0] and [1] until they are in neither. Each event keeps the code of its onset.",
        "events_code_method_on_pattern.png",
        events=[(0.1, 0.5, 1), (0.7, 0.8, 2), (0.9, 1.1, 1)],
        shaded=[
            ([1, 2], "[0]", _CODE_SHADE),
            ([3, 4], "[1]", _CODE_SHADE_SECOND),
            ([7], "[1]", _CODE_SHADE_SECOND),
            ([9, 10], "[0]", _CODE_SHADE),
        ],
        value_notes=[(0.32, "to [1], same event")],
    )


# -- selection: the first example of the selection section of the how-to ----------------------------------


def _draw_selection_table(ax, left, right, header_y, columns, rows, empty_note=None):
    """Draw one table with the columns ``timestamp`` and ``outcome``, or ``empty_note`` when it has no rows."""
    row_step = 0.42
    row_y = [header_y - 0.5 - index * row_step for index in range(max(len(rows), 1))]
    bottom = row_y[-1] - 0.27
    ax.add_patch(
        mpatches.Rectangle((left, bottom), right - left, header_y + 0.27 - bottom, facecolor="0.965", edgecolor=_FORM_RULE, lw=0.9)
    )
    ax.hlines(header_y - 0.25, left, right, color=_FORM_RULE, lw=0.9)
    for x, header in zip(columns, ["timestamp", "outcome"]):
        ax.text(x, header_y, header, ha="center", va="center", fontsize=9.5, family="monospace", color=BLACK)
    for y, row in zip(row_y, rows):
        for x, value in zip(columns, row):
            ax.text(x, y, value, ha="center", va="center", fontsize=10, color=BLACK)
    if empty_note is not None:
        ax.text((left + right) / 2, row_y[0], empty_note, ha="center", va="center", fontsize=9, color=NOTE, style="italic")


def build_event_selection():
    """``event_selection``: the table of a source of logged events, and the table of each entry that reads it.

    The events are the ones ``MockEventsInterface(event_payload="single value")`` holds on its ``events``
    source, and the entries are the ones of the first example of the selection section.
    """
    event_times, outcomes = [0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1]
    entries = [("go_trial", 0), ("no_go_trial", 1), ("aborted_trial", 7)]  # (event type id, outcome kept)
    picture = _StorageFormPicture(
        "event_selection",
        "Each entry is one event type with its own table. A value with no events in the recording gives an empty table.",
        height=6.15,
        name_family="monospace",
    )
    ax = picture.ax
    all_rows = [[f"{time:.1f}", str(outcome)] for time, outcome in zip(event_times, outcomes)]

    source_y, source_left, source_right = -2.0, 1.3, 5.7
    ax.text(_FORM_NAME_X, source_y, "events", ha="left", va="center", fontsize=10, fontweight="bold", color=BLACK, family="monospace")
    picture.term("event source", (_FORM_LEFT, source_y), (_FORM_NAME_X - 0.1, source_y), "right")
    _draw_selection_table(ax, source_left, source_right, -2.6, [2.5, 4.6], all_rows)
    picture.term("payload field", (4.6, -1.1), (4.6, -2.36), "center")

    # One table per entry, joined to the table of the source by an arrow that carries its selection.
    table_left, table_right = 10.2, 14.6
    trunk_x, arrow_y, title_y = 7.0, [-1.45, -3.5, -5.4], [-0.45, -2.55, -4.65]
    ax.plot([source_right + 0.15, trunk_x], [-3.5, -3.5], color=BLACK, lw=1.2)
    ax.plot([trunk_x, trunk_x], [arrow_y[-1], arrow_y[0]], color=BLACK, lw=1.2)
    for (event_type_id, kept_outcome), y_title, y_arrow in zip(entries, title_y, arrow_y):
        rows = [row for row, outcome in zip(all_rows, outcomes) if outcome == kept_outcome]
        ax.text(table_left, y_title, event_type_id, ha="left", va="center", fontsize=10, fontweight="bold", color=BLACK, family="monospace")
        _draw_selection_table(ax, table_left, table_right, y_title - 0.5, [11.4, 13.5], rows, empty_note=None if rows else "no events")
        ax.annotate(
            "", xy=(table_left - 0.15, y_arrow), xytext=(trunk_x, y_arrow),
            arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=1.2, shrinkA=0, shrinkB=0),
        )
        ax.text(
            (trunk_x + table_left) / 2, y_arrow + 0.24, f'"outcome": [{kept_outcome}]',
            ha="center", va="center", fontsize=9, color=NOTE, family="monospace",
        )

    picture.term("event type id", (13.1, title_y[0]), (11.75, title_y[0]), "left")
    picture.term("event type", (_FORM_RIGHT, -3.5), (table_right + 0.07, -3.5), "left")
    picture.save("events_selection.png")


def build_pipeline_model():
    """The three operations and the storage forms whose entries hold them.

    The top row draws the data at each stage: an analog trace, lines, events, and the events that a
    selection keeps. The operations sit on the arrows between them. Under it there is one row per storage
    form, which starts under what its file holds and has a box at each operation its entry can hold. A
    solid box is an operation the entry needs and a dashed box an optional one. No row chains the three
    operations, because no source supports that.
    """
    trace = np.array(
        [2.1, 2.5, 3.8, 4.3, 3.6, 2.4, 2.0, 2.6, 4.1, 4.6, 4.0, 2.9, 2.2,
         2.4, 3.5, 4.2, 3.9, 3.3, 2.5, 2.0, 2.8, 3.9, 4.4, 3.1, 2.3]
    )
    samples = np.arange(float(len(trace)))
    line = (trace >= 3.2).astype(int)
    rising = samples[1:][np.diff(line) > 0]
    # A value of a payload field for each event, so that the selection has something to keep.
    event_values = [1, 2, 2, 1]
    kept_value = 1
    faded = "0.72"

    data_x = {"analog trace": 3.0, "lines": 7.0, "events": 11.0, "the events of\none event type": 15.0}
    operation_x = {"signal_conditioning": 5.0, "event_detection": 9.0, "event_selection": 13.0}
    operation_notes = {
        "signal_conditioning": "a trace becomes a line",
        "event_detection": "the changes of lines\nbecome events",
        "event_selection": "the events with the values\nlisted are kept",
    }
    # For each storage form, the stage its file holds and the operations of its entry.
    storage_forms = {
        "Analog signals": ("analog trace", [("signal_conditioning", "needed"), ("event_detection", "needed")]),
        "Sampled lines": ("lines", [("event_detection", "needed")]),
        "Change-triggered events": ("lines", [("event_detection", "optional"), ("event_selection", "optional")]),
        "Logged events": ("events", [("event_selection", "optional")]),
    }
    sketch_y, name_y, half_width = 2.35, 1.15, 0.95
    end_x = data_x["the events of\none event type"]

    fig, ax = plt.subplots(figsize=(10.6, 5.9))

    def draw_events(x_centre, kept_only):
        """Draw the four events with their values, with the ones the selection drops faded."""
        ax.hlines(sketch_y - 0.2, x_centre - half_width, x_centre + half_width, color=BLACK, lw=1.2)
        for time, value in zip(rising, event_values):
            x = x_centre - half_width + time / samples[-1] * 2 * half_width
            color = faded if (kept_only and value != kept_value) else BLACK
            ax.plot([x], [sketch_y - 0.12], linestyle="none", marker="^", markersize=6.5, color=color)
            ax.text(x, sketch_y + 0.22, str(value), ha="center", va="center", fontsize=8.5, color=color)

    # The data at each stage.
    x_centre = data_x["analog trace"]
    ax.plot(
        x_centre - half_width + samples / samples[-1] * 2 * half_width, sketch_y + (trace - trace.mean()) * 0.2,
        color=BLACK, lw=1.4,
    )
    x_centre = data_x["lines"]
    two_valued_line(
        ax, x_centre - half_width + np.append(samples, samples[-1] + 0.6) / (samples[-1] + 0.6) * 2 * half_width,
        np.append(line, line[-1]), y_low=sketch_y - 0.25, y_high=sketch_y + 0.25, lw=1.6,
    )
    draw_events(data_x["events"], kept_only=False)
    draw_events(end_x, kept_only=True)
    for name, x in data_x.items():
        is_end = x == end_x
        ax.text(
            x, sketch_y + (0.92 if is_end else 0.8), name, ha="center", va="center", fontsize=10.5 if is_end else 9.5,
            fontweight="bold" if is_end else "normal", color=REF if is_end else NOTE,
        )

    # The operations, each on the arrow between the data it reads and the data it gives.
    lowest_row = -(len(storage_forms) - 1)
    for name, x in operation_x.items():
        ax.annotate(
            "", xy=(x + 0.85, sketch_y), xytext=(x - 0.85, sketch_y),
            arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=1.4, shrinkA=0, shrinkB=0),
        )
        ax.text(x, name_y, name, ha="center", va="center", fontsize=11, family="monospace", color=BLACK)
        ax.text(x, name_y - 0.5, operation_notes[name], ha="center", va="center", fontsize=9, color=NOTE)
        ax.vlines(x, lowest_row - 0.45, 0.42, color=GUIDE, lw=1.0, zorder=0)

    # One row per storage form.
    for row, (name, (held, operations)) in enumerate(storage_forms.items()):
        y = -row
        ax.text(1.7, y, name, ha="right", va="center", fontsize=11.5, fontweight="bold", color=BLACK)
        ax.plot([data_x[held]], [y], marker="o", markersize=8, color=BLACK, zorder=2)
        ax.annotate(
            "", xy=(end_x, y), xytext=(data_x[held], y),
            arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=1.8, shrinkA=0, shrinkB=0), zorder=1,
        )
        for operation, need in operations:
            x = operation_x[operation]
            ax.add_patch(
                mpatches.FancyBboxPatch(
                    (x - 0.62, y - 0.24), 1.24, 0.48, boxstyle="round,pad=0.06,rounding_size=0.12",
                    facecolor="white", edgecolor=BLACK, lw=1.6, zorder=3,
                    linestyle="solid" if need == "needed" else (0, (4, 2.5)),
                )
            )
            ax.text(x, y, need, ha="center", va="center", fontsize=9.5, color=BLACK, zorder=4)
    ax.text(
        2.0, lowest_row - 0.85, "A dashed box is optional, and only on the event sources that offer it.",
        ha="left", va="center", fontsize=9, color=NOTE,
    )

    clean(ax, xlim=(-2.9, 16.4), ylim=(lowest_row - 1.15, sketch_y + 1.35), title="", title_loc="left")

    fig.tight_layout()
    fig.savefig(OUTDIR / "events_pipeline_model.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# Shared by the conditioning figures, one per cut. They are drawn to a common coordinate system and a
# common output row so the two read as the same operation applied to different signals, even though each
# is now its own figure sitting beside its own paragraph. A third cut gets its own builder and reuses
# these, which is why they are module level rather than closed over.
_CUT_SAMPLES = np.arange(6.0)
_CUT_X_LIM = (-2.2, 6.6)
_CUT_Y_LIM = (-1.45, 4.75)
_CUT_X_END = _CUT_SAMPLES[-1] + 0.7
_CUT_Y_LOW, _CUT_Y_HIGH = 0.0, 0.62


def _draw_cut_output(ax, levels):
    """Draw the two-valued line a cut lands on, placed identically in every conditioning figure."""
    levels = np.asarray(levels)
    two_valued_line(
        ax,
        np.append(_CUT_SAMPLES, _CUT_X_END),
        np.append(levels, levels[-1]),
        y_low=_CUT_Y_LOW,
        y_high=_CUT_Y_HIGH,
    )
    ax.plot(
        _CUT_SAMPLES, _CUT_Y_LOW + levels * (_CUT_Y_HIGH - _CUT_Y_LOW),
        linestyle="none", marker="o", markersize=5.5, color=BLACK,
    )
    for x, level in zip(_CUT_SAMPLES, levels):
        ax.text(x, -0.28, str(level), ha="center", va="top", fontsize=11, color=BLACK)
    ax.text(-0.45, (_CUT_Y_LOW + _CUT_Y_HIGH) / 2, "line", ha="right", va="center", fontsize=11, color=BLACK)
    ax.text(2.5, -1.12, "two values, one per sample", ha="center", va="center", fontsize=10.5, color=NOTE)


def build_conditioning_binarize():
    """``binarize`` cuts a magnitude at a level, giving the line below it.

    Its own figure rather than half of a comparison, so it sits beside the paragraph that defines it and
    so a cut added later is a new figure rather than a redrawn one.
    """
    analog = np.array([480, 510, 700, 690, 505, 660], dtype=float)
    cut = 550.0

    def value_to_y(value):
        """Place an analog value in the shared coordinate system."""
        return 1.95 + (value - 450.0) / (720.0 - 450.0) * 2.05

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.vlines(_CUT_SAMPLES, -0.55, 4.35, color=GUIDE, lw=0.9, zorder=0)
    ax.text(-2.1, 4.5, "a magnitude: an analog trace", ha="left", va="center", fontsize=11, color=NOTE)
    ax.plot(_CUT_SAMPLES, value_to_y(analog), marker="o", markersize=6, color=BLACK, lw=1.7)
    for x, value in zip(_CUT_SAMPLES, analog):  # labels sit clear of the cut, so they never sit on it
        above = value > cut
        ax.text(
            x, value_to_y(value) + (0.13 if above else -0.13), f"{value:.0f}",
            ha="center", va="bottom" if above else "top", fontsize=10.5, color=BLACK,
        )
    ax.hlines(value_to_y(cut), -0.4, _CUT_X_END, color=RED, lw=1.6, linestyles=(0, (6, 4)))
    ax.text(-0.45, value_to_y(cut), "cut  ", ha="right", va="center", fontsize=11, color=RED)
    ax.annotate("", xy=(2.5, 1.02), xytext=(2.5, 1.62), arrowprops=dict(arrowstyle="-|>", color=NOTE, lw=1.6))
    ax.text(2.72, 1.32, "cut at the level you give", ha="left", va="center", fontsize=11, color=NOTE)
    _draw_cut_output(ax, (analog >= cut).astype(int))
    clean(ax, xlim=_CUT_X_LIM, ylim=_CUT_Y_LIM, title='{"binarize": {"stored_value": 550}}')

    fig.tight_layout()
    fig.savefig(OUTDIR / "events_conditioning_binarize.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# How each form of ``on_change`` is written in a configuration, keyed by the name the builders use for its row.
ON_CHANGE_LABELS = {
    "rising": '"onset": "rising"',
    "falling": '"onset": "falling"',
    "value_change": '"onset": "either"',
    "high_period": '"onset": "rising", "end": "falling"',
    "low_period": '"onset": "falling", "end": "rising"',
}


def build_conditioning_bits():
    """``detection.lines`` picks one line out of a digital word, giving the line below it.

    The bit grid is the point: the word's value per sample is not a magnitude, it is several independent
    lines carried at once, and one of them is what an entry asks for.
    """
    word = np.array([13, 15, 15, 11, 9, 1])
    selected_bit = 1

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.vlines(_CUT_SAMPLES, -0.55, 4.35, color=GUIDE, lw=0.9, zorder=0)
    ax.text(-2.1, 4.5, "a digital word: each bit is a line", ha="left", va="center", fontsize=11, color=NOTE)
    bit_y = {0: 2.02, 1: 2.44, 2: 2.86, 3: 3.28}
    cell = 0.3
    for bit, y in bit_y.items():
        selected = bit == selected_bit
        ax.text(-0.45, y, f"line {bit}", ha="right", va="center", fontsize=10.5, color=RED if selected else BLACK)
        for x, value in zip(_CUT_SAMPLES, word):
            filled = bool((value >> bit) & 1)
            ax.add_patch(
                mpatches.Rectangle(
                    (x - cell / 2, y - cell / 2), cell, cell,
                    facecolor=BLACK if filled else "white", edgecolor="0.55", lw=0.9, zorder=2,
                )
            )
    ax.text(-0.45, 3.75, "word value", ha="right", va="center", fontsize=10.5, color=BLACK)
    for x, value in zip(_CUT_SAMPLES, word):
        ax.text(x, 3.62, str(value), ha="center", va="bottom", fontsize=10.5, color=BLACK)
    ax.add_patch(
        mpatches.Rectangle(
            (_CUT_SAMPLES[0] - 0.32, bit_y[selected_bit] - 0.25), _CUT_SAMPLES[-1] - _CUT_SAMPLES[0] + 0.64, 0.5,
            facecolor="none", edgecolor=RED, lw=1.6, zorder=3,
        )
    )
    ax.annotate("", xy=(2.5, 1.02), xytext=(2.5, 1.62), arrowprops=dict(arrowstyle="-|>", color=NOTE, lw=1.6))
    ax.text(2.72, 1.32, "read one line out", ha="left", va="center", fontsize=11, color=NOTE)
    _draw_cut_output(ax, ((word >> selected_bit) & 1).astype(int))
    # The line follows the wire, never the size of the number, and the sample at 9 is where that shows:
    # 9 is larger than 1 but bit 1 is 0 in both, so the line is low across the pair. Spelled out because a
    # reader tracking the word values instead of the boxed row reads the drop as a magnitude threshold.
    ax.text(
        2.5, -1.95,
        "the line follows its bit, not the size of the word:\n"
        "9 is bigger than 1, but line 1 is low in both",
        ha="center", va="center", fontsize=10.5, color=NOTE,
    )
    clean(ax, xlim=_CUT_X_LIM, ylim=(-2.6, 4.75), title='"lines": [1]')

    fig.tight_layout()
    fig.savefig(OUTDIR / "events_conditioning_bits.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_five_readings():
    """The five forms of ``on_change`` on one line, in two families.

    A line has two values, so none of these forms needs a threshold of its own; each is a statement about
    changes. The three forms with only an onset write a timestamp per change, the two with an end write a
    timestamp and a duration per pulse, and the rows share the line's time axis so each marker sits under
    the change it came from.
    """
    edges_up = np.array([1.5, 6.5, 11.5])
    edges_down = np.array([4.0, 9.5, 13.5])
    knots_t = np.array([0.0, 1.5, 4.0, 6.5, 9.5, 11.5, 13.5, 15.0])
    knots_v = np.array([0, 1, 0, 1, 0, 1, 0, 0])
    all_edges = np.sort(np.concatenate([edges_up, edges_down]))

    y_low, y_high = 3.9, 4.6
    rows = {"rising": 2.6, "falling": 2.0, "value_change": 1.4, "high_period": 0.2, "low_period": -0.4}
    x_lim = (-13.4, 26.8)
    right_column = 15.9

    fig, ax = plt.subplots(figsize=(12.5, 5.4))

    ax.vlines(all_edges, -0.72, y_high, color=GUIDE, lw=0.9, zorder=0)
    two_valued_line(ax, knots_t, knots_v, y_low=y_low, y_high=y_high)
    ax.text(-0.5, (y_low + y_high) / 2, "line", ha="right", va="center", fontsize=11, color=BLACK)
    ax.text(right_column, (y_low + y_high) / 2, "  a line: two values", ha="left", va="center", fontsize=10.5, color=NOTE)

    def group_header(y_rule, text):
        ax.hlines(y_rule, x_lim[0] + 0.2, x_lim[1] - 0.2, color="0.82", lw=0.9)
        ax.text(x_lim[0] + 0.3, y_rule - 0.12, text, ha="left", va="top", fontsize=10.5, color=NOTE)

    group_header(3.35, "an onset only: a timestamp per change")
    group_header(0.95, "an onset and an end: a timestamp and a duration per pulse")

    def row_label(name, note):
        y = rows[name]
        ax.text(-0.5, y, ON_CHANGE_LABELS[name], ha="right", va="center", fontsize=11, color=BLACK)
        ax.text(right_column, y, "  " + note, ha="left", va="center", fontsize=10.5, color=NOTE)

    ax.hlines([rows["rising"], rows["falling"], rows["value_change"]], -0.15, 15.4, color="0.75", lw=1.2)
    point_events(ax, rows["rising"] + 0.1, edges_up)
    point_events(ax, rows["falling"] + 0.1, edges_down)
    point_events(ax, rows["value_change"] + 0.1, all_edges)
    row_label("rising", "each low-to-high change")
    row_label("falling", "each high-to-low change")
    row_label("value_change", "every change, both directions, in one table")

    for start, stop in zip(edges_up, edges_down):
        durative_event(ax, rows["high_period"], start, stop)
    for start, stop in zip(edges_down[:-1], edges_up[1:]):
        durative_event(ax, rows["low_period"], start, stop)
    row_label("high_period", "each rising change to the next falling one")
    row_label("low_period", "each falling change to the next rising one")

    clean(ax, xlim=x_lim, ylim=(-0.95, 5.05), title="The five forms of on_change on the same line")
    fig.tight_layout()
    fig.savefig(OUTDIR / "events_five_readings.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_several_levels():
    """One signal read at three cut points: three specs on the same signal, giving three nested events.

    A spec holds exactly one cut, so a trace you want read at three levels becomes three specs, each with
    its own cut and its own ``event_name``. The resulting ``high_period`` spans nest, and the band the
    signal sits in at any instant is how many cut points are currently exceeded, so nothing is lost.
    """
    knots_t = np.array([0.0, 1.0, 1.9, 3.1, 4.0, 5.2, 6.0, 7.2, 8.1, 9.3, 10.2, 12.0])
    knots_v = np.array([0.30, 0.30, 1.45, 1.45, 2.50, 2.50, 3.45, 3.45, 2.50, 1.45, 0.30, 0.30])
    t = np.linspace(0.0, 12.0, 1201)
    trace = np.interp(t, knots_t, knots_v)
    half_window = 30  # a short box filter, so the plateaus survive but the ramps read as analog
    padded = np.pad(trace, half_window, mode="edge")
    trace = np.convolve(padded, np.ones(2 * half_window + 1) / (2 * half_window + 1), mode="same")[half_window:-half_window]

    cuts = [(3.0, "above_high", -0.8), (2.0, "above_mid", -1.6), (1.0, "above_low", -2.4)]
    x_lim = (-2.9, 18.6)
    right_column = 12.7

    fig, ax = plt.subplots(figsize=(10.5, 7.6))

    ax.plot(t, trace, color=BLACK, lw=2.0)
    ax.text(-0.35, 0.30, "XA1 (analog)", ha="right", va="center", fontsize=11, color=BLACK)

    for level, name, row_y in cuts:
        above = trace >= level
        start, stop = t[above][0], t[above][-1]
        ax.hlines(level, -0.2, 12.4, color=RED, lw=1.5, linestyles=(0, (6, 4)))
        ax.text(right_column, level, f'  {{"binarize": {level}}}  {name}', ha="left", va="center", fontsize=11, color=RED)
        for crossing in (start, stop):
            ax.vlines(crossing, row_y, level, color="0.78", lw=0.9, linestyles=(0, (2, 3)), zorder=0)
        durative_event(ax, row_y, start, stop, cap=0.16)
        ax.text(-0.35, row_y, name, ha="right", va="center", fontsize=11, color=BLACK)
        ax.text(right_column, row_y, f"  high_period, {stop - start:.1f} s", ha="left", va="center", fontsize=10.5, color=NOTE)

    ax.text(
        -2.75, -0.25, "three specs on the same signal, one cut each, so the spans nest",
        ha="left", va="center", fontsize=10.5, color=NOTE,
        bbox=dict(facecolor="white", edgecolor="none", pad=2.0),  # sits over the drop lines, so it needs a backing
    )

    # -- the reconstructed band, at the bottom -----------------------------------------------------
    ax.hlines(-3.05, x_lim[0] + 0.2, x_lim[1] - 0.2, color="0.82", lw=0.9)
    band = sum((trace >= level).astype(int) for level, _, _ in cuts)
    band_base, band_step = -4.0, 0.22
    ax.plot(t, band_base + band * band_step, color=REF, lw=2.0)
    ax.text(-0.35, band_base + 1.5 * band_step, "band", ha="right", va="center", fontsize=11, color=REF)
    boundaries = np.flatnonzero(np.diff(band)) + 1
    for run in np.split(np.arange(t.size), boundaries):
        if t[run[-1]] - t[run[0]] < 0.55:
            continue
        centre = (t[run[0]] + t[run[-1]]) / 2
        ax.text(centre, band_base + band[run[0]] * band_step + 0.1, str(band[run[0]]), ha="center", va="bottom", fontsize=11, color=REF)
    ax.text(
        right_column, band_base + 1.5 * band_step,
        "  the band is how many cut points\n  are currently exceeded, so the\n  original band sequence reconstructs",
        ha="left", va="center", fontsize=10.5, color=NOTE,
    )

    clean(ax, xlim=x_lim, ylim=(-4.6, 4.3), title="One signal, three cut points: three nested durative event types")
    fig.tight_layout()
    fig.savefig(OUTDIR / "events_several_levels.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_high_period_limit():
    """Where a duration stops being about the pulse: a duration is measured in sampling periods.

    Every pulse in this train is the same width, but the sampling grid is coarser than the pulse, so one
    pulse covers a single sample and the next covers two. The duration written out is 7.69 ms or 15.38 ms
    depending only on where the pulse landed on the grid. An onset with no end writes one time per pulse
    instead and is the form to use on such a line.
    """
    period = 1000.0 / 130.0  # a 130 Hz line samples every 7.69 ms
    grid = np.arange(0.0, 100.0, period)
    pulse_starts = np.array([12.0, 45.0, 78.0])
    pulse_width = 9.0

    y_pulse_low, y_pulse_high = 3.0, 3.8
    y_samp_low, y_samp_high = 1.75, 2.45
    y_period, y_rising = 0.85, 0.05
    x_lim = (-33.0, 152.0)
    right_column = 101.0

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.vlines(grid, -0.35, y_pulse_high + 0.05, color=GUIDE, lw=0.9, zorder=0)

    # -- the real pulse train ----------------------------------------------------------------------
    knots_t, knots_v = [0.0], [0]
    for start in pulse_starts:
        knots_t += [start, start + pulse_width]
        knots_v += [1, 0]
    knots_t.append(100.0)
    knots_v.append(0)
    two_valued_line(ax, knots_t, knots_v, y_low=y_pulse_low, y_high=y_pulse_high)
    ax.text(-1.5, (y_pulse_low + y_pulse_high) / 2, "the real pulse", ha="right", va="center", fontsize=11, color=BLACK)
    ax.text(right_column, (y_pulse_low + y_pulse_high) / 2, "  every pulse is 9 ms wide", ha="left", va="center", fontsize=10.5, color=NOTE)
    for start in pulse_starts:
        ax.annotate(
            "", xy=(start, y_pulse_high + 0.3), xytext=(start + pulse_width, y_pulse_high + 0.3),
            arrowprops=dict(arrowstyle="<->", color=NOTE, lw=1.1),
        )
        ax.text(start + pulse_width / 2, y_pulse_high + 0.38, "9 ms", ha="center", va="bottom", fontsize=10, color=NOTE)

    # -- what the sampled line looks like ----------------------------------------------------------
    inside = np.zeros(grid.size, dtype=int)
    for start in pulse_starts:
        inside |= ((grid >= start) & (grid < start + pulse_width)).astype(int)
    two_valued_line(ax, np.append(grid, 100.0), np.append(inside, inside[-1]), y_low=y_samp_low, y_high=y_samp_high)
    levels = np.where(inside > 0, y_samp_high, y_samp_low)
    ax.plot(grid[inside == 0], levels[inside == 0], linestyle="none", marker="o", markersize=5, markerfacecolor="white", markeredgecolor="0.5")
    ax.plot(grid[inside == 1], levels[inside == 1], linestyle="none", marker="o", markersize=6, color=BLACK)
    ax.text(-1.5, (y_samp_low + y_samp_high) / 2, "as sampled", ha="right", va="center", fontsize=11, color=BLACK)
    ax.text(right_column, (y_samp_low + y_samp_high) / 2, "  samples 7.69 ms apart (130 Hz)", ha="left", va="center", fontsize=10.5, color=NOTE)

    # -- the durations that get written out --------------------------------------------------------
    high_indices = np.flatnonzero(inside)
    runs = np.split(high_indices, np.flatnonzero(np.diff(high_indices) > 1) + 1)
    for run in runs:
        start, stop = grid[run[0]], grid[run[-1] + 1]
        durative_event(ax, y_period, start, stop, cap=0.14)
        ax.text(
            (start + stop) / 2, y_period + 0.2,
            f"{stop - start:.2f} ms\n({run.size} sample{'s' if run.size > 1 else ''})",
            ha="center", va="bottom", fontsize=10, color=RED,
        )
    ax.text(-1.5, y_period, '"onset": "rising",\n"end": "falling"', ha="right", va="center", fontsize=11, color=RED)
    ax.text(right_column, y_period, "  what is written is the grid,\n  not the pulse", ha="left", va="center", fontsize=10.5, color=NOTE)

    # -- the honest reading ------------------------------------------------------------------------
    ax.hlines(y_rising, -1.0, 100.0, color=BLACK, lw=2.4)
    point_events(ax, y_rising + 0.13, [grid[run[0]] for run in runs])
    ax.text(-1.5, y_rising + 0.13, ON_CHANGE_LABELS["rising"], ha="right", va="center", fontsize=11, color=BLACK)
    ax.text(right_column, y_rising + 0.1, "  one time per pulse: use this", ha="left", va="center", fontsize=10.5, color=NOTE)

    ax.text(
        -33.0 + 1.0, -1.05,
        "Every pulse is identical, but a 9 ms pulse on a 7.69 ms grid covers one sample or two depending on where it started.\n"
        "A duration is worth writing once the high period covers roughly ten samples or more.",
        ha="left", va="center", fontsize=10.5, color=NOTE,
    )

    clean(ax, xlim=x_lim, ylim=(-1.6, 4.6), title="A duration is measured in sampling periods, so a fast pulse reads the grid")
    fig.tight_layout()
    fig.savefig(OUTDIR / "events_high_period_limit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# Each value of ``timestamp_estimate`` keeps one colour and one description across both panels of its figure.
EVENT_TIME_CONVENTION_COLORS = {"first_sample_after_change": RED, "halfway_between_samples": BLACK, "last_sample_before_change": REF}
EVENT_TIME_CONVENTION_DESCRIPTIONS = {
    "first_sample_after_change": "the first sample at the new level (default)",
    "halfway_between_samples": "the middle of the gap",
    "last_sample_before_change": "the last sample at the old level",
}
EVENT_TIME_CONVENTION_TIMES = {
    "first_sample_after_change": lambda gap: gap[1],
    "halfway_between_samples": lambda gap: sum(gap) / 2,
    "last_sample_before_change": lambda gap: gap[0],
}
# Both panels share this horizontal scale and label column, so the samples of the top panel sit exactly above
# the first samples of the line in the bottom one.
EVENT_TIME_CONVENTION_X_LIM = (-4.4, 9.8)


def _draw_event_time_convention_edge(ax):
    """One edge, the true edge the recording does not keep, where each convention times the event, and the legend."""
    samples = np.arange(4)
    true_edge = 1.25
    y_low, y_high = 2.3, 2.9
    y_event = 1.0

    ax.vlines(samples, y_event, y_high + 0.05, color=GUIDE, lw=0.9, zorder=0)
    two_valued_line(ax, [-0.3, true_edge, samples[-1] + 0.3], [0, 1, 1], y_low=y_low, y_high=y_high)
    ax.plot(samples, np.where(samples > true_edge, y_high, y_low), linestyle="none", marker="o", markersize=7, color=BLACK)
    ax.text(-0.5, (y_low + y_high) / 2, "line", ha="right", va="center", fontsize=11, color=BLACK)
    ax.vlines(true_edge, y_event - 0.15, y_high + 0.3, color=NOTE, lw=1.4, linestyles="dashed")
    ax.text(true_edge, y_high + 0.37, "the true edge, not recorded", ha="center", va="bottom", fontsize=10, color=NOTE)

    ax.hlines(y_event, -0.15, samples[-1] + 0.3, color="0.75", lw=1.2)
    for name, color in EVENT_TIME_CONVENTION_COLORS.items():
        point_events(ax, y_event + 0.08, [EVENT_TIME_CONVENTION_TIMES[name]((1, 2))], color=color)
    ax.text(-0.5, y_event + 0.08, "event", ha="right", va="center", fontsize=11, color=BLACK)

    # -- legend: the value name in its colour, and what it means ---------------------------------
    for y, (name, color) in zip((2.75, 1.9, 1.05), EVENT_TIME_CONVENTION_COLORS.items()):
        point_events(ax, y + 0.08, [4.6], color=color)
        ax.text(4.95, y + 0.2, name, ha="left", va="center", fontsize=11, color=color)
        ax.text(4.95, y - 0.12, EVENT_TIME_CONVENTION_DESCRIPTIONS[name], ha="left", va="center", fontsize=10, color=NOTE)

    clean(
        ax,
        xlim=EVENT_TIME_CONVENTION_X_LIM,
        ylim=(0.6, 3.75),
        title="The true edge falls between two samples, and each estimate times the event around it",
    )


def _draw_event_time_convention_readings(ax):
    """The five forms of ``on_change`` on one line, each drawn under all three estimates, across the full width."""
    values = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 1])
    samples = np.arange(values.size)
    edges = [1.25, 4.6, 7.3]  # where the line is drawn changing, inside each gap; the first matches the top panel
    rising_gaps, falling_gaps = [(1, 2), (7, 8)], [(4, 5)]
    y_low, y_high = 5.0, 5.6
    rows = {"rising": 3.95, "falling": 3.3, "value_change": 2.65, "high_period": 1.35, "low_period": 0.45}
    x_lim = EVENT_TIME_CONVENTION_X_LIM

    ax.vlines(samples, 0.1, y_high + 0.05, color=GUIDE, lw=0.9, zorder=0)
    two_valued_line(ax, [-0.3, *edges, samples[-1] + 0.3], [0, 1, 0, 1, 1], y_low=y_low, y_high=y_high)
    ax.plot(samples, np.where(values > 0, y_high, y_low), linestyle="none", marker="o", markersize=7, color=BLACK)
    ax.text(-0.5, (y_low + y_high) / 2, "line", ha="right", va="center", fontsize=11, color=BLACK)

    def group_header(y_rule, text):
        ax.hlines(y_rule, x_lim[0] + 0.1, x_lim[1] - 0.1, color="0.82", lw=0.9)
        ax.text(x_lim[0] + 0.15, y_rule - 0.12, text, ha="left", va="top", fontsize=10.5, color=NOTE)

    group_header(4.75, "an onset only: every time moves to the chosen side of its gap")
    group_header(2.15, "an onset and an end: both ends move together, so the duration does not change")

    # -- point readings: one marker per convention at each edge ----------------------------------
    point_gaps = {"rising": rising_gaps, "falling": falling_gaps, "value_change": sorted(rising_gaps + falling_gaps)}
    for reading, gaps in point_gaps.items():
        y = rows[reading]
        ax.hlines(y, -0.15, samples[-1] + 0.3, color="0.75", lw=1.2)
        for name, color in EVENT_TIME_CONVENTION_COLORS.items():
            point_events(ax, y + 0.08, [EVENT_TIME_CONVENTION_TIMES[name](gap) for gap in gaps], color=color)
        ax.text(-0.5, y + 0.08, ON_CHANGE_LABELS[reading], ha="right", va="center", fontsize=11, color=BLACK)

    # -- durative readings: one span per convention for each event, stacked ----------------------
    events = {"high_period": (rising_gaps[0], falling_gaps[0]), "low_period": (falling_gaps[0], rising_gaps[1])}
    for reading, (opening, closing) in events.items():
        y = rows[reading]
        for offset, (name, color) in zip((0.25, 0.0, -0.25), EVENT_TIME_CONVENTION_COLORS.items()):
            times = EVENT_TIME_CONVENTION_TIMES[name]
            durative_event(ax, y + offset, times(opening), times(closing), color=color, lw=2.0, cap=0.08)
        ax.text(-0.5, y, ON_CHANGE_LABELS[reading], ha="right", va="center", fontsize=11, color=BLACK)

    clean(ax, xlim=x_lim, ylim=(-0.05, 6.0), title="How the estimate moves the events of each form of on_change")


def build_event_time_convention():
    """Which time an event gets from the change of its line, in two panels sharing one horizontal scale.

    The top panel is one edge: the line changes somewhere between two samples, at a true edge the recording
    does not keep, and each ``timestamp_estimate`` puts the event at a different place around it. It also
    holds the legend, so each colour is defined next to the samples it refers to. The bottom panel is the
    five forms of ``on_change`` on one line under the three estimates: with only an onset every marker moves
    to its side of the gap, and with an end a whole interval shifts with its duration unchanged.
    """
    fig, (edge_ax, readings_ax) = plt.subplots(2, 1, figsize=(10.5, 9.2), gridspec_kw={"height_ratios": [3.2, 6.0]})
    _draw_event_time_convention_edge(edge_ax)
    _draw_event_time_convention_readings(readings_ax)
    fig.tight_layout(h_pad=2.0)
    fig.savefig(OUTDIR / "events_event_time_convention.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    """Generate every event-extraction figure into this directory."""
    build_storage_form_analog_signals()
    build_storage_form_sampled_lines()
    build_storage_form_change_triggered_events()
    build_storage_form_logged_events()
    build_pipeline_model()
    build_code_method_on_code_change()
    build_code_method_on_strobe()
    build_code_method_on_pattern()
    build_event_selection()
    build_two_stages()
    build_conditioning_binarize()
    build_conditioning_bits()
    build_five_readings()
    build_several_levels()
    build_high_period_limit()
    build_event_time_convention()
    print(
        "wrote events_two_stages.png, events_conditioning_binarize.png, events_conditioning_bits.png, "
        "events_five_readings.png, events_several_levels.png, events_high_period_limit.png and "
        "events_event_time_convention.png"
    )


if __name__ == "__main__":
    main()

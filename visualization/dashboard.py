import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


COLORS_PLT = {
    "fighter_a": "#FF7800",
    "fighter_b": "#3232FF",
}

BG_COLOR = "#0f0f1a"
PANEL_COLOR = "#161628"
TEXT_COLOR = "#e0e0e0"
GRID_COLOR = "#252540"


def generate_dashboard(analyzer, output_path: str = "dashboard.png"):
    summary = analyzer.get_summary()

    fig = plt.figure(figsize=(18, 11), facecolor=BG_COLOR)

    fig.text(0.5, 0.97, "COMBAT ANALYSIS REPORT", ha="center", va="top",
             fontsize=22, fontweight="bold", color="white", fontfamily="monospace")

    duration = summary["fight"]["duration_seconds"]
    fig.text(0.5, 0.94, f"Duration: {int(duration//60)}:{int(duration%60):02d} | "
             f"Frames: {summary['fight']['total_frames']} | "
             f"FPS: {analyzer.fps}",
             ha="center", va="top", fontsize=10, color="#888888", fontfamily="monospace")

    gs = GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35,
                  left=0.06, right=0.94, top=0.90, bottom=0.06)

    ax1 = fig.add_subplot(gs[0, :])
    _plot_activity_timeline(ax1, analyzer)

    ax2a = fig.add_subplot(gs[1, 0:2])
    _plot_phase_timeline(ax2a, analyzer)

    ax2b = fig.add_subplot(gs[1, 2])
    _plot_phase_pie(ax2b, analyzer)

    ax2c = fig.add_subplot(gs[1, 3])
    _plot_upper_lower(ax2c, analyzer)

    ax3a = fig.add_subplot(gs[2, 0])
    _plot_activity_distribution(ax3a, analyzer)

    ax3b = fig.add_subplot(gs[2, 1])
    _plot_momentum(ax3b, analyzer)

    ax3c = fig.add_subplot(gs[2, 2], polar=True)
    _plot_radar(ax3c, summary)

    ax3d = fig.add_subplot(gs[2, 3])
    _plot_summary_text(ax3d, summary, analyzer)

    for ax in fig.get_axes():
        if not hasattr(ax, "_polar") or not ax._polar:
            ax.set_facecolor(PANEL_COLOR)
        ax.tick_params(colors=TEXT_COLOR, labelsize=7)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)

    plt.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    return output_path


def _plot_activity_distribution(ax, analyzer):
    _style_ax(ax, "ACTIVITY DISTRIBUTION")

    for label in ("fighter_a", "fighter_b"):
        raw = analyzer.activity[label]
        if not raw:
            continue
        data = [v for v in raw if v > 5]
        if not data:
            continue
        ax.hist(data, bins=30, color=COLORS_PLT[label], alpha=0.5,
                label=f"Fighter {label[-1].upper()}", edgecolor="none")

    ax.set_xlabel("Activity Level", color=TEXT_COLOR, fontsize=7)
    ax.set_ylabel("Frequency", color=TEXT_COLOR, fontsize=7)
    ax.legend(loc="upper right", fontsize=6, facecolor=PANEL_COLOR,
              edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)


def _plot_momentum(ax, analyzer):
    _style_ax(ax, "FIGHT MOMENTUM")
    fps = analyzer.fps
    window = 30

    a_raw = analyzer.activity["fighter_a"]
    b_raw = analyzer.activity["fighter_b"]

    if len(a_raw) < window or len(b_raw) < window:
        return

    a_smooth = np.convolve(a_raw, np.ones(window) / window, mode="same")
    b_smooth = np.convolve(b_raw, np.ones(window) / window, mode="same")

    diff = a_smooth - b_smooth
    momentum = np.cumsum(diff) / fps
    momentum = momentum / (np.max(np.abs(momentum)) + 1e-6)

    times = [i / fps for i in range(len(momentum))]

    ax.plot(times, momentum, color="white", linewidth=0.8, alpha=0.8)
    ax.fill_between(times, momentum, 0,
                    where=np.array(momentum) > 0,
                    color=COLORS_PLT["fighter_a"], alpha=0.4, interpolate=True)
    ax.fill_between(times, momentum, 0,
                    where=np.array(momentum) < 0,
                    color=COLORS_PLT["fighter_b"], alpha=0.4, interpolate=True)

    ax.axhline(y=0, color=GRID_COLOR, linewidth=0.5)
    ax.set_xlabel("Time (s)", color=TEXT_COLOR, fontsize=7)

    ax.text(0.02, 0.95, "A dominates", transform=ax.transAxes,
            fontsize=6, color=COLORS_PLT["fighter_a"], verticalalignment="top")
    ax.text(0.02, 0.05, "B dominates", transform=ax.transAxes,
            fontsize=6, color=COLORS_PLT["fighter_b"], verticalalignment="bottom")
    
def _style_ax(ax, title):
    ax.set_title(title, color="white", fontsize=9, fontweight="bold", pad=8, fontfamily="monospace")
    ax.grid(True, alpha=0.1, color=GRID_COLOR)


def _compute_phases(analyzer) -> list[tuple[str, tuple]]:
    """Compute fight phase for each frame using same logic as real-time."""
    phases = []
    window = 15
    phase_colors = {
        "EXCHANGE": "#FF3232",
        "A PRESSING": COLORS_PLT["fighter_a"],
        "B PRESSING": COLORS_PLT["fighter_b"],
        "ACTIVE": "#00B4DC",
        "OBSERVING": "#444444",
    }

    for i in range(analyzer.frame_count):
        start = max(0, i - window)

        a_recent = analyzer.activity["fighter_a"][start:i + 1]
        b_recent = analyzer.activity["fighter_b"][start:i + 1]

        if not a_recent or not b_recent:
            phases.append(("OBSERVING", phase_colors["OBSERVING"]))
            continue

        raw_a = sum(a_recent) / len(a_recent)
        raw_b = sum(b_recent) / len(b_recent)

        long_start = max(0, i - analyzer.fps * 10)
        long_a = analyzer.activity["fighter_a"][long_start:i + 1]
        long_b = analyzer.activity["fighter_b"][long_start:i + 1]

        baseline_a = np.percentile(long_a, 55) if long_a else 15.0
        baseline_b = np.percentile(long_b, 55) if long_b else 15.0

        activity_a = max(0.0, raw_a - baseline_a)
        activity_b = max(0.0, raw_b - baseline_b)

        threshold_high = 40.0
        threshold_low = 15.0

        a_high = activity_a > threshold_high
        b_high = activity_b > threshold_high
        a_some = activity_a > threshold_low
        b_some = activity_b > threshold_low

        if a_high and b_high:
            phase = "EXCHANGE"
        elif a_high and not b_some:
            phase = "A PRESSING"
        elif b_high and not a_some:
            phase = "B PRESSING"
        elif a_some or b_some:
            phase = "ACTIVE"
        else:
            phase = "OBSERVING"

        phases.append((phase, phase_colors[phase]))

    return phases


def _plot_activity_timeline(ax, analyzer):
    _style_ax(ax, "ACTIVITY TIMELINE")
    fps = analyzer.fps
    window = 12

    for label in ("fighter_a", "fighter_b"):
        raw = analyzer.activity[label]
        if len(raw) < window:
            continue
        smoothed = np.convolve(raw, np.ones(window) / window, mode="same")
        times = [i / fps for i in range(len(smoothed))]
        ax.plot(times, smoothed, color=COLORS_PLT[label], linewidth=0.8,
                label=f"Fighter {label[-1].upper()}", alpha=0.9)
        ax.fill_between(times, smoothed, alpha=0.08, color=COLORS_PLT[label])

    # shade exchange zones
    phases = _compute_phases(analyzer)
    for i in range(len(phases)):
        if phases[i][0] == "EXCHANGE":
            ax.axvspan(i / fps, (i + 1) / fps, alpha=0.15, color="#FF3232", linewidth=0)

    ax.legend(loc="upper right", fontsize=7, facecolor=PANEL_COLOR,
              edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    ax.set_xlabel("Time (s)", color=TEXT_COLOR, fontsize=7)
    ax.set_ylabel("Activity", color=TEXT_COLOR, fontsize=7)


def _plot_phase_timeline(ax, analyzer):
    _style_ax(ax, "FIGHT PHASES OVER TIME")
    fps = analyzer.fps
    phases = _compute_phases(analyzer)

    phase_names = ["EXCHANGE", "A PRESSING", "B PRESSING", "ACTIVE", "OBSERVING"]
    phase_y = {name: i for i, name in enumerate(phase_names)}
    phase_colors = {
        "EXCHANGE": "#FF3232",
        "A PRESSING": COLORS_PLT["fighter_a"],
        "B PRESSING": COLORS_PLT["fighter_b"],
        "ACTIVE": "#00B4DC",
        "OBSERVING": "#444444",
    }

    for i in range(len(phases)):
        phase_name = phases[i][0]
        t = i / fps
        y = phase_y[phase_name]
        ax.barh(y, 1.0 / fps, left=t, height=0.8,
                color=phase_colors[phase_name], edgecolor="none", alpha=0.8)

    ax.set_yticks(range(len(phase_names)))
    ax.set_yticklabels(phase_names, color=TEXT_COLOR, fontsize=7)
    ax.set_xlabel("Time (s)", color=TEXT_COLOR, fontsize=7)
    ax.invert_yaxis()


def _plot_phase_pie(ax, analyzer):
    _style_ax(ax, "PHASE DISTRIBUTION")

    phases = _compute_phases(analyzer)
    phase_counts = {}
    for phase_name, _ in phases:
        phase_counts[phase_name] = phase_counts.get(phase_name, 0) + 1

    phase_colors_map = {
        "EXCHANGE": "#FF3232",
        "A PRESSING": COLORS_PLT["fighter_a"],
        "B PRESSING": COLORS_PLT["fighter_b"],
        "ACTIVE": "#00B4DC",
        "OBSERVING": "#444444",
    }

    labels = []
    sizes = []
    colors = []
    for phase in ["EXCHANGE", "A PRESSING", "B PRESSING", "ACTIVE", "OBSERVING"]:
        count = phase_counts.get(phase, 0)
        if count > 0:
            labels.append(phase)
            sizes.append(count)
            colors.append(phase_colors_map[phase])

    if sizes:
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors,
            autopct="%1.0f%%", pctdistance=0.75,
            textprops={"fontsize": 6, "color": TEXT_COLOR},
        )
        for t in autotexts:
            t.set_fontsize(6)
            t.set_color("white")


def _plot_upper_lower(ax, analyzer):
    _style_ax(ax, "UPPER vs LOWER BODY")

    labels = ["A\nUpper", "A\nLower", "B\nUpper", "B\nLower"]
    values = [
        np.mean(analyzer.activity_upper["fighter_a"]) if analyzer.activity_upper["fighter_a"] else 0,
        np.mean(analyzer.activity_lower["fighter_a"]) if analyzer.activity_lower["fighter_a"] else 0,
        np.mean(analyzer.activity_upper["fighter_b"]) if analyzer.activity_upper["fighter_b"] else 0,
        np.mean(analyzer.activity_lower["fighter_b"]) if analyzer.activity_lower["fighter_b"] else 0,
    ]
    colors = [COLORS_PLT["fighter_a"], COLORS_PLT["fighter_a"],
              COLORS_PLT["fighter_b"], COLORS_PLT["fighter_b"]]
    alphas = [1.0, 0.5, 1.0, 0.5]

    bars = ax.bar(labels, values, color=colors, edgecolor="none", width=0.6)
    for bar, a in zip(bars, alphas):
        bar.set_alpha(a)

    ax.set_ylabel("Avg Activity", color=TEXT_COLOR, fontsize=7)


def _plot_radar(ax, summary):
    ax.set_facecolor(PANEL_COLOR)
    ax._polar = True

    categories = ["Distance", "Activity", "Upper\nBody", "Lower\nBody", "Max\nBurst"]
    N = len(categories)

    a = summary["fighter_a"]
    b = summary["fighter_b"]

    a_vals = [a["distance_covered"], a["avg_activity"], a["avg_upper_activity"],
              a["avg_lower_activity"], a["max_activity"]]
    b_vals = [b["distance_covered"], b["avg_activity"], b["avg_upper_activity"],
              b["avg_lower_activity"], b["max_activity"]]

    max_vals = [max(av, bv, 0.01) for av, bv in zip(a_vals, b_vals)]
    a_norm = [av / mv for av, mv in zip(a_vals, max_vals)]
    b_norm = [bv / mv for bv, mv in zip(b_vals, max_vals)]

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    a_norm += a_norm[:1]
    b_norm += b_norm[:1]
    angles += angles[:1]

    ax.plot(angles, a_norm, color=COLORS_PLT["fighter_a"], linewidth=1.5, label="Fighter A")
    ax.fill(angles, a_norm, color=COLORS_PLT["fighter_a"], alpha=0.15)
    ax.plot(angles, b_norm, color=COLORS_PLT["fighter_b"], linewidth=1.5, label="Fighter B")
    ax.fill(angles, b_norm, color=COLORS_PLT["fighter_b"], alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=6, color=TEXT_COLOR)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels([])
    ax.set_ylim(0, 1.1)
    ax.grid(color=GRID_COLOR, alpha=0.3)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=6,
              facecolor=PANEL_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    ax.set_title("FIGHTER PROFILE", color="white", fontsize=9, fontweight="bold",
                 pad=15, fontfamily="monospace")


def _plot_summary_text(ax, summary, analyzer):
    _style_ax(ax, "FIGHT SUMMARY")
    ax.axis("off")

    a = summary["fighter_a"]
    b = summary["fighter_b"]
    f = summary["fight"]

    phases = _compute_phases(analyzer)
    phase_counts = {}
    for phase_name, _ in phases:
        phase_counts[phase_name] = phase_counts.get(phase_name, 0) + 1

    total = len(phases) if phases else 1
    exchange_pct = phase_counts.get("EXCHANGE", 0) / total * 100

    lines = [
        ("Duration", f"{int(f['duration_seconds']//60)}:{int(f['duration_seconds']%60):02d}", TEXT_COLOR),
        ("Exchange time", f"{exchange_pct:.0f}%", "#FF3232"),
        ("", "", TEXT_COLOR),
        ("FIGHTER A", "", COLORS_PLT["fighter_a"]),
        ("  Activity", f"{a['avg_activity']:.1f}", TEXT_COLOR),
        ("  Upper body", f"{a['avg_upper_activity']:.1f}", TEXT_COLOR),
        ("  Lower body", f"{a['avg_lower_activity']:.1f}", TEXT_COLOR),
        ("  Max burst", f"{a['max_activity']:.1f}", TEXT_COLOR),
        ("  Distance", f"{a['distance_covered']:.3f}", TEXT_COLOR),
        ("", "", TEXT_COLOR),
        ("FIGHTER B", "", COLORS_PLT["fighter_b"]),
        ("  Activity", f"{b['avg_activity']:.1f}", TEXT_COLOR),
        ("  Upper body", f"{b['avg_upper_activity']:.1f}", TEXT_COLOR),
        ("  Lower body", f"{b['avg_lower_activity']:.1f}", TEXT_COLOR),
        ("  Max burst", f"{b['max_activity']:.1f}", TEXT_COLOR),
        ("  Distance", f"{b['distance_covered']:.3f}", TEXT_COLOR),
    ]

    for i, (label, value, color) in enumerate(lines):
        y_pos = 0.97 - i * 0.06
        ax.text(0.05, y_pos, label, transform=ax.transAxes,
                fontsize=7, color=color, fontfamily="monospace", verticalalignment="top")
        if value:
            ax.text(0.75, y_pos, value, transform=ax.transAxes,
                    fontsize=7, color=color, fontfamily="monospace", verticalalignment="top",
                    horizontalalignment="right")
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

GLYPH_SCALE = 1.10
N_COLUMNS = 8
N_ROWS = 8
TEMPORAL_COLUMNS = {0, 1, 4, 6}
FREQUENCY_ROWS = {0, 3, 5, 7}

PURPLE = "#79699f"
BLUE = "#448bab"
AMBER = "#c88a2b"
MASKED = "#ebeeea"
OBJECTIVE_PAPER = "#fcfcf8"
GRID_BORDER = "#829590"
INK = "#22303a"

EXCLUSIVE = {
    "predicted_frequency": (AMBER, "#efd1a0"),
    "target_frequency": (AMBER, AMBER),
    "predicted_time": (BLUE, "#b8d7e5"),
    "target_time": (BLUE, BLUE),
}
MODES = {"input", "temporal", "frequency", "shared", "teacher", *EXCLUSIVE}

VECTOR_COLORS = {
    "frequency": {
        True: ("#e3b771", "#c8903e", "#eecf91", "#ca9347"),
        False: ("#e1b263", "#d09b44", "#e6c78b", "#bc8128"),
    },
    "time": {
        True: ("#71a6bb", "#aacdd8", "#528fab", "#92bfcf"),
        False: ("#6199b0", "#b0d1da", "#4d89a5", "#8eb5c6"),
    },
}


def _box(ax, x, y, width, height, fill, gid, *, edge="none", lw=0, style="-", z=2.1):
    shape = Rectangle(
        (x, y),
        width,
        height,
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        linestyle=style,
        joinstyle="miter",
        zorder=z,
    )
    shape.set_gid(gid)
    ax.add_patch(shape)
    return shape


def _segments(ax, segments, color, width, gid, z):
    lines = LineCollection(
        segments,
        colors=color,
        linewidths=width,
        capstyle="butt",
        joinstyle="miter",
        zorder=z,
    )
    lines.set_gid(gid)
    ax.add_collection(lines)


def paint_grid(ax, cx, cy, cell, mode, *, image=None, selected=None, gid=None):

    if mode not in MODES or cell <= 0:
        raise ValueError(f"Unsupported grid mode or cell size: {mode!r}, {cell}")
    if image is not None and mode not in {"input", "temporal", "frequency"}:
        raise ValueError(f"Image not supported for {mode!r}")
    if selected is not None and not (
        0 <= selected[0] < N_COLUMNS and 0 <= selected[1] < N_ROWS
    ):
        raise ValueError(f"Selected patch is outside the lattice: {selected}")
    tag = gid or f"{mode}-grid-{cx:g}-{cy:g}"
    cell *= GLYPH_SCALE
    width, height = N_COLUMNS * cell, N_ROWS * cell
    left, top = cx - width / 2, cy - height / 2
    right, bottom = left + width, top + height
    is_view = mode in {"input", "temporal", "frequency"}
    background = MASKED if is_view else OBJECTIVE_PAPER
    _box(ax, left, top, width, height, background, tag + "-background", z=2.0)

    if image is not None:
        picture = ax.imshow(
            image,
            extent=(left, right, bottom, top),
            origin="upper",
            interpolation="bilinear",
            aspect="equal",
            zorder=2.03,
        )
        picture.set_gid(tag + "-spectrogram")

    predicted = mode.startswith("predicted_")
    for row in range(N_ROWS):
        for col in range(N_COLUMNS):
            time_visible = col in TEMPORAL_COLUMNS
            freq_visible = row in FREQUENCY_ROWS
            x, y = left + col * cell, top + row * cell
            patch_id = f"{tag}-r{row}-c{col}"
            if is_view:
                visible = (
                    mode == "input"
                    or (mode == "temporal" and time_visible)
                    or (mode == "frequency" and freq_visible)
                )
                if image is not None:
                    if not visible:
                        _box(ax, x, y, cell, cell, MASKED, patch_id)
                elif visible:
                    color = (
                        PURPLE
                        if time_visible and freq_visible
                        else (
                            BLUE if time_visible else AMBER if freq_visible else MASKED
                        )
                    )
                    _box(ax, x, y, cell, cell, color, patch_id)
            elif mode == "shared":
                if time_visible and freq_visible:
                    _box(ax, x, y, cell, cell, PURPLE, patch_id)
            elif mode in EXCLUSIVE:
                active = (
                    freq_visible and not time_visible
                    if mode.endswith("frequency")
                    else time_visible and not freq_visible
                )
                if active:
                    edge, fill = EXCLUSIVE[mode]
                    if predicted:
                        pad = cell * 0.10
                        _box(
                            ax,
                            x + pad,
                            y + pad,
                            cell - 2 * pad,
                            cell - 2 * pad,
                            fill,
                            patch_id,
                            edge=edge,
                            lw=0.35,
                            style=(0, (2.6, 1.5)),
                        )
                    else:
                        _box(ax, x, y, cell, cell, fill, patch_id)

    lines = [
        [(left + i * cell, top), (left + i * cell, bottom)] for i in range(1, N_COLUMNS)
    ]
    lines += [
        [(left, top + j * cell), (right, top + j * cell)] for j in range(1, N_ROWS)
    ]
    grid_color = "#ffffff" if is_view else "#bdccc6" if mode == "teacher" else "#d2d3ca"
    _segments(
        ax, lines, grid_color, 0.22 if not is_view else 0.26, tag + "-lattice", 2.2
    )
    _box(
        ax,
        left,
        top,
        width,
        height,
        "none",
        tag + "-border",
        edge=GRID_BORDER,
        lw=0.34,
        z=2.25,
    )

    if selected is not None:
        col, row = selected
        x, y = left + col * cell, top + row * cell
        if mode == "teacher":
            _box(
                ax,
                x,
                y,
                cell,
                cell,
                "#647d7e",
                tag + "-selected",
                edge=INK,
                lw=0.32,
                z=2.35,
            )
        else:
            pad, arm = 0.06 * cell, 0.43 * cell
            corners = [
                [
                    (x + pad, y + pad + arm),
                    (x + pad, y + pad),
                    (x + pad + arm, y + pad),
                ],
                [
                    (x + cell - pad, y + cell - pad - arm),
                    (x + cell - pad, y + cell - pad),
                    (x + cell - pad - arm, y + cell - pad),
                ],
            ]
            _segments(ax, corners, INK, 0.49, tag + "-selected", 2.35)
    return left, top, right, bottom


def paint_vector(ax, cx, cy, cell, kind, predicted):

    if kind not in VECTOR_COLORS or cell <= 0:
        raise ValueError(f"Unsupported vector type or cell size: {kind!r}, {cell}")
    cell *= GLYPH_SCALE
    colors = VECTOR_COLORS[kind][predicted]
    left, top = cx - 2 * cell, cy - cell / 2
    tag = f"{kind}-{'prediction' if predicted else 'target'}-strip-{cx:g}-{cy:g}"
    for i, color in enumerate(colors):
        _box(ax, left + i * cell, top, cell, cell, color, f"{tag}-cell{i}")
    _segments(
        ax,
        [[(left + i * cell, top), (left + i * cell, top + cell)] for i in range(1, 4)],
        "#ffffff",
        0.23,
        tag + "-dividers",
        2.2,
    )
    edge = "#a87b3c" if kind == "frequency" else "#517f93"
    _box(
        ax,
        left,
        top,
        4 * cell,
        cell,
        "none",
        tag + "-border",
        edge=edge,
        lw=0.41,
        style=(0, (2.8, 1.6)) if predicted else "-",
        z=2.25,
    )
    return left, top, left + 4 * cell, top + cell

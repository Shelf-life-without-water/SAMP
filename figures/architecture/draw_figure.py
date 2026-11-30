import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, image as mpimg, pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

from patch_grids import AMBER, BLUE, MASKED, PURPLE, paint_grid, paint_vector


WIDTH, HEIGHT = 1200, 600
WIDTH_MM = 160
POINTS_PER_UNIT = WIDTH_MM / 25.4 * 72 / WIDTH
INK, GRAY = "#22303a", "#4e5f67"
PANEL_FILL, PANEL_EDGE = "#fbfaf3", "#bfc1b4"


def configure_fonts(font_path):
    if font_path:
        font_manager.fontManager.addfont(str(font_path))
        family = font_manager.FontProperties(fname=str(font_path)).get_name()
    else:
        installed = set(font_manager.get_font_names())
        family = next(
            f
            for f in ("Times New Roman", "Liberation Serif", "STIXGeneral")
            if f in installed
        )
    matplotlib.rcParams.update(
        {
            "font.family": family,
            "font.weight": "normal",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "cross-view-figure",
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": family,
            "mathtext.bf": family,
            "mathtext.cal": family,
            "mathtext.default": "regular",
        }
    )
    return family


def draw(spectrogram):
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, WIDTH_MM / 25.4 * HEIGHT / WIDTH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(HEIGHT, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()

    def label(x, y, value, size=22, color=INK, angle=0, align="center"):
        ax.text(
            x,
            y,
            value,
            ha=align,
            va="center",
            rotation=angle,
            color=color,
            fontsize=1.025 * size * POINTS_PER_UNIT,
            zorder=10,
        )

    def box(x, y, width, height, face, edge, radius=0, weight=0.39, depth=2):
        if radius:
            shape = FancyBboxPatch(
                (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}"
            )
        else:
            shape = Rectangle((x, y), width, height)
        shape.set(facecolor=face, edgecolor=edge, linewidth=weight, zorder=depth)
        ax.add_patch(shape)

    def wire(points, *, arrow=True, color=INK, weight=0.54, dashed=False):
        xs, ys = zip(*points)
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=weight,
            linestyle=(0, (1.45, 1.45)) if dashed else "-",
            solid_capstyle="butt",
            solid_joinstyle="round",
            zorder=4,
        )
        if arrow:
            start_x, start_y = points[-2]
            end_x, end_y = points[-1]
            dx, dy = end_x - start_x, end_y - start_y
            length = (dx * dx + dy * dy) ** 0.5
            ux, uy = dx / length, dy / length
            base_x, base_y = end_x - 8 * ux, end_y - 8 * uy
            ax.add_patch(
                Polygon(
                    [
                        (end_x, end_y),
                        (base_x - 3.5 * uy, base_y + 3.5 * ux),
                        (base_x + 3.5 * uy, base_y - 3.5 * ux),
                    ],
                    closed=True,
                    facecolor=color,
                    edgecolor="none",
                    zorder=5,
                )
            )

    def horizontal(x0, x1, y, **options):
        wire([(x0, y), (x1, y)], **options)

    label(84, 146, "Shared", 19)
    label(84, 166, "spectrogram", 19)
    paint_grid(ax, 84, 229, 11.6, "input", image=spectrogram, gid="recording")
    horizontal(33, 135, 293, color=GRAY, weight=0.32)
    label(84, 310, "Time", 17, GRAY)
    wire([(24, 280), (24, 178)], color=GRAY, weight=0.32)
    label(13, 229, "Frequency", 17, GRAY, angle=90)
    wire([(138, 229), (147, 229), (147, 123), (156, 123)])
    wire([(147, 229), (147, 333), (156, 333)])

    for cy, mode, title, symbol in (
        (123, "temporal", "Temporal view", "t"),
        (333, "frequency", "Frequency view", "f"),
    ):
        label(222 if mode == "frequency" else 213, cy - 69, title, 21)
        paint_grid(ax, 213, cy, 12.2, mode, image=spectrogram, gid=f"input-{mode}")
        horizontal(270, 281, cy)
        box(284, cy - 22, 92, 44, "#e8eded", "#7f8e91", 3)
        label(330, cy, "Encoder", 20)
        horizontal(379, 390, cy)
        paint_grid(ax, 437, cy, 9.9, mode, gid=f"student-{mode}")
        label(437, cy - 59, rf"$\mathrm{{H}}_{{\mathrm{{{symbol}}}}}$", 22)
    wire([(330, 148), (330, 203)], arrow=False, color=GRAY, weight=0.29, dashed=True)
    label(330, 219, "shared", 18, GRAY)
    label(330, 238, "weights", 18, GRAY)
    wire([(330, 254), (330, 308)], arrow=False, color=GRAY, weight=0.29, dashed=True)

    box(511, 24, 669, 393, PANEL_FILL, PANEL_EDGE, 6, weight=0.36, depth=0)
    horizontal(530, 1161, 151, arrow=False, color="#d3d4c9", weight=0.32)
    centre = 845
    pool_y = 98
    for direction, symbol in ((1, "t"), (-1, "f")):

        def position(left_x):
            return centre + direction * (left_x - centre)

        label(position(564), 46, rf"$\mathrm{{H}}_{{\mathrm{{{symbol}}}}}$", 22)
        paint_grid(ax, position(564), pool_y, 6.9, "shared", gid=f"overlap-{symbol}")
        horizontal(position(598), position(625), pool_y)
        label(position(654), 67, "Pool + g", 17, GRAY)
        funnel_outline = [(631, -14.3), (675, -4.4), (675, 4.4), (631, 14.3)]
        ax.add_patch(
            Polygon(
                [(position(x), pool_y + y) for x, y in funnel_outline],
                facecolor="#e8e1f2",
                edgecolor="#9582af",
                linewidth=0.47,
                zorder=2,
            )
        )
        for off in (-7.7, 0, 7.7):
            wire(
                [(position(636), pool_y + off), (position(671), pool_y + off * 0.24)],
                arrow=False,
                color="#a38fb7",
                weight=0.30,
            )
        horizontal(position(679), position(703), pool_y)
        z_x = position(735)
        box(z_x - 28.5, pool_y - 14.5, 57, 29, "#e7e1f0", PURPLE, 2)
        label(z_x, pool_y, rf"$\mathrm{{z}}_{{\mathrm{{{symbol}}}}}$", 22)
        horizontal(position(767), position(816), pool_y)
    label(centre, pool_y, r"$\mathrm{L}_{\mathrm{ctr}}$", 24)

    label(665, 177, "Prediction", 19, GRAY)
    label(centre, 177, "Patch MAE", 19, GRAY)
    label(1025, 177, "Teacher target", 19, GRAY)

    prediction_rows = (
        (234, 123, "frequency", (7, 3), r"$\Vert\hat{y}^{t}_{p}-y_{p}\Vert_{1}/D$"),
        (358, 333, "time", (4, 2), r"$\Vert\hat{y}^{f}_{q}-y_{q}\Vert_{1}/D$"),
    )
    for cy, source_y, kind, coord, patch_mae in prediction_rows:
        wire([(484, source_y), (494, source_y), (494, cy), (531, cy)])
        box(535, cy - 20, 40, 40, "#f5f6ef", "#849281", 2)
        label(555, cy, "P", 24)
        horizontal(579, 621, cy)
        paint_grid(
            ax, 665, cy, 9, f"predicted_{kind}", selected=coord, gid=f"pred-{kind}"
        )
        horizontal(707, 718, cy)
        paint_vector(ax, 743, cy, 10, kind, True)
        horizontal(768, 785, cy)
        label(centre, cy, patch_mae, 20)
        horizontal(921, 905, cy)
        paint_vector(ax, 947, cy, 10, kind, False)
        horizontal(983, 972, cy)
        paint_grid(
            ax, 1025, cy, 9, f"target_{kind}", selected=coord, gid=f"target-{kind}"
        )
    wire([(555, 257), (555, 335)], arrow=False, color=GRAY, weight=0.29, dashed=True)

    wire([(147, 333), (147, 487), (251, 487)])
    label(203, 472, "full view", 18, GRAY)
    box(255, 464, 114, 46, "#e8eded", "#7f8e91", 3)
    label(312, 487, "Teacher", 22)
    horizontal(373, 390, 487, arrow=False)
    teacher_y = (443, 487, 531)
    wire([(390, teacher_y[0]), (390, teacher_y[-1])], arrow=False, weight=0.35)
    for i, cy in enumerate(teacher_y):
        horizontal(390, 414, cy, weight=0.37)
        paint_grid(ax, 436, cy, 4.2, "teacher", selected=(4, 2), gid=f"layer-{i}")
    wire(
        [(461, 443), (477, 443), (477, 531), (461, 531)],
        arrow=False,
        color=GRAY,
        weight=0.32,
    )
    horizontal(482, 591, 487)
    label(668, 487, "Layer average", 22)
    wire([(741, 487), (1146, 487), (1146, 358), (1069, 358)])
    wire([(1146, 358), (1146, 234), (1069, 234)])
    label(1030, 470, "Teacher target", 20)

    for x, color, title in (
        (151, PURPLE, "Both visible"),
        (376, BLUE, "Temporal only"),
        (600, AMBER, "Frequency only"),
        (831, MASKED, "Masked in view"),
    ):
        box(x - 1, 569, 17, 17, color, "#82938f", weight=0.30)
        label(x + 25, 577.5, title, 19, GRAY, align="left")
    return fig


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=here / "output")
    parser.add_argument(
        "--image", type=Path, default=here / "assets" / "spectrogram.png"
    )
    parser.add_argument(
        "--font", type=Path, help="Optional Times New Roman regular TTF file"
    )
    args = parser.parse_args()
    family = configure_fonts(args.font)
    args.out.mkdir(parents=True, exist_ok=True)
    fig = draw(mpimg.imread(args.image))
    for suffix in ("svg", "pdf", "png"):
        output = args.out / f"MAPLE_Figure1.{suffix}"
        fig.savefig(output, dpi=360, facecolor="white")
    print(f"Saved SVG, PDF and PNG in {args.out}. Font: {family}")
    plt.close(fig)


if __name__ == "__main__":
    main()

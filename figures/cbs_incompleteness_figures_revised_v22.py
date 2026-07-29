import math
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea, VPacker
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ==================================================
# Global sizing
# ==================================================
# Increase all text by approximately 1.5x relative to the previous version.
FONT_SCALE = 1.50

# ==================================================
# Typography
# ==================================================
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12 * FONT_SCALE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ==================================================
# Shared helpers
# ==================================================
def y_from_top(top_y, height):
    """Return the center y-coordinate of a box with a given top edge."""
    return top_y - height / 2


def make_text_area(text, color="black", fontsize=12):
    return TextArea(
        text,
        textprops={
            "color": color,
            "fontsize": fontsize,
            "fontfamily": "serif",
        },
    )


def draw_path_block(ax, x, y, lines, fontsize, line_sep=0.6):
    """
    Draw center-anchored, left-aligned multiline text.

    Each line can be either:
      - a plain string, or
      - a list of (text, color) tuples for partial coloring.
    """
    packed_lines = []

    for line in lines:
        if isinstance(line, str):
            line_box = make_text_area(line, fontsize=fontsize)
        else:
            parts = [
                make_text_area(text, color=color, fontsize=fontsize)
                for text, color in line
            ]
            line_box = HPacker(
                children=parts,
                align="baseline",
                pad=0,
                sep=0,
            )

        packed_lines.append(line_box)

    vbox = VPacker(
        children=packed_lines,
        align="left",
        pad=0,
        sep=line_sep,
    )

    annotation = AnnotationBbox(
        vbox,
        (x, y),
        frameon=False,
        box_alignment=(0.5, 0.5),
        zorder=5,
    )
    ax.add_artist(annotation)


def make_node_dict(x, y, width, height):
    return {
        "cx": x,
        "cy": y,
        "width": width,
        "height": height,
        "left": x - width / 2,
        "right": x + width / 2,
        "bottom": y - height / 2,
        "top": y + height / 2,
    }


def draw_node_label(
    ax,
    node,
    label,
    gap=0.018,
    fontsize=13.0 * FONT_SCALE,
    y_offset=0.0,
):
    """Draw a node identifier immediately to the left of a node box."""
    ax.text(
        node["left"] - gap,
        node["cy"] + y_offset,
        label,
        ha="right",
        va="center",
        fontsize=fontsize,
        zorder=7,
    )


def draw_primed_node_label(
    ax,
    node,
    index,
    gap=0.040,
    base_fs=13.0 * FONT_SCALE,
    prime_fs=15.5 * FONT_SCALE,
):
    """Draw a node label with a clearly visible prime close to the N_i."""
    anchor_x = node["left"] - gap
    ax.text(
        anchor_x,
        node["cy"],
        rf"$N_{{{index}}}$",
        ha="right",
        va="center",
        fontsize=base_fs,
        zorder=7,
    )
    ax.text(
        anchor_x - 0.006,
        node["cy"] + 0.020,
        "′",
        ha="left",
        va="center",
        fontsize=prime_fs,
        fontfamily="serif",
        zorder=7,
    )


def draw_ct_node(
    ax,
    x,
    y,
    width,
    height,
    constraints,
    paths,
    footer,
    constraint_fs=11.3 * FONT_SCALE,
    path_fs=12.4 * FONT_SCALE,
    footer_fs=11.2 * FONT_SCALE,
    path_line_sep=0.6,
):
    node = make_node_dict(x, y, width, height)
    left = node["left"]
    bottom = node["bottom"]

    box = FancyBboxPatch(
        (left, bottom),
        width,
        height,
        boxstyle="round,pad=0.0025,rounding_size=0.014",
        facecolor="white",
        edgecolor="black",
        linewidth=1.8,
        zorder=3,
    )
    ax.add_patch(box)

    # A somewhat larger path compartment accommodates the 1.5x fonts.
    top_sep = bottom + 0.690 * height
    bottom_sep = bottom + 0.235 * height

    ax.plot(
        [left, left + width],
        [top_sep, top_sep],
        color="black",
        linewidth=1.05,
        zorder=4,
    )
    ax.plot(
        [left, left + width],
        [bottom_sep, bottom_sep],
        color="black",
        linewidth=1.0,
        zorder=4,
    )

    ax.text(
        x,
        bottom + 0.845 * height,
        constraints,
        ha="center",
        va="center",
        fontsize=constraint_fs,
        zorder=5,
    )

    # Keep pi_1 and pi_2 close together, while retaining visible margins
    # above pi_1 and below pi_2.
    draw_path_block(
        ax,
        x,
        bottom + 0.465 * height,
        paths,
        fontsize=path_fs,
        line_sep=path_line_sep,
    )

    ax.text(
        x,
        bottom + 0.105 * height,
        footer,
        ha="center",
        va="center",
        fontsize=footer_fs,
        zorder=5,
    )

    return node


def draw_fail_node(
    ax,
    x,
    y,
    width,
    height,
    constraints,
    fail_line=r"$\pi_1=\mathrm{Fail}$",
    footer="branch pruned",
    constraint_fs=10.7 * FONT_SCALE,
    path_fs=12.3 * FONT_SCALE,
    footer_fs=11.4 * FONT_SCALE,
    top_sep_fraction=0.690,
    bottom_sep_fraction=0.235,
):
    node = make_node_dict(x, y, width, height)
    left = node["left"]
    bottom = node["bottom"]

    box = FancyBboxPatch(
        (left, bottom),
        width,
        height,
        boxstyle="round,pad=0.0025,rounding_size=0.014",
        facecolor="white",
        edgecolor="black",
        linewidth=1.8,
        zorder=3,
    )
    ax.add_patch(box)

    top_sep = bottom + top_sep_fraction * height
    bottom_sep = bottom + bottom_sep_fraction * height

    ax.plot(
        [left, left + width],
        [top_sep, top_sep],
        color="black",
        linewidth=1.05,
        zorder=4,
    )
    ax.plot(
        [left, left + width],
        [bottom_sep, bottom_sep],
        color="black",
        linewidth=1.0,
        zorder=4,
    )

    ax.text(
        x,
        bottom + 0.845 * height,
        constraints,
        ha="center",
        va="center",
        fontsize=constraint_fs,
        zorder=5,
    )

    fail_lines = fail_line if isinstance(fail_line, list) else [fail_line]
    draw_path_block(
        ax,
        x,
        bottom + 0.465 * height,
        fail_lines,
        fontsize=path_fs,
        line_sep=0.6,
    )

    ax.text(
        x,
        bottom + 0.105 * height,
        footer,
        ha="center",
        va="center",
        fontsize=footer_fs,
        zorder=5,
    )

    return node


def boundary_point(node, target_xy):
    """Return the intersection of a center-to-target line and a node box."""
    cx = node["cx"]
    cy = node["cy"]
    tx, ty = target_xy

    dx = tx - cx
    dy = ty - cy

    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return cx, cy

    half_width = node["width"] / 2
    half_height = node["height"] / 2

    x_scale = math.inf if abs(dx) < 1e-12 else half_width / abs(dx)
    y_scale = math.inf if abs(dy) < 1e-12 else half_height / abs(dy)
    scale = min(x_scale, y_scale)

    return cx + scale * dx, cy + scale * dy


def connect_boxes(
    ax,
    node_a,
    node_b,
    label,
    label_x_offset=0.0,
    label_y_offset=0.0,
    label_position=0.5,
    label_fs=12.8 * FONT_SCALE,
    mutation_scale=21,
    linewidth=1.7,
):
    """Connect two boxes, with the arrow touching both boundaries."""
    start = boundary_point(node_a, (node_b["cx"], node_b["cy"]))
    end = boundary_point(node_b, (node_a["cx"], node_a["cy"]))

    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        color="black",
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=1,
    )
    ax.add_patch(arrow)

    label_x = (
        start[0]
        + label_position * (end[0] - start[0])
        + label_x_offset
    )
    label_y = (
        start[1]
        + label_position * (end[1] - start[1])
        + label_y_offset
    )

    ax.text(
        label_x,
        label_y,
        label,
        ha="center",
        va="center",
        fontsize=label_fs,
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "pad": 0.35,
        },
        zorder=6,
    )


# ==================================================
# Figure 1: Regular CBS
# ==================================================
def plot_regular_cbs(ax):
    ax.set_xlim(-0.24, 1.12)
    ax.set_ylim(-0.82, 1.0)
    ax.axis("off")

    # Taller nodes and larger vertical gaps prevent the 1.5x text from
    # crowding the separators and arrow labels.
    root_top = 0.985
    level1_top = 0.630
    level2_top = 0.270
    level3_top = -0.100
    level4_top = -0.470

    regular_h = 0.230
    fail_h = 0.185

    root = draw_ct_node(
        ax,
        x=0.52,
        y=y_from_top(root_top, regular_h),
        width=0.370,
        height=regular_h,
        constraints=r"$C=\emptyset$",
        paths=[
            r"$\pi_1=\langle u,v\rangle$",
            r"$\pi_2=\langle v,u\rangle$",
        ],
        footer=r"edge conflict at $t=0$",
    )

    left1 = draw_ct_node(
        ax,
        x=0.30,
        y=y_from_top(level1_top, regular_h),
        width=0.500,
        height=regular_h,
        constraints=r"$C=\{\langle a_1,u,v,0\rangle\}$",
        paths=[
            r"$\pi_1=\langle u,u,v\rangle$",
            r"$\pi_2=\langle v,u\rangle$",
        ],
        footer=r"vertex conflict at $u$, $t=1$",
    )

    # The symmetric branch has no descendants, so place it near the far
    # right edge and use that otherwise empty region of the figure.
    right1 = draw_ct_node(
        ax,
        x=0.850,
        y=y_from_top(level1_top, regular_h),
        width=0.385,
        height=regular_h,
        constraints=r"$C=\{\langle a_2,v,u,0\rangle\}$",
        paths=[
            r"$\pi_1=\langle u,v\rangle$",
            r"$\pi_2=\langle v,v,u\rangle$",
        ],
        footer="symmetric branch",
    )

    # Third tree level: sibling boxes share the same top edge.
    left2 = draw_fail_node(
        ax,
        x=0.075,
        y=y_from_top(level2_top, fail_h),
        width=0.530,
        height=fail_h,
        constraints=(
            r"$C=\{\langle a_1,u,v,0\rangle,"
            r"\langle a_1,u,1\rangle\}$"
        ),
        fail_line=r"$\pi_1=\mathrm{Fail}$",
        footer="branch pruned",
        constraint_fs=11.3 * FONT_SCALE,
        path_fs=11.5 * FONT_SCALE,
        footer_fs=10.8 * FONT_SCALE,
    )

    mid2 = draw_ct_node(
        ax,
        x=0.720,
        y=y_from_top(level2_top, regular_h),
        width=0.520,
        height=regular_h,
        constraints=(
            r"$C=\{\langle a_1,u,v,0\rangle,"
            r"\langle a_2,u,1\rangle\}$"
        ),
        paths=[
            r"$\pi_1=\langle u,u,v\rangle$",
            r"$\pi_2=\langle v,v,u\rangle$",
        ],
        footer=r"edge conflict at $t=1$",
        constraint_fs=11.3 * FONT_SCALE,
        footer_fs=10.8 * FONT_SCALE,
    )

    mid3 = draw_ct_node(
        ax,
        x=0.720,
        y=y_from_top(level3_top, regular_h),
        width=0.700,
        height=regular_h,
        constraints=(
            r"$C=\{\langle a_1,u,v,0\rangle,"
            r"\langle a_2,u,1\rangle,"
            r"\langle a_1,u,v,1\rangle\}$"
        ),
        paths=[
            r"$\pi_1=\langle u,u,u,v\rangle$",
            r"$\pi_2=\langle v,v,u\rangle$",
        ],
        footer=r"vertex conflict at $u$, $t=2$",
        constraint_fs=11.3 * FONT_SCALE,
        path_fs=11.5 * FONT_SCALE,
        footer_fs=10.8 * FONT_SCALE,
    )

    mid4 = draw_ct_node(
        ax,
        x=0.720,
        y=y_from_top(level4_top, regular_h),
        width=0.470,
        height=regular_h,
        constraints=r"$C=\{\ldots,\langle a_2,u,2\rangle\}$",
        paths=[
            r"$\pi_1=\langle u,u,u,v\rangle$",
            r"$\pi_2=\langle v,v,v,u\rangle$",
        ],
        footer=r"edge conflict at $t=2$",
        constraint_fs=11.3 * FONT_SCALE,
        path_fs=11.5 * FONT_SCALE,
        footer_fs=10.8 * FONT_SCALE,
    )

    # Node identifiers.  The unprimed labels follow the infinite branch
    # discussed in the paper; primed labels denote the displayed side branches.
    draw_node_label(ax, root, r"$N_0$", gap=0.018)
    draw_node_label(ax, left1, r"$N_1$", gap=0.018)
    draw_node_label(ax, right1, r"$N_1^{\prime}$", gap=0.020)
    draw_node_label(ax, left2, r"$N_2^{\prime}$", gap=0.020)
    draw_node_label(ax, mid2, r"$N_2$", gap=0.020)
    draw_node_label(ax, mid3, r"$N_3$", gap=0.020)
    draw_node_label(ax, mid4, r"$N_4$", gap=0.020)

    connect_boxes(
        ax, root, left1,
        label=r"$\langle a_1,u,v,0\rangle$",
        label_x_offset=-0.126,
        label_y_offset=0.004,
        label_position=0.50,
        label_fs=11.8 * FONT_SCALE,
    )
    connect_boxes(
        ax, root, right1,
        label=r"$\langle a_2,v,u,0\rangle$",
        label_x_offset=0.126,
        label_y_offset=0.004,
        label_position=0.50,
        label_fs=11.8 * FONT_SCALE,
    )
    connect_boxes(
        ax, left1, left2,
        label=r"$\langle a_1,u,1\rangle$",
        label_x_offset=-0.108,
        label_y_offset=0.004,
        label_position=0.50,
        label_fs=11.8 * FONT_SCALE,
    )
    connect_boxes(
        ax, left1, mid2,
        label=r"$\langle a_2,u,1\rangle$",
        label_x_offset=0.113,
        label_y_offset=0.004,
        label_position=0.50,
        label_fs=11.8 * FONT_SCALE,
    )
    connect_boxes(
        ax, mid2, mid3,
        label=r"$\langle a_1,u,v,1\rangle$",
        label_x_offset=0.120,
        label_position=0.50,
        label_fs=11.8 * FONT_SCALE,
    )
    connect_boxes(
        ax, mid3, mid4,
        label=r"$\langle a_2,u,2\rangle$",
        label_x_offset=0.105,
        label_position=0.50,
        label_fs=11.8 * FONT_SCALE,
    )

    ax.text(
        0.720,
        #-0.545,
        -0.785,
        r"$\vdots$",
        ha="center",
        va="center",
        fontsize=26 * FONT_SCALE,
    )



# ==================================================
# Figure 2: CBS* continuation from N_2
# ==================================================
def plot_complete_cbs(ax):
    """
    Draw only the part where CBS* differs from standard CBS.

    The prefix from N_0 to N_2 is identical to the tree in the regular-CBS
    figure, so this figure begins at N_2 and shows the merge and joint search.
    """
    ax.set_xlim(-0.05, 1.05)
    # A tighter vertical range removes unused space above the displayed prefix.
    # Add a small bottom margin so the lower node is not clipped,
    # while trimming excess whitespace at the top.
    ax.set_ylim(-0.010, 0.75)
    ax.axis("off")

    node_x = 0.53
    # Keep the layout compact, but make the top and bottom arrows the same length.
    level2_top = 0.58
    joint_top = 0.235

    regular_h = 0.230
    fail_h = regular_h
    node_width = 0.475
    caption_fs = 11.5 * FONT_SCALE

    mid2 = draw_ct_node(
        ax,
        x=node_x,
        y=y_from_top(level2_top, regular_h),
        width=node_width,
        height=regular_h,
        constraints=(
            r"$C=\{\langle a_1,u,v,0\rangle,"
            r"\langle a_2,u,1\rangle\}$"
        ),
        paths=[
            [
                (r"$\pi_1=\langle$", "black"),
                (r"$u$", "red"),
                (r"$,$", "black"),
                (r"$u$", "red"),
                (r"$,v\rangle$", "black"),
            ],
            [
                (r"$\pi_2=\langle$", "black"),
                (r"$v$", "red"),
                (r"$,$", "black"),
                (r"$v$", "red"),
                (r"$,u\rangle$", "black"),
            ],
        ],
        footer="joint loop detected",
        constraint_fs=10.5 * FONT_SCALE,
        path_fs=11.5 * FONT_SCALE,
        footer_fs=10.8 * FONT_SCALE,
    )

    joint_result = draw_fail_node(
        ax,
        x=node_x,
        y=y_from_top(joint_top, fail_h),
        width=node_width,
        height=fail_h,
        constraints=(
            r"$C=\{\langle a_1,u,v,0\rangle,"
            r"\langle a_2,u,1\rangle\}$"
        ),
        fail_line=[
            r"$\mathrm{constrained\ search}=\mathrm{Fail}$",
            r"$\mathrm{unconstrained\ search}=\mathrm{Fail}$",
        ],
        footer=r"$\mathrm{No}$-$\mathrm{Solution}$",
        constraint_fs=10.4 * FONT_SCALE,
        path_fs=caption_fs,
        footer_fs=11.0 * FONT_SCALE,
    )

    # The omitted prefix is identical to the regular-CBS tree.
    ax.text(
        #node_x,
        node_x,
        0.710,
        r"$\vdots$",
        ha="center",
        va="center",
        fontsize=22 * FONT_SCALE,
        zorder=5,
    )
    incoming = FancyArrowPatch(
        (node_x, 0.660),
        (node_x, mid2["top"]),
        arrowstyle="-|>",
        mutation_scale=21,
        linewidth=1.7,
        color="black",
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=1,
    )
    ax.add_patch(incoming)
    ax.text(
        node_x + 0.060,
        0.710,
        "same prefix as\nstandard CBS",
        ha="left",
        va="center",
        fontsize=caption_fs,
        zorder=6,
    )

    draw_node_label(ax, mid2, r"$N_2$", gap=0.040)
    draw_node_label(
        ax,
        joint_result,
        r"$N_2^{\mathrm{joint}}$",
        fontsize=11.4 * FONT_SCALE,
    )

    connect_boxes(
        ax,
        mid2,
        joint_result,
        label=r"merge $\{a_1,a_2\}$",
        label_x_offset=0.145,
        label_position=0.50,
        label_fs=caption_fs,
    )

# ==================================================
# Draw both figures
# ==================================================
# Keep the width close to the final AAAI two-column width. LaTeX should then
# need little or no down-scaling when included with width=\textwidth.
fig1, ax1 = plt.subplots(figsize=(7.4, 9.0))
fig1.subplots_adjust(left=0, right=1, top=1, bottom=0)
plot_regular_cbs(ax1)
plt.savefig("cbs_infinite_loop_example.pdf", bbox_inches="tight")

fig2, ax2 = plt.subplots(figsize=(7.1, 4.25))
fig2.subplots_adjust(left=0, right=1, top=1, bottom=0)
plot_complete_cbs(ax2)
plt.savefig("cbs_star_example.pdf", bbox_inches="tight")
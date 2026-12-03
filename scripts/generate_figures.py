"""Render the eight submission figures from reproduced metrics."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.2,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.85,
        "grid.linewidth": 0.50,
        "grid.alpha": 0.28,
        "lines.linewidth": 1.6,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    }
)

# Colorblind-safe palette
C = {
    "rf": "#005A9C",
    "rl": "#00897B",
    "af": "#C0392B",
    "nip": "#D97706",
    "cvae": "#7E57C2",
    "cfm": "#2E7D32",
    "ddim": "#AD1457",
    "reg": "#6D4C41",
    "phys": "#546E7A",
    "cma": "#90A4AE",
    "slate": "#475569",
    "dark": "#0F172A",
}

BODY_COLORS = {
    "G": "#263238",
    "W": "#1D4ED8",
    "L0": "#D32F2F",
    "L1": "#00897B",
    "L2": "#E65100",
    "L3": "#6A1B9A",
    "L4": "#2E7D32",
    "L5": "#0277BD",
}


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B", length=3.2, width=0.8)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.25, color="#94A3B8")
        ax.set_axisbelow(True)


def add_panel_tag(ax, tag: str, x: float = -0.11, y: float = 1.04):
    ax.text(
        x,
        y,
        tag,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        va="bottom",
        ha="left",
    )


def save_fig(fig, stem: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.svg")
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png", flush=True)


def draw_ground_triangle(ax, x: float, y: float, size: float = 10.5):
    tri = Polygon(
        [[x, y - 3.2], [x - size * 0.72, y - size * 1.32], [x + size * 0.72, y - size * 1.32]],
        closed=True,
        facecolor="white",
        edgecolor="#1E293B",
        linewidth=1.1,
        zorder=6,
    )
    ax.add_patch(tri)
    by = y - size * 1.32
    ax.plot([x - size * 0.92, x + size * 0.92], [by, by], color="#1E293B", lw=1.05, zorder=6)
    for dx in np.linspace(-size * 0.68, size * 0.68, 4):
        ax.plot([x + dx, x + dx - size * 0.24], [by, by - size * 0.32], color="#475569", lw=0.72, zorder=5)


def draw_mechanism_frame(
    ax,
    design: dict,
    frame: dict,
    *,
    show_domains: bool = False,
    show_cut_line: bool = True,
    show_drive_marker: bool = True,
    wing_ray_len: float = 75.0,
    joint_size: float = 28.0,
    lw_link: float = 1.9,
    lw_skin: float = 2.0,
):
    """Render one mechanism pose with a dashed outer-wing outline."""
    ac = design["aircraft"]
    LG, LW = float(ac["LG"]), float(ac["LW"])

    # 1. Fixed structural bay vertical spar lines (deployed view)
    if show_domains:
        g_skins = [s for s in frame["skins"] if s["owner"] == "G"]
        y_lo = min(pt[1] for s in g_skins for pt in s["points"])
        y_hi = max(pt[1] for s in g_skins for pt in s["points"])
        ax.plot([-LG, -LG], [y_lo, y_hi], color="#64748B", ls="--", lw=1.0, zorder=2)
        ax.plot([LW, LW], [y_lo, y_hi], color="#64748B", ls="--", lw=1.0, zorder=2)

    # 2. Compute shortened ray endpoints and draw rays cleanly
    ray_pts_w = []
    for ry in frame["rays"]:
        o = np.asarray(ry["origin"], dtype=float)
        e = np.asarray(ry["end"], dtype=float)
        d = e - o
        n = np.linalg.norm(d)
        e_short = o + d / n * wing_ray_len if n > 1e-6 else e
        col = "#334155" if ry["owner"] == "G" else "#1D4ED8"
        ax.plot([o[0], e_short[0]], [o[1], e_short[1]], color=col, lw=1.4, ls="-", alpha=0.88, zorder=3)
        if ry["owner"] == "W":
            ray_pts_w.append((o, e_short))

    # 3. Skin segments + collect W skin endpoints to build outer-wing rigid structural outline
    g_tips = []
    w_skins = []
    for sk in frame["skins"]:
        p0, p1 = sk["points"]
        col = "#1E293B" if sk["owner"] == "G" else "#1D4ED8"
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=col, lw=lw_skin, zorder=3)
        if sk["owner"] == "G":
            g_tips.append(p1)
        else:
            w_skins.append((np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)))

    # 4. Faint dashed rigid outer-wing structural box outline & joint ties (eliminates floating skin look!)
    w_joints = set(design["wing_joints"])
    if len(w_skins) == 2 and len(ray_pts_w) == 2:
        (w0_tip, w0_spar), (w1_tip, w1_spar) = w_skins
        # Outer-wing cut face (tip_lo -- tip_hi) and outer spar bulkhead (spar_lo -- spar_hi)
        ax.plot([w0_tip[0], w1_tip[0]], [w0_tip[1], w1_tip[1]], color="#60A5FA", ls="--", lw=1.05, alpha=0.75, zorder=2)
        ax.plot([w0_spar[0], w1_spar[0]], [w0_spar[1], w1_spar[1]], color="#60A5FA", ls="--", lw=1.05, alpha=0.75, zorder=2)
        # Outer-wing outboard truncation line (end_lo -- end_hi)
        e0 = ray_pts_w[0][1]
        e1 = ray_pts_w[1][1]
        ax.plot([e0[0], e1[0]], [e0[1], e1[1]], color="#93C5FD", ls="--", lw=0.9, alpha=0.70, zorder=2)
        # Rigid internal mount struts tying outer-wing joints directly to outer spar / skin box
        w_mid_spar = 0.5 * (w0_spar + w1_spar)
        for jn in w_joints:
            jp = frame["joints"][jn]
            ax.plot([jp[0], w_mid_spar[0]], [jp[1], w_mid_spar[1]], color="#60A5FA", ls=":", lw=1.0, alpha=0.75, zorder=2)

    # 5. Inclined skin cut line at deployed state
    if show_cut_line and len(g_tips) == 2:
        ax.plot(
            [g_tips[0][0], g_tips[1][0]],
            [g_tips[0][1], g_tips[1][1]],
            color="#B45309",
            lw=1.4,
            ls=":",
            zorder=4,
        )

    # 6. Pure link lines (zero polygon fill) with fixed per-body color
    for m in frame["members"]:
        owner = m["owner"]
        p0, p1 = m["points"]
        if owner == "G":
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=BODY_COLORS["G"], lw=0.95, ls="--", alpha=0.45, zorder=3)
        elif owner == "W":
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=BODY_COLORS["W"], lw=1.15, ls="--", alpha=0.60, zorder=3)
        else:
            col = BODY_COLORS.get(owner, "#334155")
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=col, lw=lw_link, solid_capstyle="round", zorder=5)

    # 7. Ground supports & hollow circular revolute joints
    g_joints = set(design["ground_joints"])
    d_joint = design["drive_joint"]
    for jn, pt in frame["joints"].items():
        if jn in g_joints:
            draw_ground_triangle(ax, pt[0], pt[1], size=10.0)

    for jn, pt in frame["joints"].items():
        if jn == d_joint:
            edge, lw_j, sz = "#D32F2F", 1.75, joint_size * 1.25
        elif jn in g_joints:
            edge, lw_j, sz = "#1E293B", 1.4, joint_size
        elif jn in w_joints:
            edge, lw_j, sz = "#1D4ED8", 1.4, joint_size
        else:
            edge, lw_j, sz = "#334155", 1.2, joint_size * 0.90
        ax.scatter([pt[0]], [pt[1]], s=sz, facecolors="white", edgecolors=edge, linewidths=lw_j, zorder=8)

    # 8. Drive joint ring & curved rotation arrow
    if show_drive_marker and d_joint in frame["joints"]:
        dp = frame["joints"][d_joint]
        ring = mpatches.Circle((dp[0], dp[1]), radius=11.0, fill=False, edgecolor="#D32F2F", lw=1.15, zorder=9)
        ax.add_patch(ring)
        arr = FancyArrowPatch(
            (dp[0] + 14.0, dp[1] - 4.0),
            (dp[0] + 4.0, dp[1] + 14.5),
            connectionstyle="arc3,rad=0.45",
            arrowstyle="-|>",
            mutation_scale=8.0,
            color="#D32F2F",
            lw=1.25,
            zorder=10,
        )
        ax.add_patch(arr)

    ax.set_aspect("equal", adjustable="box")


# =============================================================================
# FIG. 1: Folding-Wing Mechanism Geometry & Coupled Constraints (1x2 unified scale)
# =============================================================================
def make_fig1(data: dict):
    des = data["fig8_mechanisms"]["design_a"]
    fr0 = des["frames"][0]
    fr2 = des["frames"][2]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.3), gridspec_kw={"wspace": 0.20})
    shared_xlim = (-190, 225)
    shared_ylim = (-48, 675)

    # (a) Deployed state (clean, unoccluded view)
    ax = axes[0]
    draw_mechanism_frame(ax, des, fr0, show_domains=True, show_cut_line=True, show_drive_marker=True, wing_ray_len=28.0)
    style_ax(ax, grid_axis="both")
    add_panel_tag(ax, "(a)", x=-0.10, y=1.03)
    ax.set_xlim(*shared_xlim)
    ax.set_ylim(*shared_ylim)
    ax.set_xlabel("Spanwise coordinate $x$ (mm)")
    ax.set_ylabel("Thickness coordinate $y$ (mm)")

    # Crisp bay labels on main view (no colliding inset box)
    ax.text(-108, -16, r"$x=-L_G$", ha="center", va="top", fontsize=7.3, color="#475569")
    ax.text(36, -16, r"$x=+L_W$", ha="center", va="top", fontsize=7.3, color="#475569")
    ax.annotate("", xy=(-150, 0), xytext=(-150, 320), arrowprops=dict(arrowstyle="<->", color="#334155", lw=0.9))
    ax.text(-156, 160, r"$H$", ha="right", va="center", fontsize=8.4, color="#1E293B", fontweight="bold")
    ax.annotate("Inner contour", xy=(-125, 318), xytext=(-178, 368),
                fontsize=7.2, color="#334155", arrowprops=dict(arrowstyle="->", color="#475569", lw=0.85))
    ax.annotate("Outer upper\nskin", xy=(30, 314), xytext=(82, 232),
                fontsize=7.2, color="#1D4ED8", arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.85))
    ax.text(-78, 32, r"$\Omega_G$", ha="center", va="center", fontsize=8.4, color="#334155", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CBD5E1", lw=0.7))
    ax.text(21, 32, r"$\Omega_W$", ha="center", va="center", fontsize=8.4, color="#1D4ED8", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#BFDBFE", lw=0.7))
    ax.annotate("Skin cut", xy=(1, 152), xytext=(72, 132),
                fontsize=7.2, color="#B45309", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.85))
    ax.annotate(r"Drive ($\phi_{\mathrm{drive}}$)", xy=(-24, 286), xytext=(28, 376),
                fontsize=7.4, color="#D32F2F", fontweight="bold", ha="left",
                arrowprops=dict(arrowstyle="->", color="#D32F2F", lw=0.95))

    ax.text(0.03, 0.97, r"Deployed ($\theta = 0^\circ$)", transform=ax.transAxes,
            fontsize=8.1, fontweight="bold", color="#0F172A", va="top",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.75))

    # (b) Folded state with CCW fold-angle arc and CW resisting moment M_0 arc
    ax = axes[1]
    draw_mechanism_frame(ax, des, fr2, show_domains=False, show_cut_line=False, show_drive_marker=True, wing_ray_len=28.0)
    style_ax(ax, grid_axis="both")
    add_panel_tag(ax, "(b)", x=-0.10, y=1.03)
    ax.set_xlim(*shared_xlim)
    ax.set_ylim(*shared_ylim)
    ax.set_xlabel("Spanwise coordinate $x$ (mm)")
    ax.set_ylabel("Thickness coordinate $y$ (mm)")

    w_up_skin = [s for s in fr2["skins"] if s["owner"] == "W"][1]
    p_tip = np.asarray(w_up_skin["points"][0], dtype=float)
    p_spar = np.asarray(w_up_skin["points"][1], dtype=float)
    ang_folded = math.degrees(math.atan2(p_spar[1] - p_tip[1], p_spar[0] - p_tip[0]))
    if ang_folded < 0:
        ang_folded += 360.0
    r_arc = 105.0
    ax.plot([p_tip[0], p_tip[0] + r_arc + 18.0], [p_tip[1], p_tip[1]], color="#64748B", ls="-.", lw=0.95, zorder=2)
    ax.text(p_tip[0] + r_arc + 20.0, p_tip[1] - 4.0, r"$0^\circ$ ref.", fontsize=7.2, color="#64748B", va="top")
    fold_arc = Arc((p_tip[0], p_tip[1]), width=2 * r_arc, height=2 * r_arc,
                   angle=0.0, theta1=0.0, theta2=ang_folded - 4.0, color="#1D4ED8", lw=1.45, zorder=9)
    ax.add_patch(fold_arc)
    a1 = math.radians(ang_folded - 10.0)
    a2 = math.radians(ang_folded)
    ax.annotate(
        "",
        xy=(p_tip[0] + r_arc * math.cos(a2), p_tip[1] + r_arc * math.sin(a2)),
        xytext=(p_tip[0] + r_arc * math.cos(a1), p_tip[1] + r_arc * math.sin(a1)),
        arrowprops=dict(arrowstyle="-|>", color="#1D4ED8", lw=1.45, mutation_scale=10.5),
        zorder=10,
    )
    ax.text(p_tip[0] + 62.0, p_tip[1] + 95.0, r"$\theta = 150^\circ$", fontsize=8.3, fontweight="bold", color="#1D4ED8")

    # Resisting moment M_0 MUST point CLOCKWISE (opposing upward CCW wing folding)
    m_cx, m_cy, m_rad = 18.0, 505.0, 68.0
    m_arc_patch = Arc((m_cx, m_cy), width=2 * m_rad, height=2 * m_rad,
                      angle=0.0, theta1=52.0, theta2=142.0, color="#6D28D9", lw=1.5, zorder=10)
    ax.add_patch(m_arc_patch)
    # Arrowhead at clockwise end (theta1 = 52 deg, moving clockwise from 64 deg -> 50 deg)
    ma1 = math.radians(64.0)
    ma2 = math.radians(50.0)
    ax.annotate(
        "",
        xy=(m_cx + m_rad * math.cos(ma2), m_cy + m_rad * math.sin(ma2)),
        xytext=(m_cx + m_rad * math.cos(ma1), m_cy + m_rad * math.sin(ma1)),
        arrowprops=dict(arrowstyle="-|>", color="#6D28D9", lw=1.5, mutation_scale=11.0),
        zorder=11,
    )
    ax.text(m_cx - 65.0, m_cy + 78.0, r"$M_0 = 1\ \mathrm{N{\cdot}m}$ (resisting)",
            fontsize=7.8, color="#6D28D9", fontweight="bold", ha="center")
    ax.text(98, 468, "Compact outer-wing\nbox contour", fontsize=7.4, color="#1D4ED8", ha="left")
    ax.annotate("", xy=(95, 558), xytext=(116, 498), arrowprops=dict(arrowstyle="->", color="#60A5FA", lw=0.9))

    ax.text(0.03, 0.97, r"Target folded ($\theta = 150^\circ$)", transform=ax.transAxes,
            fontsize=8.1, fontweight="bold", color="#0F172A", va="top",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.75))

    # Full L0-L5 + contour legend below both plots
    handles = [
        Line2D([0], [0], color="#1E293B", lw=2.0, label="Inner wing skin / contour"),
        Line2D([0], [0], color="#1D4ED8", lw=2.0, label="Outer wing skin / contour"),
        Line2D([0], [0], color="#60A5FA", lw=1.1, ls="--", label="Outer-wing box outline"),
        Line2D([0], [0], color="#B45309", lw=1.4, ls=":", label="Skin cut"),
        Line2D([0], [0], color=BODY_COLORS["L0"], lw=2.0, label="L0 (driven)"),
        Line2D([0], [0], color=BODY_COLORS["L1"], lw=2.0, label="L1"),
        Line2D([0], [0], color=BODY_COLORS["L2"], lw=2.0, label="L2"),
        Line2D([0], [0], color=BODY_COLORS["L3"], lw=2.0, label="L3"),
        Line2D([0], [0], color=BODY_COLORS["L4"], lw=2.0, label="L4"),
        Line2D([0], [0], color=BODY_COLORS["L5"], lw=2.0, label="L5"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#1E293B",
               markersize=5.2, markeredgewidth=1.35, label="Revolute joint"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=4, frameon=False, columnspacing=1.2)
    save_fig(fig, "Fig_1")


# =============================================================================
# FIG. 2: EAAI 2025/2026 Framework Architecture w/ Zoned Backdrops & Micro-Schematics
# =============================================================================
def make_fig2():
    fig, ax = plt.subplots(figsize=(12.2, 5.9))
    ax.set_xlim(-1.0, 117.5)
    ax.set_ylim(-0.5, 56.5)
    ax.axis("off")

    def zone_bg(x, y, w, h, title, fc, ec, tc, hdr_align="right"):
        bg = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
                            facecolor=fc, edgecolor=ec, linewidth=0.95, ls="-", alpha=0.88, zorder=1)
        ax.add_patch(bg)
        hw = len(title) * 0.50 + 2.6
        hx = (x + w - hw - 1.2) if hdr_align == "right" else (x + 1.2)
        hdr = FancyBboxPatch((hx, y + h - 2.1), hw, 2.25,
                             boxstyle="round,pad=0.12,rounding_size=0.55",
                             facecolor="white", edgecolor=ec, linewidth=0.85, zorder=2)
        ax.add_patch(hdr)
        ax.text(hx + hw / 2, y + h - 0.98, title, ha="center", va="center",
                fontsize=7.0, fontweight="bold", color=tc, zorder=3)

    def node(x, y, w, h, title, sub="", fc="#FFFFFF", ec="#334155", lw=1.05, tc="#0F172A", title_fs=7.7, sub_fs=6.8, text_xc=None):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.22,rounding_size=0.85",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(p)
        tx = x + w / 2 if text_xc is None else text_xc
        if sub:
            ax.text(tx, y + h * 0.69, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=tc, zorder=4)
            ax.text(tx, y + h * 0.30, sub, ha="center", va="center",
                    fontsize=sub_fs, color="#334155", linespacing=1.18, zorder=4)
        else:
            ax.text(tx, y + h / 2, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=tc, linespacing=1.2, zorder=4)

    def diamond(cx, cy, hw, hh, text, fc="#FFFFFF", ec="#B45309", fs=7.2):
        poly = Polygon([[cx, cy + hh], [cx + hw, cy], [cx, cy - hh], [cx - hw, cy]],
                       closed=True, facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=4)
        ax.add_patch(poly)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="#0F172A", linespacing=1.1, zorder=5)

    def ortho_arrow(pts, color="#334155", lw=1.2, ls="-"):
        for i in range(len(pts) - 2):
            ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                    color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=2)
        p0, p1 = pts[-2], pts[-1]
        arr = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9.5,
                              color=color, linewidth=lw, linestyle=ls, zorder=6)
        ax.add_patch(arr)

    def tag(x, y, txt, color="#1E293B", fs=6.8, bold=True):
        ax.text(x, y, txt, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color=color,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.95), zorder=7)

    # Top ribbon: Outer Search Loop
    outer_box = FancyBboxPatch((0.8, 49.5), 107.2, 5.2, boxstyle="round,pad=0.22,rounding_size=0.9",
                               facecolor="#E2E8F0", edgecolor="#475569", linewidth=1.05, zorder=2)
    ax.add_patch(outer_box)
    ax.text(54.4, 52.1,
            r"Outer Search Loop ($t < T_{\max}^{\mathrm{search}} = 300\ \mathrm{s}$): sample unseen topology $T \in \mathcal{T}_{\mathrm{test}}$ and target $(\theta_{\mathrm{target}}, H)$ within bays $\Omega_G, \Omega_W$",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A", zorder=4)

    # Soft zoned containers (Lee et al. 2025 / Chen et al. 2026 visual language)
    zone_bg(0.8, 33.4, 44.2, 13.8, "1. Proposal & Projection", "#EFF6FF", "#93C5FD", "#1E3A8A", hdr_align="right")
    zone_bg(47.2, 33.4, 60.8, 13.8, "2. Verification & Archive", "#ECFDF5", "#6EE7B7", "#065F46", hdr_align="left")
    zone_bg(0.8, 4.8, 41.8, 23.2, "3. Failure-Conditioned Repair Pool", "#FFFBEB", "#FCD34D", "#92400E", hdr_align="right")
    zone_bg(69.2, 4.8, 39.0, 24.6, "4. Prediction & Budget Gate", "#F5F3FF", "#C4B5FD", "#4C1D95", hdr_align="left")

    # ---- Zone 1 cards + micro-schematics ----
    node(1.6, 34.8, 21.0, 9.6,
         "Cold-Start CVAE",
         "Slot-aligned GAT + CVAE\n" + r"$\hat{\mathbf{q}}_{\mathrm{cold}} \sim D_\theta(\mathbf{z}, E_\psi(T,\mathbf{c}))$",
         fc="#FFFFFF", ec="#1E3A8A", lw=1.15, tc="#1E3A8A", text_xc=9.4, title_fs=7.6)
    # Mini 4-node graph + hourglass inset on right edge of card 1
    gx, gy = [18.0, 20.8, 18.0, 20.8], [41.8, 41.8, 39.0, 39.0]
    for a, b in [(0,1),(0,2),(1,3),(2,3),(0,3)]:
        ax.plot([gx[a], gx[b]], [gy[a], gy[b]], color="#60A5FA", lw=0.85, zorder=4)
    ax.scatter(gx, gy, s=15, color=["#1E3A8A","#D32F2F","#0F766E","#0284C7"], zorder=5)
    ax.add_patch(Polygon([[17.6, 37.6],[21.2, 37.6],[20.1, 36.6],[18.7, 36.6]], closed=True, fc="#DBEAFE", ec="#1E3A8A", lw=0.7, zorder=4))
    ax.add_patch(Polygon([[18.7, 36.4],[20.1, 36.4],[21.2, 35.4],[17.6, 35.4]], closed=True, fc="#BFDBFE", ec="#1E3A8A", lw=0.7, zorder=4))

    node(24.6, 34.8, 19.6, 9.6,
         "Barrier SVD Projection",
         r"$L(\boldsymbol{\alpha})\mathbf{x}=\mathbf{r},\ \mathbf{x}=\mathbf{x}_p+\mathbf{N}\boldsymbol{\zeta}$" + "\nInterior barrier " + r"$\mathbf{M}\boldsymbol{\zeta}<\mathbf{d}$",
         fc="#FFFFFF", ec="#334155", lw=1.1, text_xc=32.2, title_fs=7.5)
    # Mini convex polyhedron Mz<h + projected point inset
    ax.add_patch(Polygon([[40.4, 41.6],[43.2, 42.6],[43.6, 38.0],[40.7, 37.2]], closed=True, fc="#E0F2FE", ec="#0284C7", lw=0.85, zorder=4))
    ax.scatter([39.8, 41.9], [42.8, 40.1], s=14, color=["#DC2626","#0F766E"], zorder=5)
    ax.annotate("", xy=(41.8, 40.3), xytext=(39.9, 42.6), arrowprops=dict(arrowstyle="-|>", color="#0284C7", lw=0.9, mutation_scale=7), zorder=5)

    # ---- Zone 2 cards ----
    node(48.2, 34.8, 17.5, 9.6,
         "Coarse Kinematic Scan",
         r"$\Delta\phi_{\mathrm{drive}} = 2^\circ$, 5-pair check" + "\nOutput state " + r"$\mathbf{s}$ (clear / hit)",
         fc="#FFFFFF", ec="#0F766E", lw=1.1, tc="#0F766E")

    node(70.6, 34.8, 17.2, 9.6,
         "Dense Verification",
         r"$\Delta\phi_{\mathrm{drive}} = 0.25^\circ$, 5-pair" + "\n& equilibrium metrics",
         fc="#FFFFFF", ec="#0F766E", lw=1.1, tc="#0F766E")

    node(90.8, 34.8, 16.0, 9.6,
         "Posterior Audit",
         "Relative rotation & min-\nchain check " + r"$\rightarrow$ Archive $\mathcal{A}$",
         fc="#FFFFFF", ec="#065F46", lw=1.25, tc="#065F46")

    # Arrows along top pipeline (avoid Zone 1 right-aligned header!)
    ortho_arrow([(8.8, 49.5), (8.8, 44.7)], color="#334155")
    ortho_arrow([(22.8, 39.6), (24.4, 39.6)], color="#1E3A8A")
    ortho_arrow([(44.4, 39.6), (48.0, 39.6)], color="#334155")
    ortho_arrow([(65.9, 39.6), (70.4, 39.6)], color="#0F766E", lw=1.35)
    tag(68.1, 41.5, "Pass", color="#0F766E")
    ortho_arrow([(88.0, 39.6), (90.6, 39.6)], color="#065F46", lw=1.35)

    # ---- Decision diamond cleanly centered below Coarse Scan ----
    diamond(56.0, 22.4, 6.8, 3.85, "Repair\nbranch?", fc="#FFFBEB", ec="#B45309")
    ortho_arrow([(56.0, 34.6), (56.0, 26.45)], color="#B45309", lw=1.25)
    tag(53.0, 31.3, "Coarse fail", color="#991B1B")

    # ---- Zone 3 cards + mini-schematics ----
    node(1.6, 16.8, 17.0, 8.2,
         "Failure-Witness Extraction",
         "Blocked parent, contact\nwitness & motion prefix",
         fc="#FFFFFF", ec="#B45309", lw=1.05, tc="#92400E")

    node(20.8, 16.8, 20.6, 8.2,
         "Conditioned CVAE Repair",
         r"Generate pool $\mathcal{P}=\{\hat{\mathbf{q}}_m\}$" + "\n& barrier-SVD project",
         fc="#FFFFFF", ec="#B45309", lw=1.15, tc="#92400E", text_xc=28.8)
    ax.scatter([38.0, 39.2, 40.0, 38.4, 39.8, 39.0], [22.2, 21.6, 22.6, 19.6, 19.3, 20.6],
               s=[14, 14, 24, 12, 12, 14], color=["#F59E0B","#F59E0B","#0F766E","#94A3B8","#94A3B8","#F59E0B"], zorder=5)

    node(20.8, 5.8, 20.6, 8.2,
         r"Pre-Scan Ordering ($P_{\phi_a}$)",
         r"Rank $\mathcal{P}$ prior to scan," + "\n" + r"compute $\mathbf{u}_{\mathrm{pool}}$, pick $\mathbf{q}^*$",
         fc="#FFFFFF", ec="#B45309", lw=1.1, tc="#92400E", text_xc=28.8)
    for bi, bh in enumerate([3.8, 2.8, 1.9, 1.1]):
        ax.add_patch(mpatches.Rectangle((37.4 + bi * 0.9, 7.1), 0.65, bh, fc="#D97706" if bi == 0 else "#FDE68A",
                               ec="#92400E", lw=0.5, zorder=5))

    # Arrows around Repair zone (enters top of Failure-Witness far left of right-aligned Zone 3 badge!)
    ortho_arrow([(49.0, 22.4), (47.4, 22.4), (47.4, 30.0), (10.1, 30.0), (10.1, 25.2)], color="#B45309")
    tag(29.8, 31.2, r"Yes ($b=\mathrm{local}$ parent)", color="#92400E")
    ortho_arrow([(18.8, 20.9), (20.6, 20.9)], color="#B45309")
    ortho_arrow([(31.1, 16.6), (31.1, 14.2)], color="#B45309")
    ortho_arrow([(41.6, 9.9), (45.7, 9.9), (45.7, 37.2), (48.0, 37.2)], color="#B45309", lw=1.2)
    ax.text(45.7, 15.8, r"Top $\mathbf{q}^*$" + "\n" + r"($b=\mathrm{repair}$)", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#FDE68A", lw=0.65, alpha=1.0), zorder=8)

    # ---- Zone 4 cards + micro-schematics ----
    node(70.2, 17.0, 21.4, 8.6,
         "Post-Coarse Predictor",
         r"$\hat{p}_\phi = P_\phi(Y^{(B_{\mathrm{full}})}=1 \mid \mathbf{q}, \mathbf{s}, b)$" + "\n3-fold OOF Platt (0.015 ms)",
         fc="#FFFFFF", ec="#005A9C", lw=1.2, tc="#005A9C", text_xc=78.4, title_fs=7.6)
    # Mini 24-unit MLP schematic cleanly right of text inside Predictor card
    mx_in = [88.0, 88.0, 88.0]
    my_in = [23.2, 21.3, 19.4]
    mx_hid = [89.4, 89.4, 89.4, 89.4]
    my_hid = [23.7, 22.1, 20.5, 18.9]
    for xi, yi in zip(mx_in, my_in):
        for xh, yh in zip(mx_hid, my_hid):
            ax.plot([xi, xh], [yi, yh], color="#93C5FD", lw=0.55, zorder=4)
    for xh, yh in zip(mx_hid, my_hid):
        ax.plot([xh, 90.8], [yh, 21.3], color="#3B82F6", lw=0.6, zorder=4)
    ax.scatter(mx_in, my_in, s=11, color="#64748B", zorder=5)
    ax.scatter(mx_hid, my_hid, s=11, color="#005A9C", zorder=5)
    ax.scatter([90.8], [21.3], s=18, color="#0F766E", zorder=5)

    node(70.2, 5.8, 21.4, 8.6,
         "Recall-Anchored Gate",
         r"Policy $B = \pi(I_\lambda(\mathbf{x}_b), b, \xi) \in \{0, 2, 5\}$" + "\n2-tier / 3-tier + 5% exploration",
         fc="#FFFFFF", ec="#C2410C", lw=1.2, tc="#9A3412", text_xc=79.1, title_fs=7.6, sub_fs=6.1)
    for ti, (th, col) in enumerate([(0.6, "#CBD5E1"), (2.1, "#FDBA74"), (3.9, "#C2410C")]):
        ax.add_patch(mpatches.Rectangle((87.9 + ti * 1.05, 7.2), 0.78, th, fc=col, ec="#7C2D12", lw=0.55, zorder=5))

    node(93.8, 17.0, 13.4, 8.6,
         "Local Continuation",
         r"Same-branch $\mathcal{R}(\mathbf{q}^*, B)$" + "\n" + r"($B=2$ or $B=5$ evals)",
         fc="#FFFFFF", ec="#C2410C", lw=1.15, tc="#9A3412")

    # Arrows inside Zone 4 & return loop
    ortho_arrow([(62.9, 21.4), (70.0, 21.4)], color="#1E3A8A", lw=1.25)
    tag(65.3, 25.4, "No / repair fail\n" + r"($b \in \{\mathrm{local},\mathrm{repair}\}$)", color="#1E3A8A", fs=6.0)

    ortho_arrow([(80.9, 16.8), (80.9, 14.6)], color="#005A9C", lw=1.25)
    ortho_arrow([(91.8, 10.1), (100.5, 10.1), (100.5, 16.8)], color="#C2410C", lw=1.25)
    tag(96.6, 7.3, "Admit ($B>0$):\nReduced (2) / Full (5)\n+ 5% exploration", color="#C2410C", fs=6.2)

    ortho_arrow([(98.5, 25.8), (98.5, 31.3), (79.2, 31.3), (79.2, 34.6)], color="#0F766E", lw=1.3)
    tag(89.5, 31.4, "Fast-scan pass", color="#0F766E")

    ortho_arrow([(107.4, 21.3), (112.4, 21.3), (112.4, 52.1), (108.3, 52.1)], color="#64748B", lw=1.15, ls="--")
    ax.text(112.4, 37.5, "Unqualified\n" + r"$\rightarrow$ Outer loop", ha="center", va="center",
            fontsize=6.1, color="#475569",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=1.0), zorder=8)

    ortho_arrow([(72.4, 5.6), (72.4, 1.8), (112.4, 1.8), (112.4, 52.1), (108.3, 52.1)], color="#005A9C", lw=1.35)
    ax.text(92.8, 1.8, r"Early skip ($B = 0$): free wall-clock budget returns directly to Outer Search Loop",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#005A9C",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=1.0), zorder=8)

    save_fig(fig, "Fig_2")


# =============================================================================
# FIG. 3: Cross-Topology Discovery Curves (Step) & 13 x 17 Topology Heatmap
# =============================================================================
def make_fig3(data: dict):
    t1_arms = data["table1"]["arms"]
    curves = data["fig3_discovery_curves"]
    topo_meta = data["table1"]["unseen_topology_metadata"]
    mat_dict = data["table1"]["topology_discovery_matrix_w1"]

    fig = plt.figure(figsize=(11.6, 5.0))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.48], wspace=0.28)

    # (a) True step curves Q(t)
    ax = fig.add_subplot(gs[0, 0])
    plot_specs = [
        ("reachability_flow", "Reachability-Flow", C["rf"], "-", 2.2, 10),
        ("reachability_local", "Reachability-Local", C["rl"], "-", 1.9, 9),
        ("neural_init_physics", "CVAE-Prior", C["nip"], "--", 1.75, 8),
        ("cvae", "Full CVAE", C["cvae"], "-.", 1.55, 7),
        ("always_flow", "Always-Flow", C["af"], "--", 1.65, 7),
        ("reg", "Reg-Prior", C["reg"], ":", 1.45, 6),
        ("cfm", "CFM", C["cfm"], ":", 1.45, 6),
        ("ddim", "DDIM-32", C["ddim"], ":", 1.45, 6),
        ("physics", "Physics-Only", C["phys"], "-", 1.75, 8),
    ]
    for k, lbl, col, ls, lw, zo in plot_specs:
        c = curves[k]
        if "step_t_s" in c:
            tx, qy = c["step_t_s"], c["step_Q"]
            ax.step(tx, qy, where="post", label=f"{lbl} ({qy[-1]})", color=col, ls=ls, lw=lw, zorder=zo)
            ax.scatter([tx[-1]], [qy[-1]], color=col, s=22, zorder=zo + 1)
        else:
            ax.step(c["t_s"], c["cum_Q"], where="post", label=f"{lbl} ({c['cum_Q'][-1]})", color=col, ls=ls, lw=lw, zorder=zo)
            ax.scatter([c["t_s"][-1]], [c["cum_Q"][-1]], color=col, s=22, zorder=zo + 1)

    style_ax(ax, grid_axis="both")
    add_panel_tag(ax, "(a)", x=-0.12, y=1.03)
    ax.set_xlim(0, 312)
    ax.set_ylim(0, 49)
    ax.set_xlabel("Search wall-clock time (s)")
    ax.set_ylabel("Cumulative qualified designs $Q(t)$ (12 runs)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.1)

    # (b) 13 methods x 17 unseen topologies discovery heatmap + exact sumU & unionU columns
    ax = fig.add_subplot(gs[0, 1])
    ordered = sorted(t1_arms, key=lambda r: (r["w1_300s"]["sumU"], r["w1_300s"]["Q"]), reverse=True)
    short_map = {
        "Physics-Only": "Physics-Only",
        "Manifold-CMA-ES": "Manifold-CMA-ES",
        "CFM": "CFM",
        "DDIM-32": "DDIM-32",
        "Reg-Prior": "Reg-Prior",
        "Decoupled (Static CVAE + Critic)": "Decoupled CVAE",
        "CVAE-Prior (Neural-Init + Physics)": "CVAE-Prior",
        "Random Critic": "Random Critic",
        "Always-Local": "Always-Local",
        "Full CVAE (Adaptive)": "Full CVAE",
        "Always-Flow": "Always-Flow",
        "Reachability-Local": "Reachability-Local",
        "Reachability-Flow": "Reachability-Flow",
    }

    role_ids = [m["role_id"] for m in topo_meta]
    mat = np.zeros((len(ordered), len(role_ids)), dtype=int)
    for r_i, arm in enumerate(ordered):
        ak = arm["arm_key"]
        for c_j, rid in enumerate(role_ids):
            mat[r_i, c_j] = mat_dict[ak][rid]

    im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=max(4, int(mat.max())))
    for r_i in range(mat.shape[0]):
        for c_j in range(mat.shape[1]):
            v = mat[r_i, c_j]
            if v > 0:
                txt_col = "white" if v >= 3 else "#0F172A"
                ax.text(c_j, r_i, str(v), ha="center", va="center", fontsize=6.9, color=txt_col, fontweight="bold")

    # Grid separators between cells & vertical separator after 6-link topology (#1)
    ax.set_xticks(np.arange(len(role_ids)))
    xt_labels = []
    for idx, m in enumerate(topo_meta, 1):
        prefix = "6L" if m["body_count"] == 6 else "8L"
        xt_labels.append(f"T{idx}\n({prefix})")
    ax.set_xticklabels(xt_labels, fontsize=6.4)
    ax.set_yticks(np.arange(len(ordered)))
    ax.set_yticklabels([short_map[a["name"]] for a in ordered], fontsize=7.6)

    ax.set_xticks(np.arange(-0.5, len(role_ids), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ordered), 1), minor=True)
    ax.grid(which="minor", color="#E2E8F0", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.axvline(0.5, color="#475569", lw=1.2, ls="--")

    # Right summary columns cleanly outside the 17-topology matrix (distinct per-run sumU vs global unionU!)
    ax.text(17.15, -0.82, r"$\Sigma U$", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F172A")
    ax.text(18.55, -0.82, r"$\cup U$", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F172A")
    for r_i, arm in enumerate(ordered):
        su = arm["w1_300s"]["sumU"]
        uu = arm["w1_300s"]["unionU"]
        b = arm["arm_key"] == "reachability_flow"
        ax.text(17.15, r_i, str(su), ha="center", va="center", fontsize=7.4,
                fontweight="bold" if b else "normal", color=C["rf"] if b else "#0F172A")
        ax.text(18.55, r_i, f"{uu}/17", ha="center", va="center", fontsize=7.1,
                fontweight="bold" if b else "normal", color=C["rf"] if b else "#475569")

    ax.set_xlim(-0.5, 19.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Unseen test topologies ordered by link count and ground/wing degree (12 runs / arm)")
    add_panel_tag(ax, "(b)", x=-0.16, y=1.05)

    save_fig(fig, "Fig_3")


# =============================================================================
# FIG. 4: Projection Ablation, Separated Pool Feasibility & Unified 300 s Decomposition
# =============================================================================
def make_fig4(data: dict):
    t2 = data["table2"]["methods"]
    f4 = data["fig4_data"]

    fig = plt.figure(figsize=(11.6, 4.0))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.15, 1.05], wspace=0.35)

    # (a) Constraint projection
    ax = fig.add_subplot(gs[0, 0])
    m_labels = ["Raw\noutput", "No-barrier\nLS", "Single-prec.\nSVD", "Double-prec.\nbarrier SVD"]
    x = np.arange(len(t2))
    p50 = [m["post_p50_mm"] for m in t2]
    p95 = [m["post_p95_mm"] for m in t2]
    qual_emit = [100.0 * m["qualified_of_emitted"] for m in t2]
    qual_prop = [100.0 * m["qualified_of_proposals"] for m in t2]

    ax.bar(x - 0.16, p50, width=0.30, color=C["rf"], alpha=0.88, label="Post-proj. median (mm)")
    ax.bar(x + 0.16, p95, width=0.30, color="#93C5FD", edgecolor=C["rf"], lw=0.8, label="Post-proj. P95 (mm)")
    ax.set_yscale("log")
    ax.set_ylim(1e-14, 1e5)
    ax.axhline(1e-3, color="#D97706", ls="--", lw=1.0, label="Eng. tol. ($10^{-3}$ mm)")
    ax.axhline(1e-12, color="#00897B", ls=":", lw=1.1, label="Strict ($10^{-12}$ mm)")

    for i, (qe, qp, p9) in enumerate(zip(qual_emit, qual_prop, p95)):
        y_txt = max(p9 * 4.5, 2.5e-11)
        if 1e-6 < y_txt < 2.2e-3:
            y_txt = 2.2e-3
        ax.text(x[i], y_txt, f"Emit: {qe:.2f}%\nAll: {qp:.2f}%", ha="center", va="bottom",
                fontsize=6.4, fontweight="bold", color="#0F172A")

    style_ax(ax, grid_axis="y")
    add_panel_tag(ax, "(a)", x=-0.17, y=1.04)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=7.0)
    ax.set_ylabel("Closure residual (mm, log scale)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.3)

    # (b) Cleanly split sub-panels inside panel (b): Left = Pool feas jump (5%->35%), Right = Post-continuation total eval time
    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], width_ratios=[0.72, 1.28], wspace=0.62)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    rep = f4["oracle_repair_pools"]
    ax_b1.bar([0, 1], [100 * rep["pre_feasible_rate"], 100 * rep["post_feasible_rate"]],
              width=0.58, color=["#94A3B8", C["rl"]], edgecolor="#1E293B", lw=0.8)
    ax_b1.text(0, 100 * rep["pre_feasible_rate"] + 1.5, "5.0%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax_b1.text(1, 100 * rep["post_feasible_rate"] + 1.5, "35.0%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C["rl"])
    ax_b1.set_xticks([0, 1])
    ax_b1.set_xticklabels(["Before\ncont.", "After\ncont."], fontsize=7.1)
    ax_b1.set_ylim(0, 46)
    ax_b1.set_ylabel("Repair-pool feasibility (%)")
    style_ax(ax_b1, grid_axis="y")
    add_panel_tag(ax_b1, "(b)", x=-0.38, y=1.04)

    ax_b2 = fig.add_subplot(gs_b[0, 1])
    pos_c, neg_c = rep["pos_costs_s"], rep["neg_costs_s"]
    bp = ax_b2.boxplot(
        [neg_c, pos_c], positions=[0, 1], widths=0.48, patch_artist=True, showfliers=False,
        medianprops=dict(color="#0F172A", lw=1.7), whiskerprops=dict(color="#475569", lw=1.0), capprops=dict(color="#475569", lw=1.0),
    )
    bp["boxes"][0].set(facecolor="#CBD5E1", edgecolor="#475569", lw=1.0)
    bp["boxes"][1].set(facecolor="#BFDBFE", edgecolor=C["rf"], lw=1.15)
    rng = np.random.default_rng(42)
    ax_b2.scatter(rng.normal(0, 0.06, len(neg_c)), neg_c, s=6, alpha=0.25, color="#64748B", zorder=2)
    ax_b2.scatter(rng.normal(1, 0.05, len(pos_c)), pos_c, s=14, alpha=0.75, color=C["rf"], zorder=4)
    ax_b2.set_yscale("log")
    ax_b2.set_ylim(0.05, 85)
    ax_b2.set_xlim(-0.55, 1.55)
    ax_b2.set_xticks([0, 1])
    ax_b2.set_xticklabels([f"Failed\n(n={len(neg_c)})", f"Qualified\n(n={len(pos_c)})"], fontsize=7.2)
    ax_b2.set_ylabel("Total eval time (s)")
    style_ax(ax_b2, grid_axis="y")
    ax_b2.annotate(f"Med: {rep['neg_median_s']:.2f} s", xy=(0, rep["neg_median_s"]), xytext=(-0.45, 3.8),
                   fontsize=7.0, color="#334155", arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8))
    ax_b2.annotate(f"Med: {rep['pos_median_s']:.2f} s\n({rep['median_cost_ratio']:.1f}× higher)",
                   xy=(1, rep["pos_median_s"]), xytext=(-0.45, 29.0),
                   fontsize=7.0, fontweight="bold", color=C["rf"], arrowprops=dict(arrowstyle="->", color=C["rf"], lw=0.9))

    # (c) Unified 300 s breakdown using true measured_refine_at300_s + gating/residual overhead
    ax = fig.add_subplot(gs[0, 2])
    decomp = f4["wall_clock_decomposition"]
    arm_lbls = ["Full\nCVAE", "Always-\nFlow", "CVAE-\nPrior", "Reach.-\nLocal", "Reach.-\nFlow"]
    x = np.arange(len(decomp))

    ref_meas = np.array([d["window_300s_mean_s"]["measured_refine_at300_s"] for d in decomp])
    ref_span = np.array([d["window_300s_mean_s"]["op_spans_300s"]["refine_path_s"] for d in decomp])
    ref_overhead = np.maximum(0.0, ref_span - ref_meas)
    op_coarse = np.array([d["window_300s_mean_s"]["op_spans_300s"]["coarse_path_s"] for d in decomp])
    op_dense = np.array([d["window_300s_mean_s"]["op_spans_300s"]["dense_path_s"] for d in decomp])
    op_guide = np.array([d["window_300s_mean_s"]["op_spans_300s"]["guide_and_proposal_s"] for d in decomp])
    op_init = np.array([d["window_300s_mean_s"]["op_spans_300s"]["init_and_precheck_s"] for d in decomp])
    op_other = np.array([d["window_300s_mean_s"]["op_spans_300s"]["other_ops_s"] for d in decomp])

    w = 0.56
    ax.bar(x, ref_meas, width=w, color=C["af"], alpha=0.88, label="Local continuation")
    b = ref_meas.copy()
    ax.bar(x, op_coarse, width=w, bottom=b, color=C["rf"], alpha=0.88, label="Coarse scan")
    b = b + op_coarse
    ax.bar(x, op_dense, width=w, bottom=b, color=C["rl"], alpha=0.88, label="Dense verify & audit")
    b = b + op_dense
    ax.bar(x, op_guide, width=w, bottom=b, color=C["nip"], alpha=0.88, label="Generator & SVD proj.")
    b = b + op_guide
    ax.bar(x, op_init + op_other + ref_overhead, width=w, bottom=b, color=C["cvae"], alpha=0.82,
           label="Init, gating & residual overhead")

    for i, rs in enumerate(ref_meas):
        ax.text(x[i], rs / 2.0, f"{100 * rs / 300.0:.0f}%", ha="center", va="center",
                fontsize=7.3, fontweight="bold", color="white")

    style_ax(ax, grid_axis="y")
    add_panel_tag(ax, "(c)", x=-0.17, y=1.04)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_lbls, fontsize=7.1)
    ax.set_ylim(0, 365)
    ax.set_ylabel("Mean 300 s operation-span split (s)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.2)

    save_fig(fig, "Fig_4")


# =============================================================================
# FIG. 5: Separated ROC/PR-AUC, Flow-CI Trade-off, & Dual-Stream Replay
# =============================================================================
def make_fig5(data: dict):
    t3 = data["table3"]

    fig = plt.figure(figsize=(11.8, 4.15))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.05, 1.15], wspace=0.33)

    # (a) Split sub-axes cleanly for ROC-AUC (0.50 baseline) vs PR-AUC (4.15% / 2.71% base rates)
    gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], wspace=0.54)
    seeds = ["42", "1024", "2025"]
    pre_roc = [t3["pre_scan"]["per_seed"][s]["roc_auc"] for s in seeds]
    post_roc = [t3["post_coarse"]["per_seed"][s]["roc_auc"] for s in seeds]
    pre_pr = [t3["pre_scan"]["per_seed"][s]["pr_auc"] for s in seeds]
    post_pr = [t3["post_coarse"]["per_seed"][s]["pr_auc"] for s in seeds]

    # ROC subplot
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    vals_roc = [pre_roc, post_roc]
    ax_a1.bar([0, 1], [np.mean(pre_roc), np.mean(post_roc)], yerr=[np.std(pre_roc, ddof=1), np.std(post_roc, ddof=1)],
              width=0.58, capsize=3, color=["#94A3B8", C["rf"]], edgecolor="#1E293B", lw=0.8)
    for gi, vv in enumerate(vals_roc):
        ax_a1.scatter([gi - 0.08, gi, gi + 0.08], vv, s=16, color="white", edgecolor="#0F172A", lw=0.9, zorder=5)
    ax_a1.text(0, np.mean(pre_roc) + 0.04, f"{np.mean(pre_roc):.3f}", ha="center", va="bottom", fontsize=7.0, color="#334155")
    ax_a1.text(1, np.mean(post_roc) + 0.02, f"{np.mean(post_roc):.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C["rf"])
    ax_a1.axhline(0.50, color="#64748B", ls=":", lw=1.0)
    ax_a1.text(0.5, 0.435, "Chance (0.50)", fontsize=6.4, color="#475569", ha="center",
               bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax_a1.set_xticks([0, 1])
    ax_a1.set_xticklabels(["Pre-\nscan", "Post-\ncoarse"], fontsize=7.2)
    ax_a1.set_ylim(0, 1.02)
    ax_a1.set_ylabel("ROC-AUC (20 holdout topo.)")
    style_ax(ax_a1, grid_axis="y")
    add_panel_tag(ax_a1, "(a)", x=-0.38, y=1.04)

    # PR-AUC subplot (honest positive base rates 4.15% pool vs 2.71% post-coarse!)
    ax_a2 = fig.add_subplot(gs_a[0, 1])
    vals_pr = [pre_pr, post_pr]
    ax_a2.bar([0, 1], [np.mean(pre_pr), np.mean(post_pr)], yerr=[np.std(pre_pr, ddof=1), np.std(post_pr, ddof=1)],
              width=0.58, capsize=3, color=["#94A3B8", C["rf"]], edgecolor="#1E293B", lw=0.8)
    for gi, vv in enumerate(vals_pr):
        ax_a2.scatter([gi - 0.08, gi, gi + 0.08], vv, s=16, color="white", edgecolor="#0F172A", lw=0.9, zorder=5)
    ax_a2.text(0, np.mean(pre_pr) + 0.012, f"{np.mean(pre_pr):.3f}", ha="center", va="bottom", fontsize=7.0, color="#334155")
    ax_a2.text(1, np.mean(post_pr) + 0.012, f"{np.mean(post_pr):.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C["rf"])
    ax_a2.plot([-0.4, 0.4], [0.0415, 0.0415], color="#64748B", ls=":", lw=1.1)
    ax_a2.plot([0.6, 1.4], [0.0271, 0.0271], color=C["rf"], ls=":", lw=1.1)
    ax_a2.text(0.0, 0.010, "4.15%", ha="center", fontsize=6.1, color="#0F172A")
    ax_a2.text(1.0, 0.010, "2.71%", ha="center", fontsize=6.1, color="white", fontweight="bold")
    ax_a2.set_xticks([0, 1])
    ax_a2.set_xticklabels(["Pre-\nscan", "Post-\ncoarse"], fontsize=7.2)
    ax_a2.set_ylim(0, 0.165)
    ax_a2.set_ylabel("PR-AUC (dotted: base)")
    style_ax(ax_a2, grid_axis="y")

    # (b) Trade-off curve WITH 95% confidence band on ALL 3 branches (incl. Flow!) + 2-tier & 3-tier points
    ax = fig.add_subplot(gs[0, 1])
    curves42 = t3["continuous_tradeoff_curves"]["42"]
    for bkey, lbl, col, ls in [
        ("local", "Local branch (95% CI)", C["rl"], "-"),
        ("all", "Pooled (95% CI)", C["rf"], "-"),
        ("flow", "Repair branch (95% CI)", C["nip"], "--"),
    ]:
        pts = curves42[bkey]
        rx = [100.0 * p["target_recall"] for p in pts]
        sy = [100.0 * p["wasted_time_saved_ratio"] for p in pts]
        lo = [100.0 * p["ci_low"] for p in pts]
        hi = [100.0 * p["ci_high"] for p in pts]
        ax.plot(rx, sy, color=col, ls=ls, lw=1.8, label=lbl, zorder=4)
        ax.fill_between(rx, lo, hi, color=col, alpha=0.13, zorder=2)

    # Mark frozen operating points: 2-tier Local 90%, and 3-tier Repair 90%
    g_loc90 = t3["gate"]["local"]["0.9"]["anchor_seed42"]
    g_flw90 = t3["gate"]["flow"]["0.9"]["anchor_seed42"]
    ax.scatter([90.0], [100.0 * g_loc90["wasted_seconds_saved_ratio"]], s=48, color="white", edgecolor=C["rl"], lw=1.7, marker="o", zorder=7)
    ax.scatter([90.0], [100.0 * g_flw90["wasted_seconds_saved_ratio"]], s=52, color="white", edgecolor=C["nip"], lw=1.7, marker="D", zorder=7)
    ax.annotate("Local branch (90%, $\\tau=0.0145$):\n58.7% saved", xy=(90.0, 58.7), xytext=(52.0, 41.0),
                fontsize=6.7, fontweight="bold", color=C["rl"], arrowprops=dict(arrowstyle="->", color=C["rl"], lw=0.9))
    ax.annotate("Repair branch (90%, $\\tau=0.0188$):\n35.2% saved", xy=(90.0, 35.2), xytext=(52.0, 14.0),
                fontsize=6.7, fontweight="bold", color="#B45309", arrowprops=dict(arrowstyle="->", color=C["nip"], lw=0.9))

    style_ax(ax, grid_axis="both")
    add_panel_tag(ax, "(b)", x=-0.16, y=1.04)
    ax.set_xlim(50, 101.5)
    ax.set_ylim(0, 95)
    ax.set_xlabel("Static calibration retention target (%)")
    ax.set_ylabel("Wasted refinement time saved (%)")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.6)

    # (c) Clean stacked sub-panels (ZERO dual-Y, ZERO inset!) comparing descriptive policies across Local & Repair streams
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], hspace=0.45)
    s3_loc = t3["stage3_streaming_replay"]["reachability_local"]["strategies"]
    s3_flw = t3["stage3_streaming_replay"]["reachability_flow"]["strategies"]

    def pick_strat(entries, name, scope="both", levels=None):
        for e in entries:
            if e["strategy"] == name and e["scope"] == scope and e["levels"] == levels:
                return e
        return None

    labels_clean = ["Full\nCritic", "S0\n(Rand)", "S1\n(Rank)", "P/C\n(E/t)", "S2\n(Recall)", "S3\n(Cost)"]
    strat_specs = [
        ("FullCritic", "both", None),
        ("S0", "both", None),
        ("S1", "both", None),
        ("P_over_C", "both", None),
        ("S2", "both", None),  # levels filled per stream
        ("S3", "both", None),
    ]

    for sub_i, (entries, lvl, title_lbl, panel_y, is_bottom) in enumerate([
        (s3_loc, 2, "Local replay (6 × 300 s streams)", 44, False),
        (s3_flw, 3, "Repair replay (8 × 35.3 s streams)", 5.6, True),
    ]):
        ax_c = fig.add_subplot(gs_c[sub_i, 0])
        items = []
        for sname, sc, _ in strat_specs:
            lv = lvl if sname in ("S2", "S3") else None
            items.append(pick_strat(entries, sname, sc, lv))
        x = np.arange(len(items))
        qv = [it["Q"] for it in items]
        rfv = [it["refine_s"] for it in items]
        cols = ["#94A3B8", "#94A3B8", "#94A3B8", "#94A3B8", C["rf"], C["rl"]]
        ax_c.bar(x, qv, width=0.55, color=cols, edgecolor="#1E293B", lw=0.75)
        for i, (q_val, r_val) in enumerate(zip(qv, rfv)):
            ax_c.text(x[i], q_val + panel_y * 0.03, f"Q={q_val}\n({r_val:.0f} s)", ha="center", va="bottom",
                      fontsize=6.0, fontweight="bold" if i == 4 else "normal", color="#0F172A", linespacing=1.05)
        ax_c.set_ylim(0, panel_y)
        ax_c.set_xticks(x)
        ax_c.set_xticklabels(labels_clean if is_bottom else [""] * len(labels_clean), fontsize=6.6)
        ax_c.set_ylabel("Qualified $Q$")
        style_ax(ax_c, grid_axis="y")
        ax_c.text(0.02, 0.96, title_lbl, transform=ax_c.transAxes, fontsize=6.8, fontweight="bold",
                  color="#334155", va="top", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CBD5E1", lw=0.6))
        if sub_i == 0:
            add_panel_tag(ax_c, "(c)", x=-0.18, y=1.08)

    save_fig(fig, "Fig_5")


# =============================================================================
# FIG. 6: Dual-Track Online Paired Gains (Flow + Local), 300 s Sims & Budget Transfer
# =============================================================================
def make_fig6(data: dict):
    t4 = data["table4"]
    rf_pair = t4["paired_tests"]["reachability_flow"]
    rl_pair = t4["paired_tests"]["reachability_local"]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.15), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0], "wspace": 0.34})

    # (a) Paired ΔQ@300 s across all 21 runs for BOTH Reachability-Flow and Reachability-Local + task grouping shading
    ax = axes[0]
    runs_rf = rf_pair["track1"]["per_run"] + rf_pair["track2"]["per_run"]
    runs_rl = rl_pair["track1"]["per_run"] + rl_pair["track2"]["per_run"]
    dq_rf = [r["delta_Q"] for r in runs_rf]
    dq_rl = [r["delta_Q"] for r in runs_rl]
    x = np.arange(len(dq_rf))
    w = 0.38

    # Subtle alternating task-group shading across 7 task triplets (indices 0..2, 3..5, ..., 18..20)
    for gi in range(0, 21, 3):
        if (gi // 3) % 2 == 0:
            ax.axvspan(gi - 0.48, gi + 2.48, color="#F1F5F9", alpha=0.85, zorder=0)

    ax.bar(x - w / 2, dq_rf, width=w, color=C["rf"], edgecolor="#0F172A", lw=0.55, alpha=0.92,
           label="Reachability-Flow vs. Always-Flow", zorder=3)
    ax.bar(x + w / 2, dq_rl, width=w, color=C["rl"], edgecolor="#0F172A", lw=0.55, alpha=0.85,
           label="Reachability-Local vs. CVAE-Prior", zorder=3)
    ax.axhline(0, color="#1E293B", lw=0.95, zorder=4)
    ax.axvline(11.5, color="#334155", ls="--", lw=1.1, zorder=4)

    ax.text(5.2, 4.38, "Track 1 (n=12)\nFlow ΔQ=+14, Local ΔQ=+4", ha="center", va="top",
            fontsize=6.7, fontweight="bold", color=C["rf"],
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#BFDBFE", lw=0.7))
    ax.text(16.7, 4.38, "Track 2 (n=9)\nFlow ΔQ=+9, Local ΔQ=+5", ha="center", va="top",
            fontsize=6.7, fontweight="bold", color=C["rl"],
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#B2DFDB", lw=0.7))

    tick_pos = [1, 4, 7, 10, 13, 16, 19]
    tick_lbl = ["120°\n320", "140°\n260", "150°\n260", "150°\n320", "125°\n290", "145°\n280", "155°\n300"]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, fontsize=6.8)
    ax.set_xlim(-0.8, 21.3)
    ax.set_ylim(-3.8, 4.65)
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3, 4])
    ax.set_ylabel(r"Paired gain $\Delta Q_{300}$")
    ax.set_xlabel("Matched runs grouped by task (fold angle / bay height mm)")
    style_ax(ax, grid_axis="y")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.5)
    add_panel_tag(ax, "(a)", x=-0.13, y=1.04)

    # (b) Window-matched 300 s throughput: Q_300 vs mean physical simulations INSIDE 300 s window
    ax = axes[1]
    t1_lookup = {a["arm_key"]: a for a in data["table1"]["arms"]}
    pts_t1 = [
        ("Physics-Only", t1_lookup["physics"]["w1_300s"]["mean_sims_at300"], t1_lookup["physics"]["w1_300s"]["Q"], C["phys"], "o", (-34, 8)),
        ("Full CVAE", t1_lookup["cvae"]["w1_300s"]["mean_sims_at300"], t1_lookup["cvae"]["w1_300s"]["Q"], C["cvae"], "s", (8, 5)),
        ("Always-Flow", t1_lookup["always_flow"]["w1_300s"]["mean_sims_at300"], t1_lookup["always_flow"]["w1_300s"]["Q"], C["af"], "o", (-26, -15)),
        ("CVAE-Prior", t1_lookup["neural_init_physics"]["w1_300s"]["mean_sims_at300"], t1_lookup["neural_init_physics"]["w1_300s"]["Q"], C["nip"], "^", (-8, 8)),
        ("Reach.-Local", t1_lookup["reachability_local"]["w1_300s"]["mean_sims_at300"], t1_lookup["reachability_local"]["w1_300s"]["Q"], C["rl"], "D", (8, -2)),
        ("Reach.-Flow", t1_lookup["reachability_flow"]["w1_300s"]["mean_sims_at300"], t1_lookup["reachability_flow"]["w1_300s"]["Q"], C["rf"], "*", (8, -3)),
    ]
    for lbl, sx, qy, col, mk, off in pts_t1:
        sz = 115 if mk == "*" else 44
        ax.scatter([sx], [qy], s=sz, color=col, marker=mk, edgecolor="#0F172A", lw=0.7, zorder=5)
        ax.annotate(lbl, xy=(sx, qy), xytext=off, textcoords="offset points",
                    fontsize=7.0, fontweight="bold" if lbl == "Reach.-Flow" else "normal", color=col)

    af_x = t1_lookup["always_flow"]["w1_300s"]["mean_sims_at300"]
    af_y = t1_lookup["always_flow"]["w1_300s"]["Q"]
    rf_x = t1_lookup["reachability_flow"]["w1_300s"]["mean_sims_at300"]
    rf_y = t1_lookup["reachability_flow"]["w1_300s"]["Q"]
    ax.annotate("", xy=(rf_x + 25, rf_y - 1.2), xytext=(af_x - 20, af_y + 1.0),
                arrowprops=dict(arrowstyle="->", color=C["rf"], lw=1.3, ls="--"))
    ax.text(1360, 36.8, "+45% $Q_{300}$\n−10% 300 s sims", fontsize=6.7, fontweight="bold", color=C["rf"],
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.9))

    style_ax(ax, grid_axis="both")
    add_panel_tag(ax, "(b)", x=-0.16, y=1.04)
    ax.set_xlim(1180, 2980)
    ax.set_ylim(2, 50)
    ax.set_xlabel("Mean simulations in 300 s window / run")
    ax.set_ylabel(r"Qualified designs $Q_{300}$ (Track 1)")

    # (c) Freed-budget evaluation transfer in 300 s across Track 1 & Track 2
    ax = axes[2]
    tr1_rf = t4["tracks"]["1"]["paired_summary"]["reachability_flow"]["release_transfer_at300"]
    tr2_rf = t4["tracks"]["2"]["paired_summary"]["reachability_flow"]["release_transfer_at300"]
    tr1_rl = t4["tracks"]["1"]["paired_summary"]["reachability_local"]["release_transfer_at300"]
    tr2_rl = t4["tracks"]["2"]["paired_summary"]["reachability_local"]["release_transfer_at300"]

    cats = ["Refinement\nsims", "Coarse\nscans", "Initial\nchecks"]
    x = np.arange(len(cats))
    w = 0.20
    v_rf1 = [tr1_rf["refinement_sims_at300"] / 12, tr1_rf["coarse_at300"] / 12, tr1_rf["initial_deployment_checks_at300"] / 12]
    v_rf2 = [tr2_rf["refinement_sims_at300"] / 9, tr2_rf["coarse_at300"] / 9, tr2_rf["initial_deployment_checks_at300"] / 9]
    v_rl1 = [tr1_rl["refinement_sims_at300"] / 12, tr1_rl["coarse_at300"] / 12, tr1_rl["initial_deployment_checks_at300"] / 12]
    v_rl2 = [tr2_rl["refinement_sims_at300"] / 9, tr2_rl["coarse_at300"] / 9, tr2_rl["initial_deployment_checks_at300"] / 9]

    ax.bar(x - 1.5 * w, v_rf1, width=w, color=C["rf"], label="Reach.-Flow (T1)")
    ax.bar(x - 0.5 * w, v_rf2, width=w, color="#60A5FA", edgecolor=C["rf"], lw=0.7, label="Reach.-Flow (T2)")
    ax.bar(x + 0.5 * w, v_rl1, width=w, color=C["rl"], label="Reach.-Local (T1)")
    ax.bar(x + 1.5 * w, v_rl2, width=w, color="#80CBC4", edgecolor=C["rl"], lw=0.7, label="Reach.-Local (T2)")

    ax.axhline(0, color="#1E293B", lw=0.95)
    style_ax(ax, grid_axis="y")
    add_panel_tag(ax, "(c)", x=-0.18, y=1.04)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.5)
    ax.set_ylim(-480, 175)
    ax.set_ylabel("Mean per-run $\\Delta$ evaluations (300 s)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.5)

    save_fig(fig, "Fig_6")


# =============================================================================
# FIG. 7: Mechanical Distributions (Unified Row Y-Limits, Clear Tick Spacing)
# =============================================================================
def make_fig7(data: dict):
    t5 = data["table5"]
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.4), gridspec_kw={"hspace": 0.38, "wspace": 0.28})

    metrics = [
        ("F_max_N", r"Peak joint reaction $F_{\max}$ (N)", (10.0, 1.5e4)),
        ("T_max_Nm", r"Peak drive torque $T_{\max}$ (N$\cdot$m)", (0.8, 125.0)),
        ("kappa_max", r"Velocity condition number $\kappa_{\max}$", (35.0, 2.2e4)),
    ]

    t1_arms = [
        ("physics", "Physics-Only", C["phys"]),
        ("cfm", "CFM", C["cfm"]),
        ("ddim", "DDIM-32", C["ddim"]),
        ("neural_init_physics", "CVAE-Prior", C["nip"]),
        ("always_flow", "Always-Flow", C["af"]),
        ("reachability_local", "Reach.-Local", C["rl"]),
        ("reachability_flow", "Reach.-Flow", C["rf"]),
    ]
    t2_arms = [
        ("neural_init_physics", "CVAE-Prior", C["nip"]),
        ("always_flow", "Always-Flow", C["af"]),
        ("reachability_local", "Reach.-Local", C["rl"]),
        ("reachability_flow", "Reach.-Flow", C["rf"]),
    ]

    tags = [["(a)", "(b)", "(c)"], ["(d)", "(e)", "(f)"]]
    rng = np.random.default_rng(2026)

    for row_i, (tr_key, arm_specs, row_lbl, rot) in enumerate([
        ("track1", t1_arms, "Track 1", 22),
        ("track2", t2_arms, "Track 2", 0),
    ]):
        raw = t5[tr_key]["raw_values_at300s"]
        bor4 = t5[tr_key]["best_of_run_common_4arms"]["arms"]
        for col_i, (mkey, ylabel, ylims) in enumerate(metrics):
            ax = axes[row_i, col_i]
            vals_list = [raw[a][mkey] for a, _, _ in arm_specs]
            pos = np.arange(len(arm_specs))

            bp = ax.boxplot(
                vals_list, positions=pos, widths=0.50, patch_artist=True, showfliers=False,
                whis=1.5, medianprops=dict(color="#0F172A", lw=1.6),
                whiskerprops=dict(color="#475569", lw=1.0), capprops=dict(color="#475569", lw=1.0),
            )
            for idx, (ak, _, col) in enumerate(arm_specs):
                bp["boxes"][idx].set(facecolor=col, alpha=0.28, edgecolor=col, lw=1.1)
                yv = np.asarray(vals_list[idx], dtype=float)
                ax.scatter(pos[idx] + rng.normal(0, 0.07, len(yv)), yv, s=10, color=col, alpha=0.55, zorder=3)
                if ak in bor4 and bor4[ak][mkey]["median"] is not None:
                    ax.scatter([pos[idx]], [bor4[ak][mkey]["median"]], s=34, marker="D",
                               facecolor="white", edgecolor="#0F172A", lw=1.3, zorder=6)

            ax.set_yscale("log")
            ax.set_ylim(*ylims)
            style_ax(ax, grid_axis="y")
            add_panel_tag(ax, tags[row_i][col_i], x=-0.16, y=1.04)
            ax.set_xticks(pos)
            ax.set_xticklabels([lbl for _, lbl, _ in arm_specs], fontsize=7.2,
                               rotation=rot, ha="right" if rot > 0 else "center")
            ax.set_ylabel(ylabel, fontsize=8.3)
            if col_i == 0:
                ax.text(0.03, 0.96, row_lbl, transform=ax.transAxes, fontsize=7.5, fontweight="bold",
                        color="#334155", va="top", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1", lw=0.7))

    handles = [
        mpatches.Patch(facecolor="#94A3B8", alpha=0.35, edgecolor="#334155",
                       label="All 300 s qualified (box: IQR & median; whiskers: 1.5×IQR)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor="#0F172A",
               markersize=5.5, markeredgewidth=1.3, label="Metric-wise Best-of-Run median (common runs)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=7.8)
    save_fig(fig, "Fig_7")


# =============================================================================
# FIG. 8: Two Representative 8-Link 10R Mechanisms (Topology Graphs + Unified Scale)
# =============================================================================
def draw_topology_graph(ax, des: dict, row_tag: str):
    """Draw a clean planar topological connectivity graph showing G, W, L0-L5 & 10 revolute joints."""
    ax.set_xlim(-0.1, 4.1)
    ax.set_ylim(-0.3, 3.3)
    ax.axis("off")

    # Fixed schematic coordinates separating Ground (G) on left, Output (W) on right, L0..L5 in middle
    coords = {
        "G": (0.35, 1.5),
        "L0": (1.45, 2.35),
        "L1": (1.45, 0.65),
        "L2": (2.35, 0.90),
        "L3": (2.05, 2.85),
        "L4": (3.08, 2.38),
        "L5": (3.00, 0.45),
        "W": (3.75, 1.5),
    }
    # Distinct edge curve offsets for readability
    d_pair = set(des["drive_pair"])
    for idx, pair in enumerate(des["joint_pairs"]):
        u, v = pair[0], pair[1]
        p0, p1 = coords[u], coords[v]
        is_drive = set(pair) == d_pair
        col = "#D32F2F" if is_drive else "#475569"
        lw = 2.0 if is_drive else 1.25
        ls = "-" if is_drive else "-"
        rad = 0.14 if ((u, v) in [("L0", "L4"), ("L2", "L5")] and abs(p0[0] - p1[0]) > 0.6) else 0.0
        arr = FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", arrowstyle="-",
                              color=col, linewidth=lw, linestyle=ls, zorder=2)
        ax.add_patch(arr)
        t_pos = 0.50
        if idx + 1 == 7:
            t_pos = 0.36
        elif idx + 1 == 8:
            t_pos = 0.66 if u == "L3" else 0.35
        elif idx + 1 in (6, 9):
            t_pos = 0.64
        mx = (1.0 - t_pos) * p0[0] + t_pos * p1[0]
        my = (1.0 - t_pos) * p0[1] + t_pos * p1[1] + (0.08 if rad == 0 else -0.10)
        if idx + 1 == 5:
            my -= 0.14
        ax.text(mx, my, f"J{idx+1}", fontsize=5.9, color="#B91C1C" if is_drive else "#475569",
                ha="center", va="center", fontweight="bold" if is_drive else "normal",
                bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.92), zorder=4)

    for b, (bx, by) in coords.items():
        col = BODY_COLORS.get(b, "#334155")
        if b in ("G", "W"):
            p = FancyBboxPatch((bx - 0.24, by - 0.22), 0.48, 0.44, boxstyle="round,pad=0.04,rounding_size=0.08",
                               facecolor=col, edgecolor="#0F172A", lw=0.9, zorder=5)
            ax.add_patch(p)
            ax.text(bx, by, b, ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=6)
        else:
            circ = mpatches.Circle((bx, by), radius=0.22, facecolor="white", edgecolor=col, lw=1.8, zorder=5)
            ax.add_patch(circ)
            ax.text(bx, by, b, ha="center", va="center", fontsize=6.9, fontweight="bold", color=col, zorder=6)

    ax.text(0.02, 0.98, row_tag, transform=ax.transAxes, fontsize=7.4, fontweight="bold", color="#0F172A",
            va="top", bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.7))


def make_fig8(data: dict):
    des_a = data["fig8_mechanisms"]["design_a"]
    des_b = data["fig8_mechanisms"]["design_b"]

    fig = plt.figure(figsize=(12.2, 6.7))
    gs = GridSpec(2, 4, figure=fig, width_ratios=[0.95, 1.0, 1.0, 1.0], hspace=0.40, wspace=0.14)
    tags = [["(a)", "(b)", "(c)", "(d)"], ["(e)", "(f)", "(g)", "(h)"]]

    # Shortened rays (25 mm) & tighter ylim (-40..685) enlarge links/joints cleanly across both rows
    shared_xlim = (-165, 365)
    shared_ylim = (-40, 685)

    for row_i, (des, topo_lbl) in enumerate([
        (des_a, r"Topology A ($H=320$ mm)"),
        (des_b, r"Topology B ($H=260$ mm)"),
    ]):
        # Col 0: Topology connectivity diagram
        ax_top = fig.add_subplot(gs[row_i, 0])
        draw_topology_graph(ax_top, des, topo_lbl)
        add_panel_tag(ax_top, tags[row_i][0], x=0.0, y=1.03)

        # Cols 1-3: Deployed (+ enlarged bay inset!) / Mid-fold / Folded
        row_axes = [fig.add_subplot(gs[row_i, col_i + 1]) for col_i in range(3)]
        for col_i, (fr, ax) in enumerate(zip(des["frames"], row_axes)):
            draw_mechanism_frame(
                ax, des, fr, show_domains=(col_i == 0), show_cut_line=(col_i == 0),
                show_drive_marker=True, wing_ray_len=25.0, joint_size=24.0, lw_link=1.85, lw_skin=1.85,
            )
            style_ax(ax, grid_axis="both")
            add_panel_tag(ax, tags[row_i][col_i + 1], x=-0.04, y=1.03)
            ax.set_xlim(*shared_xlim)
            ax.set_ylim(*shared_ylim)

            pose_lbl = f"{fr['stage']} ($\\theta={fr['actual_angle_deg']:.0f}^\\circ$)"
            ax.text(0.03, 0.96, pose_lbl, transform=ax.transAxes, fontsize=7.2, fontweight="bold",
                    color="#0F172A", va="top", bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.7))

            if col_i == 0:
                ax.set_ylabel("$y$ (mm)", fontsize=8.2)
            else:
                ax.tick_params(labelleft=False)
            if row_i == 1:
                ax.set_xlabel("$x$ (mm)", fontsize=8.2)

        # Concise row readout
        mech = des["mechanics"]
        bev = des["bevel_diagnostics"]["skins"]
        lo_b = next(s for s in bev if s["level"] == 0)
        hi_b = next(s for s in bev if s["level"] == 1)
        pos_l = row_axes[0].get_position()
        pos_r = row_axes[2].get_position()
        xc = 0.5 * (pos_l.x0 + pos_r.x1)
        yb = pos_l.y0 - (0.040 if row_i == 0 else 0.068)
        row_note = (
            f"8-link 10R ({des['task'][0]}°, $H={des['task'][1]}$ mm) · "
            f"$F_{{\\max}}={mech['F_max_N']:.1f}$ N, $T_{{\\max}}={mech['T_max_Nm']:.2f}$ N$\\cdot$m, $\\kappa_{{\\max}}={mech['kappa_max']:.1f}$ · "
            f"Cut bevel: $\\beta_{{\\mathrm{{cut}}}}={lo_b['beta_cut_deg']:+.2f}^\\circ < {lo_b['beta_critical_deg']:.2f}^\\circ$ (lower), "
            f"$< {hi_b['beta_critical_deg']:.2f}^\\circ$ (upper)"
        )
        fig.text(xc, yb, row_note, ha="center", va="top", fontsize=7.1, color="#1E293B")

    handles = [
        Line2D([0], [0], color="#1E293B", lw=1.8, label="Inner wing skin/contour"),
        Line2D([0], [0], color="#1D4ED8", lw=1.8, label="Outer wing skin/contour"),
        Line2D([0], [0], color="#60A5FA", lw=1.0, ls="--", label="Outer-wing box outline"),
        Line2D([0], [0], color=BODY_COLORS["L0"], lw=1.9, label="L0 (driven)"),
        Line2D([0], [0], color=BODY_COLORS["L1"], lw=1.9, label="L1"),
        Line2D([0], [0], color=BODY_COLORS["L2"], lw=1.9, label="L2"),
        Line2D([0], [0], color=BODY_COLORS["L3"], lw=1.9, label="L3"),
        Line2D([0], [0], color=BODY_COLORS["L4"], lw=1.9, label="L4"),
        Line2D([0], [0], color=BODY_COLORS["L5"], lw=1.9, label="L5"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#1E293B",
               markersize=5.0, markeredgewidth=1.2, label="Revolute joint"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=5, frameon=False, fontsize=7.4, columnspacing=1.0)
    save_fig(fig, "Fig_8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    global FIG_DIR
    FIG_DIR = args.output
    data = json.loads(args.data.read_text(encoding="utf-8"))
    make_fig1(data)
    make_fig2()
    make_fig3(data)
    make_fig4(data)
    make_fig5(data)
    make_fig6(data)
    make_fig7(data)
    make_fig8(data)
    print("ALL 8 FIGURES GENERATED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    main()

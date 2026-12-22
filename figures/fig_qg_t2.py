import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.font_manager import FontProperties

here = os.path.dirname(os.path.abspath(__file__))
from helvetica_labels import helvetica_labels, label_font_path

K = "#0D0D0D"
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{lmodern}\usepackage{amsmath}",
    "font.family": "serif", "font.size": 9, "pdf.fonttype": 42,
    "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "text.color": K, "axes.edgecolor": K, "axes.labelcolor": K, "xtick.color": K, "ytick.color": K,
})
FS_SMALL, FS_XS = 7, 6

_ttf = label_font_path()
label_font = FontProperties(fname=_ttf, size=9)

W, Tstar = 1.0, 1e4
T2_TOP = 20.0
T2_BOTTOM = [np.inf, 1e3, 1e1, 0.3]

cC, cS, cQ = "#E97132", "#FFC000", "#4E95D9"
cA = "#5E5E5E"
T_list = [1e0, 1e1, 1e2, 1e3, 1e4]

R_ticks = ([1 / Tstar, W], [r"$1/T^*$", r"$W$"])
e_ticks = ([1 / Tstar, np.sqrt(W / Tstar), W],
           [r"$\frac{1}{\gamma T^*}$", r"$\frac{1}{\gamma}\sqrt{\frac{W}{T^*}}$", r"$\frac{W}{\gamma}$"])
xlim, ylim = (0.05 / Tstar, 3 * W), (0.3 / Tstar, 3 * W)

def eps_C(R, T, T2):
    e = np.full_like(R, 1 / np.sqrt(T * min(1 / W, T2)))
    return np.where((R >= 1 / T) & (R <= W), e, np.nan)

def eps_S(R, T, T2):
    e = np.where(1 / R <= T2, R, np.where(R <= W * T2 / T, np.sqrt(R / T2), np.nan))
    return np.where((R >= 1 / T) & (R <= np.sqrt(W / T)), e, np.nan)

def eps_CPMG_full(R, T, T2):
    """Sequential CPMG without the round >= 1/Delta cut; beyond R = W T2/T it lies above time sampling."""
    e = np.where(1 / R <= T2, R, np.sqrt(R / T2))
    return np.where((R >= 1 / T) & (R <= np.sqrt(W / T)), e, np.nan)

def eps_AF(R, T, T2):
    """Ancilla-free curve at fixed T: the better of sequential CPMG and time sampling."""
    a, b = eps_CPMG_full(R, T, T2), eps_C(R, T, T2)
    return np.fmin(a, b)

def kink_AF(T, T2):
    """Rate at which the ancilla-free curve switches from sequential CPMG to time sampling."""
    if T <= T2 or T2 >= np.sqrt(T / W):
        return np.sqrt(W / T)
    return W * T2 / T

def eps_Q(R, T, T2):
    """Quantum receiver: eps = 1/sqrt(T e), with e the coherent phase-accumulation time per bin in one run.
    e = T/M for T <= T2; e = T2/M if a run of length T2 covers a period (R <= W T2/T);
    e ~ 1/W otherwise (time sampling); e = T2 for T2 < 1/W."""
    if T <= T2:
        e = np.sqrt(R / T)
    elif T2 >= 1 / W:
        e = np.minimum(np.sqrt(R / T2), np.sqrt(W / T))
    else:
        e = np.full_like(R, 1 / np.sqrt(T * T2))
    return np.where((R >= 1 / T) & (R <= W), e, np.nan)

T_grid = np.append(np.geomspace(1 / W, Tstar, 400), Tstar)
R_fill = np.geomspace(xlim[0], W, 800)

def boundary(eps, T2, R=R_fill):
    """Lower boundary of the achievable regime: minimum over T, then over all larger rates."""
    E = np.vstack([eps(R, T, T2) for T in T_grid])
    E = np.where(np.isnan(E), np.inf, E)
    env = E.min(axis=0)
    return np.minimum.accumulate(env[::-1])[::-1]

def setup(ax, letter):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(*R_ticks)
    ax.set_yticks(*e_ticks)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(length=2.5, pad=2)
    ax.set_xlabel(r"data rate $R$", labelpad=1)
    if letter in "ad":
        ax.set_ylabel(r"amplitude $\epsilon$", labelpad=2)
    else:
        ax.tick_params(labelleft=False)
    for x in [1 / Tstar, W]:
        ax.axvline(x, color="gray", lw=0.5, ls=":", zorder=0)

names = {}
def title(ax, text):
    """The panel titles are drawn with the panel letters, after the layout."""
    names[ax] = text

T_top = [1e1, 1e2, 1e4]
T_shade = dict(zip(T_top, [0.45, 0.7, 1.0]))

def shade(color, T):
    c = np.array(matplotlib.colors.to_rgb(color))
    return tuple(1 - T_shade[T] * (1 - c))

def top_panel(ax, eps, letter, name, T2, arrows, color, marks="end"):
    """Each curve at fixed T: dashed for T2 = infinity, solid for finite T2, same color.
    The band between the two and vertical arrows show how finite T2 distorts the curve."""
    setup(ax, letter)
    R = np.geomspace(xlim[0], W, 2000)
    for T in T_top:
        c = shade(color, T)
        e0, e1 = eps(R, T, np.inf), eps(R, T, T2)
        ax.plot(R, e0, color=c, lw=0.8, ls=(0, (3, 2)), alpha=0.9)
        both = np.isfinite(e0) & np.isfinite(e1) & (e1 > e0 * 1.001)
        ax.fill_between(R, e0, e1, where=both, color=c, alpha=0.18, lw=0)
        ax.plot(R, e1, color=c, lw=1.4)
        if marks == "end":
            ok0, ok = np.where(np.isfinite(e0))[0], np.where(np.isfinite(e1))[0]
            ax.plot([R[ok0[-1]]], [e0[ok0[-1]]], "o", mfc="white", mec=c, mew=0.7, ms=3)
            if len(ok):
                ax.plot([R[ok[-1]]], [e1[ok[-1]]], "o", color=c, ms=2.5)
        elif marks == "qkink" and T > T2:
            ax.plot([W * T2 / T], [np.sqrt(W / T)], "o", color=c, ms=2.5)
        elif marks == "kink":
            k0, k1 = kink_AF(T, np.inf), kink_AF(T, T2)
            ax.plot([k0], [np.sqrt(W / T)], "o", mfc="white", mec=c, mew=0.7, ms=3)
            ax.plot([k1], [np.sqrt(W / T)], "o", color=c, ms=2.5)
        for x in arrows.get(T, []):
            y0, y1 = eps(np.array([x]), T, np.inf)[0], eps(np.array([x]), T, T2)[0]
            ax.annotate("", xy=(x, y1), xytext=(x, y0),
                        arrowprops=dict(arrowstyle="->", color=c, lw=0.7, shrinkA=0, shrinkB=0))
    title(ax, name)

WIDTH = 183 / 25.4 + 0.15
L, Rm, Bm, Tm, GAP, VGAP = 0.72, 0.02, 0.36, 0.3, 0.1, 0.7
w = (WIDTH - L - Rm - 3 * GAP) / 4
h = 0.85 * w
H = Bm + 2 * h + VGAP + Tm
fig = plt.figure(figsize=(WIDTH, H))
axes = np.array([[fig.add_axes([(L + k * (w + GAP)) / WIDTH, (Bm + (1 - r) * (h + VGAP)) / H, w / WIDTH, h / H])
                  for k in range(4)] for r in range(2)])

T2_TS = 0.3
top_panel(axes[0, 0], eps_C, "a", "time sampling", T2_TS,
          {T: [3e-3 if T == Tstar else 3 / T] for T in T_top}, cC, marks=None)
top_panel(axes[0, 1], eps_AF, "b", "coherent quantum", T2_TOP,
          {1e2: [1.5e-2], 1e4: [3e-4, 3e-3]}, cS, marks="kink")
top_panel(axes[0, 2], eps_Q, "c", "quantum computational", T2_TOP,
          {1e2: [3e-2], 1e4: [3e-4, 3e-3]}, cQ, marks="qkink")
axes[0, 0].text(0.04, 0.95, r"$T_2 < 1/W$", transform=axes[0, 0].transAxes, fontsize=FS_XS, va="top")
for ax in axes[0, 1:3]:
    ax.text(0.04, 0.95, r"$1/W \le T_2 < \sqrt{T^*/W}$", transform=ax.transAxes, fontsize=FS_XS, va="top")

for T in [1e2, Tstar]:
    axes[0, 2].annotate(r"$T_2\Delta = 1$", (W * T2_TOP / T, np.sqrt(W / T)), xytext=(-2, 8),
                        textcoords="offset points", fontsize=FS_XS, color=shade(cQ, T), ha="right", va="center")
axes[0, 1].axvline(1 / T2_TOP, color="gray", lw=0.5, ls=":", zorder=0)
axes[0, 1].text(1 / T2_TOP * 1.25, 1.5e-4, r"$1/T_2$", fontsize=FS_XS, ha="left", va="center")

from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
axes[0, 3].axis("off")
handles = [Line2D([], [], color=K, lw=0.8, ls=(0, (3, 2))),
           Line2D([], [], color=K, lw=1.4),
           Line2D([], [], color=shade(cA, Tstar), lw=1.4),
           (Line2D([], [], color=shade(cA, 1e2), lw=1.4), Line2D([], [], color=shade(cA, 1e1), lw=1.4))]
labels = [r"$T_2 = \infty$", r"finite $T_2$", r"$T = T^*$", r"$T < T^*$, lighter" + "\n" + r"for smaller $T$"]

from matplotlib.patches import Patch
tint = lambda c, a: tuple(1 - a * (1 - np.array(matplotlib.colors.to_rgb(c))))
handles += [Patch(facecolor=tint(c, a), edgecolor=c, lw=1.0) for c, a in [(cC, 0.2), (cS, 0.3), (cQ, 0.3)]]
labels += ["time sampling", "coherent quantum", "quantum computational"]
axes[0, 3].legend(handles, labels, frameon=False, fontsize=FS_SMALL, loc="center left", bbox_to_anchor=(0.0, 0.5),
                  handlelength=2.6, borderaxespad=0.0, labelspacing=0.5,
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)})

titles = [r"$T_2 \ge T^*$", r"$\sqrt{T^*/W} \le T_2 < T^*$", r"$1/W \le T_2 < \sqrt{T^*/W}$", r"$T_2 < 1/W$"]
for ax, T2, letter, name in zip(axes[1], T2_BOTTOM, "defg", titles):
    setup(ax, letter)
    bC, bS, bQ = boundary(eps_C, T2), boundary(eps_S, T2), boundary(eps_Q, T2)
    bA = np.minimum(bC, bS)
    bQ = np.minimum(bQ, bA)
    top = np.full_like(R_fill, ylim[1])
    clip = lambda b: np.where(np.isfinite(b), b, ylim[1])
    ax.fill_between(R_fill, clip(bQ), clip(bA), color=cQ, alpha=0.3, lw=0, label=None)
    ax.fill_between(R_fill, clip(bA), clip(bC), color=cS, alpha=0.3, lw=0, label=None)
    ax.fill_between(R_fill, clip(bC), top, color=cC, alpha=0.2, lw=0)
    m = R_fill >= 1 / Tstar
    for b, c in [(boundary(eps_Q, T2), cQ), (bA, cS), (bC, cC)]:
        ax.plot(R_fill[m], np.where(np.isfinite(b), b, np.nan)[m], color=c, lw=1.2)
    title(ax, name)

fig.canvas.draw()
top = dict(fontproperties=label_font, usetex=False, color=K, va="baseline")
for row, letters in zip(axes, ["abc", "defg"]):
    bb = row[0].yaxis.label.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    ytop = row[0].get_position().y1 + 0.06 / H
    for k, (ax, letter) in enumerate(zip(row, letters)):
        p = ax.get_position()
        fig.text((bb.x0 + bb.x1) / 2 if k == 0 else p.x0 - 4 / 72 / WIDTH, ytop, letter,
                 ha="center" if k == 0 else "left", **top)
        if "$" in names[ax]:
            fig.text((p.x0 + p.x1) / 2, ytop, names[ax], fontsize=9, color=K, ha="center", va="baseline")
        else:
            fig.text((p.x0 + p.x1) / 2, ytop, names[ax], ha="center", **top)
helvetica_labels(fig, _ttf, K)
fig.canvas.draw()
print("tight width (mm)", fig.get_tightbbox(fig.canvas.get_renderer()).width * 25.4)
fig.savefig(f"{here}/fig_qg_t2.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(f"{here}/fig_qg_t2.png", bbox_inches="tight", pad_inches=0.02, dpi=250)

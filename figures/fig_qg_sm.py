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
Rk = np.sqrt(W / Tstar)
eC_min = np.sqrt(W / Tstar)

cC, cS, cQ, cX = "#E97132", "#FFC000", "#4E95D9", "#EDEDED"
tS = "#B88A00"
T_list = [1e1, 1e2, 1e3, 1e4]

R_ticks = ([1 / Tstar, Rk, W], [r"$1/T^*$", r"$\sqrt{W/T^*}$", r"$W$"])
e_ticks = ([1 / Tstar, eC_min, W], [r"$\frac{1}{\gamma T^*}$", r"$\frac{1}{\gamma}\sqrt{\frac{W}{T^*}}$", r"$\frac{W}{\gamma}$"])
xlim, ylim = (0.05 / Tstar, 3 * W), (0.3 / Tstar, 3 * W)

eps_C = lambda R, T: np.full_like(R, np.sqrt(W / T))
eps_S = lambda R, T: np.minimum(R, np.sqrt(W / T))
eps_Q = lambda R, T: np.sqrt(R / T)

R_fill = np.geomspace(xlim[0], W, 800)
left = lambda eps, R: eps(np.maximum(R, 1 / Tstar), Tstar)

def setup(ax, letter, first):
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
    if first:
        ax.set_ylabel(r"amplitude $\epsilon$", labelpad=2)
    else:
        ax.tick_params(labelleft=False)

    for x in [1 / Tstar, W]:
        ax.axvline(x, color="dimgray", lw=0.5, ls=":", zorder=1.5)
    ax.text(W * 1.8, 2.5e-4, r"$T\Delta = 1$", rotation=90, fontsize=FS_XS, ha="center", va="center", color="dimgray")

def along(ax, x, f, text, color, off, fs=FS_XS):
    """Write text along the curve eps = f(R) at R = x, shifted by off points along the normal."""
    y = f(x)
    p1 = ax.transData.transform((x, y))
    p2 = ax.transData.transform((x * 1.01, f(x * 1.01)))
    ang = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
    n = np.array([-np.sin(np.radians(ang)), np.cos(np.radians(ang))]) * off
    ax.annotate(text, (x, y), xytext=n, textcoords="offset points", rotation=ang,
                rotation_mode="anchor", ha="center", va="center", color=color, fontsize=fs)

def panel(ax, eps, color, letter):
    setup(ax, letter, letter == "a")
    ax.fill_between(R_fill, left(eps, R_fill), ylim[1], color=color, alpha=0.2, lw=0)
    shades = np.linspace(0.4, 1.0, len(T_list))
    for T, s in zip(T_list, shades):
        R = np.geomspace(1 / T, W, 300)
        ax.plot(R, eps(R, T), color=color, lw=1.4 if T == Tstar else 0.8, alpha=s,
                ls="-" if T == Tstar else "--")

WIDTH = 183 / 25.4 + 0.15
L, Rm, Bm, Tm, GAP = 0.72, 0.02, 0.44, 0.3, 0.1
w = (WIDTH - L - Rm - 3 * GAP) / 4
h = w
H = Bm + h + Tm
fig = plt.figure(figsize=(WIDTH, H))
aC, aS, aQ, aD = [fig.add_axes([(L + k * (w + GAP)) / WIDTH, Bm / H, w / WIDTH, h / H]) for k in range(4)]

panel(aC, eps_C, cC, "a")
aC.text(1.15 / Tstar, eC_min * 1.15, r"$T = T^*$", fontsize=FS_XS, color=cC, ha="left", va="bottom")

g = lambda R: np.sqrt(W * R / 0.3)
aC.annotate("", xy=(2e-4, g(2e-4)), xytext=(7.5e-2, g(7.5e-2)),
            arrowprops=dict(arrowstyle="->", color=cC, lw=0.6, shrinkA=0, shrinkB=0, mutation_scale=6))
along(aC, 4e-3, g, r"increasing $T$", cC, 5)
aC.text(Rk, eC_min * 0.65, "averaging $WT^*$\nRamsey samples", fontsize=FS_XS, color=cC, ha="center", va="top")

panel(aS, eps_S, cS, "b")
along(aS, 1e-3, lambda R: R, r"sequential CPMG", tS, 6)
along(aS, 1e-3, lambda R: R, r"$\gamma\epsilon<\Delta$", tS, -6)
aS.text(0.11, eC_min * 0.5, "time sampling\n" + r"$\gamma\epsilon>\Delta$", fontsize=FS_XS, color=tS, ha="center", va="top")
guide = dict(color="dimgray", lw=0.5, ls=":", zorder=1.5)
aS.plot([xlim[0], Rk], [eC_min, eC_min], **guide)
aS.plot([Rk, Rk], [ylim[0], eC_min], **guide)

panel(aQ, eps_Q, cQ, "c")
along(aQ, 4.5e-4, lambda R: np.sqrt(R / Tstar), r"$T = T^*$", cQ, -7)
aQ.plot([xlim[0], W], [eC_min, eC_min], **guide)
aQ.fill_between(R_fill, ylim[0], left(eps_Q, R_fill), color=cX, lw=0)
aQ.axvspan(W, xlim[1], color=cX, lw=0, zorder=0)
aQ.text(0.07, 1.4e-4, "inaccessible", fontsize=FS_XS, color="dimgray", ha="center", va="center")

setup(aD, "d", False)
R = np.geomspace(1 / Tstar, W, 600)
bC, bS, bQ = eps_C(R, Tstar), eps_S(R, Tstar), eps_Q(R, Tstar)
fC, fS, fQ = left(eps_C, R_fill), left(eps_S, R_fill), left(eps_Q, R_fill)
aD.fill_between(R_fill, ylim[0], fQ, color=cX, lw=0)
aD.axvspan(W, xlim[1], color=cX, lw=0, zorder=0)
aD.fill_between(R_fill, fQ, fS, color=cQ, alpha=0.25, lw=0, label=None)
aD.fill_between(R_fill, fS, fC, color=cS, alpha=0.25, lw=0, label=None)
aD.fill_between(R_fill, fC, ylim[1], color=cC, alpha=0.25, lw=0, label=None)
aD.plot(R, bQ, color=cQ, lw=1.4)
aD.plot(R, bS, color=cS, lw=1.4)
aD.plot(R, bC, color=cC, lw=1.4)
arrow = dict(arrowstyle="<->", color=K, lw=0.6, shrinkA=0, shrinkB=0, mutation_scale=6)
aD.annotate("", xy=(0.55 / Tstar, eC_min), xytext=(0.55 / Tstar, 1 / Tstar), arrowprops=arrow)
aD.text(0.24 / Tstar, np.sqrt(eC_min / Tstar), r"$\sqrt{WT^*}$", fontsize=FS_XS, va="center", ha="center", rotation=90)
aD.annotate("", xy=(Rk, Rk), xytext=(Rk, np.sqrt(Rk / Tstar)), arrowprops=arrow)
aD.text(Rk * 1.15, 0.8e-3, r"$(WT^*)^{1/4}$", fontsize=FS_XS, va="top")

fig.canvas.draw()
bb = aC.yaxis.label.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
ytop = aC.get_position().y1 + 0.06 / H
top = dict(fontproperties=label_font, usetex=False, color=K, va="baseline")
fig.text((bb.x0 + bb.x1) / 2, ytop, "a", ha="center", **top)
names = ["time sampling", "coherent quantum", "quantum computational", "comparison"]
for k, (letter, ax, name) in enumerate(zip("abcd", [aC, aS, aQ, aD], names)):
    p = ax.get_position()
    if k:
        fig.text(p.x0 - 4 / 72 / WIDTH, ytop, letter, ha="left", **top)
    fig.text((p.x0 + p.x1) / 2, ytop, name, ha="center", **top)
helvetica_labels(fig, _ttf, K)
fig.canvas.draw()
print("tight width (mm)", fig.get_tightbbox(fig.canvas.get_renderer()).width * 25.4)
fig.savefig(f"{here}/fig_qg_sm.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(f"{here}/fig_qg_sm.png", bbox_inches="tight", pad_inches=0.02, dpi=250)

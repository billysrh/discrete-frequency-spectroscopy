import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import NullFormatter, LogLocator
from matplotlib.transforms import blended_transform_factory

from helvetica_labels import helvetica_labels, label_font_path

K = "#0D0D0D"
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{lmodern}\usepackage{amsmath}",
    "font.family": "serif", "font.size": 9, "pdf.fonttype": 42,
    "text.color": K, "axes.edgecolor": K, "axes.labelcolor": K, "xtick.color": K, "ytick.color": K,
})
_ttf = label_font_path()
label_font = FontProperties(fname=_ttf, size=9)

here = os.path.dirname(os.path.abspath(__file__))
T2s = [float(a) for a in sys.argv[1:]] or [0.135, 0.27, 0.54, 1.08, 2.16, 4.32, 8.64, 17.28]
D = np.loadtxt(f"{here}/data/maxadv_sweep2.csv", delimiter=",", skiprows=1)
best = []
for t in T2s:
    s = D[D[:, 0] == round(t * 1000)]
    adv = s[:, 4] / s[:, 3]
    i = np.argmax(adv)
    best.append((adv[i], *s[i, 1:]))
B = np.array(best)
eta, Nv, ev, tauo, tauc, Mv, Rv = B[:, 0], B[:, 1], B[:, 2], B[:, 5], B[:, 6], B[:, 7], B[:, 8]
xi = np.array(T2s) * 1e-3 / 12e-9
Wband = 2 * np.pi * 18e6
Dl = Wband / Nv
cours, cconv = "#2171b5", "#5e5e5e"
W = 183 / 25.4

def fit(x, y):
    X = np.log(x); Y = np.log(y)
    A = np.vstack([X, np.ones_like(X)]).T
    c = np.linalg.lstsq(A, Y, rcond=None)[0]
    r = Y - A @ c
    cov = (r @ r) / max(len(X) - 2, 1) * np.linalg.inv(A.T @ A)
    return c[0], np.sqrt(cov[0, 0]), (lambda z: np.exp(c[1]) * z ** c[0])

def pts(ax, x, y, m="o", col=cours):
    ax.plot(x, y, m, color=col, ms=3.5)

xlo, xhi = xi.min() / 1.9, xi.max() * 1.9
def logxi(ax):
    ax.set_xscale("log"); ax.set_xlim(xlo, xhi)
    decades(ax.xaxis, xlo, xhi)
    ax.set_xlabel(r"maximum pulse number $\xi$", labelpad=1)

def decades(axis, lo, hi):
    """Labeled major ticks at the powers of 10 between lo and hi, unlabeled minor ticks at k 10^n (k = 2, ..., 9)."""
    tk = [10.0 ** n for n in range(int(np.ceil(np.log10(lo) - 1e-9)), int(np.floor(np.log10(hi) + 1e-9)) + 1)]
    axis.set_ticks(tk); axis.set_ticklabels([r"$10^{%d}$" % round(np.log10(t)) if t >= 1000 else f"{t:g}" for t in tk])
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    axis.set_minor_formatter(NullFormatter())

def logy(ax, lo, hi):
    ax.set_yscale("log"); ax.set_ylim(lo, hi)
    decades(ax.yaxis, lo, hi)

PAD = 0.13

def build(width, gaps=(0.6, 0.6, 0.6)):
    """gaps: horizontal distances (inches) between the axes of consecutive panels. The figure carries in fig.gaps the
    gaps that leave the clear space PAD on the left of the y axis labels of panels b, c, and d, with which the caller
    builds the figure again."""
    L, R = 0.5, 0.04
    Bm, Tm = 0.34, 0.12
    w = (width - L - R - sum(gaps)) / 4
    xcol = [L + k * w + sum(gaps[:k]) for k in range(4)]
    h1 = 1.7
    H = Bm + h1 + Tm
    fig = plt.figure(figsize=(width, H))
    axes = lambda k: fig.add_axes([xcol[k] / width, Bm / H, w / width, h1 / H])
    axA = axes(0)
    xf = np.geomspace(xlo * 1.1, xhi / 1.1, 30)

    a, da, f = fit(xi, eta)
    axA.plot(xf, f(xf), color=cours, lw=0.7, alpha=0.6)
    for sl, k, lab, labx in ((slice(0, -2), 1 / 2, r"$\xi^{1/2}$", 0.5), (slice(-3, None), 1 / 3, r"$\xi^{1/3}$", 1.6)):
        xs, ys = xi[sl], eta[sl]
        A = 1.25 * np.exp(np.mean(np.log(ys) - k * np.log(xs)))
        x0, x1 = (xs[0] / 1.3, xs[-1] * 1.8) if k == 1 / 2 else (xs[0] / 2.2, xs[-1] / 1.4)
        xg = np.geomspace(x0, x1, 20)
        axA.plot(xg, A * xg ** k, color="#969696", lw=0.7, ls="--", dashes=(3, 2), zorder=0)
        xm = np.sqrt(xs[0] * xs[-1]) * labx
        axA.text(xm, A * xm ** k * 1.06, lab, fontsize=6, color="#525252", ha="right", va="bottom")
        print(f"guide xi^{k:.3f}: prefactor {A:.4f}")
    pts(axA, xi, eta)
    logxi(axA); logy(axA, 10, 175)
    axA.set_ylabel(r"improvement factor $\mathcal{I}_{\max}$", labelpad=1)

    axA.text(0.96, 0.05, rf"fit $\xi^{{{a:.2f}\pm{da:.2f}}}$", transform=axA.transAxes, fontsize=7, color=cours,
             ha="right", va="bottom")

    axE = axes(1)
    for sl, shape, lab, up, ext, labx in ((slice(0, -2), np.sqrt, r"$\sqrt{N}$", 1.32, (1.3, 1.0), 0.55),
                                          (slice(-3, None), np.ones_like, r"constant", 1.2, (1.5, 1.5), 2.8)):
        xs, ys = Nv[sl], ev[sl]
        c0 = up * np.exp(np.mean(np.log(ys) - np.log(shape(xs))))
        xg = np.geomspace(xs[0] / ext[0], xs[-1] * ext[1], 30)
        axE.plot(xg, c0 * shape(xg), color="#969696", lw=0.7, ls="--", dashes=(3, 2), zorder=0)
        xm = np.sqrt(xs[0] * xs[-1]) * labx
        axE.text(xm, c0 * shape(xm) * 1.06, lab, fontsize=6, color="#525252", ha="right", va="bottom")
        print(f"guide {lab}: prefactor {c0:.4f}, min guide/point {np.min(c0 * shape(xs) / ys):.3f}")
    pts(axE, Nv, ev)
    axE.set_xscale("log"); axE.set_xlim(500, Nv.max() * 2.5)
    decades(axE.xaxis, 500, Nv.max() * 2.5)
    axE.set_xlabel(r"$N$ at the maximum", labelpad=1)
    logy(axE, 4, 32)
    axE.set_ylabel(r"$\epsilon/\Delta$ at the maximum", labelpad=1)

    axT = axes(2)
    axT.plot(xf, xf * 12e-9 / 2 * 1e6, color="gray", ls=":", lw=0.8)
    pts(axT, xi, tauo)
    pts(axT, xi, tauc, "s", cconv)
    axT.plot(xi, 2 * np.pi / Dl * 1e6, "o", mfc="none", mec=cours, mew=0.6, ms=6)
    axT.plot(xi, 1 / (ev * Dl) * 1e6, "s", mfc="none", mec=cconv, mew=0.6, ms=6)
    logxi(axT); logy(axT, 0.5, 3e6)
    axT.set_ylabel(r"selected $\tau_{\mathrm{evo}}$ ($\mu$s)", labelpad=1)
    axT.legend(handles=[
        Line2D([], [], color=cours, marker="o", ms=3.5, ls="none", label="RM"),
        Line2D([], [], color=cconv, marker="s", ms=3.5, ls="none", label="CPMG"),
        Line2D([], [], marker="o", mfc="none", mec=cours, mew=0.6, ms=6, ls="none", label=r"$2\pi/\Delta$"),
        Line2D([], [], marker="s", mfc="none", mec=cconv, mew=0.6, ms=6, ls="none", label=r"$1/\epsilon$"),
        Line2D([], [], color="gray", ls=":", lw=0.8, label=r"$T_2/2$"),
    ], loc="upper left", ncol=2, fontsize=7, frameon=False, handlelength=1.6, labelspacing=0.25, columnspacing=0.8,
       handletextpad=0.4, borderaxespad=0.3)

    axN = axes(3)
    aN, daN, fN = fit(xi, Nv)
    axN.plot(xf, fN(xf), color=cours, lw=0.7, alpha=0.6)
    pts(axN, xi, Nv)
    logxi(axN); logy(axN, 400, 6e4)
    axN.set_ylabel(r"$N$ at the maximum", labelpad=1)
    axN.text(0.05, 0.95, rf"fit $\xi^{{{aN:.2f}\pm{daN:.2f}}}$", transform=axN.transAxes, fontsize=7, color=cours,
             ha="left", va="top")

    fig.canvas.draw(); r = fig.canvas.get_renderer()
    letters = {}
    for letter, ax in zip("abcd", [axA, axE, axT, axN]):
        bb = ax.yaxis.label.get_window_extent(r).transformed(fig.transFigure.inverted())
        letters[ax] = fig.text((bb.x0 + bb.x1) / 2, ax.get_position().y1 + 0.1 / H, letter,
                               fontproperties=label_font, color=K, ha="center", va="top", usetex=False)
    print(f"alpha {a:.3f} ± {da:.3f}, N alpha {aN:.3f} ± {daN:.3f}")
    rows = helvetica_labels(fig, _ttf, K)

    fig.canvas.draw()
    fig.gaps = []
    for ax in (axE, axT, axN):
        ts = rows.get(id(ax.yaxis.label), [ax.yaxis.label]) + [letters[ax]]
        left = min(t.get_window_extent(r).transformed(fig.dpi_scale_trans.inverted()).x0 for t in ts)
        fig.gaps.append(ax.get_position().x0 * width - left + PAD)
    return fig

w, gaps = W, (0.6, 0.6, 0.6)
for _ in range(6):
    fig = build(w, gaps); fig.canvas.draw()
    got = fig.get_tightbbox(fig.canvas.get_renderer()).width
    if abs(got - W) < 1e-3 and max(abs(a - b) for a, b in zip(gaps, fig.gaps)) < 1e-3: break
    plt.close(fig); w *= W / got; gaps = tuple(fig.gaps)
print("gaps (in)", [round(g, 3) for g in gaps])
fig.savefig(f"{here}/maxadv.pdf", bbox_inches="tight", pad_inches=0)
fig.savefig(f"{here}/maxadv.png", bbox_inches="tight", pad_inches=0, dpi=250)

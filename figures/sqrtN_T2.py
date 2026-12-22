import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import NullFormatter, NullLocator
from matplotlib.transforms import Bbox, ScaledTranslation

from helvetica_labels import helvetica_labels, label_font_path

K = "#0D0D0D"
plt.rcParams.update({
    "text.usetex": True,

    "text.latex.preamble": (r"\usepackage{lmodern}\usepackage{amsmath}"
                            r"\input{ot1lmr.fd}\input{omllmm.fd}\input{omslmsy.fd}"
                            r"\DeclareFontShape{OT1}{lmr}{m}{n}{<->rm-lmr10}{}"
                            r"\DeclareFontShape{OML}{lmm}{m}{it}{<->lmmi10}{}"
                            r"\DeclareFontShape{OMS}{lmsy}{m}{n}{<->lmsy10}{}"),
    "font.family": "serif",
    "font.size": 9,
    "pdf.fonttype": 42,
    "text.color": K, "axes.edgecolor": K, "axes.labelcolor": K, "xtick.color": K, "ytick.color": K,
})

_ttf = label_font_path()
label_font = FontProperties(fname=_ttf, size=9)

here = os.path.dirname(os.path.abspath(__file__))
rA = np.genfromtxt(f"{here}/data/sqrtN_T.csv", delimiter=",", names=True, dtype=None, encoding=None,
                   converters={1: str})

T2s = ["0.06", "0.1", "0.2", "0.5", "1", "2", "4.3", "10", "20", "50"]
xinf = 150.0
Ns = [2, 25, 50, 100]
cN = {2: "#9ecae1", 25: "#6baed6", 50: "#2171b5", 100: "#08306b"}
cconv = "#737373"
cguide = "#bdbdbd"
W = 510 / 72.27

def guide(ax, x, y):
    ax.plot(x, y, color=cguide, lw=0.7, ls="--", dashes=(3, 2), zorder=0)

def xaxis(ax, fs):
    """The T_2 axis of panel b of main_numerics_1col.py, with a labeled tick at every T_2 of the scan, since they are
    not equally spaced, and the break between 50 ms and infinity."""
    ax.set_xscale("log")
    ax.set_xlim(0.045, 200)
    ax.set_xticks([float(t) for t in T2s] + [xinf])
    ax.set_xticklabels(T2s + [r"$\infty$"])
    ax.xaxis.set_minor_locator(NullLocator())
    xb = np.sqrt(50 * xinf)
    for dx in (0.96, 1.04):
        ax.plot([xb * dx / 1.03, xb * dx * 1.03], [-0.03, 0.03], transform=ax.get_xaxis_transform(), color=K,
                lw=0.6, clip_on=False)
    ax.tick_params(labelsize=fs)

    for tick, dx in zip(ax.xaxis.get_major_ticks()[:5], (-5.2, 0.65, 2.65, 1.75, 1.05)):
        tick.label1.set_transform(tick.label1.get_transform()
                                  + ScaledTranslation(dx / 72, 0, ax.figure.dpi_scale_trans))

def series(N, prot, col="T_s"):
    d = {r["T2_ms"]: r[col] for r in rA[(rA["protocol"] == prot) & (rA["N"] == N)]}
    ts = [t for t in T2s if t in d]
    return ts, np.array([float(t) for t in ts]), np.array([d[t] for t in ts]), d["Inf"]

def plot_curve(ax, x, y, yinf, c, mk, ms, lab=None, err=None, errinf=None, dx=1.0):
    ax.plot(x, y, mk + "-", color=c, ms=ms, lw=0.7, label=lab)
    ax.plot([x[-1], xinf], [y[-1], yinf], ":", color=c, lw=0.7)
    ax.plot(xinf, yinf, mk, color=c, ms=ms)
    if err is not None:
        ax.errorbar(np.append(x, xinf) * dx, np.append(y, yinf), yerr=np.append(err, errinf), fmt="none", ecolor=c,
                    elinewidth=0.5, capsize=0)

def strip_adv(ax, N):
    """Advantage against T_2, with guide lines of slope 1 through the points between 0.5 and 2 ms (geometric mean of
    eta / T_2 there) and of slope 0 at the value at T_2 = infinity."""
    ts, x, yo, oinf = series(N, "ours")
    _, _, yc, cinf = series(N, "conv")
    a, ainf = yc / yo, cinf / oinf
    plot_curve(ax, x, a, ainf, cN[N], "o", 2.2)
    sel = (x >= 0.5) & (x <= 2)
    k = np.exp(np.mean(np.log(a[sel] / x[sel])))
    if N > 2:
        guide(ax, np.array([0.1, 4.0]), k * np.array([0.1, 4.0]))
    guide(ax, [1, 190], [ainf, ainf])
    ax.axhline(1, color="gray", lw=0.4, zorder=0)
    ax.set_yscale("log")
    xaxis(ax, 7)
    ax.set_xlabel(r"coherence time $T_2$ (ms)", labelpad=1)
    ax.set_ylim(0.4, 15)
    ax.set_yticks([0.5, 1, 2, 5, 10]); ax.set_yticklabels(["0.5", "1", "2", "5", "10"])
    ax.yaxis.set_minor_formatter(NullFormatter())

def times(ax, N):
    ts, x, yc, cinf = series(N, "conv")
    plot_curve(ax, x, yc * 1e3, cinf * 1e3, cconv, "s", 2.5, r"$T_{\mathrm{CPMG}}$")
    ts, x, yo, oinf = series(N, "ours")
    plot_curve(ax, x, yo * 1e3, oinf * 1e3, cN[N], "o", 2.5, r"$T_{\mathrm{RM}}$")

    sel = x <= 0.5
    k = np.exp(np.mean(np.log(yo[sel] * 1e3 * x[sel])))

    xg = np.array([0.05 if N == 2 else 0.08, 3.0 if N == 100 else 1.2])
    guide(ax, xg, k / xg)
    guide(ax, [2, 190], [oinf * 1e3] * 2)
    ax.set_yscale("log")
    xaxis(ax, 7)
    ax.tick_params(labelbottom=False)
    ax.set_title(rf"$N={N}$", fontsize=9, pad=3)
    lo, hi = ax.get_ylim()
    yt = [v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if lo <= v <= hi]
    ax.set_yticks(yt); ax.set_yticklabels([str(v) for v in yt])
    ax.yaxis.set_minor_formatter(NullFormatter())
    if N == 2:
        ax.legend(loc="upper right", fontsize=7, frameon=False, handlelength=1.4, handletextpad=0.4,
                  borderaxespad=0.3, labelspacing=0.2)

def build(width):
    L, R, g = 0.45, 0.05, 0.33
    B, Tm = 0.36, 0.26
    h, hs, gv = 1.30, 0.70, 0.06
    w = (width - L - R - 3 * g) / 4
    H = B + h + gv + hs + Tm
    fig = plt.figure(figsize=(width, H))
    axs, strips = [], []
    for i, N in enumerate(Ns):
        x0 = (L + i * (w + g)) / width
        ax = fig.add_axes([x0, (B + hs + gv) / H, w / width, h / H])
        st = fig.add_axes([x0, B / H, w / width, hs / H])
        times(ax, N); strip_adv(st, N)
        axs.append(ax); strips.append(st)
    axs[0].set_ylabel(r"total sensing time (ms)", labelpad=2)
    strips[0].set_ylabel("improvement\n"+r"factor $\mathcal{I}$", labelpad=2, linespacing=1.35)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    xl = min(a.yaxis.label.get_window_extent(r).transformed(fig.transFigure.inverted()).x0 for a in (axs[0], strips[0]))
    for letter, ax, st in zip("abcd", axs, strips):
        bb = Bbox.union([a.get_tightbbox(r) for a in (ax, st)]).transformed(fig.transFigure.inverted())
        fig.text(xl if letter == "a" else bb.x0, ax.get_position().y1 + 0.20 / H, letter, fontproperties=label_font,
                 color=K, ha="left", va="top", usetex=False)
    helvetica_labels(fig, _ttf, K)
    return fig

def crop_box(fig):
    r = fig.canvas.get_renderer()
    return fig.get_tightbbox(r)

w = W
for _ in range(6):
    fig = build(w)
    fig.canvas.draw()
    box = crop_box(fig)
    if abs(box.width - W) < 1e-3:
        break
    plt.close(fig)
    w *= W / box.width
fig.savefig(f"{here}/sqrtN_T2.pdf", bbox_inches=box, pad_inches=0)
fig.savefig(f"{here}/sqrtN_T2.png", bbox_inches=box, pad_inches=0, dpi=300)

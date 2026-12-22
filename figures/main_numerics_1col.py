import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.colors import to_rgba
from scipy.ndimage import distance_transform_edt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import NullFormatter
from matplotlib.transforms import blended_transform_factory, Bbox
import matplotlib.text
import matplotlib.offsetbox
from helvetica_labels import label_font_path

K = "#0D0D0D"
plt.rcParams.update({
    "text.usetex": True,

    "text.latex.preamble": (r"\usepackage{lmodern}\usepackage{amsmath}\usepackage{amssymb}"
                            r"\input{ot1lmr.fd}\input{omllmm.fd}\input{omslmsy.fd}"
                            r"\DeclareFontShape{OT1}{lmr}{m}{n}{<->rm-lmr10}{}"
                            r"\DeclareFontShape{OML}{lmm}{m}{it}{<->lmmi10}{}"
                            r"\DeclareFontShape{OMS}{lmsy}{m}{n}{<->lmsy10}{}"),
    "font.family": "serif",
    "font.size": 9,
    "hatch.linewidth": 0.4,
    "pdf.fonttype": 42,
    "text.color": K, "axes.edgecolor": K, "axes.labelcolor": K, "xtick.color": K, "ytick.color": K,
})

_ttf = label_font_path()
label_font = FontProperties(fname=_ttf, size=9)
name_font = FontProperties(fname=_ttf, size=9)

def mixed_label(fig, label, parts):
    """Redraw an axis label as a row of parts on a common baseline, where each part is (text, is_math): the words in
    Helvetica Neue and the math in LaTeX. The original label is kept transparent so that it still sets the layout, and
    the row is centered on it. The row is laid out in inches and then placed in figure coordinates."""
    r = fig.canvas.get_renderer()
    inch = fig.dpi_scale_trans
    vert = label.get_rotation() == 90
    target = label.get_window_extent(r).transformed(inch.inverted())
    label.set_alpha(0)
    gap = 0.28 * name_font.get_size() / 72
    texts, pos = [], 0.0
    for txt, is_math in parts:
        kw = dict(usetex=True, fontsize=9) if is_math else dict(usetex=False, fontproperties=name_font)
        t = fig.text(0, pos, txt, rotation=90, **kw) if vert else fig.text(pos, 0, txt, **kw)
        t.set(transform=inch, rotation_mode="anchor", ha="left", va="baseline", color=K)
        bb = t.get_window_extent(r).transformed(inch.inverted())
        pos += (bb.height if vert else bb.width) + gap
        texts.append(t)
    u = Bbox.union([t.get_window_extent(r).transformed(inch.inverted()) for t in texts])
    dx, dy = (target.x0 + target.x1 - u.x0 - u.x1) / 2, (target.y0 + target.y1 - u.y0 - u.y1) / 2

    fw, fh = fig.get_size_inches()
    for t in texts:
        x, y = t.get_position()
        t.set(transform=fig.transFigure, position=((x + dx) / fw, (y + dy) / fh))
    return texts

def shift(texts, dx, dy):
    """Shift texts placed in figure coordinates by (dx, dy) in figure coordinates."""
    for t in texts:
        x, y = t.get_position()
        t.set_position((x + dx, y + dy))

def extent(fig, texts):
    """Union of the bounding boxes of texts, in figure coordinates."""
    r = fig.canvas.get_renderer()
    return Bbox.union([t.get_window_extent(r).transformed(fig.transFigure.inverted()) for t in texts])

here = os.path.dirname(os.path.abspath(__file__))
rT = np.genfromtxt(f"{here}/data/sqrtN_T.csv", delimiter=",", names=True, dtype=None, encoding=None,
                   converters={1: str})

cols = {"Inf": "#3182bd", "4.3": "#115ca5"}
cours = "#08519c"
cconv = "#737373"
Nt = [10, 20, 50, 100, 200]
W = 246 / 72.27

cpulse = "#6baed6"
csig = "#c00000"

def dim(ax, x0, x1, y, label, inward=False, ly=None, fs=7):
    """Dimension arrow between x0 and x1 at height y with a label centered above it at ly. If inward, the arrow heads
    sit outside the interval and point at its ends, for intervals too short to hold a double arrow."""
    kw = dict(arrowstyle="-|>", mutation_scale=5, lw=0.6, color=K, shrinkA=0, shrinkB=0)
    if inward:
        d = 0.28
        ax.annotate("", xy=(x0, y), xytext=(x0 - d, y), arrowprops=kw)
        ax.annotate("", xy=(x1, y), xytext=(x1 + d, y), arrowprops=kw)
    else:
        ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(kw, arrowstyle="<|-|>"))
    if label:
        ax.text((x0 + x1) / 2, y + 0.12 if ly is None else ly, label, ha="center", va="bottom", fontsize=fs)

sensor_img = plt.imread(f"{os.path.dirname(os.path.abspath(__file__))}/data/sensor.png")

def meter(ax, xc, yc, h):
    """Measurement symbol of Fig. 1d, a rounded square of height h (in y data units) centered at (xc, yc), with a dial
    arc and a needle, drawn in display units so that it stays square."""
    from matplotlib.patches import FancyBboxPatch, Arc
    bb = ax.get_window_extent()
    sx = (bb.height / np.diff(ax.get_ylim())[0]) / (bb.width / np.diff(ax.get_xlim())[0])
    w = h * sx
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={0.18 * w}",
                                fc="white", ec=K, lw=0.8, zorder=6, mutation_aspect=1 / sx,
                                clip_on=False))
    ax.add_patch(Arc((xc, yc - 0.22 * h), 0.62 * w, 0.62 * h, theta1=20, theta2=160, color=K, lw=0.8, zorder=7))
    ax.plot([xc, xc + 0.24 * w], [yc - 0.22 * h, yc + 0.22 * h], color=K, lw=0.8, zorder=7, solid_capstyle="round")

def round_schematic(ax):
    """The axes span the full width of the figure, so that the signal symbol starts at the left edge of the figure and
    the measurement symbol ends at the right edge of panels c and d."""
    ax.set_xlim(0, 10); ax.set_ylim(-1.05, 1.25); ax.axis("off")
    bb = ax.get_window_extent()
    sx = (bb.height / np.diff(ax.get_ylim())[0]) / (bb.width / np.diff(ax.get_xlim())[0])
    hm = 0.95
    wm = hm * sx
    t1, xb = 10 - wm, 6.3
    wp, hp = 0.48, 0.55
    gmin = 0.55
    centers = [3.0, 3.0 + wp + gmin, 5.25, 7.45, 8.55]

    hs_ = 1.15
    ws_ = hs_ * sx * sensor_img.shape[1] / sensor_img.shape[0]
    ys_ = -0.02
    rb = 0.30 * hs_
    yb = ys_ - 0.05 * hs_
    ang = np.deg2rad(-20)
    u = np.linspace(0, 1.75 * rb, 300)
    v = 0.2 * rb * np.sin(2 * np.pi * 2.5 * u / u[-1])
    xw = (u * np.cos(ang) - v * np.sin(ang)) * sx
    yw = u * np.sin(ang) + v * np.cos(ang)
    xw += 0.04 - xw.min()
    yw += yb + 0.73 * rb - yw[-1]
    ax.plot(xw, yw, color=csig, lw=1.2, zorder=6, solid_capstyle="round", clip_on=False)
    xs_ = xw[-1] + 1.15 * rb * sx + 0.03 * ws_
    ax.imshow(sensor_img, extent=(xs_ - ws_ / 2, xs_ + ws_ / 2, ys_ - hs_ / 2, ys_ + hs_ / 2), aspect="auto",
              interpolation="none", zorder=6)
    t0 = xs_ + ws_ / 2 + 0.62
    ax.set_xlim(0, 10); ax.set_ylim(-1.05, 1.25)

    ax.text(t0 - 0.06, 0.0, r"$|{+}\rangle$", ha="right", va="center", fontsize=9)

    for a, b in ((t0, xb - 0.12), (xb + 0.12, t1)):
        x = np.linspace(a, b, 400)
        ax.plot(x, 0.27 * np.cos(2 * np.pi * (x - t0) / 1.15 + 1.6), color=csig, lw=0.9, zorder=3)
    ax.text(5.95, 0.33, r"$f(t)$", color=csig, fontsize=9, ha="center", va="bottom")
    for c in centers:
        ax.add_patch(plt.Rectangle((c - wp / 2, 0), wp, hp, fc=cpulse, ec=K, lw=0.5, alpha=0.75, zorder=3.5))

        ax.text(c, 0.68 * hp, r"$\pi$", fontsize=7, ha="center", va="center", color=K, zorder=5)

    for a, b in ((t0, xb - 0.12), (xb + 0.12, t1)):
        ax.plot([a, b], [0, 0], color=K, lw=0.7, zorder=4)
    for dx in (-0.12, 0.12):
        ax.plot([xb + dx - 0.07, xb + dx + 0.07], [-0.14, 0.14], color=K, lw=0.7, zorder=4)

    meter(ax, 10 - wm / 2, 0.0, hm)

    ax.text(10 - wm / 2, hm / 2 + 0.1, r"$e^{-\tau/T_2}$", ha="center", va="bottom", fontsize=9)

    c = centers[2]
    dim(ax, c - wp / 2, c + wp / 2, hp + 0.15, r"$\tau_\pi$", fs=9)
    dim(ax, centers[0] + wp / 2, centers[1] - wp / 2, hp + 0.15, r"$\tau_{\min}$", fs=9)

    dim(ax, t0, t1, -0.6, None)
    ax.text((t0 + t1) / 2, -0.6, r"$\tau$", ha="center", va="center", fontsize=9,
            bbox=dict(fc="white", ec="none", pad=1.0), zorder=5)

N = 10 ** 3
sqN = np.sqrt(N)
xmin, xmax = 1.0, 10 ** 5.6
emin, emax = 10 ** -1.9, sqN

xlo, ehi = xmin / 10 ** 0.2, emax * 10 ** 0.2
e_scan = emin * 10 ** 0.45

def case_adv(x, e):
    if e < 1:
        if x > sqN / e:
            return 1
        return 2 if x > 1 / e else 3
    return 4 if x > sqN / e else 5

labels_adv = {1: r"$\sqrt{N}$", 2: r"$\epsilon T_2$", 3: r"$O(1)$", 4: r"$\sqrt{N}\Delta/\epsilon$", 5: r"$\Delta T_2$"}

colors_adv = {0: "#ffffff", 1: "#a6c6e8", 2: "#c6dbef", 3: "#ffffff", 4: "#fdbe85", 5: "#fdd9b5"}

def phase(ax):

    n, w = 700, 0.15
    xs = np.logspace(np.log10(xlo), np.log10(xmax), n)
    es = np.logspace(np.log10(emin), np.log10(ehi), n)
    X, E = np.meshgrid(xs, es)
    Z = np.vectorize(case_adv)(X, E)
    rgba = np.array([to_rgba(colors_adv[i]) for i in range(6)])[Z]
    rgba[(Z == 3) | (X < xmin) | (E > emax), 3] = 0
    L = np.where(rgba[..., 3] > 0, Z, 0)
    bnd = np.zeros_like(L, bool)
    bnd[:-1] |= L[:-1] != L[1:]; bnd[1:] |= L[:-1] != L[1:]
    bnd[:, :-1] |= L[:, :-1] != L[:, 1:]; bnd[:, 1:] |= L[:, :-1] != L[:, 1:]
    bb = ax.get_window_extent().transformed(ax.figure.dpi_scale_trans.inverted())
    d = distance_transform_edt(~bnd, sampling=(bb.height / n, bb.width / n))
    rgba[..., 3] *= np.sqrt(np.clip(d / w, 0, 1))
    ax.pcolormesh(X, E, np.clip(rgba, 0, 1), shading="nearest", rasterized=True)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(xlo, xmax); ax.set_ylim(emin, ehi)

    ax.fill([xlo, xmax, xmax, xmin, xmin, xlo], [ehi, ehi, emax, emax, emin, emin], facecolor="white",
            lw=0, zorder=0)

    lw, cb = 0.5, "#c8c8c8"
    for e in (1, emax):
        ax.axhline(e, color=cb, lw=lw)
    ax.axvline(xmin, color=cb, lw=lw)
    for c in (1, sqN):
        ee = np.array([emin, c / xlo])
        ax.plot(c / ee, ee, color=cb, lw=lw)

    ax.scan = (10 ** -0.55 / e_scan, xmax / 10 ** 0.5, e_scan)
    ax.plot(ax.scan[:2], [e_scan, e_scan], color=K, lw=0.7, ls="--", dashes=(3, 2))

    lX, lE = np.log10(X), np.log10(E)
    cen = {}
    for i in (1, 2, 4, 5):
        m = (Z == i) & (X >= xmin) & (E <= emax)
        cen[i] = [lX[m].mean(), lE[m].mean()]
    for i, (lx, le) in cen.items():
        ax.text(10 ** lx, 10 ** le, labels_adv[i], ha="center", va="center", fontsize=7)

    ax.text(xmin * 10 ** 0.06, 10 ** ((np.log10(emin) + np.log10(e_scan)) / 2), labels_adv[3], ha="left",
            va="center", fontsize=7)

    P = 2
    def ticks(lo, hi):
        major = np.arange(np.ceil(lo / P), np.floor(hi / P) + 1) * P
        minor = np.array([m + P * np.log10(k) for m in np.arange(np.floor(lo / P), np.ceil(hi / P)) * P for k in range(2, 10)])
        return major, 10.0 ** minor[(minor > lo) & (minor < hi)]
    xM, xm = ticks(np.log10(xlo), np.log10(xmax))
    ax.set_xticks(10.0 ** xM); ax.set_xticklabels([r"$1/\Delta$" if k == 0 else "" for k in xM])
    ax.set_xticks(xm, minor=True)
    yM, ym = ticks(np.log10(emin), 0)

    ls = np.log10(sqN)
    ym = np.concatenate([ym, 10.0 ** (ls * np.log10(np.arange(2, 10)))])
    yM = np.append(yM[yM <= 0], ls)
    ax.set_yticks(10.0 ** yM); ax.set_yticklabels([r"$\Delta$" if k == 0 else r"$\sqrt{N}\Delta$" if k == ls else "" for k in yM])
    ax.set_yticks(ym, minor=True)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="major", length=3)
    ax.tick_params(which="minor", length=1.5, width=0.5)
    ax.set_xlabel(r"coherence time $T_2$", labelpad=1); ax.set_ylabel(r"signal strength $\epsilon$", labelpad=1)

    p0, p1 = ax.transData.transform([(1, 1), (10, 0.1)])
    ang = np.arctan2(p1[1] - p0[1], p1[0] - p0[0])
    d = np.array([np.cos(ang), np.sin(ang)])
    n = np.array([-np.sin(ang), np.cos(ang)])
    gap, h, lift = 1.0, 5.2, 2.0
    kw = dict(textcoords="offset points", rotation=np.degrees(ang), rotation_mode="anchor", fontsize=6)
    t = (-(gap + h) * n[1] - lift) / abs(d[1])
    ax.annotate(r"$T_2\sim1/\epsilon$", (1 / e_scan, e_scan), xytext=-gap * n + t * d, ha="right", va="top", **kw)
    t = (lift + (gap + h) * n[1]) / abs(d[1])
    ax.annotate(r"$T_2\sim\sqrt{N}/\epsilon$", (sqN, 1.0), xytext=gap * n + t * d, ha="left", va="bottom", **kw)

def fit(Nv, T):
    """Least squares fit of log T against log N; returns the exponent, its standard error, and the fitted function."""
    (a, b), cov = np.polyfit(np.log(Nv), np.log(T), 1, cov="unscaled")
    r = np.log(T) - (a * np.log(Nv) + b)
    da = np.sqrt(cov[0, 0] * (r @ r) / (len(Nv) - 2))
    return a, da, lambda x: np.exp(b) * x ** a

T2s = ["0.06", "0.1", "0.2", "0.5", "1", "2", "4.3", "10", "20", "50"]
xinf = 150.0
Ns = [2, 25, 50, 100]
cN = {2: "#9ecae1", 25: "#6baed6", 50: "#2171b5", 100: "#08306b"}

Tsig = {(r["protocol"], r["T2_ms"], int(r["N"])): r["T_s"] for r in rT}

def inset_scaling(ax):
    """Total sensing time against N at T_2 = infinity of both protocols, on the grid N = 13 ... 200, with the name
    and the fitted exponent written horizontally in the empty corners (conventional top left, ours bottom right)."""
    Nf = np.geomspace(12, 210, 50)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(11, 235); ax.set_ylim(1, 700)
    for prot, c, mk, ms, name, pos in (
            ("ours", cols["Inf"], "o", 1.8, "RM, ", dict(x=0.97, y=0.04, ha="right", va="bottom")),
            ("conv", cconv, "s", 2.0, "CPMG\n", dict(x=0.04, y=0.96, ha="left", va="top"))):
        s = rT[(rT["protocol"] == prot) & (rT["T2_ms"] == "Inf") & (rT["N"] >= 13)]
        s = s[np.argsort(s["N"])]
        a, da, f = fit(s["N"], s["T_s"])
        ax.plot(Nf, f(Nf) * 1e3, color=c, lw=0.6, alpha=0.6)
        ax.plot(s["N"], s["T_s"] * 1e3, mk, color=c, ms=ms)
        ax.text(s=rf"{name}$N^{{{a:.2f}\pm{da:.2f}}}$", transform=ax.transAxes, color=c, fontsize=6,
                linespacing=1.5, **pos)
    ax.set_xticks([20, 100]); ax.set_xticklabels(["20", "100"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([10, 100]); ax.set_yticklabels(["10", "100"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(labelsize=6, length=2, pad=1)
    ax.tick_params(which="minor", length=1.2)
    ax.set_xlabel(r"$N$", fontsize=7, labelpad=0); ax.set_ylabel(r"time (ms)", fontsize=7, labelpad=0.5)

inset_rect = [0.11, 0.57, 0.32, 0.41]

HB_REF, HB = 1.30, 1.60
SQRTN_ALPHA = 0.45

def adv_T2(ax):
    for N in Ns:
        c = cN[N]
        ts = [t for t in T2s if ("ours", t, N) in Tsig and ("conv", t, N) in Tsig]
        x = np.array([float(t) for t in ts])
        a = np.array([Tsig[("conv", t, N)] / Tsig[("ours", t, N)] for t in ts])
        ainf = Tsig[("conv", "Inf", N)] / Tsig[("ours", "Inf", N)]
        ax.plot(x, a, "o-", color=c, ms=3, lw=0.7, label=rf"$N={N}$")
        ax.plot([x[-1], xinf], [a[-1], ainf], ":", color=c, lw=0.7)
        ax.plot(xinf, ainf, "o", color=c, ms=3)
    ax.axhline(1, color="gray", lw=0.6, dashes=(5, 1.5, 1, 1.5))

    for N in Ns:
        ax.axhline(np.sqrt(N), color=cN[N], alpha=SQRTN_ALPHA, lw=0.6, ls="--", dashes=(4, 2), zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.045, 200); ax.set_ylim(0.4, 200)
    ax.set_xticks([float(t) for t in T2s] + [xinf])
    ax.set_xticklabels(T2s + [r"$\infty$"])

    ax.get_xticklabels()[0].set_horizontalalignment("right")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([0.5, 1, 2, 5, 10, 20]); ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    xb = np.sqrt(50 * xinf)
    for dx in (0.96, 1.04):
        ax.plot([xb * dx / 1.03, xb * dx * 1.03], [-0.02, 0.02], transform=ax.get_xaxis_transform(), color=K, lw=0.7,
                clip_on=False)
    ax.set_xlabel(r"coherence time $T_2$ (ms)", labelpad=1); ax.set_ylabel(r"improvement factor $\mathcal{I}$", labelpad=1)
    ax.plot([], [], color="gray", lw=0.6, ls="--", dashes=(4, 2), label=r"$\mathcal{I}=\sqrt{N}$")
    ax.legend(loc="upper right", fontsize=7, frameon=False, handlelength=1.8, handletextpad=0.5, borderaxespad=0.15,
              labelspacing=0.1)

    x_, y_, w_, h_ = inset_rect
    hi = h_ * HB_REF / HB
    inset_scaling(ax.inset_axes([x_, y_ + h_ - hi, w_, hi]))

P = np.genfromtxt(f"{here}/data/maxadv_sweep2.csv", delimiter=",", names=True)

GUIDE_UP = 1.25
GUIDE_LAB_X = {1 / 2: 0.5, 1 / 3: 1.6}

STAR_LAB = {"NV": ((4.5, -4.5), "left", "center"), "Si donor": ((2.5, -5.0), "left", "top"),
            "Ion": ((4.0, -5.0), "right", "top")}

def maxadv(ax):
    xi, y = [], []
    for t in sorted(set(P["T2_us"])):
        q = P[P["T2_us"] == t]
        xi.append(t * 1e-6 / 12e-9); y.append(np.max(q["T_conv_ms"] / q["T_ours_ms"]))
    xi, y = np.array(xi), np.array(y)

    for sl, k, lab in ((slice(0, -2), 1 / 2, r"$\xi^{1/2}$"), (slice(-3, None), 1 / 3, r"$\xi^{1/3}$")):
        xs, ys = xi[sl], y[sl]

        A = GUIDE_UP * np.exp(np.mean(np.log(ys) - k * np.log(xs)))
        x0, x1 = (xs[0] / 1.3, xs[-1] * 1.8) if k == 1 / 2 else (xs[0] / 2.2, xs[-1] / 1.4)
        xg = np.geomspace(x0, x1, 20)
        ax.plot(xg, A * xg ** k, color="#969696", lw=0.7, ls="--", dashes=(3, 2), zorder=0)

        xm = np.sqrt(xs[0] * xs[-1]) * GUIDE_LAB_X[k]
        ax.text(xm, A * xm ** k * 1.12, lab, fontsize=6, color="#525252", ha="right", va="bottom")

    ax.fill_between(xi, 1, y, color=colors_adv[1], lw=0, zorder=-1)
    ax.plot(xi, y, "o", color=cours, ms=3)

    lx, ly = np.log(xi), np.log(y)
    h = lambda x: np.exp(np.interp(np.log(x), lx, ly)) if x <= xi[-1] else y[-1] * (x / xi[-1]) ** (1 / 3)
    for name, T2, tpi, tmin in (("NV", 4.2e-3, 8e-9, 4e-9), ("Si donor", 0.56, 3e-6, 0.0), ("Ion", 2.1, 1.2e-6, 0.0)):
        x = T2 / (tpi + tmin)

        ax.plot(x, h(x), "*", mfc=(0.973, 0.816, 0.376, 0.8), mec="#d98c00", mew=0.7, ms=8, zorder=5)

        off, ha, va = STAR_LAB[name]
        ax.annotate(name, (x, h(x)), xytext=off, textcoords="offset points",
                    fontproperties=FontProperties(fname=_ttf, size=7), usetex=False, ha=ha, va=va, color=K)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(6e3, 2.5e6); ax.set_ylim(10, 250)
    ax.set_xticks([1e4, 1e5, 1e6])
    ax.set_xticklabels([r"$10^4$", r"$10^5$", r"$10^6$"])
    ax.xaxis.set_minor_formatter(NullFormatter())

    ax.set_yticks([10, 100]); ax.set_yticklabels(["10", "100"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"maximum pulse number $\xi$", labelpad=1); ax.set_ylabel(r"improvement factor $\mathcal{I}_{\max}$", labelpad=1)

def cone(fig, axa, axb):
    """Gray cone from the scan line of panel a to the top edge of panel b, in figure coordinates, darkest at the scan
    line and lighter at panel b. It lies on an overlay axes above the panels, so that it also shows over
    panel a below the scan line, and below the figure texts (the axis labels)."""
    inv = fig.transFigure.inverted()
    (x0, y0), (x1, _) = inv.transform(axa.transData.transform([(axa.scan[0], axa.scan[2]), (axa.scan[1], axa.scan[2])]))
    pb = axb.get_position()
    ov = fig.add_axes([0, 0, 1, 1], zorder=0.5)
    ov.set_axis_off(); ov.set_xlim(0, 1); ov.set_ylim(0, 1); ov.patch.set_alpha(0); ov.set_in_layout(False)

    a = (0.04 + 0.36 * np.linspace(0, 1, 256) ** 2)[:, None, None] * np.array([0, 0, 0, 1])
    img = np.broadcast_to(a, (256, 2, 4)).copy()
    img[..., :3] = to_rgba("#8c8c8c")[:3]
    im = ov.imshow(img, extent=[0, 1, pb.y1, y0], origin="lower", aspect="auto", interpolation="bilinear")
    im.set_clip_path(Polygon([(x0, y0), (x1, y0), (pb.x1, pb.y1), (pb.x0, pb.y1)], transform=ov.transData))

def build(width):
    L, R = 0.36, 0.04
    g = 0.49
    B, gv, Tm = 0.34, 0.46, 0.0
    ht, hb = 1.05, HB
    hs, gs = 0.62, 0.14
    wa = (width - L - R) * (inset_rect[0] + inset_rect[2])
    wc = width - L - R - g - wa
    H = B + hb + gv + ht + gs + hs + Tm
    fig = plt.figure(figsize=(width, H))
    yt = (B + hb + gv) / H
    axa = fig.add_axes([L / width, yt, wa / width, ht / H])
    axc = fig.add_axes([(L + wa + g) / width, yt, wc / width, ht / H])
    axb = fig.add_axes([L / width, B / H, (width - L - R) / width, hb / H])
    axs = fig.add_axes([L / width, (B + hb + gv + ht + gs) / H, (width - L - R) / width, hs / H])
    axs.set_xticks([]); axs.set_yticks([]); axs.axis("off")
    phase(axa); adv_T2(axb); maxadv(axc)

    fig.canvas.draw()
    r = fig.canvas.get_renderer()

    xs = [ax.yaxis.label.get_window_extent(r).transformed(fig.transFigure.inverted()) for ax in (axa, axb)]
    xl = min((bb.x0 + bb.x1) / 2 for bb in xs)
    for ax in (axa, axb):
        ax.yaxis.set_label_coords(xl, 0.5, transform=blended_transform_factory(fig.transFigure, ax.transAxes))
    fig.canvas.draw()
    rows = {}
    for key, lab, parts in (
            ("ax", axa.xaxis.label, [("coherence time", False), (r"$T_2$", True)]),
            ("ay", axa.yaxis.label, [("signal strength", False), (r"$\epsilon$", True)]),
            ("bx", axb.xaxis.label, [("coherence time", False), (r"$T_2$", True), ("(ms)", False)]),
            ("by", axb.yaxis.label, [("improvement factor", False), (r"$\mathcal{I}$", True)]),
            ("cx", axc.xaxis.label, [("maximum pulse number", False), (r"$\xi$", True)]),
            ("cy", axc.yaxis.label, [("improvement factor", False), (r"$\mathcal{I}_{\max}$", True)])):
        rows[key] = mixed_label(fig, lab, parts)
        lab.set_visible(False)

    inv = fig.transFigure.inverted()
    tk = next(t for t in axa.yaxis.get_ticklabels() if "sqrt" in t.get_text())
    tb = tk.get_window_extent(r).transformed(inv)
    ua = extent(fig, rows["ay"])
    shift(rows["ay"], tb.x0 - ua.x0, min(0, tb.y0 - 4 / 72 / H - ua.y1))
    ua, ub = extent(fig, rows["ay"]), extent(fig, rows["by"])
    shift(rows["by"], (ua.x0 + ua.x1 - ub.x0 - ub.x1) / 2, 0)

    uc = extent(fig, rows["cx"])
    shift(rows["cx"], axc.get_position().x1 - uc.x1, 0)

    ud = extent(fig, rows["cy"])
    shift(rows["cy"], 0, min(0, axc.get_position().y1 - ud.y1))
    cone(fig, axa, axb)

    x0 = min([axa.get_tightbbox(r).transformed(inv).x0, axb.get_tightbbox(r).transformed(inv).x0,
              extent(fig, rows["ay"]).x0, extent(fig, rows["by"]).x0])
    p = axs.get_position()
    axs.set_position([x0, p.y0, axb.get_position().x1 - x0, p.height])
    round_schematic(axs)

    xa = (extent(fig, rows["ay"]).x0 + extent(fig, rows["ay"]).x1) / 2
    ytop = max(t.get_window_extent(r).transformed(inv).y1 for t in axs.texts)
    fig.text(xa, ytop, "a", fontproperties=label_font, color=K, ha="center", va="top", usetex=False)
    for letter, ax, key in zip("bcd", (axa, axb, axc), ("ay", "by", "cy")):
        bb = extent(fig, rows[key])
        fig.text((bb.x0 + bb.x1) / 2, ax.get_position().y1 + 0.18 / H, letter,
                 fontproperties=label_font, color=K, ha="center", va="top", usetex=False)
    return fig

def crop_box(fig):
    """Tight bounding box of the figure (inches), extended to the full extent of every text, since the tight bounding
    box of matplotlib cuts off part of the x axis label of panel c."""
    r = fig.canvas.get_renderer()
    bbs = [fig.get_tightbbox(r)]
    bbs += [t.get_window_extent(r).transformed(fig.dpi_scale_trans.inverted())
            for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
    return Bbox.union(bbs)

w = W
for _ in range(6):
    fig = build(w)
    fig.canvas.draw()
    box = crop_box(fig)
    if abs(box.width - W) < 1e-3:
        break
    plt.close(fig)
    w *= W / box.width
fig.savefig(f"{here}/main_numerics_1col.pdf", bbox_inches=box, pad_inches=0)
fig.savefig(f"{here}/main_numerics_1col.png", bbox_inches=box, pad_inches=0, dpi=300)

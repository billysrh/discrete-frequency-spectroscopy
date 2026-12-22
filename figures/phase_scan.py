import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from matplotlib.colors import ListedColormap, BoundaryNorm

from helvetica_labels import helvetica_labels, label_font_path
from scipy.optimize import minimize

K = "#0D0D0D"
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{lmodern}\usepackage{amsmath}",
    "font.family": "serif",
    "font.size": 9,
    "pdf.fonttype": 42,
    "text.color": K, "axes.edgecolor": K, "axes.labelcolor": K, "xtick.color": K, "ytick.color": K,
})

_ttf = label_font_path()
label_font = FontProperties(fname=_ttf, size=9)

here = os.path.dirname(os.path.abspath(__file__))
d = np.genfromtxt(f"{here}/data/phase_T.csv", delimiter=",", names=True, dtype=None, encoding=None)

_k = 4 * np.log10(d["eps_over_Delta"])
d = d[np.abs(_k - np.round(_k)) < 1e-3]

N, T2D = 200, 100.0
sqN = np.sqrt(N)

cconv, cours = "#5e5e5e", "#2171b5"
bands = [2000, 100, 10, 5]
mk = {2000: "o", 100: "D", 10: "^", 5: "s"}

msf = {2000: 1.0, 100: 0.75, 10: 1.0, 5: 0.75}
blab = {2000: r"$2$ kHz", 100: r"$100$ Hz", 10: r"$10$ Hz", 5: r"$5$ Hz"}
W = 183 / 25.4
xlo, xhi = 10 ** -2.8, 10 ** 4.6
Tlo, Thi = 1.0, 1e4

Ns = 1e8
sNs = np.sqrt(Ns)
sx_lo, sx_hi = 1.0, 1e7
se_lo, se_hi = 1e-6, 1e10
s_line = 1e5

def sc_conv(t, e):
    if e < 1:
        return 1 if t > 1 / e else 2
    return 3 if e < Ns else 4

def sc_ours(t, e):
    if e < sNs:
        return 1 if t > sNs / e else 2
    if e < Ns ** 0.75:
        return 3
    return 4 if e < Ns else 5

def sc_adv(t, e):
    if e < 1:
        if t > sNs / e:
            return 1
        return 2 if t > 1 / e else 7
    if e < sNs:
        return 3 if t > sNs / e else 4
    if e < Ns ** 0.75:
        return 5
    return 6 if e < Ns else 8

def schematic(ax, case, labels, colors, hlines, dashed, diags, ticks, diag_labs, fs=7, pos={}):
    ts = np.geomspace(sx_lo, sx_hi, 500)
    es = np.geomspace(se_lo, se_hi, 900)
    TT, EE = np.meshgrid(ts, es)
    Z = np.vectorize(case)(TT, EE)
    keys = sorted(labels)
    cmap = ListedColormap([colors[k] for k in keys])
    norm = BoundaryNorm(np.array(keys + [keys[-1] + 1]) - 0.5, cmap.N)
    ax.pcolormesh(TT, EE, Z, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(sx_lo, sx_hi); ax.set_ylim(se_lo, se_hi)
    for e in hlines:
        ax.axhline(e, color=K, lw=0.5)
    for e in dashed:
        ax.axhline(e, color=K, lw=0.5, ls=(0, (3, 2)))
    for c, e_hi in diags:
        ee = np.array([se_lo, e_hi])
        ax.plot(c / ee, ee, color=K, lw=0.5)
    lt, le = np.log10(TT), np.log10(EE)
    for k in keys:
        m = Z == k
        left = m & (TT < s_line)
        m = left if left.sum() >= (m & ~left).sum() else m & ~left

        xk, yk = pos.get(k, (lt[m].mean(), le[m].mean()))
        ax.text(10 ** xk, 10 ** yk, labels[k], fontsize=fs, ha="center", va="center")
    ax.figure.canvas.draw()
    p0, p1 = ax.transData.transform([(1, 1), (10, 0.1)])
    ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    for c, tl, txt in diag_labs:
        ax.text(10 ** tl, c / 10 ** tl * 10 ** 0.3, txt, fontsize=6, ha="left", va="bottom",
                rotation=ang, rotation_mode="anchor")
    ax.axvline(s_line, color=K, lw=1.4, ls=(0, (4, 2)))
    ax.set_xticks([1]); ax.set_xticklabels([r"$1/\Delta$"])
    ax.set_yticks([e for e, _ in ticks]); ax.set_yticklabels([t for _, t in ticks])
    ax.tick_params(which="minor", left=False, bottom=False)
    ax.set_xlabel(r"coherence time $T_2$", labelpad=1); ax.set_ylabel(r"signal strength $\epsilon$", labelpad=1)

regs_conv = (["2", "1", "3", "4"], [-2, -1, -2, -1], [1 / T2D, 1.0, N])
regs_ours = (["2", "1", "3a", "3b", "4"], [-2, -1, 0, -4, -1], [sqN / T2D, sqN, N ** 0.75, N])

def band(b, col):
    s = d[d["Delta_Hz"] == b]
    s = s[np.argsort(s["eps_over_Delta"])]
    ok = np.isfinite(s[col])
    return s["eps_over_Delta"][ok], s[col][ok]

def band_std(b, col):
    s = d[d["Delta_Hz"] == b]
    s = s[np.argsort(s["eps_over_Delta"])]
    return s[col + "_std"][np.isfinite(s[col])]

def local_slopes(x, y):
    return np.sqrt(x[1:] * x[:-1]), np.diff(np.log(y)) / np.diff(np.log(x))

def broken_power(u, c, bps, ks):
    """ln T at u = ln(epsilon/Delta) of the continuous piecewise power law with exponents ks and breakpoints exp(bps)."""
    y = c + ks[0] * u
    for bp, k0, k1 in zip(bps, ks[:-1], ks[1:]):
        y = y + (k1 - k0) * np.maximum(u - bp, 0)
    return y

def fit_breaks(col, regs):
    """Least squares fit of ln T by broken_power with the exponents fixed; free: the breakpoints and one constant."""
    ks, b0 = regs[1], regs[2]
    ok = np.isfinite(d[col])
    u, v = np.log(d["eps_over_Delta"][ok]), np.log(d[col][ok])

    def cost(bps):
        m = broken_power(u, 0.0, np.sort(bps), ks)
        return np.sum((v - m - np.mean(v - m)) ** 2)
    best = min((minimize(cost, np.log(b0) + sh, method="Nelder-Mead",
                         options=dict(xatol=1e-5, fatol=1e-10, maxiter=40000)) for sh in np.linspace(-0.7, 0.7, 5)),
               key=lambda r: r.fun)
    bps = np.sort(best.x)
    c = np.mean(v - broken_power(u, 0.0, bps, ks))
    return c, bps

def regime_marks(ax, names, bps, top=True):
    edges = np.concatenate([[np.log(xlo)], bps, [np.log(xhi)]])
    for bp in bps:
        ax.axvline(np.exp(bp), color="gray", lw=0.5, ls=":")
    if top:
        for name, lo, hi in zip(names, edges[:-1], edges[1:]):
            ax.text(np.exp((lo + hi) / 2), 1.02, name, transform=ax.get_xaxis_transform(), fontsize=7, ha="center", va="bottom")

def time_panel(ax, axs, col_T, pc, regs):

    for b in bands:
        x, y = band(b, col_T)
        ax.plot(x, y, marker=mk[b], color=pc, ms=3 * msf[b], lw=0.7, mfc=pc)
        xs, sl = local_slopes(x, y)
        axs.plot(xs, sl, marker=mk[b], color=pc, ms=2.5 * msf[b], lw=0, mfc=pc)

    names, ks, _ = regs
    c, bps = fit_breaks(col_T, regs)
    uu = np.linspace(np.log(xlo), np.log(xhi), 800)
    ax.plot(np.exp(uu), np.exp(broken_power(uu, c, bps, ks)), color="gray", lw=2.4, alpha=0.35, zorder=0)
    edges = np.concatenate([[np.log(xlo)], bps, [np.log(xhi)]])
    for k, lo, hi in zip(ks, edges[:-1], edges[1:]):
        axs.plot(np.exp([lo, hi]), [k, k], color="gray", lw=2.4, alpha=0.35, solid_capstyle="butt", zorder=0)
    for a_ in (ax, axs):
        a_.set_xscale("log"); a_.set_xlim(xlo, xhi)
    ax.set_yscale("log")
    ax.set_yticks(10.0 ** np.arange(-2, 9, 2))
    ax.set_ylabel(r"total sensing time $\times\,\Delta$")
    ax.tick_params(labelbottom=False)
    regime_marks(ax, names, bps); regime_marks(axs, names, bps, top=False)
    axs.set_ylim(-5, 1); axs.set_yticks([-4, -2, 0])
    axs.axhline(0, color="gray", lw=0.4)
    axs.set_ylabel("local slope")
    axs.set_xlabel(r"signal strength $\epsilon/\Delta$")
    axs.set_xticks([1e-2, 1, 1e2, 1e4])
    print(col_T, "fitted breakpoints", np.round(np.exp(bps), 3), "predicted", np.round(regs[2], 3))
    return c, bps

def build(width):
    L, g, R = 0.9, 0.7, 0.05
    B, vg, Tm = 0.32, 0.68, 0.2
    wl = 2.1
    wr = width - L - R - g - wl
    hT, hs, hsg = 1.35, 0.55, 0.06
    hrow = hT + hsg + hs
    hrow3 = hrow
    H = B + 2 * hrow + hrow3 + 2 * vg + Tm
    fig = plt.figure(figsize=(width, H))

    def ax_at(x, y, w, h):
        return fig.add_axes([x / width, y / H, w / width, h / H])

    y_row = [B + hrow3 + vg + (hrow + vg) * (1 - i) for i in range(2)] + [B]
    xr = L + wl + g
    hm = hrow

    axm1 = ax_at(L, y_row[0], wl, hm)
    schematic(axm1, sc_conv,
              {1: r"$N/\epsilon$", 2: r"$\dfrac{N}{\epsilon^2T_2}$", 3: r"$N\Delta/\epsilon^2$", 4: r"$1/\epsilon$"},
              {1: "#c6dbef", 2: "#deebf7", 3: "#fdd0a2", 4: "#f2f2f2"},
              [1.0, Ns], [], [(1.0, 1.0)],
              [(1.0, r"$\Delta$"), (Ns, r"$N\Delta$")],
              [(1.0, 1.0, r"$T_2=1/\epsilon$")])
    axT1 = ax_at(xr, y_row[0] + hs + hsg, wr, hT)
    axs1 = ax_at(xr, y_row[0], wr, hs)
    fit_c = time_panel(axT1, axs1, "conv_TD", cconv, regs_conv)
    axT1.legend(handles=[
        Line2D([], [], color=cconv, marker="o", ms=3, lw=0.7, label=r"CPMG spectroscopy"),
        Line2D([], [], color="gray", lw=2.4, alpha=0.35, label=r"fitted curve"),
    ], loc="lower left", fontsize=7, frameon=False, handlelength=2.0)

    axm2 = ax_at(L, y_row[1], wl, hm)
    schematic(axm2, sc_ours,
              {1: r"$\sqrt{N}/\epsilon$", 2: r"$\dfrac{N}{\epsilon^2T_2}$", 3: r"$1/\Delta$", 4: r"$N^3\Delta^3/\epsilon^4$", 5: r"$1/\epsilon$"},
              {1: "#c6dbef", 2: "#deebf7", 3: "#e5f5e0", 4: "#f4c7c3", 5: "#f2f2f2"},
              [sNs, Ns ** 0.75, Ns], [], [(sNs, sNs)],
              [(sNs, r"$\sqrt{N}\Delta$"), (Ns ** 0.75, r"$N^{3/4}\Delta$"), (Ns, r"$N\Delta$")],
              [(sNs, 2.4, r"$T_2=\sqrt{N}/\epsilon$")],
              pos={1: (6.0, 2.0)})
    axT2 = ax_at(xr, y_row[1] + hs + hsg, wr, hT)
    axs2 = ax_at(xr, y_row[1], wr, hs)
    fit_o = time_panel(axT2, axs2, "ours_TD", cours, regs_ours)
    axT2.legend(handles=[
        Line2D([], [], color=cours, marker="o", ms=3, lw=0.7, label=r"RM algorithm"),
        Line2D([], [], color="gray", lw=2.4, alpha=0.35, label=r"fitted curve"),
    ], loc="lower left", fontsize=7, frameon=False, handlelength=2.0)

    axm3 = ax_at(L, y_row[2], wl, hrow3)
    schematic(axm3, sc_adv,
              {1: r"$\sqrt{N}$", 2: r"$\epsilon T_2$", 3: r"$\sqrt{N}\Delta/\epsilon$", 4: r"$\Delta T_2$",
               5: r"$N\Delta^2/\epsilon^2$", 6: r"$\epsilon^2/(N^2\Delta^2)$", 7: r"$1$", 8: r"$1$"},

              {1: "#c6dbef", 2: "#deebf7", 3: "#fdd0a2", 4: "#fee6ce", 5: "#e5f5e0", 6: "#f4c7c3", 7: "#f2f2f2",
               8: "#f2f2f2"},
              [1.0, sNs, Ns ** 0.75, Ns], [], [(1.0, 1.0), (sNs, sNs)],
              [(1.0, r"$\Delta$"), (sNs, r"$\sqrt{N}\Delta$"), (Ns ** 0.75, r"$N^{3/4}\Delta$"), (Ns, r"$N\Delta$")],
              [(1.0, 1.0, r"$T_2=1/\epsilon$")])

    axA = ax_at(xr, y_row[2], wr, hrow3)
    for b in bands:
        x, y = band(b, "ours_TD")
        s = d[d["Delta_Hz"] == b]; s = s[np.argsort(s["eps_over_Delta"])]
        ok = np.isfinite(s["ours_TD"])
        s = s[ok]
        axA.plot(s["eps_over_Delta"], s["conv_TD"] / s["ours_TD"], marker=mk[b], color=cours, ms=3 * msf[b], lw=0.7)
    axA.axhline(1, color="gray", lw=0.7, ls="--")
    axA.set_xscale("log"); axA.set_yscale("log"); axA.set_xlim(xlo, xhi); axA.set_ylim(0.02, 200)
    axA.set_xticks([1e-2, 1, 1e2, 1e4])
    axA.set_xlabel(r"signal strength $\epsilon/\Delta$"); axA.set_ylabel(r"improvement factor $\mathcal{I}$")
    uu = np.linspace(np.log(xlo), np.log(xhi), 800)
    axA.plot(np.exp(uu), np.exp(broken_power(uu, fit_c[0], fit_c[1], regs_conv[1]) - broken_power(uu, fit_o[0], fit_o[1], regs_ours[1])),
             color="gray", lw=2.4, alpha=0.35, zorder=0)
    axA.legend(handles=[
        Line2D([], [], color=cours, marker="o", ms=3, lw=0.7, label=r"$\mathcal{I}$"),
        Line2D([], [], color="gray", lw=2.4, alpha=0.35, label=r"ratio of the fitted curves"),
    ], loc="upper left", fontsize=7, frameon=False, handlelength=2.0)
    axA.add_artist(axA.get_legend())
    axA.legend(handles=[Line2D([], [], color="gray", marker=mk[b], ms=3 * msf[b], ls="none", label=r"$\Delta/2\pi=$ " + blab[b])
                        for b in bands], loc="lower left", fontsize=7, frameon=False, ncol=2)

    for ax in (axT1, axs1, axT2, axs2, axA):
        ax.yaxis.set_label_coords(-0.105, 0.5)

    for ax in (axm1, axm2, axm3):
        ax.yaxis.set_label_coords(-0.72 / wl, 0.5)

    fig.canvas.draw()
    for letter, ax in zip("abcdef", [axm1, axT1, axm2, axT2, axm3, axA]):

        x0 = ax.yaxis.label.get_window_extent(fig.canvas.get_renderer()).x0 / fig.bbox.width
        y1 = ax.get_position().y1 + 0.17 / H
        fig.text(x0, y1, letter, fontproperties=label_font, color=K, ha="left", va="top", usetex=False)
    helvetica_labels(fig, _ttf, K)
    return fig

w = W
for _ in range(4):
    fig = build(w)
    fig.canvas.draw()
    got = fig.get_tightbbox(fig.canvas.get_renderer()).width
    if abs(got - W) < 1e-3:
        break
    plt.close(fig)
    w *= W / got
fig.savefig(f"{here}/phase_scan.pdf", bbox_inches="tight", pad_inches=0)
fig.savefig(f"{here}/phase_scan.png", bbox_inches="tight", pad_inches=0, dpi=200)

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import NullFormatter

from helvetica_labels import helvetica_labels, label_font_path
from scipy.stats import binom

K = "#0D0D0D"
plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{lmodern}\usepackage{amsmath}",
                     "font.family": "serif", "font.size": 9, "pdf.fonttype": 42,
                     "text.color": K, "axes.edgecolor": K, "axes.labelcolor": K, "xtick.color": K, "ytick.color": K})
_ttf = label_font_path()
label_font = FontProperties(fname=_ttf, size=9)
here = os.path.dirname(os.path.abspath(__file__))
data = f"{here}/data"
rT = np.genfromtxt(f"{data}/sqrtN_T.csv", delimiter=",", names=True, dtype=None, encoding=None, converters={1: str})
rf = np.genfromtxt(f"{data}/sqrtN_fn.csv", delimiter=",", names=True, dtype=None, encoding=None, converters={1: str})
Nrun, delta, alpha, Nphi = 1000, 0.1, 0.05, 6
T2s = ["Inf", "4.3", "2", "1", "0.5", "0.2"]
cols = {"Inf": "#083c7d", "4.3": "#115ca5", "2": "#2c7cba", "1": "#4d99ca", "0.5": "#77b5d9", "0.2": "#a6cee4"}
cconv, cours, ckal = "#5e5e5e", "#2171b5", "#E69F00"
lab = {t: (r"$T_2=\infty$" if t == "Inf" else rf"$T_2={t}$ ms") for t in T2s}
Nt = [13, 25, 50, 100, 200]; Nscan = [13, 18, 25, 35, 50, 71, 100, 141, 200]
W = 183 / 25.4; eps = 2 * np.pi * 2e3

def k_alpha(N):
    k = 0
    while binom.sf(k, Nrun, delta) > alpha / (N * Nphi): k += 1
    return k / Nrun
def fit(N, T):
    (a, b), cov = np.polyfit(np.log(N), np.log(T), 1, cov="unscaled")
    r = np.log(T) - (a * np.log(N) + b)
    return a, np.sqrt(cov[0, 0] * (r @ r) / (len(N) - 2)), lambda x: np.exp(b) * x ** a
def logx(ax, ticks=Nt):
    ax.set_xscale("log"); ax.set_xticks(ticks); ax.set_xticklabels([str(n) for n in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
def sel(p, t):
    s = rT[(rT["protocol"] == p) & (rT["T2_ms"] == t) & np.isin(rT["N"], Nscan)]
    return s[np.argsort(s["N"])]
CUR = [("ours", t, cols[t], "o", "RM") for t in T2s] + [("conv", "Inf", cconv, "s", "CPMG")]

def build(width):
    L, g, R = 0.52, 0.58, 0.04
    D = 0.5
    B, vg, Tm = 0.34, 0.48, 0.2
    w = (width - L - R - 3 * g) / 4
    hr = [1.35, 1.35, 1.15, 1.15]
    H = B + sum(hr) + 3 * vg + Tm
    fig = plt.figure(figsize=(width, H))
    def axes(col, row, ncol=1, nrow=1, **kw):
        bot = row + nrow - 1
        x = L + col * (w + g); y = B + sum(hr[bot + 1:]) + vg * (3 - bot)
        return fig.add_axes([x / width, y / H, (ncol * w + (ncol - 1) * g) / width,
                             (sum(hr[row:bot + 1]) + (nrow - 1) * vg) / H], **kw)

    axT = axes(0, 0, 2, 2); hs, ls = [], []
    for p, t, c, mk, name in CUR:
        s = sel(p, t); a, da, f = fit(s["N"], s["T_s"]); Nf = np.geomspace(13, s["N"].max(), 50)
        axT.plot(Nf, f(Nf) * 1e3, color=c, lw=0.7, alpha=0.6); axT.plot(s["N"], s["T_s"] * 1e3, mk, color=c, ms=3)
        hs.append(Line2D([], [], color=c, marker=mk, ms=3, lw=0.7)); ls.append(rf"{name}, {lab[t]}, $N^{{{a:.2f}\pm{da:.2f}}}$")
    logx(axT); axT.set_yscale("log"); axT.set_xlim(11.5, 225); axT.set_ylim(0.75, 4000)
    yt = [1, 10, 100, 1000]; axT.set_yticks(yt); axT.set_yticklabels([str(v) for v in yt])
    axT.set_xlabel(r"$N$", labelpad=1); axT.set_ylabel("total sensing time (ms)")
    axT.legend(hs, ls, loc="upper left", fontsize=7, frameon=False, handlelength=1.6, labelspacing=0.2, borderaxespad=0.2)
    ins = axT.inset_axes([0.55, 0.07, 0.43, 0.15])
    for p, t, c, mk, _ in CUR:
        s = sel(p, t); ins.plot(s["N"], s["T_std_s"] / s["T_s"], mk + "-", color=c, ms=1.8, lw=0.5)
    logx(ins, [13, 50, 200]); ins.set_ylim(0.35, 0.65); ins.set_yticks([0.4, 0.5, 0.6])
    ins.tick_params(labelsize=6, length=2, pad=1); ins.set_ylabel(r"$\mathrm{std}/\mathrm{mean}$", fontsize=7, labelpad=1)

    ax = [axes(2, 0), axes(3, 0), axes(2, 1), axes(3, 1)]
    for t in T2s:
        s = sel("ours", t); kw = dict(color=cols[t], ms=2.2, lw=0.7)
        ax[0].plot(s["N"], s["tau_s"] * 1e6, "o-", **kw)
        if t != "Inf": ax[0].axhline(float(t) / 2 * 1e3, color=cols[t], ls=":", lw=0.7)
        ax[1].plot(s["N"], s["M"], "o-", **kw)
        ax[2].plot(s["N"], s["R"], "o-", **kw)
        ax[3].plot(s["N"], s["T_s"] / (s["M"] * s["tau_s"]), "o-", **kw)
    s = sel("conv", "Inf")
    ax[0].plot(s["N"], s["tau_s"] * 1e6, "s-", color=cconv, ms=2.4, lw=0.7)
    ax[1].plot(s["N"], s["M"], "s-", color=cconv, ms=2.4, lw=0.7)
    Nf0 = np.geomspace(13, 200, 50); ax[0].plot(Nf0, np.sqrt(Nf0) / eps * 1e6, color="gray", ls="--", lw=0.8)
    ax[0].set_yscale("log"); ax[0].set_ylim(40, 8000); ax[0].set_yticks([100, 1000]); ax[0].set_yticklabels(["100", "1000"])
    ax[0].legend(handles=[
        Line2D([], [], color="gray", ls="--", lw=0.8, label=r"$\sqrt{N}/\epsilon$"),
        Line2D([], [], color="gray", ls=":", lw=0.8, label=r"$T_2/2$"),
    ], loc="upper center", ncol=2, fontsize=7, frameon=False, handlelength=1.6, handletextpad=0.4, columnspacing=1.0,
        borderaxespad=0.15)
    ax[0].set_ylabel(r"evolution time $\tau_{\mathrm{evo}}$ ($\mu$s)", labelpad=1)
    ax[1].set_yscale("log"); ax[1].set_ylim(4, 4000); ax[1].set_ylabel(r"number of rounds $M$", labelpad=1)
    ax[2].set_ylim(0, 6); ax[2].set_yticks(range(0, 7, 2)); ax[2].set_ylabel("maximum number of\n" r"random modulations $R$", labelpad=3)
    ax[3].set_ylim(0, 6); ax[3].set_yticks(range(0, 7, 2)); ax[3].set_ylabel(r"$T_{\mathrm{RM}}/(M\tau_{\mathrm{evo}})$", labelpad=3)
    for a_ in ax: logx(a_)
    ax[2].set_xlabel(r"$N$", labelpad=1); ax[3].set_xlabel(r"$N$", labelpad=1)

    slots = [(0, 2), (1, 2), (2, 2), (3, 2), (0, 3), (1, 3), (2, 3)]
    Ns = np.array(sorted(set(rf["N"]))); kal = [k_alpha(N) for N in Ns]
    rng = np.random.default_rng(0); axs = []
    for (p, t, *_), (col, row) in zip(CUR, slots):
        a_ = axes(col, row, sharey=axs[0] if axs else None); axs.append(a_)
        pc = cours if p == "ours" else cconv
        s = rf[(rf["protocol"] == p) & (rf["T2_ms"] == t) & (rf["index"] > 0)]
        for N in Ns:
            v = s[s["N"] == N]["rate"]
            if v.size == 0: continue
            a_.scatter(N * np.exp(rng.uniform(-0.12, 0.12, v.size)), v, s=1.0, color=pc, alpha=0.25, lw=0)
            a_.plot(N, v.max(), "_", color=K, ms=6, mew=1.2)
        a_.axhline(delta, color="gray", ls="--", lw=0.7); a_.step(Ns, kal, where="mid", color=ckal, lw=1.0)
        logx(a_); a_.set_ylim(0, 0.16); a_.set_yticks([0, 0.05, 0.1, 0.15])
        a_.set_title(("RM, " if p == "ours" else "CPMG, ") + lab[t], fontsize=7, pad=3)
        if col == 0: a_.set_ylabel(r"$\hat P_{n,\phi}$", labelpad=3)
        a_.tick_params(labelleft=True)
        if row == 3 or col == 3: a_.set_xlabel(r"$N$", labelpad=1)
    axL = axes(3, 3); axL.axis("off")
    axL.legend(handles=[
        Line2D([], [], color=cours, marker="o", ms=2, ls="none", alpha=0.6, label=r"$\hat P_{n,\phi}$, every $(n,\phi)$"),
        Line2D([], [], color=K, marker="_", ms=6, mew=1.2, ls="none", label=r"$\max_{n,\phi}\hat P_{n,\phi}$"),
        Line2D([], [], color=ckal, lw=1.0, label=r"$k_\alpha/N_{\mathrm{run}}$"),
        Line2D([], [], color="gray", ls="--", lw=0.7, label=r"$\delta$")], loc="center", fontsize=7, frameon=False)

    for a_ in [axT] + ax + axs:
        if a_.get_ylabel():
            a_.yaxis.label.set_verticalalignment("top")
            a_.yaxis.set_label_coords(-D / (a_.get_position().width * width), 0.5)
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    for letter, a_ in zip("abcdefghijkl", [axT] + ax + axs):
        x0 = a_.get_position().x0 - D / width
        y1 = inv.transform((0, a_.title.get_window_extent(r).y1))[1] if a_.get_title() else a_.get_position().y1 + 0.17 / H
        fig.text(x0, y1, letter, fontproperties=label_font, color=K, ha="left", va="top", usetex=False)
    helvetica_labels(fig, _ttf, K)
    return fig

w = W
for _ in range(4):
    fig = build(w); fig.canvas.draw()
    got = fig.get_tightbbox(fig.canvas.get_renderer()).width
    if abs(got - W) < 1e-3: break
    plt.close(fig); w *= W / got
fig.savefig(f"{here}/sqrtN_scaling.pdf", bbox_inches="tight", pad_inches=0)
fig.savefig(f"{here}/sqrtN_scaling.png", bbox_inches="tight", pad_inches=0, dpi=250)

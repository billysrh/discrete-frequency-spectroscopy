import re
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import Bbox

def _parts(line):
    """Split a line into (text, is_math, space_before), where the text of a word part has no outer spaces."""
    out, space = [], False
    for chunk in re.split(r"(\$[^$]*\$)", line):
        if not chunk:
            continue
        if chunk.startswith("$"):
            out.append((chunk, True, space)); space = False
        else:
            if chunk.strip():
                out.append((chunk.strip(), False, space or chunk[0] == " "))
                space = chunk[-1] == " "
            else:
                space = True
    return out

def _mixed(fig, label, ttf, color):
    r = fig.canvas.get_renderer()
    inch = fig.dpi_scale_trans
    vert = label.get_rotation() == 90
    size = label.get_fontsize()
    font = FontProperties(fname=ttf, size=size)
    target = label.get_window_extent(r).transformed(inch.inverted())
    gap = 0.28 * size / 72
    ls = label._linespacing
    ls = ls if isinstance(ls, (int, float)) else 1.2
    step = ls * size / 72
    box = lambda ts: Bbox.union([t.get_window_extent(r).transformed(inch.inverted()) for t in ts])
    rows = []
    for k, line in enumerate(label.get_text().split("\n")):
        row, pos = [], 0.0
        for txt, is_math, space in _parts(line):
            pos += gap if space and row else 0.0
            kw = dict(usetex=True, fontsize=size) if is_math else dict(usetex=False, fontproperties=font)

            t = fig.text(k * step, pos, txt, rotation=90, **kw) if vert else fig.text(pos, -k * step, txt, **kw)
            t.set(transform=inch, rotation_mode="anchor", ha="left", va="baseline", color=color)
            bb = t.get_window_extent(r).transformed(inch.inverted())
            pos += bb.height if vert else bb.width
            row.append(t)
        rows.append(row)

    ext = [box(row) for row in rows]
    mid = lambda b: (b.y0 + b.y1) / 2 if vert else (b.x0 + b.x1) / 2
    m0 = mid(Bbox.union(ext))
    for row, b in zip(rows, ext):
        for t in row:
            x, y = t.get_position()
            t.set_position((x, y + m0 - mid(b)) if vert else (x + m0 - mid(b), y))
    texts = [t for row in rows for t in row]
    u = box(texts)
    dx, dy = (target.x0 + target.x1 - u.x0 - u.x1) / 2, (target.y0 + target.y1 - u.y0 - u.y1) / 2

    fw, fh = fig.get_size_inches()
    for t in texts:
        x, y = t.get_position()
        t.set(transform=fig.transFigure, position=((x + dx) / fw, (y + dy) / fh))
    label.set_visible(False)
    return texts

def helvetica_labels(fig, ttf, color):
    fig.canvas.draw()
    done = {}
    for ax in fig.axes + [c for a in fig.axes for c in a.child_axes]:
        for label in (ax.xaxis.label, ax.yaxis.label):
            s = label.get_text()
            if id(label) in done or not s or not label.get_visible() or not ax.get_visible():
                continue
            if not re.sub(r"\$[^$]*\$", "", s).strip():
                continue
            done[id(label)] = _mixed(fig, label, ttf, color)
    return done

def label_font_path():
    """Use the system typeface when available, otherwise Matplotlib's bundled sans."""
    from pathlib import Path
    from matplotlib.font_manager import findfont
    from tempfile import TemporaryDirectory
    from fontTools.ttLib import TTFont
    source = Path("/System/Library/Fonts/HelveticaNeue.ttc")
    if not source.exists():
        return findfont("DejaVu Sans")
    label_font_path.directory = TemporaryDirectory()
    target = Path(label_font_path.directory.name) / "Regular.ttf"
    with TTFont(source, fontNumber=0) as font:
        font.save(target)
    return str(target)

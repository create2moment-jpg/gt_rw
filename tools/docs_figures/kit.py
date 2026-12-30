"""Drawing kit for the figures of our documents: one self-contained SVG per figure, with layout checks.

Coordinates are SVG units, x to the right, y down. A figure is shown at about its own size, so a text of size 16 reads like the page around it.
Colours are names with one meaning in every figure (``COLOURS``); the file holds a light and a dark set. ``data-theme`` on the root wins, else
the setting of the system counts (GitHub).
"""
from __future__ import annotations

import html
import math
from collections.abc import Sequence
from dataclasses import dataclass

#        name     light      dark        meaning
COLOURS = {
    "bg": ("#ffffff", "#1c1c1e"),       # the paper
    "panel": ("#f5f5f7", "#262629"),
    "text": ("#1d1d1f", "#f5f5f7"),
    "soft": ("#62626a", "#a5a5ad"),     # second text, limits, axes
    "line": ("#d2d2d7", "#48484c"),
    "ego": ("#3a3a3f", "#d1d1d6"),      # our own vehicle
    "label": ("#1f7a34", "#4cd471"),    # what the label says
    "points": ("#0060c7", "#4da3ff"),   # what the sensor measured
    "ignore": ("#a85f00", "#ffb340"),   # ignore regions
    "wrong": ("#c4271d", "#ff6961"),    # lost, wrong
    "model": ("#7a3fc2", "#c39bff"),    # what the model works out
}
FONT = "-apple-system,'Segoe UI',Roboto,'Noto Sans','Liberation Sans',Arial,sans-serif"
CHAR = 0.56        # mean width of a letter, in sizes
MARGIN = 1.15      # fonts differ between machines


def _vars(i: int) -> str:
    return "".join(f"--{k}:{v[i]};" for k, v in COLOURS.items())


STYLE = (f"svg{{{_vars(0)}font-family:{FONT}}}@media(prefers-color-scheme:dark){{svg{{{_vars(1)}}}}}"
         f'svg[data-theme="light"]{{{_vars(0)}}}svg[data-theme="dark"]{{{_vars(1)}}}')


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    name: str

    def overlaps(self, o: Box) -> bool:
        return self.x < o.x + o.w and o.x < self.x + self.w and self.y < o.y + o.h and o.y < self.y + self.h


def text_width(s: str, size: float, bold: bool = False) -> float:
    """Estimated width on the widest of the fonts."""
    return len(s) * size * CHAR * MARGIN * (1.06 if bold else 1)


class Figure:
    """One figure. ``title`` stands in the picture, ``about`` describes it for screen readers."""

    def __init__(self, name: str, w: int, h: int, title: str, about: str) -> None:
        self.name, self.w, self.h, self.about = name, w, h, about
        self.out: list[str] = []
        self.texts: list[Box] = []
        self.panels: list[Box] = []
        self.problems: list[str] = []
        self.text(32, 44, title, size=24, bold=True)

    def text(self, x: float, y: float, s: str, *, size: float = 16, bold: bool = False, colour: str = "text", anchor: str = "start") -> None:
        """Text with its baseline at y; ``anchor`` is start, middle or end."""
        w = text_width(s, size, bold)
        b = Box(x - {"start": 0, "middle": w / 2, "end": w}[anchor], y - size * 0.8, w, size, s)
        home = next((p for p in reversed(self.panels) if p.x <= x <= p.x + p.w and p.y <= y <= p.y + p.h), Box(0, 0, self.w, self.h, "picture"))
        if b.x < home.x + 8 or b.x + b.w > home.x + home.w - 8 or b.y < home.y or b.y + b.h > home.y + home.h:
            self.problems.append(f"text leaves the {home.name}: {s!r}")
        self.problems += [f"text {s!r} overlaps {o.name!r}" for o in self.texts if b.overlaps(o)]
        self.texts.append(b)
        self.out.append(f'<text x="{x:g}" y="{y:g}" font-size="{size:g}"{" font-weight=" + chr(34) + "600" + chr(34) if bold else ""} text-anchor="{anchor}" fill="var(--{colour})">'
                        f"{html.escape(s, quote=False)}</text>")

    def panel(self, x: float, y: float, w: float, h: float, title: str = "") -> None:
        if x < 0 or y < 0 or x + w > self.w or y + h > self.h:
            self.problems.append(f"panel leaves the picture: {title!r}")
        self.panels.append(Box(x, y, w, h, "panel"))
        self.rect(x, y, w, h, fill="panel", r=14)
        if title:
            self.text(x + 20, y + 32, title, size=17, bold=True)

    def rect(self, x: float, y: float, w: float, h: float, *, fill: str = "", stroke: str = "", width: float = 2, r: float = 0, dash: str = "", tint: float = 1) -> None:
        self.out.append(f'<rect x="{x:.5g}" y="{y:.5g}" width="{w:.5g}" height="{h:.5g}" rx="{r:g}"{self._paint(fill, stroke, width, dash, tint)}/>')

    def strokes(self, boxes: Sequence[tuple[float, float]], w: float, h: float, *, fill: str, tint: float = 1) -> None:
        """Many equal rectangles as one shape; ``boxes`` holds their top left corners."""
        if boxes:
            self.out.append(f'<path d="{"".join(f"M{x:.5g},{y:.5g}h{w:g}v{h:g}h-{w:g}z" for x, y in boxes)}"{self._paint(fill, "", 0, "", tint)}/>')

    def circle(self, x: float, y: float, r: float, *, fill: str = "", stroke: str = "", width: float = 2, dash: str = "", tint: float = 1) -> None:
        self.out.append(f'<circle cx="{x:.5g}" cy="{y:.5g}" r="{r:.5g}"{self._paint(fill, stroke, width, dash, tint)}/>')

    def line(self, *points: tuple[float, float], colour: str = "soft", width: float = 2, dash: str = "") -> None:
        self.out.append(f'<path d="M{" L".join(f"{x:.5g},{y:.5g}" for x, y in points)}"{self._paint("", colour, width, dash, 1)}/>')

    @staticmethod
    def _paint(fill: str, stroke: str, width: float, dash: str, tint: float) -> str:
        return ((f' fill="var(--{fill})"' if fill else ' fill="none"') + (f' fill-opacity="{tint:g}"' if fill and tint != 1 else "")
                + (f' stroke="var(--{stroke})" stroke-width="{width:g}"' if stroke else "") + (f' stroke-dasharray="{dash}"' if dash else ""))

    def arrow(self, a: tuple[float, float], b: tuple[float, float], *, colour: str = "soft", width: float = 2.5, both: bool = False) -> None:
        self.line(a, b, colour=colour, width=width)
        for p, q in ((a, b), (b, a))[: 2 if both else 1]:
            t = math.atan2(q[1] - p[1], q[0] - p[0])
            self.line((q[0] - 10 * math.cos(t + 0.5), q[1] - 10 * math.sin(t + 0.5)), q, (q[0] - 10 * math.cos(t - 0.5), q[1] - 10 * math.sin(t - 0.5)), colour=colour, width=width)

    def scale_bar(self, x: float, y: float, metre: float, metres: float = 1) -> None:
        """A bar of so many metres; ``metre`` is the length of one in the drawing. Its text stands to the right."""
        e = x + metre * metres
        self.line((x, y - 6), (x, y + 6), colour="text")
        self.line((x, y), (e, y), colour="text")
        self.line((e, y - 6), (e, y + 6), colour="text")
        self.text(e + 10, y + 5, f"{metres:g} m", size=15)

    def ego(self, x: float, y: float, w: float = 74, h: float = 32) -> None:
        """Our own vehicle from above, nose to the right; x, y is the centre."""
        self.rect(x - w / 2, y - h / 2, w, h, fill="ego", r=8)
        self.rect(x + w * 0.12, y - h * 0.36, w * 0.17, h * 0.72, fill="bg", r=3, tint=0.85)

    def svg(self) -> str:
        body = "\n".join(self.out)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" role="img">\n'
                f"<!-- drawn by tools/docs_figures/build.py; do not edit -->\n<title>{html.escape(self.about)}</title>\n<style>{STYLE}</style>\n"
                f'<rect width="{self.w}" height="{self.h}" rx="16" fill="var(--bg)"/>\n{body}\n</svg>\n')

"""The page as Markdown, for an AI agent or a text editor. It is made from the finished page and not from the data, so the two can never say different
things. It knows only the tags :mod:`sensor_state.report.render` writes.

    write(for_agent(render(data)), Path("/data/night_store/export/report.md"))
"""

from __future__ import annotations

from html.parser import HTMLParser

HOW_TO_READ = """> **For an AI agent.** This is a measured evaluation of an object detection model on labelled driving sequences. Use only numbers from this file and
> name the section they are from.
>
> - Separate what is measured from what you conclude. A difference without an interval, or with an interval that includes 0, is not a finding.
> - A weak spot marked "only a hint" or "not confirmed" is a guess to check, not a result.
> - Causes (section 4) say in which step an object was lost. They do not prove what to change in training.
> - Good questions: which weak spot costs the most and is confirmed; which cause explains it; which data or change would show it; what this file cannot tell (section 6).
> - After an overnight run the same data for a program is in `report.json` beside `report.md`. Every object is in the results store: `python -m sensor_state metrics --help`, and
>   `weakspots`, `why`, `budget`.
"""
_SKIP = {"style", "title"}


class _Page(HTMLParser):
    """Text of the page, block by block."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.text = ""
        self.skip = 0
        self.cells: list[str] = []
        self.head = False
        self.wide = 1
        self.in_row = False
        self.in_header = False
        self.numbered: list[bool] = []
        self.no = 0

    def _take(self) -> str:
        text, self.text = " ".join(self.text.split()), ""
        return text

    def _block(self, before: str = "") -> None:
        if text := self._take():
            self.out += [before + text, ""]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "header":
            self.in_header = True
        if tag in _SKIP:
            self.skip += 1
        elif tag in ("h1", "h2", "h3", "p", "table", "header", "footer", "dl"):
            self._block()
        elif tag == "tr":
            self.cells, self.head, self.in_row = [], False, True
        elif tag in ("td", "th"):
            self.text, self.head = "", tag == "th"
            self.wide = int(dict(attrs).get("colspan") or 1)
        elif tag in ("small", "span") and self.text.strip() and (tag == "small" or self.in_header or dict(attrs).get("class") == "l"):
            self.text += " " if self.in_row or self.text.endswith(":") else " · "
        elif tag in ("ol", "ul"):
            self._block()
            self.numbered.append(tag == "ol")
            self.no = 0

    def handle_endtag(self, tag: str) -> None:
        if tag == "header":
            self.in_header = False
        if tag in _SKIP:
            self.skip -= 1
        elif tag in ("h1", "h2", "h3"):
            self._block("#" * int(tag[1]) + " ")
        elif tag in ("p", "header", "footer"):
            self._block()
        elif tag == "span" and self.text.strip().isdigit() and not self.in_row:  # the number of a section
            self.text += ". "
        elif tag == "b":
            self.text += ":"
        elif tag in ("td", "th"):
            self.cells += [self._take().replace("|", "\\|"), *[""] * (self.wide - 1)]
        elif tag == "tr":
            self.out.append("| " + " | ".join(self.cells) + " |")
            if self.head:
                self.out.append("|" + " --- |" * len(self.cells))
            self.in_row = False
        elif tag == "table":
            self.out.append("")
        elif tag == "li":
            self.no += 1
            self.out.append((f"{self.no}. " if self.numbered[-1] else "- ") + self._take())
        elif tag in ("ol", "ul"):
            self.numbered.pop()
            self.out.append("")
        elif tag == "dt":
            self.text = f"- **{self._take()}:** "
        elif tag == "dd":
            self.out.append(self._take())
        elif tag == "dl":
            self.out.append("")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.text += data


def for_agent(page: str) -> str:
    """The Markdown of a page made by :func:`sensor_state.report.render`, with a few rules for the reader after its title."""
    p = _Page()
    p.feed(page)
    p.close()
    lines = p.out
    at = next((i for i, x in enumerate(lines) if x.startswith("# ")), 0)
    lines[at + 1:at + 1] = ["", *HOW_TO_READ.splitlines(), ""]
    out: list[str] = []
    for x in lines:
        if x or (out and out[-1]):
            out.append(x)
    return "\n".join(out).rstrip() + "\n"

# Docs: read the documents in the workbench

Tab **Docs** (sidebar, Workbench). It shows every Markdown document of this repository: improvement plans, prompts, dataset checks, feature pages, commands. Read-only.

## Use
- **Bar, always in view:** *Index* and *Outline* show or hide the lists beside the page (keys `[` and `]`), *Width* is a slider with *Full* for the whole window, *Aa* has text size and typeface (sans or serif), *Theme* the colours for reading, *More* folds all sections and copies the link, the path or the page. All of it is remembered in this browser; your place in the text stays when the page changes its shape.
- **Themes:** White, Paper, Grey, Night, or the same as the workbench (default). They colour this tab only, with its diagrams and figures.
- **Index by subject:** *Improve the GT model*, *How the GT model works*, *Checks*, *Online model*, *Use the workbench*, *Run on the machine*, *How the tool is built*. *Working notes* at the end holds plans, templates and everything without a place of its own. The files stay where they are; the rules are `SHELVES` in `docs_logic.js`.
- **Start page:** where you stopped reading, four questions with the pages that answer them, and the latest changes. *Documents* in the bar leads back to it.
- **Search:** `/` goes to it. A hit contains every word; titles come first. Arrow keys walk through the hits, Enter opens the first. The page opens at the section of the hit with the words marked; the arrows below the bar go to the next match.
- **Sections:** the arrow left of a title folds it, `#` right of it copies its link. A page whose sections have no numbers of their own gets them. The line below the bar shows how far you are.
- **File names** in the text, such as `04_query_lifecycle.md`, lead to that page when only one can be meant.
- **References:** rest on a link, or on an id like F-98, FP-10 or D3, to see what it says without leaving the page.
- **Tables:** click a header to sort (a third click gives the order of the file). From 12 rows a filter appears. *Enlarge* opens a wide table over the whole window.
- **Cards:** six or more entries of the form `### Title` + `- **Label:** text` show as cards. A line `- **State:** open` becomes a chip and a filter with counts, as in the list of concerns. The state is only in the file; the tab never writes.
- **Outline** (right): the section on screen is marked. Links between documents work, web links open in a new browser tab.
- **Diagrams** are drawn in the colours of the workbench. *Enlarge* opens one over the whole window (Ctrl + wheel zooms, drag moves, Esc closes), *Source* shows its text. A flowchart too wide to read is laid out in the other direction.
- **Figures:** a picture (`.svg`, `.png`) alone in its paragraph is numbered; an italic paragraph after it is its caption. Click it for the large view, *Save as PNG* there gives a file for slides.
- **Code** is coloured for Python, shell, YAML, JSON, JavaScript and SQL.
- **Copy** on a block copies a prompt or command. *More > Copy path* gives the path to name in a Copilot chat, *Copy page as Markdown* the whole document.
- The open page is in the address: reload keeps it, Back returns to the page before, and the link can be sent.

## Limits
- Formulas show as their source. A diagram with a mistake in its text shows its source and the reason.
- Links to code files are not opened (dotted underline; the path is in the tooltip).
- Documents are found in the workspace root and in `docs`, `features`, `commands`, `feature_development`, `roadmap`, `worklog`, `scenario_study`, `integration_package`, `modules` (`FOLDERS` in `docs_pages/library.py`). Only `.md`, at most 2 MB, no links, no names starting with a dot.

## Draw a figure
Our figures lie in `docs/figures/` and are drawn by `tools/docs_figures/`: one function per figure in `figures.py`, shapes and colours in `kit.py`. `python tools/docs_figures/build.py` writes them and reports text that does not fit or overlaps; a test keeps them up to date. Numbers are named values with their source, colours have one meaning everywhere (green label, blue measured, amber ignore region, red lost or wrong), and the picture says what is an example.

## Code
Plugin `kernel.docs` (switch it off in *Solution*). `backend/gtdebug_backend/docs_pages/`, `ext/docs.py`, `frontend/js/tabs/ext/docs*.js` (`docs_page.js` tables, cards, folding, marked words; `docs_peek.js` previews; `docs_figure.js` pictures, shown as `<img>` so that nothing in an SVG runs; `docs_reading.js` the bar and what it remembers; `docs_start.js` start page; `docs_code.js` colours of code; `docs_style.js` styles and reading themes), `frontend/js/components/markdown.js` (builds nodes, never runs HTML of a document), `frontend/js/components/diagram.js` (Mermaid from `frontend/vendor/`, loaded with the first diagram, no network). Tests: `tests/backend/test_docs_pages.py`, `tests/frontend/test_docs.js`.

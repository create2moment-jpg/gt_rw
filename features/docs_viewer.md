# Docs: read the documents in the workbench

Tab **Docs** (sidebar, Workbench). It shows every Markdown document of this repository: improvement plans, prompts, dataset checks, feature pages, commands. Read-only.

## Use
- **Start page:** four questions with the pages that answer them, and the latest changes. *All documents* leads back to it.
- **Search:** `/` goes to it. A hit contains every word; titles come first. Arrow keys walk through the hits, Enter opens the first. The page opens at the section of the hit with the words marked; the arrows in the bar go to the next match.
- **Reading mode:** hides both lists, the page gets the whole width; remembered in this browser. **Fold all** leaves only the section titles; the arrow left of a title folds one.
- **References:** rest on a link, or on an id like F-98, FP-10 or D3, to see what it says without leaving the page.
- **Tables:** click a header to sort (a third click gives the order of the file). From 12 rows a filter appears. *Enlarge* opens a wide table over the whole window.
- **Cards:** six or more entries of the form `### Title` + `- **Label:** text` show as cards. A line `- **State:** open` becomes a chip and a filter with counts, as in the list of concerns. The state is only in the file; the tab never writes.
- **Outline** (right): the section on screen is marked. Links between documents work, web links open in a new browser tab.
- **Diagrams** are drawn in the colours of the workbench. *Enlarge* opens one over the whole window (Ctrl + wheel zooms, drag moves, Esc closes), *Source* shows its text. A flowchart too wide to read is laid out in the other direction.
- **Width:** the page uses the whole monitor; only running text keeps a line length that reads well.
- **Copy** on a block copies a prompt or command. *Copy path* gives the path to name in a Copilot chat, *Copy page* the whole document as Markdown.
- The open page is in the address: reload keeps it, Back returns to the page before, and the link can be sent.

## Limits
- Formulas show as their source. A diagram with a mistake in its text shows its source and the reason.
- Links to code files are not opened (dotted underline; the path is in the tooltip).
- Documents are found in the workspace root and in `docs`, `features`, `commands`, `feature_development`, `roadmap`, `worklog`, `scenario_study`, `integration_package`, `modules` (`FOLDERS` in `docs_pages/library.py`). Only `.md`, at most 2 MB, no links, no names starting with a dot.

## Code
Plugin `kernel.docs` (switch it off in *Solution*). `backend/gtdebug_backend/docs_pages/`, `ext/docs.py`, `frontend/js/tabs/ext/docs*.js` (`docs_page.js` tables, cards, folding, marked words; `docs_peek.js` previews), `frontend/js/components/markdown.js` (builds nodes, never runs HTML of a document), `frontend/js/components/diagram.js` (Mermaid from `frontend/vendor/`, loaded with the first diagram, no network). Tests: `tests/backend/test_docs_pages.py`, `tests/frontend/test_docs.js`.

# Docs: read the documents in the workbench

Tab **Docs** (sidebar, Workbench). It shows every Markdown document of this repository: improvement plans, prompts, dataset checks, feature pages, commands. Read-only.

## Use
- **Start page:** the most useful documents and the latest changes. *All documents* leads back to it.
- **Left:** the folders, or the hits when you type in *Search all documents*. A hit contains every word; hits in titles come first.
- **Page:** links between documents work, web links open in a new browser tab. *On this page* jumps to a section.
- **Diagrams** are drawn in the colours of the workbench. *Enlarge* opens one over the whole window (Ctrl + wheel zooms, drag moves, Esc closes), *Source* shows its text. A flowchart too wide to read is laid out in the other direction.
- **Width:** the page uses the whole monitor; only running text keeps a line length that reads well.
- **Copy** on a block copies a prompt or command. *Copy path* gives the path to name in a Copilot chat, *Copy page* the whole document as Markdown.
- The open page is in the address: reload keeps it, Back returns to the page before, and the link can be sent.

## Limits
- Formulas show as their source. A diagram with a mistake in its text shows its source and the reason.
- Links to code files are not opened (dotted underline; the path is in the tooltip).
- Documents are found in the workspace root and in `docs`, `features`, `commands`, `feature_development`, `roadmap`, `worklog`, `scenario_study`, `integration_package`, `modules` (`FOLDERS` in `docs_pages/library.py`). Only `.md`, at most 2 MB, no links, no names starting with a dot.

## Code
Plugin `kernel.docs` (switch it off in *Solution*). `backend/gtdebug_backend/docs_pages/`, `ext/docs.py`, `frontend/js/tabs/ext/docs*.js`, `frontend/js/components/markdown.js` (builds nodes, never runs HTML of a document), `frontend/js/components/diagram.js` (Mermaid from `frontend/vendor/`, loaded with the first diagram, no network). Tests: `tests/backend/test_docs_pages.py`, `tests/frontend/test_docs.js`.

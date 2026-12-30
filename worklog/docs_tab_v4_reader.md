# Docs tab, fourth version: a reader, not a file list

**State 2026-12-30:** plan reviewed (Opus) and corrected, see *After the review*; built and looked at in all four themes. Not tried on the A6000.
**Owner's words (v5.371, A6000):** "I don't see an option to adjust the width. No option to show and hide index. Or theme. It's just basic documentation, nothing like modern high quality." Reference: the owner's own book (`sparse_detection_documentation`, port 8766).
**Goal:** someone who opens Docs sees within five seconds how to set the page up, and finds a topic by its subject, not by its file name.

## Why the third version failed
1. Width and hiding exist since v5.365, but behind *Aa* and *Reading mode* at the far right, among copy buttons. Not seen = not there.
2. No theme in the tab.
3. The left list is the folder tree of 331 files. Working notes (plans, worklogs, templates) stand beside the pages worth reading; the owner landed on "Documentation plan".
4. The page looks like rendered Markdown: one typeface, no section numbers, no opening line, plain code, file names in tables that lead nowhere.

## Decisions
1. **Reading bar, always in view,** in this order: `[Index]` breadcrumb ... `Width [slider] 1200 px [Full]`, `[Aa]`, `[Theme]`, `[Outline]`, `[More]`. *Index* and *Outline* are separate switches (`aria-pressed`), keys `[` and `]`. *Reading mode* goes away: it is both off. *More* holds Fold all, Copy path, Copy page, Print. On a narrow bar the slider moves into *Aa*.
2. **Themes for reading,** only inside this tab: Same as workbench (default), White, Paper, Grey, Night. A theme is a set of the existing tokens on `.docs[data-reading]`; no second set of styles. Diagrams and figures take light or dark from the computed `color-scheme` of their own card instead of from the page root; large view and previews open inside `.docs` (top layer), so they inherit the theme.
   *Rejected:* changing the theme of the whole workbench from here (surprises in the other tabs).
3. **Aa:** text size, typeface (Sans default, Serif as in the book, both system fonts, nothing downloaded), line spacing (normal, relaxed).
4. **Index by subject.** `docs_logic.js` gets `SHELVES`: title + path rules, first match wins. *Improve the GT model*, *How the GT model works*, *Checks on data and results*, *Online model (1v5r)*, *Use the workbench*, *Run on the machine*, *How the tool is built*, *Working notes* (closed; everything without a shelf lands here, so nothing can disappear). Shelf titles as small caps, pages numbered as in their file name, folders inside a shelf stay foldable. The files do not move.
5. **Page:** line above the title with the shelf; first paragraph as the opening line when it is plain and short; reading time in the facts; numbered level 2 sections (not when the heading has its own number or id); a thin progress line under the bar; a link sign beside headings that copies the address of the section; notes with icon and colour edge; comments, strings, keywords and numbers coloured in Python, shell, YAML and JSON.
6. **File names lead to their page:** `code` that is exactly the path or unique file name of a known document becomes a link.
7. **Start page:** short intro, the four questions as cards with a colour each, *Continue reading* (last pages of this browser), latest changes without working notes.

Kept: search, cards, sort and filter, folding, previews, figures, large view.

## After the review
- The slider sets the real text column; *Full* removes the line cap too. Characters per line stand beside it.
- A theme sets `color`, `background`, `color-scheme` and the full token set of `mac.css`, not only the tokens. Contrast is tested per theme.
- `openLarge`, table enlarge and previews get a `host`; previews become `popover="manual"` (top layer), because `position: fixed` inside a container may sit wrong.
- Diagrams and figures read `color-scheme` of their own card when they are drawn, and are drawn again after a change of the reading theme.
- Keys: `[` and `]` belong to the decoder layer in the workbench. Docs takes them first while it is open, like `/`. Arrow, Home, End, Page and space keys inside Docs stay in Docs.
- Outline and index open as an overlay when the window is narrow; the outline button is off with a reason when a page has none.
- One shelf model feeds index, breadcrumb and Previous/Next. Longest prefix wins, names with `_` first are working notes.
- Opening line only when the first paragraph is not metadata ("Status:", "Date:").
- Numbers and link signs are drawn by CSS, so the text of headings stays as it is. A page is numbered only if no heading has its own number.
- The place in the text is kept when width, size, typeface or lists change.
- Search matches get their own row, only while there are some.
- Dropped: line spacing, reading time. Kept against the review: Grey (the owner was told; it is only tokens).

## Settings
`gtwb.docs.reading.2` = `{width, size, face, spacing, theme, index, outline}`; read with a default for every odd value; `reading.1` and `docs.wide` are taken over once.

## Steps
1. `docs_reading.js` (state, bar controls, panel). 2. Themes in `docs_style.js`; theme source in `diagram.js`, `docs_figure.js`, `docs_peek.js`. 3. Shelves + index. 4. Page dressing + `docs_code.js` (colouring). 5. Start page. 6. Tests, look at it in all themes at 1920, 2560 and narrow; feature page; commit, push.

## Tests
Settings: odd values, take-over. Index and outline switches, keys not inside a field. Every document is on exactly one shelf. Theme: tokens on the frame, diagram drawn again with the right colours, workbench theme untouched. File name links: unique only. Colouring never changes the text. Existing Docs tests stay green.

## Not now
Own colours, drag to resize the index, notes in the margin, new text for pages 01 and 02 (content, separate step).

## Open
- `check.py --only-frontend` often stops at the test *docs.figure* (three of three runs on the unchanged main too): the headless browser runs on a simulated clock that does not wait for the decoding of a picture. In a normal browser all 1383 tests pass. Fix the runner, not the test.

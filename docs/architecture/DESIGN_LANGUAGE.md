# Design language (2026-12-05)

Owner request: "intuitive, modern and clean; Steve Jobs philosophy / Mac style". The workbench follows macOS
System Settings / Finder conventions so it reads at a glance and stays quiet until something needs attention.

## Rules
- **One accent** (system blue) for the selection, the primary action and focus; data colours (TP / FP / FN,
  classes, layers, sensors) are the only other strong colours.
- **Sentence case** for every label, header and title; no small caps or upper-case headers.
- **Hairlines, not boxes**: 0.5 px separators, rounded cards (12 px), soft shadows; translucent chrome (top bar,
  tab toolbars, bottom timeline, toasts) over the content.
- **Controls look like controls**: filled buttons with a subtle shadow; fields with an inset look and a focus ring;
  segmented controls as a track with the chosen segment raised; switches for on / off (Settings); pills for
  badges (a dashed outline keeps meaning "hypothesis", dotted "note").
- **Progressive disclosure**: everyday options first, the rest under "Advanced" / "More options"; technical
  details (keys, layers, paths) one click away (ⓘ), not on every row.
- **Say it, then edit it**: a form at rest is a list of lines, each with a label and its value in words ("Data: Azure (remote) · TEST"); a click
  opens the editor of that line and closes the others, Esc or Enter closes it. A problem is said on the closed line in the warning colour
  (Run Control, `tabs/ext/launcher_card.js`).
- **Name the next step**: a finished action says what it did and offers what comes next as a button ("checked, nothing built yet": Build now).
- **Organised by task**: sidebar sections Run, Results, Investigate, Inside the model, Data, Training, Workbench,
  each with its own icon tint; inside a section the tabs follow the way you work (`registry.js NAV_ORDER`).

## Where it lives
- `frontend/css/mac.css`: the design layer, loaded last. It re-tunes the tokens (`css/tokens.css`: dark and
  light), redraws the shared controls and the shell. Every tab uses these classes, so a change here changes all.
- `frontend/js/tabs/registry.js`: sections, their names and the order of tabs in the sidebar.
- Settings (`tabs/settings.js`, `settings_logic.js`) is the reference layout for a two-pane page.
- Density (Settings > Appearance) still scales every size; dark / light / auto follow the system.

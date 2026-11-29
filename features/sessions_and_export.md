# Investigation sessions and export 🟡 (tab 0)

## What it answers
How do I save an investigation (selections, bookmarks, hypothesis verdicts, notes), reopen it later without rerunning inference, and share it?

## How to use
Open **Sessions**:
- Give the investigation a title and notes.
- Bookmark selections (`b`).
- Mark hypotheses confirmed or rejected in the FP/FN tab.
- **Save to server:** stored as JSON in `sessions/`.
- **Export** as JSON or Markdown; **import** JSON.

## What it needs
The backend, for server storage. Export works in the browser alone.

## Limits
- Save and export were rendered but not yet exercised end to end in the browser (roadmap).
- Exports reference run IDs. The recipient needs the same bundles to reopen the views.
- No PNG snapshots in reports yet.

## Related
- `backend/gtdebug_backend/sessions.py`
- `frontend/js/tabs/sessions.js`

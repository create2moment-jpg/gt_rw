# Feature development

Where we plan, track and close out **new capabilities that span several modules or several weeks**. It sits between
the three documents that already exist and replaces none of them:

| Document | Question it answers | Written when |
|---|---|---|
| `features/` | What can the tool do **today**, and how do I use it? | After a feature works |
| `roadmap/` | What is planned across the whole program, in what order? | Continuously |
| `docs/decisions/` | Why did we choose X over Y? (one record per decision) | When a decision is taken |
| **`feature_development/`** | **What exactly are we building for feature F, how far along is it, what is open?** | **From the first idea until the feature is shipped** |

When a feature ships, its user-facing page moves to `features/<name>.md`, its row in `roadmap/README.md` is marked
done, and its folder here is kept as the development record (status `shipped`). Nothing here is deleted.

## Folder convention

One folder per feature, named `snake_case`, containing:

| File | Content | Required |
|---|---|---|
| `README.md` | One-screen summary: goal, owner request in the owner's words, status, links, how to navigate the folder | yes |
| `REQUIREMENTS.md` | Numbered requirements (`R-xx`) with source, acceptance criterion and **current status**; traceability to the owner brief | yes |
| `GAP_ANALYSIS.md` | What already exists (cited `path`), what is missing (`G-xx`), what is unknown | yes |
| `design/` | Target design: architecture, interfaces, data contracts, risks. Decisions that bind the repo go to `docs/decisions/` and are linked | yes |
| `ROADMAP.md` | Phases with entry/exit criteria and the verification command for each | yes |
| `status/` | Dated progress notes (`YYYY-MM-DD_<topic>.md`): what changed, commands run, real results, open risks | yes |

Use [`_template/`](_template/) to start a feature.

## Rules

1. **Evidence over claims.** A status of done needs a file, a test count or a command with its real result. "Synthetic"
   and "real data" are always distinguished.
2. **Never invent an interface.** If a format or API of the owner's pipeline is unknown, list it under *Unknowns* in
   `GAP_ANALYSIS.md` with the question and who can answer it. Design against a clearly named adapter boundary instead.
3. **Reference project stays read-only** (`PROJECT_RULES.md`). Anything that belongs in it ships as a change set in
   `integration_package/`.
4. **Linux first, no machine paths, no real data in git** (`AGENTS.md` §5).
5. **Update on change.** A pull request that changes a feature's behaviour updates its `REQUIREMENTS.md` status and adds
   a `status/` note in the same commit.
6. Requirement IDs are stable; retire one by marking it `dropped` with a reason, never by renumbering.

## Status vocabulary

`idea` → `designed` → `in progress` → `verified synthetic` → `verified real` → `shipped` (or `dropped`).

## Index

| Feature | Status | Summary |
|---|---|---|
| [sensor_state_evaluation_platform](sensor_state_evaluation_platform/README.md) | designed (core exists, synthetic) | Versioned sensor/object state + persisted predictions and matches, so custom metrics and run comparisons are computed on the fly; hosted for the team; promoted into the standard evaluation |

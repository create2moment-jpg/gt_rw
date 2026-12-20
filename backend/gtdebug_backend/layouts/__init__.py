"""Layouts add-on: named views of the workbench (which tabs are shown and in what order, the start tab, a few display settings,
the panel and split state of tabs). Repo layouts live in config/layouts/*.toml, local ones next to the user settings file.

Stdlib only; nothing in the workbench core imports this package (an AST test pins it). Modules: settings.py (declarations),
model.py (the schema: validation, TOML text), files.py (the store: list, atomic save, delete, import, export, copy-on-write sha).
The routes are ext/layouts.py; the switch is ``layouts.enabled`` (off by default).
"""

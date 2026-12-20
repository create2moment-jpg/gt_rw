"""Storage add-on (decision 0011): what uses disk space, and a safe way to give it back.

Stdlib only; nothing in the workbench core imports this package (an AST test pins it). Modules: settings.py (declarations),
sizes.py (bounded folder sizes and the part split of a bundle), state.py (pins and last-opened, a small JSON in the workspace state
folder, never in a bundle), ops.py (trash, restore, empty trash, slim; every path is checked), inventory.py (the background scan and its
cache). The routes are ext/storage.py; the switch is ``storage.enabled``.
"""

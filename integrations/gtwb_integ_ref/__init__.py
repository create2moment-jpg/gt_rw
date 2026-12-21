"""``integ.ref``: what the workbench knows about the reference integration (the supplier's model, data and tools).

Every name of the supplier stack that the workbench needs lives here: config registry parsing, loss profiles, source
kinds, the Run Control command table, the Model Forensic bridge. The core never imports this package: it reads it by
name through ``plugins.registry().data_module(<name>)`` (manifest ``builtin_plugins/integ.ref.toml``,
``[provides.data]``), so the package can later be installed on its own (migration card P7.1).
"""

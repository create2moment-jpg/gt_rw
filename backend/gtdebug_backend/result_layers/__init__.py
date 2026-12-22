"""Result layers: the results of several models on one recording, for the merged view of the Sensor Player.

One scene (the dataset version), N layers (one match set of one run each). ``port.py`` is the contract, ``store_provider.py`` reads it from the
sensor state store, ``merge.py`` says which boxes of different models mean the same thing, ``settings.py`` keeps the look of a model
(name, colour, line, role). Nothing here matches or scores: that is stored already. Contract and reasons: docs/architecture/RESULT_LAYERS.md.
"""

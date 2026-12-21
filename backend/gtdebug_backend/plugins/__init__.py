"""Plugins of the workbench (decision 0013, PRODUCT_ARCHITECTURE §4): manifest, discovery, state.

    from gtdebug_backend.plugins import registry
    registry().available()        # every plugin with its state, for the GUI
    registry().enabled()          # the usable ones; targets are imported on first use

``manifest.py`` describes and validates ``plugin.toml``; ``loader.py`` finds the plugins and loads their targets.
"""
from __future__ import annotations

from .loader import Plugin, PluginRegistry, registry, set_registry

__all__ = ["Plugin", "PluginRegistry", "registry", "set_registry"]

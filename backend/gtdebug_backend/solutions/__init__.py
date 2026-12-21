"""Configurator (cards P3.1 - P3.3, features/solutions.md): a *solution* is a TOML file that names the plugins a product needs and
sets their settings. The active one is a layer of the settings registry, between the built-in defaults and everything set
on this machine:

    default < solution < hardware < repo (config/*.toml) < user < env < run

- :mod:`.model`     the file format
- :mod:`.files`     where files live; writing user solutions
- :mod:`.checks`    problems of the active configuration, each with its fix
- :mod:`.snapshot`  the effective configuration recorded with every run

A solution is data: it cannot name a program or a folder, and settings of the machine or of security (``Setting.locked``) are
refused. Without an active solution nothing changes.
"""

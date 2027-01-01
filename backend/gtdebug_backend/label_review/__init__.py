"""Judging suspicions about labels, one case at a time: is this label wrong? (docs/improvement_plans/topics/designs/DQ-2_review_queue.md)

``core.py`` is the whole logic on plain values (cases, answers, the share of wrong labels with its range), ``store.py`` the one file that is written,
``sources.py`` where cases come from, ``export.py`` the table for the label team. Labels, datasets and the sensor state store are only read.
"""

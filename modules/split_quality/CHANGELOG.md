# Changelog

## 0.2.0
- "piles up" needs a gap of at least 10 points and 3 standard deviations; with too few or very unequal splits the report says "too few to tell". New field `chance_sd` in `report.json`.
- The report says that one bad track per split can also make faults pile up, and that a small difference can go unseen.
- A split with unknown label kind is `cannot_judge` when a rule is limited to a label kind. Before, such a rule passed it by and it counted as kept.
- The order and repeats of group values no longer change the digest.
- `--records` takes a folder. Policy files may start with a byte order mark. `--out .` ends with a clear message.

## 0.1.0
- First version: records, policies, decisions with a list on request, report with the spread of the faults and the cost of limits by group, `decide` and `verify`.

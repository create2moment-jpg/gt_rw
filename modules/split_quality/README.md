# split_quality

## Package status

**Active** package, version 1 of the stored formats. No limit is agreed yet, so the shipped policy leaves nothing out.

## Description

Answers one question: **which splits of a dataset are good enough to train on, and what would we lose without the others?**

A *split* is one piece of a drive. A check measures every split once and stores the numbers. This library turns the numbers and a policy file into a decision. Changing a limit means deciding again, never measuring again. It needs Python and nothing else, and it never reads a dataset.

```
measurements (records.jsonl)  ─┐
all splits (population.jsonl) ─┼─> decide ─> report, one verdict per split, and a list only if the policy asks for one
policy (TOML)                 ─┘
```

## Use it

```sh
python -m split_quality decide --records records.jsonl --population population.jsonl --out decision_1
python -m split_quality decide --records records.jsonl --population population.jsonl --policy my_policy.toml --out decision_2
python -m split_quality verify --decision decision_2 --actual ids_in_use.txt
python -m split_quality --version
```

Without `--policy` nothing is left out: the report shows whether the faults pile up in a few splits, and what each limit would cost by group. `--records` takes several files in any order, or a folder: then all `*.jsonl` in it except the population. Every decision gets a new folder. A killed run can leave a hidden folder `.<name>.<number>.part` beside it; it is never read and can be deleted.

| File in the folder | Content |
|---|---|
| `report.txt`, `report.json` | the numbers, without any split id: safe to pass on if the reasons and group names of your records are |
| `verdicts.jsonl` | verdict and reasons of every split; stays on your machine |
| `selection.txt` | the train splits to use, one id per line; only when the policy asks for a list and nothing speaks against it |
| `decision.json` | policy, versions and digests; `read_decision` refuses a folder that was changed |

| Exit code | Meaning |
|---|---|
| 0 | done; the first line says PARTIAL when splits are missing or failed |
| 2 | wrong input, nothing written |
| 3 | the policy asks for a list, but it was not written; the report says why |
| 4 | `verify` found a difference |

In Python:

```python
import split_quality

decision = split_quality.read_decision(folder)
ids = decision.selected("train")  # raises when there is no list; never empty
print(decision.digest, decision.n_used, "of", decision.n_expected)
```

In a training, in the dataset generation, and moving the library: [docs/USE_IN_XFLOW.md](docs/USE_IN_XFLOW.md).

## Policy

The numbers only show the form. They are not a proposal.

```toml
schema = "split_quality.policy/1"
name = "example"
mode = "select"            # "report" (default) never writes a list
cannot_judge = "keep"      # or "leave_out"; what happens to splits without a clear result
min_measured = 0.98        # no list when a smaller share of the train splits was measured

[[rule]]
check = "label_quality"
count = "jump"
max_share = 0.05           # fires above this share of faults
min_checked = 200          # with fewer cases the rule says nothing
action = "leave_out"       # or "review": only marked in verdicts.jsonl
label_kind = "auto"        # optional: only splits with this kind of labels; unknown kind = cannot_judge

[[protect]]                # no list when this is broken
group = "time_of_day"      # a group of the population, or label_kind
value = "night"
max_left_out = 0.10        # at most this share of the night splits may go
min_known = 0.90           # the group must be known for this share of the splits
```

| Verdict | When |
|---|---|
| `leave_out` | a rule with this action fired |
| `cannot_judge` | the record is missing, failed or has no counts, every rule had too few cases, or a rule is limited to a label kind and the kind of this split is unknown |
| `not_applicable` | the check does not concern the split, e.g. it has no labels of this task; always used |
| `keep` | everything else |

Fixed, not a setting: validation splits are only reported, test splits are refused, and more than 1 % failed splits give no list.

## Write your own records

One JSON line per split and check, and one line per expected split. Build them with `Measurement`, `Expected` and `to_line`; wrong values raise `InputError`. Keep names and paths out of `why` and the groups: both are shown in the report.

```python
from split_quality import Count, Expected, Measurement, Source, to_line

source = Source(dataset="my_dataset", version=13, label_stream="labels")
split = Expected("<split id>", "train", "auto", source, {"time_of_day": ("night",)})
record = Measurement(split.split_id, "train", "auto", "label_quality", 1, "<sha256 of the rule file>", "ok", source, {"jump": Count(checked=812, fired=3)})
line = to_line(record)
```

## How the spread is calculated

Rare faults pile up in some splits even when all are equally good. So the share of all faults in the worst 5, 10 and 20 % of the splits stands beside the share expected by chance: `fired ~ binomial(checked, common rate)`, ranked like the real data, for each rule and kind of labels. The same data always gives the same numbers. Draws with a fixed seed show how far chance alone moves the share.

| Reading | When (worst 20 %) | What it can mean |
|---|---|---|
| piles up | above chance by at least 10 points and 3 standard deviations | bad splits, or one bad track per split that fires many times: then ignoring the track is enough. Look at cases first |
| spread evenly | a smaller gap | no clear difference; a small one may go unseen |
| too few to tell | fewer than 100 splits, 3 standard deviations above 10 points, or chance alone above 90 % | measure more splits |

## Tests

```sh
python -m pytest -q -p no:cacheprovider
```

**NOT PROVEN: that a wheel builds and installs.** `pyproject.toml` names a build hook `../hatch_build.py`, as in xflow, and this repository has none. It also has no Python 3.12 with hatchling and hatch-requirements-txt. The test for it is skipped until both are there (`SPLIT_QUALITY_PYTHON312` names the Python). Proven is the use by path: a copy of the folder passes its tests and runs in an empty place.

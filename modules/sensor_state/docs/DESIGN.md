# Design of sensor_state

**For:** everyone who wants to understand or extend the module. **Goal of the design:** we do not know all future questions, so adding something must be easy and must not
break anything that exists.

**Binding decisions:** [DECISIONS.md](DECISIONS.md) (DR-01 to DR-21). Where this page and a decision differ, the decision wins.

**Status words:** **v1 part 1** = being built now (2026-12-21) · **next** = decided, not built · **open** = only the place is prepared

## 1. The one idea

> The core knows *how* to compute, store and ask. It does not know *what*. Everything specific is a small file that is plugged in.

| To add | You write | You change in the core | Status |
|---|---|---|---|
| a fact about objects | one Python file | nothing | v1 part 1 |
| a dataset format | one reader | nothing | v1 part 1 |
| settings for another model | one TOML profile | nothing | v1 part 1 |
| a model output format | one reader | nothing | next |
| a matching rule | one TOML file | nothing | next |
| a question or a release limit | one TOML file | nothing | next |
| a new measure | one Python function | nothing | next |
| events, pairs, lanes, occupancy | new tables with the same keys | nothing expected | open |

## 2. Building blocks

```mermaid
flowchart TB
    subgraph HOSTS["Hosts"]
        direction LR
        H1["Command line"] ~~~ H2["Notebook"] ~~~ H3["gt_rw plugin"] ~~~ H4["Project"]
    end
    APP["app<br/>connects the parts using the config"]
    subgraph PLUG["Plug-ins, one file each"]
        direction LR
        P1["readers"] ~~~ P2["facts"] ~~~ P3["store"]
    end
    CFG["config<br/>TOML files"]
    CORE["core and ports<br/>keys, schema, plan, interfaces"]
    HOSTS --> APP
    APP --> CFG
    APP --> PLUG
    PLUG --> CORE
    CFG --> CORE
```

Arrows mean "knows about". They only point down: the core knows nobody, and plug-ins do not know each other. An automatic test checks this.

| Folder | Task | Must not |
|---|---|---|
| `core/` | keys, schema, order of work | read files, know Loomy, a model or a host |
| `ports.py` | the small interfaces | contain logic |
| `facts/` | one calculation per file | read files or write tables |
| `readers/` | turn one format into the common form | calculate facts, remove labels |
| `store/` | write and read tables safely | know what the columns mean |
| `config/` | load, merge and check settings | contain paths of a machine |
| `app.py` | the only place that connects everything | contain calculations |
| `cli.py` | commands and JSON output | contain logic |

## 3. What happens in a build

```mermaid
sequenceDiagram
    participant U as User
    participant A as app
    participant C as config
    participant R as reader
    participant F as facts
    participant S as store
    U->>A: build
    A->>C: load and check settings
    A->>S: what already exists?
    A->>A: plan only what is missing
    loop each recording
        A->>R: labels, points, ego motion
        A->>F: compute, in the order of needs
        A->>S: write to a temporary place
    end
    A->>S: write the manifest last
    S-->>U: done, with a list of problems
```

If it is interrupted, the manifest is missing or old, so an unfinished result never looks finished.

## 4. A fact is one file

A fact says what it needs. The order of work follows from that; nobody maintains a list.

```mermaid
flowchart LR
    L["labels"] --> M["object_motion"]
    E["ego motion"] --> M
    M --> R["object_radar"]
    RP["radar points"] --> R
    L --> LI["object_lidar"]
    LP["lidar points"] --> LI
    M -.-> LA["lane and direction<br/>(next)"]
    E -.-> LA
```

Shape of such a file (example, names may differ slightly in the code):

```python
@dataclass(frozen=True)
class Params:
    margin_m: float = 0.3            # can be changed in the config

SPEC = FactGroup(
    name="object_radar", version="2", level="object", key="object_key", scope="recording",
    needs=("radar_points", "object_motion"),        # sensors and other facts
    params=Params,
    columns=(Column("radar_points_moved", "int", meaning="old points shifted with the object",
                    unknown_when="no radar data or no track speed", trust="A"),),
)

def compute(ctx) -> dict[str, ArrayLike]:
    motion = ctx.input("object_motion")      # already lined up with this group's keys by the engine
    points = ctx.input("radar_points")       # decoded once per recording by the engine
    ...                                      # only calculation: no files, no global state; ctx.problem(...) to report
```

**When is something computed again?** Per recording (DR-01). The fingerprint is: version of the fact + its settings + fingerprints of what it needs + the recording's content fingerprint from the reader. If one of these changes, only this fact, only for that recording, and the facts that need it are computed again. A stopped build continues where it stopped.

**Scope (DR-05):** `recording` facts see one recording; `dataset` facts are SQL across recordings; `run` facts may use model output and belong to a run, never to the facts.

## 5. Config files

```mermaid
flowchart LR
    D["default.toml<br/>in the package"] --> P["profile<br/>1v5r, gt"] --> U["your file<br/>--config"] --> C["command line<br/>--set"] --> E["effective config<br/>stored in the manifest"]
```

The later one wins. `python -m sensor_state config` shows every value and where it came from.

| File | Content | Status |
|---|---|---|
| `config/default.toml` | all settings with their default | v1 part 1 |
| `config/profiles/<name>.toml` | only what is different for one model or dataset | v1 part 1 |
| your own file | your paths and trials, not in git | v1 part 1 |
| `rules/<name>.toml` | when is a detection correct | next |
| `questions/<name>.toml` | a question in six slots | next |

```toml
[build]
facts = ["object_motion", "object_radar", "object_lidar"]

[facts.object_radar]
margin_m = 0.3

[link]
max_offset_ms = 50
```

**Rules**
- A wrong or misspelled key is an error that names the closest valid key. Settings are never silently ignored.
- **Config is for values, code is for logic.** If a TOML file needs an "if", it should be a Python file.
- The result stores the complete effective config, so every number can be repeated.

## 5a. Storage: configurable, any place (owner 2026-12-21)

The store is a **port**. Where and how tables are written is chosen in the config, never in the code that computes facts.

```mermaid
flowchart LR
    A["app"] --> P["FactStore port"]
    P --> L["location<br/>local folder, Azure, S3, ..."]
    P --> C["commit strategy<br/>swap or versioned"]
    P --> F["table format<br/>parquet now, delta later"]
```

```toml
[store]
location = ""          # folder or URI; --out sets it. Examples: /data/ss/v1, file:///data/ss/v1, abfs://container@account.dfs.core.windows.net/ss/v1
commit = "auto"        # swap: local folder, fixed file paths. versioned: each build in its own folder, manifest.json written last. auto: swap for local, versioned otherwise
format = "parquet"     # format of the tables; delta can be added as a plug-in
keep_builds = 1        # versioned: older builds kept for readers that are still reading

[store.parquet]
compression = "zstd"
compression_level = 3
row_group_rows = 131072
```

| Choice | Why |
|---|---|
| Locations through `pyarrow.fs` | local, Azure, S3 and Google storage with a library we already use; no new dependency |
| Two commit strategies | object storage has no safe rename. Writing one small manifest last is safe everywhere; locally, fixed paths are easier for DuckDB users |
| Format as a plug-in | Delta needs another library; it must not become a dependency of the core |
| **No secrets in config files** | login comes from the environment or the machine identity; a key that looks like a password or token is refused |
| Reading also goes through the port | `list` and `validate` work on every location, not only on local folders |

**Layout (DR-01 to DR-03):** one file per fact group and recording, named by its fingerprint and written once. Dataset versions, runs, match sets and answer sets each have their own manifest, written last, and are listed in an append-only catalog. Nobody reads files by path pattern: use the manifest or `sensor_state views`.

**Appending and combining (DR-25):** a dataset version is only a manifest over shared files, so "10 recordings, then 10 more, possibly from another machine" is `combine`: the union of manifests, written last, with the id of a build of everything at once. `store/combine.py` does it with the store interfaces only (`Location`), checks alikeness first (a refusal names the difference and the fix), copies files from another store before the manifest, and never changes an existing version.

## 6. Design patterns, and why

| Pattern | Where | What it gives us |
|---|---|---|
| **Ports and adapters** | `ports.py`, `readers/`, `store/`, hosts | the module works in the project, in gt_rw or alone |
| **Registry** | facts and readers are found by name | adding a file is enough |
| **Strategy** | facts; later matching rules and measures | exchange a calculation without touching the rest |
| **Pipeline with declared needs** | planner | right order, only the missing work |
| **Unit of work = (fact group, recording)** | engine, store | continue after a stop, parallel workers, new recordings cost only themselves |
| **Repository** | `store/` | the rest does not know that it is Parquet, or where it is |
| **Strategy** (storage) | commit and format of the store | local folder and cloud storage with the same code |
| **Composition root** | `app.py` | one place shows how everything is connected |
| **Schema as data** | column descriptions | documentation, checks and tables come from one source |

Deliberately **not** used: deep class hierarchies, a dependency injection framework, an event bus, a language of our own for questions (SQL is enough).

## 7. SOLID in this module

| Principle | Here |
|---|---|
| **S**ingle responsibility | a reader reads, a fact calculates, the store stores |
| **O**pen for extension, closed for change | new fact, reader, rule, question = new file |
| **L**iskov: replaceable | every reader must pass the same tests; synthetic and Loomy behave alike |
| **I**nterface segregation | small interfaces: a fact never sees the store, a reader never sees facts |
| **D**ependency inversion | core and app depend on the interfaces, not on Loomy or Parquet |

## 8. Leaving things open without building too much
1. **Prepare the place, not the feature.** Keys, versions and "unknown" are fixed now, because changing them later is expensive. All else can wait.
2. **An interface needs two users.** Dataset readers have two (Loomy, synthetic). The store has one real use and is only separated to keep file handling out of the calculations.
3. **New knowledge goes into a new table,** not into an old column with a new meaning.
4. **Second model as the test:** if the GT model needs a change in the core, the design is wrong at that place and is corrected there.

| Open topic | Prepared place |
|---|---|
| per-second metadata, sun | another table with recording + time |
| events such as cut-in | table with track + start + end |
| pairs of objects | table with two object keys |
| other shapes (lanes, occupancy) | own tables; frame and recording stay the same |
| Databricks | the same Parquet files |
| very large datasets | recordings are independent, so they can be computed in parallel |

## 9. How to extend

**A new fact:** 1. copy the most similar file in `facts/` · 2. describe needs, columns, unit and when it is unknown · 3. write the calculation · 4. add a test with an example calculated by
hand · 5. check 20 real cases by eye before it gets trust level A.

**A new dataset:** 1. write a reader that fulfils the interface · 2. run the common reader tests on it · 3. add a profile if settings differ. Never remove labels in the reader.

**Checklist for a review:** no change in `core/`? · unknown handled? · unit in the name? · version raised if the calculation changed? · no personal data?

## 10. Decisions

| Decision | Alternative | Reason |
|---|---|---|
| Tables as the main interface | shared Python objects | every team and tool can read them |
| Separate process for gt_rw | import | libraries and errors stay apart, as with Model Forensic |
| TOML | YAML | reader is part of Python, fewer surprises with types |
| SQL for conditions | own query language | known by everyone, works in Databricks |
| Fact as one Python file | separate TOML description + code | description and code cannot drift apart |
| Lives in gt_rw for now | own repository | owner decision; the copy test keeps the move cheap |

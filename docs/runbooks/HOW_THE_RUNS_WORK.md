# How the runs work: what happens when, on GPU or CPU

Which part needs the GPU, what runs one after the other, and which command to choose. Blue = GPU, green = CPU, grey = stored on disk.

## The short answer

Inference comes first, scoring second. **Only inference needs the GPU.** Evil (the project's own metrics) and our own scoring both run on the CPU.

```mermaid
flowchart LR
  D[("Your sequences<br/>only read")] --> L["Load and decode<br/>CPU"]
  L --> I["Inference<br/>GPU"]
  I --> B[("Predicted boxes")]
  B --> S["Our scoring<br/>CPU"]
  B -. "off by default" .-> E["Evil<br/>CPU"]
  S --> R["Scorecard and report"]
  E -.-> P["The project's own numbers"]
  classDef gpu fill:#1f6feb,stroke:#1f6feb,color:#ffffff
  classDef cpu fill:#2da44e,stroke:#2da44e,color:#ffffff
  classDef disk fill:#6e7781,stroke:#6e7781,color:#ffffff
  class I gpu
  class L,S,E cpu
  class D,B disk
```

Two things follow from this:

- Loading runs **during** inference. When the CPU cannot load fast enough, the GPU waits, and more GPU memory does not help.
- Evil runs **after** the inference of each part, before the next part starts. The GPU has nothing to do in that time.

## Which command for which question

```mermaid
flowchart TD
  Q{"What do you want?"}
  Q -->|"Numbers over the whole test set"| N["Overnight<br/>GPU, then CPU"]
  Q -->|"A look inside the model on a few sequences"| C["Evaluate a checkpoint<br/>GPU"]
  Q -->|"Prepare the labels, no model yet"| F["Build scene facts<br/>CPU"]
  Q -->|"Does this checkpoint work at all?"| V["Validate a checkpoint<br/>GPU"]
  Q -->|"Use boxes that exist already"| T["Take over an earlier model run<br/>CPU"]
  N --> S["Scorecard"]
  T --> S
  C --> O["Capture overview, Detections"]
  C -->|"with saved head inputs"| H["Head-only re-run<br/>GPU"]
  classDef gpu fill:#1f6feb,stroke:#1f6feb,color:#ffffff
  classDef cpu fill:#2da44e,stroke:#2da44e,color:#ffffff
  class N,C,V,H gpu
  class F,T cpu
```

All of them are in **Run Control**.

## Overnight, step by step

The sequences are split into parts (25 by default, rounded to the batch), and the parts run one after the other.

```mermaid
flowchart TD
  A["Check paths, GPU, disk<br/>CPU"] --> F["Scene facts, once per dataset<br/>CPU"]
  F --> P
  subgraph P ["Repeated for every part"]
    direction LR
    U["Start the evaluator"] --> I["Inference<br/>GPU"] --> W["Write the boxes<br/>CPU"] --> X["Add the boxes to the results<br/>CPU"]
  end
  P --> C["Sequences with lost frames<br/>again, batch 1, GPU"]
  C --> M["Match boxes and labels<br/>CPU"]
  M --> T["Tables, weak spots, causes<br/>CPU"]
  T --> R["Report for you and for an AI agent"]
  classDef gpu fill:#1f6feb,stroke:#1f6feb,color:#ffffff
  classDef cpu fill:#2da44e,stroke:#2da44e,color:#ffffff
  class I,C gpu
  class A,F,U,W,X,M,T cpu
```

A stopped run goes on where it was: finished parts and scene facts are kept.

## The options of Overnight

### Rehearse, Night, Tune, Check

```mermaid
flowchart LR
  K["Check<br/>paths and an estimate"] --> H["Rehearse<br/>one batch of sequences, all steps"] --> N["Night<br/>all sequences"]
```

Rehearse goes through the same steps as the night, into a folder of its own. Its numbers only prove that everything runs.
Tune is a side step, once per machine: it times the evaluation with different speed settings on a few sequences, says what holds it up, and saves the best number of loader processes for the next night.

### The project's own metrics: off or on

```mermaid
flowchart TD
  subgraph OFF ["Off (default from v5.375): the GPU goes on at once"]
    direction LR
    A1["Part 1<br/>inference, GPU"] --> A2["Part 2<br/>inference, GPU"] --> A3["Part 3<br/>inference, GPU"]
  end
  subgraph ON ["On, and always before v5.375: the GPU waits after every part"]
    direction LR
    B1["Part 1<br/>inference, GPU"] --> E1["Evil, CPU<br/>GPU idle"] --> B2["Part 2<br/>inference, GPU"] --> E2["Evil, CPU<br/>GPU idle"]
  end
  OFF ~~~ ON
  classDef gpu fill:#1f6feb,stroke:#1f6feb,color:#ffffff
  classDef cpu fill:#2da44e,stroke:#2da44e,color:#ffffff
  class A1,A2,A3,B1,B2 gpu
  class E1,E2 cpu
```

Switch it on with *The project's own metrics too*, when you want evil's numbers beside ours. The Scorecard does not use them.

### Scene facts: first, beside, or already there

```mermaid
flowchart TD
  subgraph ONE ["First (default)"]
    direction LR
    F1["Scene facts, CPU"] --> G1["Inference, GPU"] --> M1["Matching, CPU"]
  end
  subgraph TWO ["Beside the GPU (NIGHT_PARALLEL=1): shorter, but both read the same disk"]
    direction LR
    F2["Scene facts, CPU"] --> M2["Matching, CPU"]
    G2["Inference, GPU"] --> M2
  end
  subgraph THREE ["Already there: a second model on the same data"]
    direction LR
    S3[("Stored scene facts")] --> M3["Matching, CPU"]
    G3["Inference, GPU"] --> M3
  end
  ONE ~~~ TWO
  TWO ~~~ THREE
  classDef gpu fill:#1f6feb,stroke:#1f6feb,color:#ffffff
  classDef cpu fill:#2da44e,stroke:#2da44e,color:#ffffff
  classDef disk fill:#6e7781,stroke:#6e7781,color:#ffffff
  class G1,G2,G3 gpu
  class F1,F2,M1,M2,M3 cpu
  class S3 disk
```

## Evaluate a checkpoint

A deep recording of a few sequences. It shows **why** the model decided something, not how good it is over the test set.

```mermaid
flowchart LR
  D[("A few sequences")] --> I["Inference with recording<br/>GPU"] --> C[("Capture")]
  C --> O["Capture overview, Detections"]
  C -->|"head inputs saved"| H["Head-only re-run<br/>GPU, without the encoders"] --> K["Compare"]
  classDef gpu fill:#1f6feb,stroke:#1f6feb,color:#ffffff
  classDef disk fill:#6e7781,stroke:#6e7781,color:#ffffff
  class I,H gpu
  class D,C disk
```

## Where to go on

- Settings and problems of the night: [The night on the A6000](OVERNIGHT_A6000.md)
- What is stored where: [Storage](../architecture/STORAGE.md)

Checked against the code on 2026-12-30: `tools/sensor_state/overnight.py` (`main_run`, `do_job`, `finish_model`, `report_step`).

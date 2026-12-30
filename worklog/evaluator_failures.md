# Overnight: say why the evaluator failed, and find out before the hour of facts

**Goal (owner, 2026-12-30):** "next time we should make the logging more verbose that I won't have to read the code to know what is exit 2".
**What happened:** facts built for an hour, then 15 parts failed twice with "exit 2, see log". Cause, reproduced with the project's own enum: we passed `--run_mode LONG`,
its command line takes `long` (fixed in 88d6982; the stand-in evaluator of the tests now refuses what the real one refuses).
**Step that gets better:** read one line, know what to change, start again without waiting for the facts.

## Design
1. **`tools/sensor_state/failure.py`** (new, standard library, no import of the driver). `explain(log, exit_code, reason="", limit_s=0) -> Failure(text, tail)`.
   First match wins: stopped / time limit; signal (negative or 128+n: 9 = killed, usually no memory (RAM) left; 11 = crash in a native library); exit 2 with
   `prog: error: ...` = options refused; `can't open file`; last Python error line (today's `last_error`); else what the exit code means in general. `tail` = the last
   12 lines with text of the log, progress bars reduced to their last state. `text` always holds a reason and the exit code. `same_kind(a, b)`: texts without digits, hashes and paths.
2. **Failure line:** `night_c000: failed: the evaluator did not accept its options: argument --run_mode: invalid RunMode value: 'LONG' (exit 2). 24 of 24 recordings missing. Full log: <path>`.
   The tail follows as `  | ...` lines: always when no reason was recognised, else once per kind of failure. The same `explain` for the other steps of the night (facts, match, export,
   weak spots ...), which prefer the problems the module itself reports.
3. **Start check** `start_problem(n, hashes)`: the evaluator's python runs the real `evaluate.py` with the real options of the first part, but `load_config` is replaced by one that
   composes and finalizes the config and returns before the model (the script is loaded under another name than `__main__`, so its model can never start). Same parser, same config code; no GPU; about half a minute (the imports). Runs after the other checks and before
   the facts, also for `--check` and the rehearsal, not for `--export`. Fails = `CHECK FAILED: ...` with reason and tail, exit 2, nothing written. No answer in 10 minutes = a warning, the run goes on.
   Rejected: `--help` (does not test values or config); an own copy of the option list (is what went wrong).
4. **Stop early:** three parts in a row fail for the same kind of reason, the third taken from the far end of the plan, and no part of this model ever gave frames -> no more
   parts, no second round. Refused options stop at once. The next start tries the parts nobody tried first, so bad recordings can never block a run. No results at all -> no matching, no export; `STATUS stopped: the evaluation does not work: <reason>. The scene facts are kept...`, exit 1.
   Several models: only this model stops. The run stays unfinished, so the next start goes on with it and skips the facts.
5. **Progress in a part**, every NIGHT_PROGRESS_S: `progress: part 3 of 15, 4m10s so far, batch 50 of 210 (24%), GPU 8.1 GB now; about 2h10m to go for all`. Batch from the evaluator's log
   (`step=50/210` or a tqdm bar) when there is one; time to go from the parts finished in this start; "NOTHING new in its log for ..." when it is silent.
6. **Summary:** first line says the result: `NOTHING WAS EVALUATED: <reason>` / `2 of 15 parts failed: <reason>`; the RECORDINGS and chunk lines follow. The GUI: "First problem" takes the first
   failed check, failed part or that line before any other warning; lines with failures are red, not green; "0 done, n not done" is never green.
7. **Log of the failed part in the GUI:** the driver copies its last 200 KB to `RUN_DIR/report/evaluator_<part>.txt` (first of each kind). The runs table already lists and opens files of `report/`.

## Must be proven
A stub project with the real parser rules: a wrong value fails the check before any fact is built. Dead evaluator: 3 parts tried, not 30; exit 1; restart with a working one evaluates
all and builds no facts, also in a store of the old form with 15 parts that failed twice (the owner's folder). One bad recording in the first part does not stop the night.

## Log
- 2026-12-30: plan; independent review (Opus): 2 P1, 6 P2, 3 P3, all taken in. P1: stopping after two parts could block a run for good when two neighbours hold bad recordings;
  a check run as `__main__` could have started the real model. Cut: reading tqdm bars. A failed rehearsal wrote `measure.json`: its estimate (16 min) was wrong.
- 2026-12-30: the evaluator's output as DEBUG lines (`log_follow.py`). Tightly bounded: Run Control loads the last 256 KB of a log, and a night must still show its plan.
- 2026-12-30: all typed overrides tried with the real omegaconf 2.4 on a copy of the config types: accepted, `run_mode=LONG` too. Not tried: the real project and the A6000.

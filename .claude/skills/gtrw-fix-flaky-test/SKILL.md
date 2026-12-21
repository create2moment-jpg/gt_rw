---
name: gtrw-fix-flaky-test
description: Fix a flaky gt_rw test by finding the race - reproduce in a loop under load, fix the harness or the code, never loosen. Use when a test passes and fails without code changes.
---
# Fix a flaky test

1. Reproduce: run it in a loop (for example 50 times) under CPU load; note the failure rate.
2. Find the race: fixed sleeps, shared ports, global state, unbounded waits, order between threads or processes.
3. Fix the cause: an event or a poll with a deadline instead of a sleep; a free port per test; no shared global state; bounded waits in the product (`AGENTS.md` §5 zone 3).
4. **Never** widen the product's limits, delete or weaken an assertion, add a retry or a skip.
5. Prove it: the same loop passes; say how many runs and under which load.

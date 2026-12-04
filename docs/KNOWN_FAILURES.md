# Known test failures

List: [`tests/known_failures.tsv`](../tests/known_failures.tsv): 44 test ids,
each with a reason, owner, date and the CI jobs in which it fails.

**No gate is in place.** CI does not read this list. A job with listed failures
still ends red, and nothing stops a new failure, an unexpected pass or a longer
list. Until a gate is merged, compare failures by test id and job by hand.

Rules: the list may only shrink. Remove an entry (or a job from its `jobs`
field) in the change that fixes, removes or skips the test.

## Platform differences

| Where | Listed failures |
| --- | --- |
| every `pytest` matrix leg (`windows-`, `ubuntu-`, `macos-` 3.11 to 3.14) | 38 |
| `ubuntu-` legs and the installed Linux wheel suite (`linux-wheel`) only | 5 more, all in `tests/test_workflow2_process_supervisor.py` |
| `positive-planning` (Windows immutable profile, runs one test) | 1 |

So Windows and macOS legs have 38, Ubuntu legs and `linux-wheel` 43. The failing
`positive-planning` test means that job's caller planning qualification does
**not** pass.

These jobs run on dispatch (not a diagnostic-only dispatch), schedule and
release tags. `smoke`, which runs on
pull requests and main pushes, does not run them. The list describes hosted CI,
not a developer machine.

## Measurement (2026-12-03)

- Dispatched full run 46950163752 on `594e6ae`, whose tree `1e0a62f` equals that
  of main `7539043`. `macos-3.11` and `macos-3.14` were cancelled in it.
- Dispatched full run 47219130588 on `e24888c` (main `7539043` plus an unmerged
  gate; no product code changes) measured those two legs: the same 38 ids, plus
  one test of the unmerged gate itself, which is not on main and not listed.

## Limits

- Causes were not examined. A reason records the message first seen, in some entries only an excerpt.
- Entries are test ids, so a listed test that starts failing for another reason
  looks unchanged.
- Intermittent failures are not listed.

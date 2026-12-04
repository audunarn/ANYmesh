# Known test failures

List: [`tests/known_failures.tsv`](../tests/known_failures.tsv).
Gate: [`tools/known_failures.py`](../tools/known_failures.py).

Rules: every entry has a test id, reason, owner, date and the CI jobs it applies
to. The list may only shrink. A job passes only when the tests that fail in it
are exactly the ids listed for it. Nothing is deselected, skipped or retried.

## Jobs

| `jobs` value | CI job |
| --- | --- |
| `windows-3.11` .. `windows-3.14`, `ubuntu-3.11` .. `ubuntu-3.14`, `macos-3.11` .. `macos-3.14` | the `pytest` matrix leg |
| `linux-wheel` | Installed Linux native wheel full suite |
| `positive-planning` | Required positive caller planning (Windows immutable profile); it runs one test |

These are the jobs that run on dispatch, schedule and release tags; which jobs
run when is unchanged. `smoke` (every pull request and main push) checks only
that the list has not grown.

## What fails a job

- A failure or error of a test not listed for that job, including a module that
  fails to collect. A module id cannot be listed.
- A listed id that fails to collect.
- A listed id that passes, is skipped (or xfails), is not in the report (not
  collected, renamed, deselected or removed), strictly xpasses, or has rows that
  disagree. A skipped or uncollected entry is therefore never counted as passing
  or as the known failure: change the list in the same commit that removes or
  skips the test.
- Refused (exit 2): pytest ending with anything but "passed" or "failed" (crash,
  `os.abort`, an exception after the report was written, interruption, internal or usage error), a status that disagrees
  with the report, a missing, truncated or inconsistent JUnit report, an unknown
  job, or a malformed list. The gate deletes any old report before the run. A job
  timeout cancels the job itself; the gate cannot turn it green.

For `positive-planning`, the follow-up step that requires the positive JUnit case
is not run while the gate has accepted that case as a known failure. **That job
being green therefore does not mean the caller planning qualification passed.**
Removing the entry restores the requirement without another change.

## Shrinking

`smoke` compares the list with the pull request's base (on a main push, the
previous main; otherwise `main`) by (id, job) pair. A new id, or an existing id
extended to another job, fails. Only a base without the file is accepted as the
first list. A release tag older than a later shrink of `main` is reported as
growth.

To remove an entry, delete its line (or the job from its `jobs` field).

## Running the gate

```bash
python -B tools/known_failures.py run --job ubuntu-3.13 --junit results.xml -- \
    python -m pytest --junitxml=results.xml --continue-on-collection-errors
python -B tools/known_failures.py check --job linux-wheel --junit installed-mesh-results.xml --status 1
python -B tools/known_failures.py shrink --base-ref origin/main
```

`check` judges a downloaded CI report; `--status` is pytest's exit status. The
list describes hosted CI, not a developer machine.

`run` starts pytest as `python -m pytest` would, through a small `-c` wrapper
that records the status pytest returned. `check` has no such record and trusts
the `--status` given to it.

## What the gate does not check

- **Open review findings.** Two errors raised after the report is complete are
  not refused, so a job whose failures are exactly the listed ones stays green:
  an exception (not a process exit) in an `atexit` callback, and a
  `BrokenPipeError` that `pytest.console_main` turns into status 1.
- A listed test that fails and also errors in teardown is still the known
  failure of that id.
- Matching is by test id: a listed test that starts failing for another reason
  still passes. The reasons record the message first seen; causes were not
  examined.
- Only listed ids are checked for presence. An unlisted test that is skipped or
  no longer collected is not noticed, as before the gate. A test that ends the
  session early with status 0 or 1 (`pytest.exit`) is noticed only if a listed
  id had not yet run.
- Intermittent tests are not listed; the job fails when they do.

## First list (2026-12-03)

44 ids from the dispatched full run 46950163752 on `594e6ae` (its tree
`1e0a62f` equals that of main `7539043`): 38 on every platform that ran, 5 more
(`tests/test_workflow2_process_supervisor.py`) on Linux and the installed wheel,
and 1 in `positive-planning`. `macos-3.11` and `macos-3.14` were cancelled in
that run. The dispatched run 47219130588 on the branch (`e24888c`) measured
them: both fail the same 38 ids, and every other job matched the list. Its only
other failure in the 13 full-suite legs was a test of the gate itself, which
assumed the JUnit counts of pytest 9.0.3 (CI installs 9.2.0).

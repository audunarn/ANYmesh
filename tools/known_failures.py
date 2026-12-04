"""Gate a pytest run against the recorded known-failure list of one CI job.

``run`` executes the pytest command and gates its JUnit report; ``check`` gates
an existing report; ``shrink`` refuses a list that gained an (id, job) pair over
a base git ref. Exit 0 passes, 1 is a difference, 2 means the input cannot be
trusted (malformed list, no complete report, pytest neither passed nor failed).
Nothing is deselected, skipped or retried here. Contract: docs/KNOWN_FAILURES.md.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
LIST = 'tests/known_failures.tsv'
COLUMNS = ('test_id', 'reason', 'owner', 'date', 'jobs')
JOBS = frozenset(
    [f'{system}-3.{minor}' for system in ('windows', 'ubuntu', 'macos') for minor in (11, 12, 13, 14)]
    + ['linux-wheel', 'positive-planning'])

# One reader of pytest's JUnit output (ids and completeness checks) for both CI tools.
_spec = importlib.util.spec_from_file_location('_known_failures_ids', Path(__file__).with_name('ci_failed_ids.py'))
_ids = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ids)


# ``python -m pytest``, but recording that the process ended with the status pytest
# returned. An exception or ``sys.exit`` after the report is written (for example in
# ``pytest_unconfigure``) never returns from ``console_main``; a later ``atexit``
# callback that ends the process never reaches the first-registered one, which
# runs last. Either leaves no record.
_CHILD = '''
import atexit, os, sys
record = sys.argv.pop(1)
returned = []

def finish():
    if returned:
        with open(record, 'w') as stream:
            stream.write(str(returned[0]))

atexit.register(finish)
if sys.path and sys.path[0] == '':
    sys.path[0] = os.getcwd()  # as ``-m`` does: the start directory, not the current one
import pytest
code = int(pytest.console_main())
returned.append(code)
raise SystemExit(code)
'''


class Refused(ValueError):
    """The input cannot be trusted, so there is no verdict."""


def job_key(job: str) -> str:
    """``ubuntu-latest-3.11`` (the matrix) and ``ubuntu-3.11`` (the list) are one job."""
    key = job.replace('-latest-', '-')
    if key not in JOBS:
        raise Refused(f'unknown job {job!r}')
    return key


def parse_list(text: str, source: str) -> dict[str, frozenset[str]]:
    """``{test_id: jobs}``; anything incomplete, unknown or ambiguous is refused."""
    rows = [line for line in text.splitlines() if line.strip() and not line.startswith('#')]
    if not rows or tuple(rows[0].split('\t')) != COLUMNS:
        raise Refused(f'{source}: header must be the tab-separated {" ".join(COLUMNS)}')
    entries: dict[str, frozenset[str]] = {}
    for line in rows[1:]:
        fields = line.split('\t')
        if len(fields) != len(COLUMNS) or any(not f.strip() or f != f.strip() for f in fields):
            raise Refused(f'{source}: need {len(COLUMNS)} non-empty, unpadded fields: {line!r}')
        node, _reason, _owner, date, jobs = fields
        # A whole module (a collection error) can never be listed.
        if not node.startswith('tests/') or '.py::' not in node:
            raise Refused(f'{source}: not a test id: {node!r}')
        try:
            datetime.date.fromisoformat(date)
        except ValueError:
            raise Refused(f'{source}: bad date {date!r}') from None
        names = jobs.split(';')
        if len(set(names)) != len(names) or not set(names) <= JOBS:
            raise Refused(f'{source}: unknown or repeated job in {jobs!r}')
        if node in entries:
            raise Refused(f'{source}: duplicate id {node}')
        entries[node] = frozenset(names)
    return entries


def load_list(path: Path) -> dict[str, frozenset[str]]:
    try:
        text = Path(path).read_text(encoding='utf-8')
    except (OSError, UnicodeError) as error:
        raise Refused(f'{path}: {error}') from None
    return parse_list(text, str(path))


def outcomes(junit: Path) -> dict[str, str]:
    """Outcome per test id from a complete pytest JUnit report.

    Only a plain ``failed`` can match a list entry: a strict xpass, a collection
    failure, or an id with both a failure and a pass or skip, cannot.
    """
    try:
        _ids.failed_ids(junit)  # refuses a missing, truncated or inconsistent report
        cases = list(ET.parse(junit).getroot().iter('testcase'))
    except (OSError, ET.ParseError, _ids.Incomplete) as error:
        raise Refused(f'{junit}: {type(error).__name__}: {error}') from None
    rows: dict[str, set[str]] = {}
    for case in cases:
        problems = [child for child in case if child.tag in ('failure', 'error')]
        kinds = rows.setdefault(_ids.case_id(case), set())
        messages = [p.get('message') or '' for p in problems]
        if any(m.startswith('[XPASS(strict)]') for m in messages):
            kinds.add('xpassed')
        elif 'collection failure' in messages:
            kinds.add('uncollected')  # the test itself never ran
        elif problems:
            kinds.add('failed')
        if case.find('skipped') is not None:
            kinds.add('skipped')
        elif not problems:
            kinds.add('passed')
    return {node: next(iter(kinds)) if len(kinds) == 1 else 'mixed' for node, kinds in rows.items()}


def evaluate(listed: dict[str, frozenset[str]], job: str, junit: Path,
             status: int) -> tuple[list[str], int]:
    """(problems, number of listed failures seen) for one finished pytest run."""
    if status not in (0, 1):
        raise Refused(f'pytest ended with status {status}: crash, timeout, interruption or usage error')
    results = outcomes(junit)
    red = {node for node, outcome in results.items() if outcome not in ('passed', 'skipped')}
    if bool(red) != (status == 1):
        raise Refused(f'pytest status {status} disagrees with {len(red)} failed ids in {junit}')
    expected = {node for node, jobs in listed.items() if job in jobs}
    problems = [f'NEW FAILURE ({results[node]}): {node}' for node in sorted(red - expected)]
    for node in sorted(expected):
        outcome = results.get(node, 'not run')
        if outcome != 'failed':
            problems.append(f'LISTED BUT {outcome.upper()}: {node}')
    return problems, sum(results.get(node) == 'failed' for node in expected)


def _append(variable: str, text: str) -> None:
    target = os.environ.get(variable)
    if target:
        with open(target, 'a', encoding='utf-8') as stream:
            stream.write(text)


def verdict(listed, job, junit, status) -> int:
    problems, known = evaluate(listed, job, junit, status)
    summary = f'known-failure gate {job}: {known} known failures, {len(problems)} problems'
    for line in problems:
        print(line)
    print(summary, flush=True)
    _append('GITHUB_STEP_SUMMARY',
            f'### {summary}\n' + ('```\n' + '\n'.join(problems) + '\n```\n' if problems else ''))
    if problems:
        return 1
    _append('GITHUB_OUTPUT', f'known={known}\n')
    return 0


def run(listed, job: str, junit: Path, command: list[str]) -> int:
    if f'--junitxml={junit}' not in command:
        raise Refused(f'the command must write --junitxml={junit}')
    try:
        at = command.index('-m')
    except ValueError:
        at = len(command)
    if command[at:at + 2] != ['-m', 'pytest']:
        raise Refused('the command must be python [options] -m pytest ...')
    junit.unlink(missing_ok=True)  # a stale report must never be judged
    with tempfile.TemporaryDirectory(prefix='known-failures-') as directory:
        record = Path(directory) / 'status'
        status = subprocess.call([*command[:at], '-c', _CHILD, str(record), *command[at + 2:]])
        returned = record.read_text() if record.is_file() else None
    print(f'pytest status {status}', flush=True)
    if returned != str(status):
        raise Refused(f'pytest did not return status {status} itself: it crashed or the process was ended')
    return verdict(listed, job, junit, status)


def shrink(path: str, base_ref: str, root: Path = ROOT) -> int:
    """Fail when the list holds an (id, job) pair that ``base_ref`` does not."""
    def git(*arguments: str) -> str:
        try:
            return subprocess.check_output(['git', *arguments], cwd=root).decode('utf-8')
        except (OSError, subprocess.CalledProcessError, UnicodeError) as error:
            raise Refused(f'git {" ".join(arguments)}: {error}') from None

    head = load_list(root / path)
    # ls-tree fails on a bad ref and prints nothing only when the file is absent.
    if not git('ls-tree', '--name-only', base_ref, '--', path).strip():
        print(f'{base_ref} has no {path}: first list, {len(head)} ids')
        return 0
    base = parse_list(git('show', f'{base_ref}:{path}'), f'{base_ref}:{path}')
    grown = sorted((node, job) for node, jobs in head.items() for job in jobs - base.get(node, frozenset()))
    for node, job in grown:
        print(f'LIST GREW: {node} [{job}]')
    print(f'{len(base)} ids on {base_ref}, {len(head)} here, {len(grown)} added (id, job) pairs')
    return 1 if grown else 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if '--' in argv:
        split = argv.index('--')
        argv, command = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = parser.add_subparsers(dest='mode', required=True)
    for name in ('run', 'check'):
        mode = modes.add_parser(name)
        mode.add_argument('--job', required=True)
        mode.add_argument('--junit', type=Path, required=True)
        mode.add_argument('--list', type=Path, default=ROOT / LIST)
        if name == 'check':
            mode.add_argument('--status', type=int, required=True, help="pytest's exit status")
    modes.add_parser('shrink').add_argument('--base-ref', required=True)
    options = parser.parse_args(argv)
    try:
        if options.mode == 'shrink':
            return shrink(LIST, options.base_ref)
        job = job_key(options.job)
        listed = load_list(options.list)  # before the suite: a bad list must not cost a run
        if options.mode == 'run':
            return run(listed, job, options.junit, command)
        return verdict(listed, job, options.junit, options.status)
    except Refused as error:
        print(f'::error title=known-failure gate::REFUSED: {error}', flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

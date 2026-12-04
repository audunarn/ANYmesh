"""The known-failure gate must fail closed."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('known_failures_under_test', ROOT / 'tools/known_failures.py')
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

HEADER = 'test_id\treason\towner\tdate\tjobs\n'
A, B = 'tests/test_x.py::test_a', 'tests/test_x.py::test_b'
JOB = 'ubuntu-3.11'
BODY = {'passed': '', 'skipped': '<skipped/>', 'failed': '<failure/>', 'error': '<error/>',
        'xpassed': '<failure message="[XPASS(strict)] now works"/>', 'both': '<failure/><skipped/>'}


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    """Verdicts of these tests must not reach the real CI job, nor its options the child."""
    for name in ('GITHUB_OUTPUT', 'GITHUB_STEP_SUMMARY', 'PYTEST_ADDOPTS'):
        monkeypatch.delenv(name, raising=False)


def row(node, jobs=JOB):
    return f'{node}\treason\towner\t2026-12-03\t{jobs}\n'


def write_list(path, text):
    path.write_text(HEADER + text, encoding='utf-8')
    return path


def junit(path, *cases):
    """``cases`` are (test name, kind); an empty name stands for a collection error."""
    body = ''.join(
        f'<testcase classname="tests.test_x" name="{name}">{BODY[kind]}</testcase>' if name else
        f'<testcase classname="" name="tests.test_broken">{BODY[kind]}</testcase>'
        for name, kind in cases)
    counts = {tag: body.count(f'<{tag}') for tag in ('failure', 'error')}
    path.write_text(f'<testsuites><testsuite tests="{len(cases)}" failures="{counts["failure"]}" '
                    f'errors="{counts["error"]}">{body}</testsuite></testsuites>', encoding='utf-8')
    return path


def check(tmp_path, listed, *cases, status=None, job=JOB):
    if status is None:
        status = int(any(kind not in ('passed', 'skipped') for _, kind in cases))
    return gate.main(['check', '--job', job, '--list', str(write_list(tmp_path / 'l.tsv', listed)),
                      '--junit', str(junit(tmp_path / 'j.xml', *cases)), '--status', str(status)])


@pytest.mark.parametrize('kind', ['failed', 'error'])
def test_exact_match_passes(tmp_path, kind):
    assert check(tmp_path, row(A), ('test_a', kind), ('test_b', 'passed'), ('test_c', 'skipped')) == 0
    assert check(tmp_path, '', ('test_a', 'passed')) == 0


@pytest.mark.parametrize('kind', ['failed', 'error', 'xpassed'])
def test_new_failure_fails(tmp_path, kind):
    assert check(tmp_path, row(A), ('test_a', 'failed'), ('test_b', kind)) == 1


@pytest.mark.parametrize('kind', ['passed', 'skipped', 'xpassed', 'both', None])
def test_listed_id_that_does_not_plainly_fail_fails(tmp_path, kind):
    cases = [('test_b', 'passed')] + ([('test_a', kind)] if kind else [])
    assert check(tmp_path, row(A), *cases) == 1


def test_failure_row_does_not_hide_another_row_of_the_same_id(tmp_path):
    assert check(tmp_path, row(A), ('test_a', 'failed'), ('test_a', 'passed')) == 1


def test_entry_applies_only_to_its_jobs(tmp_path):
    listed = row(A, 'windows-3.14;linux-wheel')
    assert check(tmp_path, listed, ('test_a', 'failed')) == 1
    assert check(tmp_path, listed, ('test_a', 'passed')) == 0
    assert check(tmp_path, listed, ('test_a', 'failed'), job='linux-wheel') == 0
    assert check(tmp_path, listed, ('test_a', 'failed'), job='windows-latest-3.14') == 0
    assert check(tmp_path, listed, ('test_a', 'failed'), job='solaris-3.14') == 2


def test_collection_error_is_never_hidden(tmp_path):
    assert check(tmp_path, row(A), ('test_a', 'failed'), ('', 'error')) == 1


@pytest.mark.parametrize('status', [2, 3, 4, 5, -9, -11, 124, 3221225477])
def test_crash_timeout_or_interruption_is_refused(tmp_path, status):
    assert check(tmp_path, row(A), ('test_a', 'failed'), status=status) == 2


def test_status_must_agree_with_the_report(tmp_path):
    assert check(tmp_path, row(A), ('test_a', 'failed'), status=0) == 2
    assert check(tmp_path, '', ('test_a', 'passed'), status=1) == 2


@pytest.mark.parametrize('text', [
    None, '', '<testsuites><testsu', '<testsuites><testsuite tests="0" failures="0" errors="0"/></testsuites>',
    '<testsuites><testsuite tests="2" failures="0" errors="0"><testcase classname="tests.test_x" name="test_a"/>'
    '</testsuite></testsuites>',
])
def test_missing_or_incomplete_report_is_refused(tmp_path, text):
    report = tmp_path / 'j.xml'
    if text is not None:
        report.write_text(text, encoding='utf-8')
    assert gate.main(['check', '--job', JOB, '--list', str(write_list(tmp_path / 'l.tsv', '')),
                      '--junit', str(report), '--status', '0']) == 2


@pytest.mark.parametrize('text', [
    '', 'test_id\treason\n', HEADER + f'{A}\treason\towner\t2026-12-03\n',
    HEADER + f'{A}\t\towner\t2026-12-03\t{JOB}\n', HEADER + f'{A}\tr\to\tsoon\t{JOB}\n',
    HEADER + row(A) + row(A), HEADER + row(A, 'ubuntu-3.10'), HEADER + row(A, f'{JOB};{JOB}'),
    HEADER + row(A, f'{JOB};'), HEADER + row('tests/test_x.py'), HEADER + row(A + ' '),
])
def test_malformed_list_is_refused(tmp_path, text):
    path = tmp_path / 'l.tsv'
    path.write_text(text, encoding='utf-8')
    with pytest.raises(gate.Refused):
        gate.load_list(path)
    assert gate.main(['check', '--job', JOB, '--list', str(path),
                      '--junit', str(junit(tmp_path / 'j.xml', ('test_a', 'passed'))), '--status', '0']) == 2


def test_recorded_list_is_well_formed():
    assert gate.load_list(ROOT / gate.LIST) is not None


def run_pytest(tmp_path, monkeypatch, source, conftest='', command=None):
    """``run`` over a real one-module pytest project that lists ``test_a``."""
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests' / 'test_x.py').write_text(source, encoding='utf-8')
    (tmp_path / 'conftest.py').write_text(conftest, encoding='utf-8')
    (tmp_path / 'pytest.ini').write_text('[pytest]\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    command = command or [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--junitxml=j.xml',
                          '--continue-on-collection-errors', 'tests']
    return gate.main(['run', '--job', JOB, '--junit', 'j.xml',
                      '--list', str(write_list(tmp_path / 'l.tsv', row(A))), '--', *command])


FAILS = 'def test_a():\n    assert False\n'


@pytest.mark.parametrize('source,expected', [
    (FAILS, 0),
    ('def test_a():\n    pass\n', 1),
    (FAILS + 'def test_b():\n    assert False\n', 1),
    ('import not_a_module\n', 1),
    ('import os\ndef test_a():\n    os._exit(1)\n', 2),
    ('import os\ndef test_a():\n    os.abort()\n', 2),
    # Fails in the body and again in teardown: two rows, one test.
    ('import pytest\n@pytest.fixture\ndef f():\n    yield\n    raise RuntimeError\n'
     'def test_a(f):\n    assert False\n', 0),
])
def test_run_gates_a_real_pytest(tmp_path, monkeypatch, source, expected):
    assert run_pytest(tmp_path, monkeypatch, source) == expected


@pytest.mark.parametrize('crash', [
    'def pytest_unconfigure(config):\n    raise RuntimeError("late")\n',
    'import sys\ndef pytest_unconfigure(config):\n    sys.exit(1)\n',
    'import atexit, os\natexit.register(os._exit, 1)\n',
])
def test_crash_after_the_report_is_written_is_refused(tmp_path, monkeypatch, crash):
    assert run_pytest(tmp_path, monkeypatch, FAILS, crash) == 2


def test_run_keeps_the_start_directory_on_the_import_path(tmp_path, monkeypatch):
    source = ('import os, sys\ndef test_a():\n    assert "" not in sys.path\n'
              '    assert os.getcwd() in sys.path\n    assert False, "reached"\n')
    assert run_pytest(tmp_path, monkeypatch, source) == 0
    assert 'reached' in (tmp_path / 'j.xml').read_text()


@pytest.mark.parametrize('declared,expected', [(2, 0), (1, 0), (0, 2), (3, 2)])
def test_both_pytest_counts_of_a_teardown_double_are_read(tmp_path, declared, expected):
    rows = ''.join(f'<testcase classname="tests.test_x" name="test_a"><{tag}/></testcase>'
                   for tag in ('failure', 'error'))
    report = tmp_path / 'j.xml'
    report.write_text(f'<testsuites><testsuite tests="{declared}" failures="1" errors="1">{rows}'
                      '</testsuite></testsuites>', encoding='utf-8')
    assert gate.main(['check', '--job', JOB, '--list', str(write_list(tmp_path / 'l.tsv', row(A))),
                      '--junit', str(report), '--status', '1']) == expected


def test_collection_failure_never_matches_a_listed_id(tmp_path):
    report = tmp_path / 'j.xml'
    report.write_text('<testsuites><testsuite tests="1" failures="0" errors="1">'
                      '<testcase classname="tests.test_x" name="test_a"><error message="collection failure"/>'
                      '</testcase></testsuite></testsuites>', encoding='utf-8')
    assert gate.main(['check', '--job', JOB, '--list', str(write_list(tmp_path / 'l.tsv', row(A))),
                      '--junit', str(report), '--status', '1']) == 1


@pytest.mark.parametrize('report_written_before', [False, True])
def test_run_never_judges_a_stale_report(tmp_path, monkeypatch, report_written_before):
    if report_written_before:
        junit(tmp_path / 'j.xml', ('test_a', 'failed'))
    # A usage error ends pytest before it writes any report.
    command = [sys.executable, '-m', 'pytest', '--no-such-option', '--junitxml=j.xml']
    assert run_pytest(tmp_path, monkeypatch, FAILS, command=command) == 2
    assert not (tmp_path / 'j.xml').exists()


@pytest.mark.parametrize('command', [
    [sys.executable, '-c', 'raise SystemExit(1)', '--junitxml=j.xml'],
    [sys.executable, '-m', 'pytest', 'tests'],
])
def test_run_requires_a_pytest_command_that_writes_the_report(tmp_path, monkeypatch, command):
    assert run_pytest(tmp_path, monkeypatch, FAILS, command=command) == 2


def test_known_count_is_published_only_on_a_pass(tmp_path, monkeypatch):
    output = tmp_path / 'out'
    monkeypatch.setenv('GITHUB_OUTPUT', str(output))
    assert check(tmp_path, row(A), ('test_a', 'passed')) == 1
    assert not output.exists()
    assert check(tmp_path, row(A), ('test_a', 'failed')) == 0
    assert output.read_text() == 'known=1\n'


@pytest.mark.skipif(shutil.which('git') is None, reason='needs git')
def test_list_may_only_shrink(tmp_path):
    def git(*arguments):
        subprocess.check_call(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.invalid',
                               '-c', 'commit.gpgsign=false', *arguments], cwd=tmp_path,
                              stdout=subprocess.DEVNULL)

    def shrink(text, base='HEAD'):
        write_list(tmp_path / 'l.tsv', text)
        try:
            return gate.shrink('l.tsv', base, tmp_path)
        except gate.Refused:
            return 2

    git('init', '-q')
    git('commit', '-q', '--allow-empty', '-m', 'none')
    assert shrink(row(A)) == 0  # the base has no list yet
    assert shrink(row(A), 'no-such-ref') == 2
    git('add', 'l.tsv')
    git('commit', '-q', '-m', 'list')
    assert shrink(row(A)) == 0
    assert shrink('') == 0
    assert shrink(row(A) + row(B)) == 1
    assert shrink(row(B)) == 1
    assert shrink(row(A, f'{JOB};linux-wheel')) == 1

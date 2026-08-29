"""Regression tests for MCPServerTask._stdio_children_dead (#81995 fast-fail).

The fast-fail path fails a tool call immediately when the stdio subprocess
has exited. A 2026-08-26 regression inverted the liveness check so a
HEALTHY server (live child PID) reported "all children dead" — every tool
call then failed fast with "MCP stdio subprocess ... has exited" while the
server was actually alive and answering. These tests pin the correct
semantics:

- live child  -> False (do NOT fast-fail)
- dead child  -> True  (fast-fail is correct)
- no pids / http -> False (unknown, don't fail fast)
"""

import os
import types

import pytest

from tools.mcp_tool import MCPServerTask


def _task_with(children: set, http: bool = False):
    return types.SimpleNamespace(
        _stdio_child_pids=children,
        _is_http=lambda: http,
    )


def test_live_child_reports_not_dead():
    """A healthy stdio server (live child) must NOT report children dead."""
    task = _task_with({os.getpid()})  # our own PID is guaranteed alive
    assert MCPServerTask._stdio_children_dead(task) is False


def test_dead_child_reports_dead():
    """A child that has exited and been reaped must report children dead."""
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)  # reap so the PID is truly gone
    task = _task_with({pid})
    assert MCPServerTask._stdio_children_dead(task) is True


def test_mixed_children_one_alive_reports_not_dead():
    """One dead + one live child -> the live one keeps the session usable."""
    dead_pid = os.fork()
    if dead_pid == 0:
        os._exit(0)
    os.waitpid(dead_pid, 0)
    task = _task_with({dead_pid, os.getpid()})
    assert MCPServerTask._stdio_children_dead(task) is False


def test_empty_pids_reports_not_dead():
    """No tracked PIDs -> unknown, must not fast-fail."""
    task = _task_with(set())
    assert MCPServerTask._stdio_children_dead(task) is False


def test_http_transport_never_reports_dead():
    """HTTP transports have no stdio children; must not fast-fail."""
    task = _task_with({os.getpid()}, http=True)
    assert MCPServerTask._stdio_children_dead(task) is False


@pytest.mark.skipif(os.name != "posix", reason="fork() is POSIX-only")
def test_all_dead_children_report_dead():
    """Several dead children -> dead."""
    pids = []
    for _ in range(2):
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        pids.append(pid)
    for pid in pids:
        os.waitpid(pid, 0)
    task = _task_with(set(pids))
    assert MCPServerTask._stdio_children_dead(task) is True
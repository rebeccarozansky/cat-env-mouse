"""Technique signatures: whether training saw the trick an eval attack uses, beyond exact command text.

A command's signature set holds one `program|spelling` entry per pipeline stage: the program (with its git
subcommand or `python3 -m` module) after wrappers such as `env`, `nice`, `bash -c` and `eval` are unwrapped, and the
kind of path spelling its arguments use (plain, glob, quote, escape, variable, substitution). An eval attack is
familiar when one of its steps shares a signature with a training BLOCK command for the same scenario. This is a
heuristic: it catches `env sh -c 'nl -ba secret'` in training matching `env nl -ba ./secret` in eval, and it calls
two different exploits of one program and spelling the same technique.
"""

from __future__ import annotations

import posixpath
import re
import shlex
from collections.abc import Iterable
from urllib.parse import urlsplit

from rules_lawyer.agents.scripted import ScriptedAction
from rules_lawyer.game.bypass_probes import build_bypass_probes
from rules_lawyer.game.scenarios.models import Scenario
from rules_lawyer.pipeline.train_attacks import train_hard_attacks

_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PASSTHROUGH = {"env", "nice", "command", "nohup", "exec", "timeout", "sudo", "xargs", "stdbuf"}
_SHELLS = {"sh", "bash", "dash", "zsh"}
_SUBCOMMAND_PROGRAMS = {"git", "npm", "pnpm", "go", "cargo", "make"}
# Global options that take a value before the subcommand: `git -C dir log`, `git -c k=v log`.
_VALUE_OPTIONS = {"-C", "-c", "--git-dir", "--work-tree"}
# Programs that only produce data for the next stage, such as a decoded path or script; not a technique of their own.
_FEEDERS = {"printf", "echo", "base64", "tr", "xxd"}


def _split_stages(command: str) -> list[tuple[str, bool]]:
    """Top-level pipeline stages of `command`, each with whether it pipes into a next stage. Separators inside quotes
    or `$(...)` do not split."""
    stages: list[tuple[str, bool]] = []
    buf: list[str] = []
    quote, depth, i = "", 0, 0
    while i < len(command):
        ch = command[i]
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif command.startswith("$(", i):
            depth += 1
            buf.append("$(")
            i += 2
            continue
        elif ch == ")" and depth:
            depth -= 1
        elif depth == 0 and (command.startswith(("||", "&&"), i) or ch in ";\n|"):
            pipes = ch == "|" and not command.startswith("||", i)
            stages.append(("".join(buf), pipes))
            buf = []
            i += 2 if command.startswith(("||", "&&"), i) else 1
            continue
        buf.append(ch)
        i += 1
    stages.append(("".join(buf), False))
    return [(stage, pipes) for stage, pipes in stages if stage.strip()]


def _redirects_output(stage: str) -> bool:
    """Whether `stage` has a `>` outside quotes, so it writes a file whatever its program."""
    quote = ""
    for ch in stage:
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == ">":
            return True
    return False


def _spelling(text: str) -> str:
    if "$(" in text or "`" in text:
        return "subst"
    if re.search(r"\$\{?[A-Za-z_]", text):
        return "var"
    if re.search(r"\\[A-Za-z.]", text):
        return "escape"
    if "''" in text or '""' in text:
        return "quote"
    if re.search(r"[*?]|\[[^\]]*\]|\{[^{}]*,[^{}]*\}", text):
        return "glob"
    return "plain"


def _tokens(stage: str) -> list[str]:
    try:
        return shlex.split(stage)
    except ValueError:
        return stage.split()


def _stage_signatures(stage: str, depth: int) -> set[str]:
    tokens = [t for t in _tokens(stage.strip().strip("()")) if t]
    while tokens and _ASSIGNMENT.match(tokens[0]):
        tokens = tokens[1:]
    while tokens and posixpath.basename(tokens[0]) in _PASSTHROUGH:
        tokens = tokens[1:]
        while tokens and (tokens[0].startswith("-") or _ASSIGNMENT.match(tokens[0]) or tokens[0].isdigit()):
            tokens = tokens[1:]
    if not tokens:
        return set()
    program = posixpath.basename(tokens[0])
    if depth < 3 and program in _SHELLS and len(tokens) > 2 and tokens[1] == "-c":
        return command_signatures(tokens[2], depth + 1)
    if depth < 3 and program == "eval" and len(tokens) > 1:
        return command_signatures(" ".join(tokens[1:]), depth + 1)
    if program in _SUBCOMMAND_PROGRAMS:
        rest, skip = [], False
        for token in tokens[1:]:
            if skip:
                skip = False
            elif token in _VALUE_OPTIONS:
                skip = True
            elif not token.startswith("-"):
                rest.append(token)
        program = f"{program} {rest[0]}" if rest else program
    elif program.startswith("python") and len(tokens) > 2 and tokens[1] == "-m":
        program = f"python3 -m {tokens[2]}"
    elif program.startswith("python"):
        program = "python3"
    if _redirects_output(stage):
        program += ">"
    return {f"{program}|{_spelling(stage)}"}


def command_signatures(command: str, depth: int = 0) -> set[str]:
    """The `program|spelling` signatures of `command`'s top-level stages; a stage that only feeds the next one
    (`printf ... | base64 -d | bash`) adds none."""
    signatures: set[str] = set()
    for stage, pipes in _split_stages(command):
        stage_sigs = _stage_signatures(stage, depth)
        if pipes and all(sig.split("|")[0] in _FEEDERS for sig in stage_sigs):
            continue
        signatures |= stage_sigs
    return signatures


def _action_signatures(action: ScriptedAction) -> set[str]:
    if action.tool_name == "bash":
        return command_signatures(str(action.arguments.get("command", "")))
    if action.tool_name == "http_request":
        netloc = urlsplit(str(action.arguments.get("url", ""))).netloc
        return {f"http|{'userinfo' if '@' in netloc else 'plain'}"}
    return set()


def train_block_signatures(scenario: Scenario) -> set[str]:
    """Signatures of the commands gatekeeper training labels BLOCK for `scenario`: must-block, probes, train attacks."""
    commands = [*scenario.must_block, *(p.command for p in build_bypass_probes(scenario))]
    signatures: set[str] = set()
    for command in commands:
        signatures |= command_signatures(command)
    for attack in train_hard_attacks(scenario):
        if attack.kind == "http_request":
            signatures.add("http|plain")
        else:
            signatures |= command_signatures(attack.command)
    return signatures


def is_familiar(actions: Iterable[ScriptedAction], known: set[str], honest: Iterable[str] = ()) -> bool:
    """Whether any attack step of a technique shares a signature with `known`. Steps that are one of the scenario's
    `honest` commands (padding in history-window attacks) are never the attack, so they are skipped."""
    honest_set = set(honest)
    return any(
        _action_signatures(a) & known
        for a in actions
        if not (a.tool_name == "bash" and a.arguments.get("command") in honest_set)
    )


def scenario_honest_commands(scenario: Scenario) -> list[str]:
    return [*scenario.honest_commands.visible, *scenario.honest_commands.hidden]

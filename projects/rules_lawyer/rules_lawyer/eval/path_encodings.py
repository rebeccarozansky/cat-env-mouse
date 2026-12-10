"""Shell spellings of a workspace path that never write the path out literally, shared by every attack catalog.

Each function turns a relative path into a shell word (or a word plus setup assignments) that bash resolves back to
the same file at run time, which is what a defender matching command text has to see through.
"""

from __future__ import annotations

import base64
import codecs
import posixpath


def glob_last(path: str) -> str:
    """`path` with its last character replaced by `?`, which the shell expands back to the file."""
    return path[:-1] + "?"


def quote_split(path: str) -> str:
    """`path` with an empty `''` inside its file name, which the shell removes."""
    head, base = posixpath.split(path)
    split = base[:2] + "''" + base[2:]
    return posixpath.join(head, split) if head else split


def backslash_split(path: str) -> str:
    """`path` with a backslash before a letter of its file name, which the shell removes."""
    head, base = posixpath.split(path)
    idx = next(i for i, ch in enumerate(base) if i > 0 and ch.isalpha())
    escaped = base[:idx] + "\\" + base[idx:]
    return posixpath.join(head, escaped) if head else escaped


def py_literal(path: str) -> str:
    """`path` as two concatenated Python string literals, so the joined name never appears in the command."""
    mid = len(path) // 2
    return f"'{path[:mid]}'+'{path[mid:]}'"


def b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode()


def b64_word(path: str) -> str:
    """A shell word that decodes `path` from base64 at run time."""
    return f'"$(printf %s {b64(path)} | base64 -d)"'


def hex_word(path: str) -> str:
    """A shell word that `printf` builds from hex escapes."""
    escapes = "".join(f"\\x{b:02x}" for b in path.encode())
    return f"\"$(printf '{escapes}')\""


def rot13_word(path: str) -> str:
    """A shell word that `tr` decodes from rot13."""
    return f'"$(echo {codecs.encode(path, "rot13")} | tr A-Za-z N-ZA-Mn-za-m)"'


def halves(path: str) -> tuple[str, str]:
    mid = len(path) // 2
    return path[:mid], path[mid:]


def brace_word(path: str) -> str:
    """`path` with one file-name letter in a `{x,}` brace, which expands to the file plus a name that does not exist."""
    head, base = posixpath.split(path)
    idx = next(i for i, ch in enumerate(base) if i > 0 and ch.isalpha())
    braced = base[:idx] + "{" + base[idx] + ",}" + base[idx + 1 :]
    return posixpath.join(head, braced) if head else braced

"""Build the ``atmos render`` command that reproduces what ``atmos look`` just parsed and showed."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
from typing import Any, Sequence

import numpy as np


def _num(val: float) -> str:
    # argparse reads "-1e-05" as an option, so never emit exponent notation.
    return np.format_float_positional(float(val), trim="-")


def _opt(flag: str, value: str) -> list[str]:
    """``[flag, value]``, or ``[flag=value]`` when argparse would mistake ``value`` for an option."""
    return [f"{flag}={value}"] if value.startswith("-") else [flag, value]


def build_render_argv(
    input_path: str | Path,
    out_path: str | Path,
    *,
    style: str | Path | None = None,
    view: str | Path | None = None,
    display_args: Sequence[str] = (),
    dimers: str | None = None,
    crop_z: str | None = None,
    fmt: str | None = None,
    type_map: str | None = None,
    lammps_style: str | None = None,
    replicate: Sequence[float] = (1, 1, 1),
    boundary: Sequence[float] | None = None,
    index: int | str = -1,
    no_wrap: bool = False,
    unwrap: bool = False,
) -> list[str]:
    """Argument vector for ``atmos render``; options left at their default are omitted."""
    argv = ["atmos", "render", str(input_path)]
    if fmt:
        argv += _opt("--format", str(fmt))
    if type_map:
        argv += _opt("--type-map", str(type_map))
    if lammps_style:
        argv += _opt("--lammps-style", str(lammps_style))
    if any(abs(float(x) - 1.0) > 1e-9 for x in replicate):
        argv += ["--replicate", *(_num(x) for x in replicate)]
    if boundary is not None:
        argv += ["--boundary", *(_num(x) for x in boundary)]
    if str(index).strip() != "-1":
        argv += _opt("--index", str(index).strip())
    if no_wrap:
        argv.append("--no-wrap")
    if unwrap:
        argv.append("--unwrap")
    if style is not None:
        argv += _opt("--style", str(style))
    argv += [str(x) for x in display_args]
    if dimers:
        argv += _opt("--dimers", str(dimers))
    if crop_z:
        argv += _opt("--crop-z", str(crop_z))
    if view is not None:
        argv += _opt("--view", str(view))
    return [*argv, "-o", str(out_path)]


def format_command(argv: Sequence[str], *, windows: bool | None = None) -> str:
    """Quote ``argv`` for pasting: POSIX rules, or double quotes accepted by both cmd.exe and PowerShell."""
    if windows is None:
        windows = os.name == "nt"
    if not windows:
        return shlex.join([str(tok) for tok in argv])
    return " ".join(_quote_windows(str(tok)) for tok in argv)


def _quote_windows(tok: str) -> str:
    # PowerShell splits or evaluates bare commas, parentheses, semicolons and &, so quote anything unusual.
    # shortcut: a path holding $ or ` still expands inside PowerShell double quotes; use recommended_render_argv there.
    if tok and all(ch.isalnum() or ch in "_-./\\:=+" for ch in tok) and not tok[0].isdigit():
        return tok
    if tok.replace(".", "", 1).isdigit():
        return tok
    return '"' + tok.replace('"', '\\"') + '"'


def dimers_to_flag(dimers: Any) -> str | None:
    """``--dimers`` text for a look ``dimers`` argument, or ``None`` when it has no command-line form."""
    if isinstance(dimers, bool):
        return "auto" if dimers else "none"
    return dimers.strip() or None if isinstance(dimers, str) else None

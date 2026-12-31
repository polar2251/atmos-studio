"""Non-destructive analysis pipeline over neutral structure dicts (Qt/OpenGL/Blender-free).

A pipeline is an ordered list of :class:`PipelineStep` objects evaluated in two stages:

``l2a`` (physics)
    ``compute`` and ``select`` steps run on the unit-cell structure *before* Boundary/Wrap/Unwrap
    expansion, so coordination numbers and other neighbor-based quantities see the true periodic
    environment. ``compute`` writes a per-atom column into ``structure["scalars"]``; ``select``
    stores a named atom group in ``structure["named_selections"]``. Both follow every periodic
    copy through expansion (see ``convert.transform_neutral_dict``).

``l2b`` (view)
    ``slice`` steps run on the displayed (expanded) structure and drop atoms outside a slab with
    ``convert.slice_neutral_dict``, which keeps ``uids``, ``image_shifts``, ``scalars``, vectors,
    ``named_selections`` and ``ghost_start_index`` consistent. Every renderer (OpenGL viewport,
    Pillow preview, Blender Cycles) draws exactly the atoms left in the dict.

Inputs are never modified: each stage returns a new shallow structure dict whose changed entries
(``scalars``, ``named_selections``, per-atom lists) are new objects.

``compute`` expressions are parsed with :mod:`ast` and evaluated by a whitelist interpreter over
NumPy arrays: numeric literals, per-atom variable names, arithmetic, comparisons, logical
operators, ``a if cond else b`` and a fixed set of math functions. Attribute access, subscripts,
calls to anything outside the whitelist, lambdas, comprehensions and dunder names are rejected
with ``ValueError`` before evaluation.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
import keyword
import math
import re
from typing import Any, Callable, Iterable, Mapping, Sequence
import warnings

import numpy as np

from atmos_studio.convert import (
    slice_neutral_dict,
    structure_uids,
    transform_neutral_dict,
    unwrap_trajectory_frames,
)
from atmos_studio.core.semantic_query import compute_coordination_numbers, query_atoms
from atmos_studio.core.topology import BondRules
from atmos_studio.core.vectors import coerce_vector_array_f64

STEP_KINDS: tuple[str, ...] = ("compute", "select", "slice")
STEP_STAGES: dict[str, str] = {"compute": "l2a", "select": "l2a", "slice": "l2b"}
SLICE_MODES: tuple[str, ...] = ("cart", "hkl", "normal")
SLICE_AXES: tuple[str, ...] = ("x", "y", "z")

# Per-atom variables available to ``compute`` expressions (scalar columns are added per structure)
BUILTIN_VARIABLES: tuple[str, ...] = (
    "x", "y", "z", "fa", "fb", "fc", "fx", "fy", "fz", "fnorm", "forces", "cn", "magmom", "uid",
)
EXPRESSION_FUNCTIONS: tuple[str, ...] = (
    "abs", "sqrt", "exp", "log", "log10", "sin", "cos", "tan", "clip", "minimum", "maximum",
    "where", "norm", "mean", "std", "min", "max",
)
# Output names that would be shadowed by geometry, built-in variables or color-by built-ins
RESERVED_COLUMN_NAMES: frozenset[str] = frozenset({"none", "positions", "symbols", *BUILTIN_VARIABLES, *EXPRESSION_FUNCTIONS})
# Selection names with a fixed meaning in the atom query language
RESERVED_SELECTION_NAMES: frozenset[str] = frozenset({"sel", "selected", "all"})

MAX_EXPRESSION_LENGTH = 1000
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# ---- Steps ----


def _validate_identifier(name: Any, what: str) -> str:
    if not isinstance(name, str):
        raise ValueError(f"{what} name must be a string identifier, got {type(name).__name__}")
    text = name.strip()
    if not text:
        raise ValueError(f"{what} name must be a non-empty identifier")
    if not _IDENT_RE.match(text):
        raise ValueError(f"{what} name {text!r} must match [A-Za-z_][A-Za-z0-9_]*")
    if text.startswith("__"):
        raise ValueError(f"{what} name {text!r} must not start with '__'")
    if keyword.iskeyword(text):
        raise ValueError(f"{what} name {text!r} is a reserved Python keyword")
    return text


def _finite_float(value: Any, what: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{what} must be a number, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} must be a number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return out


def _vector3(value: Any, what: str) -> np.ndarray:
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 3:
        raise ValueError(f"{what} must be a 3-vector, got {value!r}")
    return np.asarray([_finite_float(v, what) for v in value], dtype=np.float64)


def _validate_slice_params(params: Mapping[str, Any]) -> None:
    mode = str(params.get("mode") or "").strip().lower()
    if mode not in SLICE_MODES:
        raise ValueError(f"Unknown slice mode {params.get('mode')!r}; expected one of {SLICE_MODES}")
    thickness = params.get("thickness")
    if thickness is None:
        if mode != "hkl":
            raise ValueError(f"A {mode!r} slice needs 'thickness' (full slab width in Å)")
    elif _finite_float(thickness, "Slice thickness") <= 0.0:
        raise ValueError(f"Slice thickness must be > 0, got {thickness!r}")
    if mode == "cart":
        axis = str(params.get("axis") or "").strip().lower()
        if axis not in SLICE_AXES:
            raise ValueError(f"Cartesian slice axis must be one of {SLICE_AXES}, got {params.get('axis')!r}")
        if params.get("center") is not None:
            _finite_float(params["center"], "Slice center")
    elif mode == "hkl":
        hkl = _vector3(params.get("hkl"), "Miller indices 'hkl'")
        if not np.all(hkl == np.round(hkl)):
            raise ValueError(f"Miller indices must be integers, got {params.get('hkl')!r}")
        if not np.any(hkl):
            raise ValueError("Miller indices (0, 0, 0) do not define a plane")
        if params.get("offset") is not None and params.get("offset_d") is not None:
            raise ValueError("Give either 'offset' (Å) or 'offset_d' (d-spacings), not both")
        for key in ("offset", "offset_d"):
            if params.get(key) is not None:
                _finite_float(params[key], f"Slice {key}")
    else:
        normal = _vector3(params.get("normal"), "Slice normal")
        if float(np.linalg.norm(normal)) <= 1e-12:
            raise ValueError("Slice normal must be a non-zero vector")
        if params.get("origin") is not None:
            _vector3(params["origin"], "Slice origin")


def validate_step_params(kind: str, params: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` when ``params`` cannot form a valid ``kind`` step (expressions are parsed too)."""
    if kind in ("compute", "select"):
        what = "Column" if kind == "compute" else "Selection"
        name = _validate_identifier(params.get("name"), what)
        if kind == "compute" and name.lower() in RESERVED_COLUMN_NAMES:
            raise ValueError(f"Column name {name!r} is reserved (built-in variable or function)")
        if kind == "select" and name.lower() in RESERVED_SELECTION_NAMES:
            raise ValueError(f"Selection name {name!r} is reserved")
        expr = params.get("expr")
        if not isinstance(expr, str) or not expr.strip():
            raise ValueError(f"A {kind} step needs a non-empty 'expr' string")
        if kind == "compute":
            parse_expression(expr)
    elif kind == "slice":
        _validate_slice_params(params)
    else:
        raise ValueError(f"Unknown pipeline step kind {kind!r}; expected one of {STEP_KINDS}")


from atmos_studio.core.edit_journal import DEFAULT_LAYER_ID


@dataclass
class PipelineStep:
    """One pipeline operation; ``params`` depend on ``kind`` (see module docstring)."""

    id: str
    kind: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    layer: str = DEFAULT_LAYER_ID

    def __post_init__(self) -> None:
        self.id = str(self.id or "").strip()
        if not self.id:
            raise ValueError("Pipeline step id must be a non-empty string")
        self.kind = str(self.kind or "").strip().lower()
        if self.kind not in STEP_KINDS:
            raise ValueError(f"Unknown pipeline step kind {self.kind!r}; expected one of {STEP_KINDS}")
        if not isinstance(self.params, Mapping):
            raise ValueError(f"Pipeline step params must be a mapping, got {type(self.params).__name__}")
        self.params = copy.deepcopy(dict(self.params))
        if self.kind in ("compute", "select"):
            for key in ("name", "expr"):
                if isinstance(self.params.get(key), str):
                    self.params[key] = self.params[key].strip()
        else:
            if isinstance(self.params.get("mode"), str):
                self.params["mode"] = self.params["mode"].strip().lower()
            # Plain lists keep steps equal after a JSON round trip (undo history, saved documents)
            for key in ("hkl", "normal", "origin"):
                raw = self.params.get(key)
                if isinstance(raw, np.ndarray):
                    self.params[key] = raw.tolist()
                elif isinstance(raw, tuple):
                    self.params[key] = list(raw)
        self.enabled = bool(self.enabled)
        self.layer = str(self.layer or DEFAULT_LAYER_ID).strip() or DEFAULT_LAYER_ID
        validate_step_params(self.kind, self.params)

    @property
    def stage(self) -> str:
        """``"l2a"`` (physics, before expansion) or ``"l2b"`` (view, after expansion)."""
        return STEP_STAGES[self.kind]


def step_to_dict(step: PipelineStep) -> dict[str, Any]:
    out: dict[str, Any] = {"id": step.id, "kind": step.kind, "enabled": step.enabled, "params": copy.deepcopy(step.params)}
    if step.layer != DEFAULT_LAYER_ID:
        out["layer"] = step.layer
    return out


def step_from_dict(data: Mapping[str, Any]) -> PipelineStep:
    if not isinstance(data, Mapping):
        raise ValueError(f"Pipeline step entry must be a mapping, got {type(data).__name__}")
    params = data.get("params", {})
    if not isinstance(params, Mapping):
        raise ValueError("Pipeline step 'params' must be a mapping")
    if "layer" in data:
        raw_layer = data["layer"]
        if not isinstance(raw_layer, str) or not raw_layer.strip():
            raise ValueError(f"Pipeline step 'layer' must be a non-empty string, got {raw_layer!r}")
        layer_id = raw_layer.strip()
    else:
        layer_id = DEFAULT_LAYER_ID
    raw_enabled = data.get("enabled", True)
    if not isinstance(raw_enabled, bool):
        raise ValueError(f"Pipeline step 'enabled' must be a boolean, got {raw_enabled!r}")
    return PipelineStep(
        id=str(data.get("id") or ""),
        kind=str(data.get("kind") or ""),
        enabled=raw_enabled,
        params=dict(params),
        layer=layer_id,
    )


def pipeline_to_dicts(steps: Iterable[PipelineStep]) -> list[dict[str, Any]]:
    return [step_to_dict(s) for s in steps]


def pipeline_from_dicts(data: Any, *, strict: bool = False) -> list[PipelineStep]:
    """Rebuild steps from :func:`pipeline_to_dicts` output.

    ``strict=False`` skips malformed and duplicate-id entries; ``strict=True`` raises ``ValueError``.
    """
    if not isinstance(data, (list, tuple)):
        if strict:
            raise ValueError(f"Pipeline must be a list of steps, got {type(data).__name__}")
        return []
    out: list[PipelineStep] = []
    seen: set[str] = set()
    for item in data:
        try:
            # PipelineStep inputs are copied so callers never share mutable params with the result
            step = step_from_dict(step_to_dict(item) if isinstance(item, PipelineStep) else item)
        except (TypeError, ValueError):
            if strict:
                raise
            continue
        if step.id in seen:
            if strict:
                raise ValueError(f"Duplicate pipeline step id {step.id!r}")
            continue
        seen.add(step.id)
        out.append(step)
    return out


def active_steps(
    steps: Iterable[PipelineStep],
    stage: str | None = None,
    *,
    disabled_layers: Iterable[str] | None = None,
) -> list[PipelineStep]:
    """Enabled steps not in ``disabled_layers``, optionally restricted to one stage (``"l2a"`` / ``"l2b"``)."""
    off_layers = set(disabled_layers or ())
    return [s for s in steps if s.enabled and s.layer not in off_layers and (stage is None or s.stage == stage)]


# ---- Safe expression evaluation ----

_BINOPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.true_divide,
    ast.FloorDiv: np.floor_divide,
    ast.Mod: np.mod,
    ast.Pow: np.power,
    ast.BitAnd: np.logical_and,
    ast.BitOr: np.logical_or,
}
_CMPOPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
}
_UNARYOPS: dict[type, Callable[[Any], Any]] = {
    ast.USub: np.negative,
    ast.UAdd: np.positive,
    ast.Invert: np.logical_not,
    ast.Not: np.logical_not,
}
_ALLOWED_NODES: tuple[type, ...] = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.And,
    ast.Or,
    *_BINOPS,
    *_CMPOPS,
    *_UNARYOPS,
)


def _vector_norm(a: np.ndarray) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim == 2:
        return np.linalg.norm(arr, axis=1)
    return np.abs(arr)


def _reduce_or_pair(reduce: Callable[..., Any], pairwise: Callable[..., Any]) -> Callable[..., Any]:
    def fn(*args: Any) -> Any:
        if len(args) == 1:
            arr = np.asarray(args[0])
            if arr.size == 0:
                return np.nan
            return reduce(arr)
        return pairwise(args[0], args[1])

    return fn


# name -> (min args, max args, implementation)
_FUNCTIONS: dict[str, tuple[int, int, Callable[..., Any]]] = {
    "abs": (1, 1, np.abs),
    "sqrt": (1, 1, np.sqrt),
    "exp": (1, 1, np.exp),
    "log": (1, 1, np.log),
    "log10": (1, 1, np.log10),
    "sin": (1, 1, np.sin),
    "cos": (1, 1, np.cos),
    "tan": (1, 1, np.tan),
    "clip": (3, 3, np.clip),
    "minimum": (2, 2, np.minimum),
    "maximum": (2, 2, np.maximum),
    "where": (3, 3, lambda c, a, b: np.where(np.asarray(c, dtype=bool), a, b)),
    "norm": (1, 1, _vector_norm),
    "mean": (1, 1, np.nanmean),
    "std": (1, 1, np.nanstd),
    "min": (1, 2, _reduce_or_pair(np.nanmin, np.minimum)),
    "max": (1, 2, _reduce_or_pair(np.nanmax, np.maximum)),
}


@dataclass(frozen=True)
class ParsedExpression:
    """A validated ``compute`` expression and the variable names it reads."""

    text: str
    tree: ast.Expression
    variables: frozenset[str]


def parse_expression(expr: str) -> ParsedExpression:
    """Parse and whitelist-check ``expr``; raises ``ValueError`` for syntax errors or forbidden constructs."""
    if not isinstance(expr, str):
        raise ValueError(f"Expression must be a string, got {type(expr).__name__}")
    text = expr.strip()
    if not text:
        raise ValueError("Expression is empty")
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression exceeds {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax: {exc.msg}") from exc
    except (RecursionError, MemoryError) as exc:
        raise ValueError("Expression is nested too deeply") from exc

    variables: set[str] = set()
    func_nodes: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"Forbidden construct in expression: {type(node).__name__}")
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (bool, int, float)):
                raise ValueError(f"Only numeric and boolean literals are allowed, got {node.value!r}")
            try:
                float(node.value)
            except OverflowError as exc:
                raise ValueError("Numeric literal is too large") from exc
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct calls to whitelisted functions are allowed")
            fname = node.func.id
            if fname not in _FUNCTIONS:
                raise ValueError(f"Unknown function {fname!r}; allowed: {', '.join(EXPRESSION_FUNCTIONS)}")
            if node.keywords:
                raise ValueError(f"Keyword arguments are not allowed in {fname}()")
            lo, hi, _impl = _FUNCTIONS[fname]
            if not lo <= len(node.args) <= hi:
                want = str(lo) if lo == hi else f"{lo}-{hi}"
                raise ValueError(f"{fname}() takes {want} argument(s), got {len(node.args)}")
            func_nodes.add(id(node.func))
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise ValueError(f"Name {node.id!r} is not allowed")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and id(node) not in func_nodes:
            variables.add(node.id)
    return ParsedExpression(text=text, tree=tree, variables=frozenset(variables))


def _check_shapes(*values: Any) -> None:
    """Refuse to mix per-atom 3-vectors with per-atom scalars (NumPy would broadcast them wrongly)."""
    ndims = {np.ndim(v) for v in values}
    if 1 in ndims and 2 in ndims:
        raise ValueError("Cannot combine per-atom vectors (e.g. 'forces') with per-atom scalars; use norm(...)")


class _Evaluator:
    def __init__(self, lookup: Callable[[str], Any]) -> None:
        self._lookup = lookup

    def eval(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return self.eval(node.body)
        if isinstance(node, ast.Constant):
            return np.float64(node.value)
        if isinstance(node, ast.Name):
            return self._lookup(node.id)
        if isinstance(node, ast.BinOp):
            a, b = self.eval(node.left), self.eval(node.right)
            _check_shapes(a, b)
            if not isinstance(node.op, (ast.BitAnd, ast.BitOr)):
                if np.asarray(a).dtype == np.bool_:
                    a = np.asarray(a, dtype=np.float64)
                if np.asarray(b).dtype == np.bool_:
                    b = np.asarray(b, dtype=np.float64)
            return _BINOPS[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp):
            val = self.eval(node.operand)
            if isinstance(node.op, (ast.USub, ast.UAdd)) and np.asarray(val).dtype == np.bool_:
                val = np.asarray(val, dtype=np.float64)
            return _UNARYOPS[type(node.op)](val)
        if isinstance(node, ast.BoolOp):
            vals = [self.eval(v) for v in node.values]
            _check_shapes(*vals)
            fn = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            combined = vals[0]
            for v in vals[1:]:
                combined = fn(combined, v)
            return combined
        if isinstance(node, ast.Compare):
            # Chained comparisons (0 < z < 5) are element-wise conjunctions of each pair
            left = self.eval(node.left)
            chained: Any = None
            for op, comp in zip(node.ops, node.comparators):
                right = self.eval(comp)
                _check_shapes(left, right)
                res = _CMPOPS[type(op)](left, right)
                chained = res if chained is None else np.logical_and(chained, res)
                left = right
            return chained
        if isinstance(node, ast.IfExp):
            cond, a, b = self.eval(node.test), self.eval(node.body), self.eval(node.orelse)
            _check_shapes(cond, a, b)
            return np.where(np.asarray(cond, dtype=bool), a, b)
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            args = [self.eval(a) for a in node.args]
            if len(args) > 1:
                _check_shapes(*args)
            return _FUNCTIONS[node.func.id][2](*args)
        raise ValueError(f"Forbidden construct in expression: {type(node).__name__}")


def _float_column(values: Sequence[Any], n: int) -> np.ndarray | None:
    """Per-atom float64 column (``None`` -> NaN); ``None`` when any entry is non-numeric."""
    if isinstance(values, np.ndarray):
        if values.dtype.kind in ("i", "u", "f") and values.shape == (n,):
            return values.astype(np.float64)
        values = values.tolist()
    out = np.empty(n, dtype=np.float64)
    for i, v in enumerate(list(values)[:n]):
        if v is None:
            out[i] = np.nan
        elif isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            return None
        else:
            out[i] = float(v)
    return out


def _cell_matrix(structure: Mapping[str, Any]) -> np.ndarray | None:
    if not structure.get("has_cell") or structure.get("cell") is None:
        return None
    try:
        cell = np.asarray(structure["cell"], dtype=np.float64).reshape(3, 3)
    except (TypeError, ValueError):
        return None
    det = float(np.linalg.det(cell))
    if not np.all(np.isfinite(cell)) or abs(det) <= 1e-9:
        return None
    return cell


def _origin(structure: Mapping[str, Any]) -> np.ndarray:
    raw = structure.get("origin")
    try:
        return np.zeros(3) if raw is None else np.asarray(raw, dtype=np.float64).reshape(3)
    except (TypeError, ValueError):
        return np.zeros(3)


def _positions(structure: Mapping[str, Any]) -> np.ndarray:
    n = len(structure.get("symbols", []) or [])
    pos = np.asarray(structure.get("positions", []), dtype=np.float64).reshape(-1, 3)
    if len(pos) != n:
        raise ValueError(f"positions length {len(pos)} does not match {n} symbols")
    return pos


class _AtomVariables:
    """Lazy per-atom variables of one structure (CN and fractional coordinates only when read)."""

    def __init__(self, structure: Mapping[str, Any], cn_provider: Callable[[], Sequence[float]]) -> None:
        self.structure = structure
        self.n = len(structure.get("symbols", []) or [])
        self._cn_provider = cn_provider
        self._cache: dict[str, Any] = {}

    def _scalar_columns(self) -> dict[str, Any]:
        raw = self.structure.get("scalars")
        if not isinstance(raw, Mapping):
            return {}
        return {str(k): v for k, v in raw.items() if isinstance(v, (list, tuple, np.ndarray)) and len(v) == self.n}

    def names(self) -> list[str]:
        return [*BUILTIN_VARIABLES, *sorted(k for k in self._scalar_columns() if k not in BUILTIN_VARIABLES)]

    def _vector(self, key: str) -> np.ndarray:
        raw = self.structure.get(key)
        if raw is None and isinstance(self.structure.get("vectors"), Mapping):
            raw = self.structure["vectors"].get(key)
        if raw is None:
            raise ValueError(f"Property {key!r} is not present in this structure")
        return coerce_vector_array_f64(raw, self.n, key_name=key)

    def _resolve(self, name: str) -> Any:
        if name in ("x", "y", "z"):
            return _positions(self.structure)[:, "xyz".index(name)].copy()
        if name in ("fa", "fb", "fc"):
            cell = _cell_matrix(self.structure)
            if cell is None:
                raise ValueError(f"Variable {name!r} needs a periodic cell, but this structure has none")
            frac = (_positions(self.structure) - _origin(self.structure)) @ np.linalg.inv(cell)
            return frac[:, ("fa", "fb", "fc").index(name)].copy()
        if name == "forces":
            return self._vector("forces")
        if name in ("fx", "fy", "fz"):
            return self.get("forces")[:, ("fx", "fy", "fz").index(name)].copy()
        if name == "fnorm":
            return np.linalg.norm(self.get("forces"), axis=1)
        if name == "cn":
            vals = np.asarray(list(self._cn_provider())[: self.n], dtype=np.float64)
            out = np.full(self.n, np.nan, dtype=np.float64)
            out[: len(vals)] = vals
            return out
        if name == "magmom":
            scalars = self._scalar_columns()
            key = next((k for k in scalars if k.lower() == "magmom"), None)
            if key is not None:
                col = _float_column(scalars[key], self.n)
                if col is not None:
                    return col
            # Collinear moments are promoted to [0, 0, m]; non-collinear use the signed z-component.
            return self._vector("magmoms")[:, 2].copy()
        if name == "uid":
            return np.asarray(structure_uids(dict(self.structure)), dtype=np.float64)
        scalars = self._scalar_columns()
        if name in scalars:
            col = _float_column(scalars[name], self.n)
            if col is None:
                raise ValueError(f"Column {name!r} is not numeric")
            return col
        raise ValueError(f"Unknown variable {name!r} (available: {', '.join(self.names())})")

    def get(self, name: str) -> Any:
        if name not in self._cache:
            self._cache[name] = self._resolve(name)
        return self._cache[name]


def evaluate_expression(
    structure: Mapping[str, Any],
    expr: str | ParsedExpression,
    *,
    bond_rules: BondRules | None = None,
    cn_provider: Callable[[], Sequence[float]] | None = None,
) -> np.ndarray:
    """Evaluate a ``compute`` expression to an ``(N,)`` float64 array (non-finite results stay NaN/inf).

    ``cn_provider`` supplies cached coordination numbers; otherwise CN is computed with
    ``bond_rules`` only when the expression reads ``cn``.
    """
    parsed = expr if isinstance(expr, ParsedExpression) else parse_expression(expr)
    n = len(structure.get("symbols", []) or [])
    if cn_provider is None:
        def cn_provider() -> list[int]:
            return compute_coordination_numbers(dict(structure), bond_rules=bond_rules)["cn"]
    env = _AtomVariables(structure, cn_provider)
    for name in sorted(parsed.variables):
        env.get(name)  # resolve every name first so a missing property reports before any math runs
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            raw = _Evaluator(env.get).eval(parsed.tree)
    except RecursionError as exc:
        raise ValueError("Expression is nested too deeply") from exc
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr), dtype=np.float64)
    if arr.shape != (n,):
        raise ValueError(f"Expression must give one value per atom ({n},), got shape {arr.shape}; use norm(...) for vectors")
    return arr


# ---- Slab slicing ----


def reciprocal_plane(cell: Any, hkl: Sequence[float]) -> tuple[np.ndarray, float]:
    """Unit normal of the ``(hkl)`` lattice planes and their spacing ``d`` (Å) for row-vector ``cell``."""
    try:
        c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        if not np.all(np.isfinite(c)):
            raise ValueError("Cell matrix must contain only finite numbers")
        recip = np.linalg.inv(c).T  # rows b1, b2, b3 with a_i . b_j = delta_ij
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"Singular cell matrix: {exc}") from exc
    g = np.asarray(hkl, dtype=np.float64).reshape(3) @ recip
    g_len = float(np.linalg.norm(g))
    if not math.isfinite(g_len) or g_len <= 1e-12:
        raise ValueError(f"Miller indices {tuple(hkl)!r} do not define a valid plane")
    return g / g_len, 1.0 / g_len


def slab_mask(structure: Mapping[str, Any], params: Mapping[str, Any]) -> tuple[np.ndarray, str]:
    """Boolean keep-mask of a ``slice`` step over ``structure`` plus a short description of the slab."""
    _validate_slice_params(params)
    mode = str(params["mode"]).strip().lower()
    pos = _positions(structure)
    n = len(pos)
    origin = _origin(structure)
    thickness = params.get("thickness")
    if mode == "cart":
        axis = "xyz".index(str(params["axis"]).strip().lower())
        coord = pos[:, axis]
        if params.get("center") is not None:
            center = float(params["center"])
        else:
            center = 0.5 * (float(coord.min()) + float(coord.max())) if n else 0.0
        half = 0.5 * float(thickness)
        dist = coord - center
        desc = f"{'xyz'[axis]} = {center:.3f} ± {half:.3f} Å"
    elif mode == "hkl":
        cell = _cell_matrix(structure)
        if cell is None:
            raise ValueError("A Miller-index (hkl) slice needs a periodic cell")
        hkl = [int(round(float(v))) for v in params["hkl"]]
        normal, d = reciprocal_plane(cell, hkl)
        offset = float(params["offset_d"]) * d if params.get("offset_d") is not None else float(params.get("offset") or 0.0)
        half = 0.5 * (float(thickness) if thickness is not None else d)
        dist = (pos - origin) @ normal - offset
        desc = f"({hkl[0]} {hkl[1]} {hkl[2]}) d = {d:.3f} Å, offset {offset:.3f} ± {half:.3f} Å"
    else:
        normal = _vector3(params["normal"], "Slice normal")
        normal = normal / float(np.linalg.norm(normal))
        point = _vector3(params["origin"], "Slice origin") if params.get("origin") is not None else origin
        half = 0.5 * float(thickness)
        dist = (pos - point) @ normal
        desc = f"normal plane ± {half:.3f} Å"
    keep = np.abs(dist) <= half + 1e-9
    if bool(params.get("invert", False)):
        keep = ~keep
        desc = f"outside {desc}"
    return keep, desc


# ---- Evaluation ----


@dataclass
class PipelineResult:
    """Output of one pipeline stage.

    ``structure`` is a new dict (``None`` input stays ``None``); ``kept_indices`` maps each output
    atom to its input index when an ``l2b`` slice dropped atoms (``None`` when no atom was dropped);
    ``step_diagnostics`` holds a status or error string per evaluated step id.
    """

    structure: dict[str, Any] | None
    named_selections: dict[str, list[int]] = field(default_factory=dict)
    computed_columns: list[str] = field(default_factory=list)
    kept_indices: list[int] | None = None
    step_diagnostics: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def _named_selections(structure: Mapping[str, Any], n: int) -> dict[str, list[int]]:
    raw = structure.get("named_selections")
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, list[int]] = {}
    for k, v in raw.items():
        if isinstance(v, (list, tuple, np.ndarray)):
            out[str(k)] = sorted({int(i) for i in v if 0 <= int(i) < n})
    return out


def _record_error(result: PipelineResult, step: PipelineStep, exc: Exception, strict: bool) -> None:
    msg = str(exc) or type(exc).__name__
    if strict:
        raise ValueError(f"Pipeline step {step.id} ({step.kind}): {msg}") from exc
    result.step_diagnostics[step.id] = f"error: {msg}"
    result.errors[step.id] = msg


def evaluate_l2a(
    structure: Mapping[str, Any] | None,
    steps: Iterable[PipelineStep],
    *,
    bond_rules: BondRules | None = None,
    strict: bool = False,
    disabled_layers: Iterable[str] | None = None,
) -> PipelineResult:
    """Run enabled ``compute``/``select`` steps on the unit-cell ``structure``.

    A failing step is skipped and its error recorded in ``step_diagnostics`` / ``errors``
    (``strict=True`` raises ``ValueError`` instead). Later steps see earlier columns and selections.
    """
    step_list = list(steps)
    off_layers = set(disabled_layers or ())
    if not isinstance(structure, Mapping):
        return PipelineResult(structure=None)
    out = dict(structure)
    n = len(out.get("symbols", []) or [])
    result = PipelineResult(structure=out)
    selections = _named_selections(out, n)
    scalars_raw = out.get("scalars")
    scalars: dict[str, Any] = dict(scalars_raw) if isinstance(scalars_raw, Mapping) else {}
    cn_cache: dict[str, Any] | None = None

    def cn_data() -> dict[str, Any]:
        # compute/select steps never move atoms, so one CN evaluation serves the whole stage
        nonlocal cn_cache
        if cn_cache is None:
            cn_cache = compute_coordination_numbers(out, bond_rules=bond_rules)
        return cn_cache

    for step in step_list:
        if step.stage != "l2a":
            continue
        if not step.enabled or step.layer in off_layers:
            result.step_diagnostics[step.id] = "disabled"
            continue
        name = str(step.params["name"])
        try:
            if step.kind == "compute":
                view = {**out, "scalars": scalars}
                vals = evaluate_expression(view, step.params["expr"], cn_provider=lambda: cn_data()["cn"])
                finite = np.isfinite(vals)
                scalars = {**scalars, name: [float(v) if ok else None for v, ok in zip(vals.tolist(), finite.tolist())]}
                if name not in result.computed_columns:
                    result.computed_columns.append(name)
                n_fin = int(np.count_nonzero(finite))
                rng = f", range [{float(vals[finite].min()):.4g}, {float(vals[finite].max()):.4g}]" if n_fin else ""
                result.step_diagnostics[step.id] = f"{name}: {n_fin}/{n} finite{rng}"
            else:
                view = {**out, "scalars": scalars} if scalars else {k: v for k, v in out.items() if k != "scalars"}
                idx = query_atoms(
                    view,
                    str(step.params["expr"]),
                    cn_data=cn_data() if _query_reads_cn(str(step.params["expr"])) else None,
                    bond_rules=bond_rules,
                    named_selections=selections,
                )
                selections = {**selections, name: [int(i) for i in idx]}
                result.step_diagnostics[step.id] = f"@{name}: {len(idx)} atom{'s' if len(idx) != 1 else ''}"
        except (ValueError, TypeError) as exc:
            _record_error(result, step, exc, strict)

    if scalars:
        out["scalars"] = scalars
    else:
        out.pop("scalars", None)
    if selections:
        out["named_selections"] = {k: list(v) for k, v in selections.items()}
    else:
        out.pop("named_selections", None)
    result.named_selections = {k: list(v) for k, v in selections.items()}
    return result


_CN_TOKEN_RE = re.compile(r"\b(cn|defect|defects|undercoordinated)\b", re.IGNORECASE)


def _query_reads_cn(expr: str) -> bool:
    return bool(_CN_TOKEN_RE.search(expr))


def evaluate_l2b(
    structure: Mapping[str, Any] | None,
    steps: Iterable[PipelineStep],
    *,
    strict: bool = False,
    disabled_layers: Iterable[str] | None = None,
) -> PipelineResult:
    """Run enabled ``slice`` steps on the displayed ``structure`` (atoms outside each slab are dropped)."""
    step_list = list(steps)
    off_layers = set(disabled_layers or ())
    if not isinstance(structure, Mapping):
        return PipelineResult(structure=None)
    out = dict(structure)
    n_in = len(out.get("symbols", []) or [])
    result = PipelineResult(structure=out)
    kept = np.arange(n_in, dtype=np.int64)
    for step in step_list:
        if step.stage != "l2b":
            continue
        if not step.enabled or step.layer in off_layers:
            result.step_diagnostics[step.id] = "disabled"
            continue
        try:
            mask, desc = slab_mask(out, step.params)
            n_before = len(mask)
            n_keep = int(np.count_nonzero(mask))
            if n_keep != n_before:
                out = slice_neutral_dict(out, mask)
                kept = kept[mask]
            result.step_diagnostics[step.id] = f"kept {n_keep} of {n_before} atoms ({desc})"
        except (ValueError, TypeError) as exc:
            _record_error(result, step, exc, strict)
    result.structure = out
    if len(kept) != n_in:
        result.kept_indices = [int(i) for i in kept]
    result.named_selections = _named_selections(out, len(out.get("symbols", []) or []))
    return result


def evaluate_pipeline_frames(
    frames: Sequence[Mapping[str, Any]],
    steps: Iterable[PipelineStep],
    *,
    replicate: tuple[float, float, float] = (1, 1, 1),
    boundary: Any = None,
    wrap: bool = True,
    unwrap: bool = False,
    bond_rules: BondRules | None = None,
    disabled_layers: Iterable[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """L2a on each unit-cell frame, then Boundary/Wrap/Unwrap expansion, then L2b on each displayed frame.

    ``frames`` must be unexpanded and unwrapped (as read with identity boundary and ``wrap=False``).
    Returns the displayed frames and the diagnostics of the first frame.
    """
    step_list = list(steps)
    off_layers = set(disabled_layers or ())
    run_l2a = bool(active_steps(step_list, "l2a", disabled_layers=off_layers))
    run_l2b = bool(active_steps(step_list, "l2b", disabled_layers=off_layers))
    diagnostics: dict[str, str] = {s.id: "disabled" for s in step_list if (not s.enabled or s.layer in off_layers)}
    displayed: list[dict[str, Any]] = []
    for k, frame in enumerate(frames):
        unit = dict(frame)
        if run_l2a:
            res_a = evaluate_l2a(unit, step_list, bond_rules=bond_rules, disabled_layers=off_layers)
            unit = res_a.structure if res_a.structure is not None else unit
            if k == 0:
                diagnostics.update(res_a.step_diagnostics)
        displayed.append(
            transform_neutral_dict(
                unit,
                replicate=replicate,
                wrap=wrap,
                strict_nonperiodic_replicate=False,
                boundary=boundary,
                unwrap=unwrap,
            )
        )
    if unwrap and len(displayed) > 1:
        displayed = unwrap_trajectory_frames(displayed)
    if run_l2b:
        for k, frame in enumerate(displayed):
            res_b = evaluate_l2b(frame, step_list, disabled_layers=off_layers)
            if res_b.structure is not None:
                displayed[k] = res_b.structure
            if k == 0:
                diagnostics.update(res_b.step_diagnostics)
    return displayed, diagnostics

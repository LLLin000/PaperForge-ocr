"""JSON serialization (to_dict / from_dict) and JSON Schema export for 5-Layer IR."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from enum import Enum
from types import UnionType
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

from paperforge_ocr.ir import geometry as _geometry
from paperforge_ocr.ir import layers as _layers

T = TypeVar("T")

_IR_NS: dict[str, Any] = {
    **_geometry.__dict__,
    **_layers.__dict__,
}

_SCHEMA_CLASSES: tuple[type[Any], ...] = (
    # L1
    _layers.RawDocument,
    _layers.RawPage,
    _layers.RawBlock,
    # L2
    _layers.DocumentEvidence,
    _layers.PageEvidence,
    _layers.DocumentBlueprint,
    _layers.PdfNativeHints,
    _layers.PageVectorLayout,
    _layers.VectorRule,
    _layers.VectorRect,
    _layers.PdfLineEvidence,
    _layers.PdfCharSpan,
    # L3
    _layers.RoleScore,
    _layers.RoleCandidate,
    _layers.ClaimProposal,
    _layers.LayoutOrderCandidate,
    # L4
    _layers.ResolvedDocument,
    _layers.ResolvedBlock,
    _layers.ResolvedFigure,
    _layers.ResolvedTable,
    _layers.DecisionRecord,
    _layers.OwnershipLedgerSnapshot,
    # L5
    _layers.MarkdownExport,
    _layers.ReaderFigureProjection,
    _layers.HealthSummary,
    _layers.ConsistencyReport,
    # Geometry
    _geometry.BBox,
)


def to_dict(obj: Any) -> Any:
    """Recursively convert frozen IR dataclasses, enums, mappings, and tuples into JSON-safe types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        out: dict[str, Any] = {}
        for f in dataclasses.fields(obj):
            out[f.name] = to_dict(getattr(obj, f.name))
        return out
    if isinstance(obj, Mapping):
        return {str(k): to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        items = [to_dict(v) for v in obj]
        try:
            return sorted(items, key=lambda x: repr(x))
        except Exception:
            return items
    raise TypeError(f"Unsupported type for IR JSON serialization: {type(obj)!r}")


def _unwrap_optional(tp: Any) -> tuple[bool, Any]:
    origin = get_origin(tp)
    if origin in (Union, UnionType):
        args = [a for a in get_args(tp) if a is not type(None)]
        has_none = len(args) < len(get_args(tp))
        if len(args) == 1:
            return has_none, args[0]
        return has_none, tp
    return False, tp


def _coerce_key(key_type: Any, raw_key: Any) -> Any:
    if key_type is int:
        return int(raw_key)
    if key_type is float:
        return float(raw_key)
    if key_type is str or key_type is Any:
        return str(raw_key)
    if isinstance(key_type, type) and issubclass(key_type, Enum):
        return key_type(raw_key)
    return raw_key


def _deserialize_value(tp: Any, value: Any) -> Any:
    allow_none, inner = _unwrap_optional(tp)
    if value is None:
        if allow_none or inner is Any:
            return None
        return None

    if inner is Any or inner is object:
        return value
    if inner is str:
        return str(value)
    if inner is int:
        return int(value)
    if inner is float:
        return float(value)
    if inner is bool:
        return bool(value)

    if isinstance(inner, type) and issubclass(inner, Enum):
        return inner(value)

    if isinstance(inner, type) and dataclasses.is_dataclass(inner):
        if isinstance(value, inner):
            return value
        if not isinstance(value, Mapping):
            raise TypeError(f"Expected mapping for {inner.__name__}, got {type(value)!r}")
        return from_dict(inner, value)

    origin = get_origin(inner)
    args = get_args(inner)

    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"Expected sequence for tuple type, got {type(value)!r}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_deserialize_value(args[0], item) for item in value)
        if args:
            return tuple(
                _deserialize_value(args[min(i, len(args) - 1)], item)
                for i, item in enumerate(value)
            )
        return tuple(value)

    if origin is frozenset:
        if not isinstance(value, (list, tuple, set, frozenset)):
            raise TypeError(f"Expected iterable for frozenset, got {type(value)!r}")
        elem_type = args[0] if args else Any
        return frozenset(_deserialize_value(elem_type, item) for item in value)

    if origin in (Mapping, dict):
        if not isinstance(value, Mapping):
            raise TypeError(f"Expected mapping for {inner!r}, got {type(value)!r}")
        key_type = args[0] if len(args) >= 1 else Any
        val_type = args[1] if len(args) >= 2 else Any
        return {
            _coerce_key(key_type, k): _deserialize_value(val_type, v)
            for k, v in value.items()
        }

    return value


def from_dict(cls: type[T], data: Mapping[str, Any]) -> T:
    """Reconstruct a frozen IR dataclass instance from a JSON-decoded mapping."""
    if not (isinstance(cls, type) and dataclasses.is_dataclass(cls)):
        raise TypeError(f"from_dict target must be a dataclass type, got {cls!r}")
    hints = get_type_hints(cls, globalns=_IR_NS, localns=_IR_NS)
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name in data:
            tp = hints.get(f.name, Any)
            kwargs[f.name] = _deserialize_value(tp, data[f.name])
    return cls(**kwargs)  # type: ignore[return-value]


def _type_to_json_schema(tp: Any, defs: dict[str, Any]) -> dict[str, Any]:
    allow_none, inner = _unwrap_optional(tp)

    def _maybe_nullable(schema: dict[str, Any]) -> dict[str, Any]:
        if not allow_none:
            return schema
        return {"anyOf": [schema, {"type": "null"}]}

    if inner is Any or inner is object:
        return {}
    if inner is str:
        return _maybe_nullable({"type": "string"})
    if inner is int:
        return _maybe_nullable({"type": "integer"})
    if inner is float:
        return _maybe_nullable({"type": "number"})
    if inner is bool:
        return _maybe_nullable({"type": "boolean"})

    if isinstance(inner, type) and issubclass(inner, Enum):
        return _maybe_nullable({"type": "string", "enum": [e.value for e in inner]})

    if isinstance(inner, type) and dataclasses.is_dataclass(inner):
        _ensure_dataclass_schema(inner, defs)
        return _maybe_nullable({"$ref": f"#/$defs/{inner.__name__}"})

    origin = get_origin(inner)
    args = get_args(inner)

    if origin in (tuple, list):
        if len(args) == 2 and args[1] is Ellipsis:
            return _maybe_nullable(
                {"type": "array", "items": _type_to_json_schema(args[0], defs)}
            )
        if args:
            return _maybe_nullable(
                {
                    "type": "array",
                    "prefixItems": [_type_to_json_schema(a, defs) for a in args],
                    "minItems": len(args),
                    "maxItems": len(args),
                }
            )
        return _maybe_nullable({"type": "array"})

    if origin is frozenset:
        item_schema = _type_to_json_schema(args[0], defs) if args else {}
        return _maybe_nullable({"type": "array", "items": item_schema, "uniqueItems": True})

    if origin in (Mapping, dict):
        val_schema = _type_to_json_schema(args[1], defs) if len(args) >= 2 else {}
        return _maybe_nullable({"type": "object", "additionalProperties": val_schema})

    return {}


def _ensure_dataclass_schema(cls: type[Any], defs: dict[str, Any]) -> None:
    name = cls.__name__
    if name in defs:
        return
    # Placeholder first to handle any cycles safely
    defs[name] = {}
    hints = get_type_hints(cls, globalns=_IR_NS, localns=_IR_NS)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for f in dataclasses.fields(cls):
        tp = hints.get(f.name, Any)
        properties[f.name] = _type_to_json_schema(tp, defs)
        has_default = (
            f.default is not dataclasses.MISSING
            or f.default_factory is not dataclasses.MISSING
        )
        if not has_default:
            required.append(f.name)
    schema: dict[str, Any] = {
        "type": "object",
        "title": name,
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    defs[name] = schema


def export_ir_schemas() -> dict[str, dict[str, Any]]:
    """Export Draft 2020-12 JSON Schemas for L1-L4 (and L5) IR contract models."""
    defs: dict[str, Any] = {}
    for cls in _SCHEMA_CLASSES:
        _ensure_dataclass_schema(cls, defs)

    contracts: dict[str, dict[str, Any]] = {}
    for cls in _SCHEMA_CLASSES:
        name = cls.__name__
        contracts[name] = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": f"https://paperforge-ocr.local/schemas/{name}.json",
            "$ref": f"#/$defs/{name}",
            "$defs": defs,
        }
    return contracts

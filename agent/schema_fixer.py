"""
schema_fixer.py  —  Convert MCP tool schemas → Gemini-compatible FunctionDeclarations.

The google-genai SDK is strict about schema structure. This module:
  1. Accepts raw MCP tool objects (each has .name, .description, .inputSchema).
  2. Deep-cleans the JSON schema (resolves $ref/$defs, flattens anyOf, strips
     unsupported keywords, normalises type names to uppercase).
  3. Returns a list of google.genai.types.FunctionDeclaration objects ready
     to be wrapped in a types.Tool([...]) call.
"""

import copy
import json
import logging

from google.genai import types as genai_types

logger = logging.getLogger(__name__)

# ── Fields that Gemini's schema validation rejects ────────────────────────────
FIELDS_TO_STRIP: set[str] = {
    "additionalProperties",
    "default",
    "title",
    "$defs",
    "$ref",
    "definitions",
    "examples",
    "format",
    "pattern",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "uniqueItems",
    "oneOf",
    "allOf",
    "not",
    "if",
    "then",
    "else",
    "dependentRequired",
    "dependentSchemas",
    "prefixItems",
    "unevaluatedProperties",
    "unevaluatedItems",
    "contentEncoding",
    "contentMediaType",
    "deprecated",
}

# JSON Schema → Gemini type (uppercase required by the proto spec)
_TYPE_MAP: dict[str, str] = {
    "object":  "OBJECT",
    "array":   "ARRAY",
    "string":  "STRING",
    "number":  "NUMBER",
    "integer": "INTEGER",
    "boolean": "BOOLEAN",
}


# ── Public entry point ────────────────────────────────────────────────────────

def build_function_declarations(mcp_tools: list) -> list[genai_types.FunctionDeclaration]:
    """
    Convert a list of MCP tool objects to Gemini FunctionDeclaration objects.

    Args:
        mcp_tools: list of mcp.types.Tool objects (from session.list_tools().tools)

    Returns:
        list of genai_types.FunctionDeclaration, ready for genai_types.Tool([...])
    """
    declarations: list[genai_types.FunctionDeclaration] = []
    debug_output: list[dict] = []

    for tool in mcp_tools:
        schema = copy.deepcopy(tool.inputSchema) if tool.inputSchema else {
            "type": "OBJECT",
            "properties": {},
        }
        _clean_schema_dict(schema)

        debug_output.append({
            "name": tool.name,
            "description": (tool.description or "")[:200],
            "parameters": schema,
        })

        declarations.append(
            genai_types.FunctionDeclaration(
                name=tool.name,
                description=tool.description or "",
                parameters=schema,
            )
        )

    # Write cleaned schemas for debugging (helps spot remaining incompatibilities)
    try:
        with open("debug_tools.json", "w") as fh:
            json.dump(debug_output, fh, indent=2, default=str)
        logger.info(f"Schema: Wrote {len(debug_output)} cleaned tool schemas → debug_tools.json")
    except Exception as exc:
        logger.warning(f"Schema: Could not write debug_tools.json: {exc}")

    return declarations


# ── Internal helpers ──────────────────────────────────────────────────────────

def _clean_schema_dict(d: dict, _defs: dict | None = None) -> None:
    """
    Recursively clean a JSON schema dict in-place for Gemini compatibility.

    Handles:
    - Hoisting $defs / definitions for $ref resolution
    - Normalising type to a single uppercase string
    - Flattening anyOf by merging the first non-null variant
    - Stripping all unsupported keywords
    - Defaulting missing types where the shape implies one
    - Fixing bare arrays (items required) and bare properties (type required)
    - Normalising enum values to match the declared type
    """
    if not isinstance(d, dict):
        return

    # Collect any local $defs so nested calls can resolve $ref within this schema
    local_defs: dict = {}
    for key in ("$defs", "definitions"):
        if key in d:
            local_defs.update(d.pop(key))
    effective_defs = {**(_defs or {}), **local_defs}

    # ── Normalise type ─────────────────────────────────────────────────────────
    if "type" in d:
        raw = d["type"]
        if isinstance(raw, list):
            # e.g. ["string", "null"] → "STRING"
            non_null = [t for t in raw if t != "null"]
            raw = non_null[0] if non_null else "string"
        raw_lower = raw.lower() if isinstance(raw, str) else "string"
        d["type"] = _TYPE_MAP.get(raw_lower, "STRING")

    # ── Resolve $ref ───────────────────────────────────────────────────────────
    if "$ref" in d:
        ref_name = d.pop("$ref").rsplit("/", 1)[-1]
        if ref_name in effective_defs:
            resolved = copy.deepcopy(effective_defs[ref_name])
            _clean_schema_dict(resolved, effective_defs)
            # Merge resolved fields in (don't overwrite already-set keys)
            for k, v in resolved.items():
                d.setdefault(k, v)

    # ── Flatten anyOf → merge first non-null variant ───────────────────────────
    if "anyOf" in d:
        any_of = d.pop("anyOf")
        resolved_variants: list[dict] = []
        for item in any_of:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "null":
                continue
            if "$ref" in item:
                ref_name = item["$ref"].rsplit("/", 1)[-1]
                if ref_name in effective_defs:
                    r = copy.deepcopy(effective_defs[ref_name])
                    _clean_schema_dict(r, effective_defs)
                    resolved_variants.append(r)
            else:
                _clean_schema_dict(item, effective_defs)
                resolved_variants.append(item)
        if resolved_variants:
            for k, v in resolved_variants[0].items():
                d.setdefault(k, v)

    # ── Strip unsupported keywords ─────────────────────────────────────────────
    for field in FIELDS_TO_STRIP:
        d.pop(field, None)

    # ── Infer missing type from shape ──────────────────────────────────────────
    if "properties" in d:
        d["type"] = "OBJECT"
    elif "items" in d and "type" not in d:
        d["type"] = "ARRAY"
    elif "type" not in d:
        d["type"] = "STRING"

    # ── Recurse into properties ────────────────────────────────────────────────
    if "properties" in d and isinstance(d["properties"], dict):
        for prop_name, prop_def in list(d["properties"].items()):
            if not isinstance(prop_def, dict):
                d["properties"][prop_name] = {"type": "STRING"}
                continue
            # Resolve top-level $ref in a property definition
            if "$ref" in prop_def:
                ref_name = prop_def.pop("$ref").rsplit("/", 1)[-1]
                if ref_name in effective_defs:
                    prop_def = copy.deepcopy(effective_defs[ref_name])
                    d["properties"][prop_name] = prop_def
            _clean_schema_dict(prop_def, effective_defs)
            # Default type
            if "type" not in prop_def:
                prop_def["type"] = "STRING"
            # Arrays must have items
            if prop_def.get("type") == "ARRAY":
                if not prop_def.get("items"):
                    prop_def["items"] = {"type": "STRING"}
                elif isinstance(prop_def["items"], dict):
                    _clean_schema_dict(prop_def["items"], effective_defs)

    # ── Recurse into items ─────────────────────────────────────────────────────
    if "items" in d:
        if not d["items"]:
            d["items"] = {"type": "STRING"}
        elif isinstance(d["items"], dict):
            _clean_schema_dict(d["items"], effective_defs)

    # ── Normalise enum values ──────────────────────────────────────────────────
    if "enum" in d:
        e_type = d.get("type", "STRING")
        if e_type in ("STRING", "string"):
            d["enum"] = [str(v) for v in d["enum"]]
        elif e_type in ("NUMBER", "INTEGER", "number", "integer"):
            try:
                d["enum"] = [float(v) for v in d["enum"]]
            except (TypeError, ValueError):
                d.pop("enum")  # Remove if types don't match
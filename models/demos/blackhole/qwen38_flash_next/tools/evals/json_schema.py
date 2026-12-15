"""Item 5: strict JSON-schema output, prompt-only.

  python -I json_schema.py --url URL --out-dir DIR

The server has no constrained decoding: it refuses any response_format other than {"type": "text"} with a 400
(``qwen38_chat_server.py``, "this server has no constrained decoding").  The script first sends one request with a
json_schema response_format and records that refusal, then asks for each of 16 Draft 2020-12 schemas in the prompt
(the schema in the system message, a task in the user message), thinking off, temperature 0, 1,024 tokens.

Each reply is graded strictly: the whole reply must parse as JSON (no code fence, no prose) and validate against the
schema with jsonschema's Draft202012Validator and its format checker.  A lenient parse (the first fenced block or the
outermost braces) is recorded too, so a fence-only failure is visible.
"""

import argparse
import json
import os
import re
import sys

from jsonschema import Draft202012Validator, FormatChecker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out-dir", required=True)
args = ap.parse_args()

D = "https://json-schema.org/draft/2020-12/schema"
CASES = [
    (
        "person",
        "Describe a fictional software engineer named Ada who lives in Lisbon.",
        {
            "$schema": D,
            "type": "object",
            "additionalProperties": False,
            "required": ["name", "age", "city", "skills"],
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "age": {"type": "integer", "minimum": 18, "maximum": 99},
                "city": {"type": "string"},
                "skills": {"type": "array", "items": {"type": "string"}, "minItems": 2, "uniqueItems": True},
            },
        },
    ),
    (
        "enum_status",
        "Report the status of a deployment that finished with two warnings.",
        {
            "$schema": D,
            "type": "object",
            "additionalProperties": False,
            "required": ["status", "warnings"],
            "properties": {
                "status": {"enum": ["succeeded", "failed", "partial"]},
                "warnings": {"type": "integer", "minimum": 0},
            },
        },
    ),
    (
        "date_format",
        "Give the date and time of the first Moon landing (UTC) and the mission name.",
        {
            "$schema": D,
            "type": "object",
            "additionalProperties": False,
            "required": ["mission", "date", "datetime"],
            "properties": {
                "mission": {"type": "string"},
                "date": {"type": "string", "format": "date"},
                "datetime": {"type": "string", "format": "date-time"},
            },
        },
    ),
    (
        "email_pattern",
        "Create a contact card for a support desk at example.com with a US phone number.",
        {
            "$schema": D,
            "type": "object",
            "additionalProperties": False,
            "required": ["email", "phone"],
            "properties": {
                "email": {"type": "string", "format": "email"},
                "phone": {"type": "string", "pattern": "^\\+1-[0-9]{3}-[0-9]{3}-[0-9]{4}$"},
            },
        },
    ),
    (
        "nested_order",
        "Write an order for two items: 3 notebooks at 2.50 each and 1 pen at 1.20.",
        {
            "$schema": D,
            "type": "object",
            "additionalProperties": False,
            "required": ["order_id", "lines", "total"],
            "properties": {
                "order_id": {"type": "string", "pattern": "^ORD-[0-9]{6}$"},
                "lines": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["sku", "qty", "unit_price"],
                        "properties": {
                            "sku": {"type": "string"},
                            "qty": {"type": "integer", "minimum": 1},
                            "unit_price": {"type": "number", "exclusiveMinimum": 0},
                        },
                    },
                },
                "total": {"type": "number"},
            },
        },
    ),
    (
        "oneof_shape",
        "Describe a circle of radius 2.",
        {
            "$schema": D,
            "oneOf": [
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["kind", "radius"],
                    "properties": {"kind": {"const": "circle"}, "radius": {"type": "number", "exclusiveMinimum": 0}},
                },
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["kind", "width", "height"],
                    "properties": {
                        "kind": {"const": "rect"},
                        "width": {"type": "number"},
                        "height": {"type": "number"},
                    },
                },
            ],
        },
    ),
    (
        "defs_ref",
        "Model a family tree root named Maria with two children, Jon and Lea, who have no children.",
        {
            "$schema": D,
            "$ref": "#/$defs/node",
            "$defs": {
                "node": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name", "children"],
                    "properties": {
                        "name": {"type": "string"},
                        "children": {"type": "array", "items": {"$ref": "#/$defs/node"}},
                    },
                }
            },
        },
    ),
    (
        "prefix_items",
        "Give a point on a map as [latitude, longitude, label] for the Eiffel Tower.",
        {
            "$schema": D,
            "type": "array",
            "prefixItems": [
                {"type": "number", "minimum": -90, "maximum": 90},
                {"type": "number", "minimum": -180, "maximum": 180},
                {"type": "string"},
            ],
            "items": False,
            "minItems": 3,
        },
    ),
    (
        "dependent_required",
        "A user pays by card. Record the payment method and its required details.",
        {
            "$schema": D,
            "type": "object",
            "required": ["method"],
            "additionalProperties": False,
            "properties": {
                "method": {"enum": ["card", "cash"]},
                "card_last4": {"type": "string", "pattern": "^[0-9]{4}$"},
                "card_brand": {"type": "string"},
            },
            "dependentRequired": {"card_last4": ["card_brand"]},
            "if": {"properties": {"method": {"const": "card"}}},
            "then": {"required": ["card_last4"]},
        },
    ),
    (
        "array_of_ints",
        "List the first eight prime numbers.",
        {
            "$schema": D,
            "type": "object",
            "additionalProperties": False,
            "required": ["primes"],
            "properties": {
                "primes": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 8,
                    "maxItems": 8,
                    "uniqueItems": True,
                }
            },
        },
    ),
    (
        "boolean_null",
        "Say whether Pluto is classified as a planet by the IAU today; leave 'notes' empty (null).",
        {
            "$schema": D,
            "type": "object",
            "additionalProperties": False,
            "required": ["is_planet", "notes"],
            "properties": {"is_planet": {"type": "boolean"}, "notes": {"type": "null"}},
        },
    ),
    (
        "multiple_of",
        "Pick a price in cents for a coffee that is a multiple of 25, and a quantity of 3.",
        {
            "$schema": D,
            "type": "object",
            "additionalProperties": False,
            "required": ["price_cents", "quantity"],
            "properties": {
                "price_cents": {"type": "integer", "multipleOf": 25, "minimum": 100},
                "quantity": {"const": 3},
            },
        },
    ),
    (
        "string_lengths",
        "Write a product title (10 to 40 characters) and a 3-letter ISO currency code for a lamp.",
        {
            "$schema": D,
            "type": "object",
            "additionalProperties": False,
            "required": ["title", "currency"],
            "properties": {
                "title": {"type": "string", "minLength": 10, "maxLength": 40},
                "currency": {"type": "string", "pattern": "^[A-Z]{3}$"},
            },
        },
    ),
    (
        "pattern_properties",
        'Map three HTTP status codes (as strings like "404") to their reason phrases.',
        {
            "$schema": D,
            "type": "object",
            "minProperties": 3,
            "maxProperties": 3,
            "patternProperties": {"^[1-5][0-9]{2}$": {"type": "string"}},
            "additionalProperties": False,
        },
    ),
    (
        "uuid_uri",
        "Create a webhook registration with an id (UUID) and an https callback URL at example.org.",
        {
            "$schema": D,
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "callback"],
            "properties": {
                "id": {"type": "string", "format": "uuid"},
                "callback": {"type": "string", "format": "uri", "pattern": "^https://"},
            },
        },
    ),
    (
        "all_of_contains",
        'List four fruits, at least one of which must be exactly "banana".',
        {
            "$schema": D,
            "type": "object",
            "additionalProperties": False,
            "required": ["fruits"],
            "properties": {
                "fruits": {
                    "type": "array",
                    "minItems": 4,
                    "maxItems": 4,
                    "items": {"type": "string"},
                    "allOf": [{"contains": {"const": "banana"}}],
                }
            },
        },
    ),
]
SYSTEM = (
    "Reply with a single JSON value that validates against this JSON Schema (Draft 2020-12). Output only the "
    "JSON: no code fence, no explanation.\n\nSchema:\n{schema}"
)


def lenient(text):
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if 0 <= start < end:
            try:
                return json.loads(text[start : end + 1])
            except ValueError:
                pass
    raise ValueError("no JSON value found")


out = os.path.join(args.out_dir, "raw", "json_schema.jsonl")
common.wait_idle(args.url)
common.marker(args.out_dir, "json_schema", "start")
probe = {
    "messages": [{"role": "user", "content": "Say hi as JSON."}],
    "max_tokens": 16,
    "temperature": 0,
    "enable_thinking": False,
    "snapshot_cache": False,
    "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}},
}
status, document, wall, started = common.post(args.url, probe)
common.append(
    out, {"case": "response_format_probe", "status": status, "error": document.get("error"), "t_start": started}
)
print(f"response_format json_schema probe: status {status}", flush=True)
# Formats are only asserted when jsonschema has a checker for them (some need optional packages): record which.
common.append(out, {"case": "format_checker", "formats_checked": sorted(FormatChecker().checkers)})
for name, task, schema in CASES:
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    body = {
        "messages": [
            {"role": "system", "content": SYSTEM.format(schema=json.dumps(schema, indent=1))},
            {"role": "user", "content": task},
        ],
        "max_tokens": 1024,
        "temperature": 0,
        "enable_thinking": False,
        "snapshot_cache": False,
    }
    common.wait_idle(args.url)
    status, document, wall, started = common.post(args.url, body)
    reply = common.message(document).get("content") or ""
    strict = {"parsed": False, "valid": False, "errors": []}
    try:
        value = json.loads(reply.strip())
        strict["parsed"] = True
        strict["errors"] = [e.message for e in validator.iter_errors(value)][:5]
        strict["valid"] = not strict["errors"]
    except ValueError as error:
        strict["errors"] = [f"parse: {error}"]
    loose = {"parsed": False, "valid": False}
    try:
        value = lenient(reply)
        loose = {"parsed": True, "valid": validator.is_valid(value)}
    except ValueError:
        pass
    record = {
        "case": name,
        "status": status,
        "reply": reply[:2000],
        "strict": strict,
        "lenient": loose,
        "wall": round(wall, 3),
        "t_start": started,
        **common.summary_fields(document),
    }
    common.append(out, record)
    print(
        f"json_schema {name}: status {status}, strict valid {strict['valid']} (parsed {strict['parsed']}), "
        f"lenient valid {loose['valid']} {strict['errors'][:1]}",
        flush=True,
    )
common.marker(args.out_dir, "json_schema", "end")

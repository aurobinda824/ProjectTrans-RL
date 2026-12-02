"""Python reference runner for differential tests (Stage 8).

This file is copied into the sandbox and run there with ``python3 -I -B``;
it imports the *original* Python project, which is untrusted, so it must
never run on the host. Standard library only. It interprets the JSON case
language of :mod:`projecttrans_rl.evaluator.differential` (no ``eval``) and
writes one JSON line (protocol ``pt-diff-1``) to the response file.

Usage: ``runner.py <cases.json> <request.json> <python_root> <response.jsonl>``
"""

import contextlib
import importlib
import io
import json
import math
import operator
import sys

BINOPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
          "//": operator.floordiv, "%": operator.mod, "==": operator.eq, "!=": operator.ne,
          "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


class SpecError(Exception):
    pass


def tag(value, depth=0):
    if depth > 50:
        return {"t": "object", "type": "deep"}
    if value is None:
        return {"t": "none"}
    if isinstance(value, bool):
        return {"t": "bool", "v": value}
    if isinstance(value, int):
        return {"t": "int", "v": value}
    if isinstance(value, float):
        if math.isnan(value):
            return {"t": "float", "v": "nan"}
        if math.isinf(value):
            return {"t": "float", "v": "inf" if value > 0 else "-inf"}
        return {"t": "float", "v": value}
    if isinstance(value, str):
        return {"t": "str", "v": value}
    if isinstance(value, (list, tuple)):
        return {"t": "list", "v": [tag(v, depth + 1) for v in value]}
    return {"t": "object", "type": type(value).__name__}


def evaluate(expr, env):
    if isinstance(expr, bool) or expr is None or isinstance(expr, (int, float, str)):
        return expr
    if not isinstance(expr, dict) or len(expr) == 0:
        raise SpecError(f"bad expression: {expr!r}")
    if "list" in expr:
        return [evaluate(e, env) for e in expr["list"]]
    if "var" in expr:
        if expr["var"] not in env:
            raise SpecError(f"unknown variable {expr['var']!r}")
        return env[expr["var"]]
    if "ref" in expr:
        mod = importlib.import_module(expr["ref"]["module"])
        return getattr(mod, expr["ref"]["name"])
    if "call" in expr:
        mod = importlib.import_module(expr["call"]["module"])
        fn = getattr(mod, expr["call"]["name"])
        return fn(*[evaluate(a, env) for a in expr.get("args", [])])
    if "method" in expr:
        obj = evaluate(expr["on"], env)
        return getattr(obj, expr["method"])(*[evaluate(a, env) for a in expr.get("args", [])])
    if "attr" in expr:
        return getattr(evaluate(expr["on"], env), expr["attr"])
    if "binop" in expr:
        if expr["binop"] not in BINOPS:
            raise SpecError(f"unsupported operator {expr['binop']!r}")
        return BINOPS[expr["binop"]](evaluate(expr["left"], env), evaluate(expr["right"], env))
    if "len" in expr:
        return len(evaluate(expr["len"], env))
    if "list_of" in expr:
        return list(evaluate(expr["list_of"], env))
    if "index" in expr:
        return evaluate(expr["index"], env)[evaluate(expr["at"], env)]
    raise SpecError(f"unknown expression form: {sorted(expr)}")


def run_case(case, root):
    sys.path.insert(0, root)
    env = {}
    out: dict = {"stage": "setup"}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            for step in case.get("setup", []):
                env[step["let"]] = evaluate(step["value"], env)
            out["stage"] = "expr"
            out["result"] = {"kind": "value", "value": tag(evaluate(case["expr"], env))}
            out["observe"] = [tag(evaluate(e, env)) for e in case.get("observe", [])]
    except SpecError as exc:
        out["spec_error"] = str(exc)
    except Exception as exc:  # the reference behaviour may be an exception
        out["result"] = {"kind": "exception", "type": type(exc).__name__, "message": str(exc)[:500]}
    out["stdout"] = buf.getvalue()[:65536]
    return out


def main(argv):
    cases_path, request_path, root, response_path = argv[1], argv[2], argv[3], argv[4]
    with open(request_path, encoding="utf-8") as fh:
        req = json.load(fh)
    with open(cases_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    out = {"protocol": req.get("protocol"), "case_id": req.get("case_id"), "nonce": req.get("nonce")}
    case = next((c for c in spec["cases"] if c["id"] == req.get("case_id")), None)
    if case is None:
        out["spec_error"] = "unknown case"
    else:
        out.update(run_case(case, root))
        out["python_version"] = sys.version.split()[0]
    with open(response_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

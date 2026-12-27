"""Answers equivalence checks with VeriEQL. ``counterexample.py`` starts it with the interpreter of
VeriEQL's environment and with the folder of VeriEQL's source code as the only argument.

It first solves a small example and writes ``{"state": "ready"}`` if that works. Then it answers each
request, one line of JSON on standard input, with one line: ``state`` is EQU, NEQ, UNK or ERR, and
``tables`` holds the rows of a counterexample.
"""
import contextlib
import io
import json
import os
import sys


#: two queries that differ; an installation that cannot tell them apart is broken
EXAMPLE = {"queries": ["SELECT A FROM T", "SELECT A FROM T WHERE A > 1"], "rows": 1, "constraints": [],
           "schema": {"T": {"A": "INT"}}}


def check(request):
    from constants import DIALECT
    from environment import Environment

    with Environment(generate_code=True, show_counterexample=False, timer=True, dialect=DIALECT.ALL) as env:
        for name, columns in request["schema"].items():
            env.create_database(attributes=columns, bound_size=request["rows"], name=name)
        if request["constraints"]:
            env.add_constraints(request["constraints"])
        env.save_checkpoints()
        equivalent = env.analyze(*request["queries"])
        if equivalent is False:
            return {"state": "NEQ", "tables": {k: list(v) for k, v in env.counterexample_dict.items()}}
        return {"state": "EQU" if equivalent is True else "UNK"}


def answer(request):
    # VeriEQL raises its own exceptions, and those of its solver and parser, for unsupported queries
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return check(request)
    except (Exception, SystemExit) as exc:
        return {"state": "ERR", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def reply(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def main():
    source = os.path.abspath(sys.argv[1])
    sys.path.insert(0, source)
    os.chdir(source)
    with contextlib.redirect_stdout(io.StringIO()):
        import constants  # noqa: F401
        import environment  # noqa: F401
    result = answer(EXAMPLE)
    reply({"state": "ready"} if result["state"] == "NEQ" else result)
    for line in sys.stdin:
        reply(answer(json.loads(line)))


if __name__ == "__main__":
    main()

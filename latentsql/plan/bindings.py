"""Bounded symbolic slots shared by the compiler and inference codebook."""

from sqlglot import exp
from sqlglot.errors import OptimizeError
from sqlglot.optimizer.scope import Scope, traverse_scope

from .operators import OPERATORS

SLOTS = 16


def slot(prefix, index):
    return prefix + (str(index) if index < SLOTS else "OTHER")


def vocabulary(scopes, relations):
    prefixes = []
    if scopes:
        prefixes.extend(("Q", "REF_Q"))
    if relations:
        prefixes.extend(("DEFINE_REL_", "REL_", "DEFINE_COL_", "COL_"))
    return OPERATORS + tuple(slot(p, i) for p in prefixes for i in range(SLOTS + 1))


def annotate(tree, scopes, relations):
    """Attach codes only to this parse tree. Scope zero is the outer query."""
    if scopes:
        for i, query in enumerate(tree.find_all(exp.Select, exp.SetOperation)):
            query.meta["qid"] = i
    if not relations and not scopes:
        return
    outputs = {}
    col_id = 0
    blocks = traverse_scope(tree)
    for block in blocks:
        if not (block.is_cte or block.is_derived_table):
            continue
        node = block.expression
        rid = len(outputs)
        names = block.outer_columns or node.named_selects
        cols = {}
        definitions = [slot("DEFINE_REL_", rid)]
        for name in names:
            if name and name != "*":
                cols[name.lower()] = col_id
                definitions.append(slot("DEFINE_COL_", col_id))
                col_id += 1
        outputs[id(node)] = rid, cols
        if relations:
            node.meta["definitions"] = definitions
    for block in blocks:
        sources = {}
        try:
            selected = block.selected_sources
        except OptimizeError:
            # Ambiguous duplicate aliases have no reliable source binding.
            continue
        for alias, (source, target) in selected.items():
            if not isinstance(target, Scope) or id(target.expression) not in outputs:
                continue
            rid, cols = outputs[id(target.expression)]
            sources[alias.lower()] = cols
            codes = []
            if scopes and "qid" in target.expression.meta:
                codes.append(slot("REF_Q", target.expression.meta["qid"]))
            if relations:
                codes.append(slot("REL_", rid))
            if isinstance(source, exp.Table):
                source.meta["links"] = codes
            else:
                block.expression.meta.setdefault("sources", []).extend(codes)
        if relations:
            for col in block.columns:
                candidates = [
                    cols[col.name.lower()]
                    for alias, cols in sources.items()
                    if (not col.table or col.table.lower() == alias) and col.name.lower() in cols
                ]
                if len(candidates) == 1:
                    col.meta["links"] = [slot("COL_", candidates[0])]

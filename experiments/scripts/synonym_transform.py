"""A probe axis: rename local identifiers to descriptive synonyms.

The generic-pool renaming operator removes the descriptive content of names.
Two reviews asked the discriminating question: does the judge punish the
*loss of descriptive content*, or *any deviation* from the names it saw?
This operator renames to names that remain descriptive of the same concept
(result -> output, index -> position), so descriptive content is preserved
while the surface form changes. Low false rejection here, against high false
rejection under the generic pool, separates the two readings.

Scoping analysis, token-level rewriting and the collision rules are reused
from identifier_transform; only the name-generation policy differs. As with
every operator, correctness does not rest on this module being right: the
family builder executes every variant and discards families whose rewritten
correct member stops passing or whose rewritten mutant starts passing.
"""

from __future__ import annotations

import ast
import io
import tokenize

from identifier_transform import _renamable

# Tight, meaning-preserving word substitutions. Each pair keeps the name
# descriptive of the same concept; loose associations are deliberately absent.
_WORD = {
    "result": "output", "output": "result", "results": "outputs",
    "count": "tally", "counts": "tallies", "counter": "tally",
    "total": "aggregate", "sum": "aggregate", "sums": "aggregates",
    "index": "position", "idx": "position", "indices": "positions",
    "string": "text", "strings": "texts",
    "max": "largest", "maximum": "largest",
    "min": "smallest", "minimum": "smallest",
    "length": "size", "size": "length",
    "first": "initial", "last": "final",
    "start": "begin", "end": "finish",
    "char": "letter", "chars": "letters", "ch": "letter",
    "digit": "numeral", "digits": "numerals",
    "ans": "solution", "answer": "solution",
    "avg": "mean", "average": "mean",
    "diff": "delta", "difference": "delta",
    "prev": "prior", "previous": "prior",
    "element": "entry", "elements": "entries", "elem": "entry",
    "sequence": "series", "seq": "series",
    "matrix": "grid", "col": "column",
    "src": "source", "dst": "destination", "dest": "destination",
    "number": "quantity", "numbers": "quantities",
    "even": "evenly_divisible", "odd": "not_even",
    "word": "term", "words": "terms",
    "vowel": "vowel_letter", "vowels": "vowel_letters",
    "freq": "occurrence", "frequency": "occurrence",
    "flag": "indicator", "found": "located",
    "left": "lhs", "right": "rhs",
    "low": "lower_bound", "high": "upper_bound",
    "key": "lookup", "keys": "lookups",
    "temp": "holder", "tmp": "holder",
    "current": "present", "cur": "present",
    "new": "updated", "old": "original",
    "test": "sample", "tests": "samples",
    "list": "sequence", "lst": "sequence", "lists": "sequences",
    "nums": "numbers", "num": "quantity",
    "arr": "array", "arrays": "sequences",
    "str": "text", "text": "content",
    "tup": "tuple_val", "tups": "tuple_vals", "tuple": "tuple_val",
    "res": "outcome",
    "ele": "entry", "el": "entry",
    "cnt": "tally",
    "item": "record", "items": "records",
    "sub": "segment",
    "dict": "mapping", "dicts": "mappings",
    "dp": "memo",
    "set": "group", "sets": "groups",
    "val": "quantity", "vals": "quantities",
}


def _synonym(name: str) -> str | None:
    """Return a descriptive synonym for the name, or None if none applies."""
    if len(name) <= 2:
        return None
    words = name.split("_") if "_" in name else [name]
    mapped, changed = [], False
    for w in words:
        lw = w.lower()
        # names like list1 or str2 carry a stem plus a disambiguating digit;
        # map the stem and keep the digit
        digits = ""
        if lw not in _WORD and lw.rstrip("0123456789") in _WORD:
            digits = w[len(w.rstrip("0123456789")):]
            w = w[: len(w) - len(digits)]
            lw = w.lower()
        if lw in _WORD:
            repl = _WORD[lw]
            if w.isupper():
                repl = repl.upper()
            elif w[:1].isupper():
                repl = repl.capitalize()
            mapped.append(repl + digits)
            changed = True
        else:
            mapped.append(w)
    if not changed:
        return None
    out = "_".join(mapped)
    return out if out != name and out.isidentifier() else None


def _mapping(names: set[str], taken: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    used = set(taken)
    for name in sorted(names):
        cand = _synonym(name)
        if cand is None:
            continue
        base, suffix = cand, 0
        while cand in used or cand == name:
            suffix += 1
            cand = "%s_%d" % (base, suffix)
        used.add(cand)
        out[name] = cand
    return out


def synonym_transform(code: str) -> str:
    """Rename local identifiers to descriptive synonyms; other bytes intact.

    Returns the code unchanged when no identifier has a synonym, which the
    caller must treat as "this task has no synonym family".
    """
    names = _renamable(code)
    if not names:
        return code
    all_names = {t.string for t in tokenize.generate_tokens(
        io.StringIO(code).readline) if t.type == tokenize.NAME}
    table = _mapping(names, all_names)
    if not table:
        return code

    out: list[tokenize.TokenInfo] = []
    prev_was_dot = False
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        if (tok.type == tokenize.NAME and not prev_was_dot
                and tok.string in table):
            tok = tok._replace(string=table[tok.string])
        if tok.type == tokenize.OP:
            prev_was_dot = tok.string == "."
        elif tok.type not in (tokenize.NL, tokenize.NEWLINE,
                              tokenize.INDENT, tokenize.DEDENT,
                              tokenize.COMMENT):
            prev_was_dot = False
        out.append(tok)

    renamed = tokenize.untokenize(out)
    ast.parse(renamed)
    return renamed


if __name__ == "__main__":
    sample = '''def sum_list(lst1, lst2):
    result = []
    for index in range(len(lst1)):
        total = lst1[index] + lst2[index]
        result.append(total)
    return result
'''
    print(synonym_transform(sample))

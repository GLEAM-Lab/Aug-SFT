"""Do the four tested surfaces cover naturally occurring presentation variation?

Universe: pairs of correct solutions to the same CodeCriticBench task, which
are behaviorally interchangeable by label, restricted to pairs whose syntax
trees match once identifiers, docstrings, and constant values are masked --
the same algorithm written twice. For each differing pair the script records
which surfaces differ: identifiers, comments, docstrings, layout (residual
whitespace when nothing else differs), or constant values, the one surface no
presentation operator edits. Coverage is the share of pairs fully explained
by the four tested surfaces. Supports the coverage sentence in Experimental
Setup.

Usage: coverage_stats.py [--root results]
"""

import argparse
import ast
import io
import itertools
import json
import os
import re
import sys
import tokenize

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

FENCE = re.compile(r'```(?:python)?\n(.*?)```', re.S)


def extract(code):
    m = FENCE.search(code)
    return m.group(1) if m else code


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef, ast.Module)):
            if (node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                node.body = node.body[1:] or [ast.Pass()]
    return tree


def skeleton(tree):
    """AST node walk with identifiers and constant values masked."""
    parts = []

    def walk(node):
        parts.append(type(node).__name__)
        if isinstance(node, ast.Constant):
            parts.append(type(node.value).__name__)
        for child in ast.iter_child_nodes(node):
            walk(child)

    walk(tree)
    return tuple(parts)


def names_of(tree):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            out.append(node.id)
        elif isinstance(node, ast.arg):
            out.append(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(node.name)
        elif isinstance(node, ast.Attribute):
            out.append(node.attr)
    return out


def consts_of(tree):
    return [repr(n.value) for n in ast.walk(tree)
            if isinstance(n, ast.Constant)]


def docstrings_of(tree):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef, ast.Module)):
            d = ast.get_docstring(node)
            if d:
                out.append(d)
    return out


def comments_of(code):
    try:
        toks = tokenize.generate_tokens(io.StringIO(code).readline)
        return [t.string for t in toks if t.type == tokenize.COMMENT]
    except Exception:
        return None


def load(path):
    groups = {}
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        if r.get('correctness') != 'Correct':
            continue
        code = extract(r.get('answer') or '')
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        groups.setdefault(r['group_id'], []).append((code, tree))
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results')
    args = ap.parse_args()
    base = os.path.join(args.root, 'data/processed/codecritic_scoring')
    counts = {'identifiers': 0, 'comments': 0, 'docstrings': 0, 'layout': 0,
              'constants': 0, 'covered': 0, 'identical': 0, 'skeleton': 0}
    total = 0
    for fname in ('train.jsonl', 'test.jsonl', 'dev.jsonl'):
        for gid, cands in load(os.path.join(base, fname)).items():
            for (ca, ta), (cb, tb) in itertools.combinations(cands, 2):
                total += 1
                sa = skeleton(strip_docstrings(ast.parse(ca)))
                sb = skeleton(strip_docstrings(ast.parse(cb)))
                if sa != sb:
                    continue
                counts['skeleton'] += 1
                if ca == cb:
                    counts['identical'] += 1
                    continue
                axes = set()
                if names_of(ta) != names_of(tb):
                    axes.add('identifiers')
                if docstrings_of(ta) != docstrings_of(tb):
                    axes.add('docstrings')
                coma, comb = comments_of(ca), comments_of(cb)
                if coma is not None and comb is not None and coma != comb:
                    axes.add('comments')
                da = strip_docstrings(ast.parse(ca))
                db = strip_docstrings(ast.parse(cb))
                if consts_of(da) != consts_of(db):
                    axes.add('constants')
                if not axes:
                    axes.add('layout')
                for a in axes:
                    counts[a] += 1
                if 'constants' not in axes:
                    counts['covered'] += 1
    n = counts['skeleton'] - counts['identical']
    print('same-task correct pairs: %d' % total)
    print('same-skeleton pairs: %d (identical %d, differing %d)'
          % (counts['skeleton'], counts['identical'], n))
    for k in ('identifiers', 'comments', 'docstrings', 'layout', 'constants'):
        print('  %-12s %4d  (%.1f%%)'
              % (k, counts[k], 100.0 * counts[k] / n if n else 0))
    print('covered by the four tested surfaces: %d / %d = %.1f%%'
          % (counts['covered'], n, 100.0 * counts['covered'] / n if n else 0))


if __name__ == '__main__':
    main()

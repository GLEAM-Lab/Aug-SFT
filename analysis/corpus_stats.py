"""Prevalence of the presentation surfaces the rewrite operators edit.

Supports the operator-selection sentence in Experimental Setup: for each
CodeCriticBench split, the share of candidates that carry at least one
comment line, at least one docstring, and at least one descriptive local
identifier (three or more alphabetic characters, not a generic placeholder,
not an ALL-CAPS constant). Candidates that do not parse as Python fall back
to a regex over the raw text rather than being dropped.

Usage: corpus_stats.py [--root results]
"""

import argparse
import ast
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

GENERIC = {'tmp', 'val', 'res', 'acc', 'idx', 'i', 'j', 'k', 'n', 'm',
           'x', 'y', 'z', 's', 't', 'a', 'b', 'c', 'd', 'e', 'f', 'g',
           'lst', 'arr', 'num', 'obj', 'it', 'el'}
FENCE = re.compile(r'```(?:python)?\n(.*?)```', re.S)
WORD = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


def stats(path):
    total = com = doc = desc = parse_ok = 0
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        code = r.get('answer') or ''
        m = FENCE.search(code)
        if m:
            code = m.group(1)
        total += 1
        has_doc = False
        names = set()
        try:
            tree = ast.parse(code)
            parse_ok += 1
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef, ast.Module)):
                    if ast.get_docstring(node):
                        has_doc = True
                if isinstance(node, ast.Name):
                    names.add(node.id)
                if isinstance(node, ast.arg):
                    names.add(node.arg)
        except SyntaxError:
            names |= set(WORD.findall(code))
            has_doc = '"""' in code or "'''" in code
        com += any(re.search(r'(^|\s)#', ln) for ln in code.split('\n'))
        doc += has_doc
        desc += any(len(w.strip('_')) >= 3 and w.lower() not in GENERIC
                    and not w.isupper() for w in names)
    return total, parse_ok, 100.0 * com / total, 100.0 * doc / total, \
        100.0 * desc / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results')
    args = ap.parse_args()
    base = os.path.join(args.root, 'data/processed/codecritic_scoring')
    for name in ('train.jsonl', 'test.jsonl'):
        total, ok, com, doc, desc = stats(os.path.join(base, name))
        print('%-12s n=%d parse_ok=%d comments=%.1f%% docstrings=%.1f%% '
              'descriptive-name=%.1f%%' % (name, total, ok, com, doc, desc))


if __name__ == '__main__':
    main()

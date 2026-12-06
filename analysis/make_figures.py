"""Emit the data figures and the two remaining tables, from raw predictions.

Same contract as make_paper_tables.py: every coordinate is computed here, so a
rerun moves the plots, and nothing in a figure is drawn by hand. The figures are
standalone TikZ with explicit coordinates rather than pgfplots, because the
geometry checkers read the rendered PDF and a plotting package that reflows on
its own would defeat them.

Produces
  figures/fig_opgap.tex     paired false rejection by operator, with intervals
  figures/fig_shift.tex     distribution of the score change under a rewrite
  figures/fig_seeds.tex     where each seed puts its acceptance threshold
  figures/fig_failmodes.tex how many family roles each judge gets right
  tables/sft_roles.tex      acceptance rate for each of the four family roles
  tables/sft_lang.tex       the multilingual pool, by language

Usage: make_figures.py [--root results] [--out .]
"""

import argparse
import collections
import json
import os
import random
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse_bf16 import config_input, join, load_jsonl, gold_of, pred_of
from make_paper_tables import load_all, indicators, JUDGE_LABEL

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BOOT_REPS = 4000
BOOT_SEED = 20260725

JUDGES = [('base', 'zero-shot'), ('sft', 'SFT'),
          ('continued_sft', 'Continued-SFT'), ('aug_sft', 'Aug-SFT')]
SEEDS = {'base': ['na'], 'sft': ['42', '7', '2027', '3407'],
         'continued_sft': ['42', '7', '2027', '3407'],
         'aug_sft': ['42', '7', '2027', '3407']}

PREAMBLE = r"""\documentclass[tikz,border=2pt,11pt]{standalone}
\usepackage{amsmath}
\usepackage{amssymb}
% lmodern before fontenc, or T1 falls back to bitmap PK fonts that embed as
% Type 3, which AAAI does not accept
\usepackage{lmodern}
\usepackage[T1]{fontenc}
\usetikzlibrary{arrows.meta,positioning,calc}
\definecolor{ink}{HTML}{1F2933}
\definecolor{grn}{HTML}{2E8B57}
\definecolor{rdd}{HTML}{C0392B}
\definecolor{amb}{HTML}{B7791F}
\definecolor{blu}{HTML}{3D6EA8}
\definecolor{gry}{HTML}{78838C}
\tikzset{
  ax/.style={draw=gry!55, semithick},
  gl/.style={draw=gry!25, thin},
  lbl/.style={font=\sffamily\small, text=ink!85},
  hd/.style={font=\sffamily\small\bfseries, text=ink!85},
}
\begin{document}
"""
POSTAMBLE = "\\end{document}\n"


def boot_ci(values, reps=BOOT_REPS, seed=BOOT_SEED):
    """Percentile interval for the mean of a 0/1 indicator list, with repeats."""
    if not values:
        return float('nan'), float('nan'), float('nan')
    rng = random.Random(seed)
    n = len(values)
    point = 100.0 * sum(values) / n
    draws = sorted(100.0 * sum(rng.choice(values) for _ in range(n)) / n
                   for _ in range(reps))
    return point, draws[int(0.025 * reps)], draws[int(0.975 * reps) - 1]


def fr_with_ci(fams, judge, split):
    """Paired false rejection and its interval, pooled over seeds."""
    vals = []
    for seed in SEEDS[judge]:
        key = (judge, seed, split)
        if key not in fams:
            continue
        vals += list(indicators(fams, key, 'fr').values())
    return boot_ci(vals)


# --------------------------------------------------------------------------
# A: paired false rejection by operator, with intervals
# --------------------------------------------------------------------------
def fig_opgap(fams, out):
    ops = [('testfam', 'comment / format'),
           ('docfam', 'docstring'),
           ('identfam', 'identifier renaming')]
    rows = []
    for split, opname in ops:
        for judge, label in JUDGES:
            p, lo, hi = fr_with_ci(fams, judge, split)
            if p == p:
                rows.append((opname, label, judge, p, lo, hi))
    if not rows:
        return
    xmax = max(hi for *_, hi in rows)
    xmax = 5.0 * (int(xmax / 5.0) + 1)
    W = 5.6                      # cm of plotting area
    sx = W / xmax
    body = []
    y = 0.0
    ticks = []
    for opname, _, _, _, _, _ in rows:
        pass
    cur = None
    for opname, label, judge, p, lo, hi in rows:
        if opname != cur:
            if cur is not None:
                y -= 0.30
            body.append('\\node[hd, anchor=west] at (-2.55,%.2f) {%s};' % (y, opname))
            y -= 0.46
            cur = opname
        colour = 'amb' if judge == 'aug_sft' else 'gry'
        body.append('\\node[lbl, anchor=east] at (-0.12,%.2f) {%s};' % (y, label))
        body.append('\\draw[%s!70, line width=0.9pt] (%.3f,%.2f) -- (%.3f,%.2f);'
                    % (colour, lo * sx, y, hi * sx, y))
        body.append('\\draw[%s!70, line width=0.9pt] (%.3f,%.2f) -- (%.3f,%.2f);'
                    % (colour, lo * sx, y - 0.07, lo * sx, y + 0.07))
        body.append('\\draw[%s!70, line width=0.9pt] (%.3f,%.2f) -- (%.3f,%.2f);'
                    % (colour, hi * sx, y - 0.07, hi * sx, y + 0.07))
        body.append('\\fill[%s] (%.3f,%.2f) circle (1.5pt);' % (colour, p * sx, y))
        y -= 0.42
    ybot = y + 0.20
    grid = []
    t = 0
    while t <= xmax + 0.01:
        grid.append('\\draw[gl] (%.3f,%.2f) -- (%.3f,0.25);' % (t * sx, ybot, t * sx))
        grid.append('\\node[lbl, anchor=north] at (%.3f,%.2f) {%d};'
                    % (t * sx, ybot, t))
        t += 5
    grid.append('\\draw[ax] (0,%.2f) -- (%.3f,%.2f);' % (ybot, xmax * sx, ybot))
    grid.append('\\node[lbl, anchor=north] at (%.3f,%.2f) {paired false rejection (\\%%)};'
                % (xmax * sx / 2, ybot - 0.42))
    open(os.path.join(out, 'figures/fig_opgap.tex'), 'w', encoding='utf-8').write(
        PREAMBLE + '\\begin{tikzpicture}\n' + '\n'.join(grid) + '\n'
        + '\n'.join(body) + '\n\\end{tikzpicture}\n' + POSTAMBLE)
    return rows


# --------------------------------------------------------------------------
# D: what a rewrite does to the overall score of a correct program
# --------------------------------------------------------------------------
def score_shifts(root, cfgdir, judge, seeds, split):
    """overall(canonical) - overall(rewritten) for correct programs."""
    resdir = os.path.join(root, 'results/codecritic_scoring/cf/bf16_study')
    deltas = []
    for seed in seeds:
        tag = '%s_seed%s_%s' % (judge, seed, split)
        path = os.path.join(resdir, tag + '_predictions.jsonl')
        if not os.path.exists(path):
            continue
        try:
            rows = join(load_jsonl(path),
                        load_jsonl(os.path.join(root, config_input(cfgdir, tag))), tag)
        except (ValueError, OSError, KeyError):
            continue
        byfam = collections.defaultdict(dict)
        for pred, inp in rows:
            fid, role = inp.get('cf_family_id'), inp.get('cf_role')
            if fid is None or role is None:
                continue
            byfam[fid][role] = pred.get('predicted_overall_score')
        for roles in byfam.values():
            a, b = roles.get('correct_canonical'), roles.get('correct_surface')
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                deltas.append(a - b)
    return deltas


def fig_shift(root, cfgdir, out):
    panels = [('testfam', 'comment / format'), ('docfam', 'docstring'),
              ('identfam', 'generic renaming')]
    judge, seeds = 'sft', SEEDS['sft']
    data = [(name, score_shifts(root, cfgdir, judge, seeds, split))
            for split, name in panels]
    data = [(n, d) for n, d in data if d]
    if not data:
        return
    # One proportion bar per operator: the share of correct programs whose
    # overall score fell, stayed, or rose after the rewrite. A reader gets
    # the message from three numbers instead of decoding histograms.
    # Segment labels sit inside where they fit and perch above, tinted in
    # the segment's own colour, where they do not.
    # Drawn at the width of one column, so the figure is included unscaled
    # and its 10 pt labels stay 10 pt on the page.
    X0, X1, BH, GAP = 2.95, 8.05, 0.42, 0.56
    body = []
    ytop = 0.0
    for name, d in data:
        n = float(len(d))
        fell = sum(1 for v in d if round(v) > 0) / n
        rose = sum(1 for v in d if round(v) < 0) / n
        same = 1.0 - fell - rose
        body.append('\\node[lbl, anchor=east] at (%.2f,%.2f) {%s};'
                    % (X0 - 0.22, ytop - BH / 2, name))
        x = X0
        for frac, colour in ((fell, 'rdd'), (same, 'gry'), (rose, 'grn')):
            w = (X1 - X0) * frac
            if w > 0.005:
                body.append('\\fill[%s!65] (%.3f,%.2f) rectangle (%.3f,%.2f);'
                            % (colour, x, ytop - BH, x + w, ytop))
                pct = round(100.0 * frac)
                label = '%d\\%%' % pct
                if w > 0.20 * len(label) + 0.25:
                    body.append('\\node[lbl, text=white] at (%.3f,%.2f) {%s};'
                                % (x + w / 2, ytop - BH / 2, label))
                elif frac >= 0.03:
                    # a label above the last segment is right-aligned to the
                    # bar end so it cannot stick out past the figure
                    last = colour == 'grn'
                    body.append('\\node[font=\\sffamily\\small, inner sep=1pt, '
                                'text=%s!85!ink, anchor=%s] '
                                'at (%.3f,%.2f) {%s};'
                                % (colour, 'south east' if last else 'south',
                                   X1 if last else x + w / 2, ytop + 0.03, label))
            x += w
        body.append('\\draw[ink!25, semithick] (%.3f,%.2f) rectangle (%.3f,%.2f);'
                    % (X0, ytop - BH, X1, ytop))
        ytop -= BH + GAP
    legend_y = ytop + 0.16
    lx = 0.90
    for colour, text in (('rdd', 'score fell'), ('gry', 'unchanged'),
                         ('grn', 'score rose')):
        body.append('\\fill[%s!65] (%.3f,%.2f) rectangle (%.3f,%.2f);'
                    % (colour, lx, legend_y - 0.24, lx + 0.28, legend_y))
        body.append('\\draw[ink!25, thin] (%.3f,%.2f) rectangle (%.3f,%.2f);'
                    % (lx, legend_y - 0.24, lx + 0.28, legend_y))
        body.append('\\node[lbl, anchor=west] at (%.3f,%.2f) {%s};'
                    % (lx + 0.36, legend_y - 0.12, text))
        lx += 2.50
    open(os.path.join(out, 'figures/fig_shift.tex'), 'w', encoding='utf-8').write(
        PREAMBLE + '\\begin{tikzpicture}\n' + '\n'.join(body)
        + '\n\\end{tikzpicture}\n' + POSTAMBLE)
    return data


# --------------------------------------------------------------------------
# B: where each seed puts its acceptance threshold
# --------------------------------------------------------------------------
def fig_seeds(cells, out):
    pts = []
    for judge, label in JUDGES:
        for seed in SEEDS[judge]:
            c = cells.get((judge, seed, 'test'))
            if c:
                pts.append((judge, label, c['tpr'], c['far']))
    if not pts:
        return
    W = H = 5.2
    xmin, xmax = 0, 30
    ymin, ymax = 40, 95
    sx, sy = W / (xmax - xmin), H / (ymax - ymin)
    body = []
    for t in range(xmin, xmax + 1, 10):
        body.append('\\draw[gl] (%.3f,0) -- (%.3f,%.2f);' % ((t - xmin) * sx, (t - xmin) * sx, H))
        body.append('\\node[lbl, anchor=north] at (%.3f,-0.05) {%d};' % ((t - xmin) * sx, t))
    for t in range(ymin, ymax + 1, 10):
        body.append('\\draw[gl] (0,%.3f) -- (%.2f,%.3f);' % ((t - ymin) * sy, W, (t - ymin) * sy))
        body.append('\\node[lbl, anchor=east] at (-0.08,%.3f) {%d};' % ((t - ymin) * sy, t))
    body.append('\\draw[ax] (0,0) -- (%.2f,0) -- (%.2f,%.2f) -- (0,%.2f) -- cycle;' % (W, W, H, H))
    marks = {'base': ('gry', 'square'), 'sft': ('blu', 'circle'),
             'continued_sft': ('grn', 'triangle'), 'aug_sft': ('amb', 'diamond')}
    for judge, label, tpr, far in pts:
        colour, shape = marks[judge]
        x, y = (far - xmin) * sx, (tpr - ymin) * sy
        if shape == 'square':
            body.append('\\fill[%s] (%.3f,%.3f) rectangle (%.3f,%.3f);'
                        % (colour, x - 0.07, y - 0.07, x + 0.07, y + 0.07))
        elif shape == 'circle':
            body.append('\\fill[%s] (%.3f,%.3f) circle (2.0pt);' % (colour, x, y))
        elif shape == 'triangle':
            body.append('\\fill[%s] (%.3f,%.3f) -- (%.3f,%.3f) -- (%.3f,%.3f) -- cycle;'
                        % (colour, x, y + 0.09, x - 0.08, y - 0.06, x + 0.08, y - 0.06))
        else:
            body.append('\\fill[%s] (%.3f,%.3f) -- (%.3f,%.3f) -- (%.3f,%.3f) -- (%.3f,%.3f) -- cycle;'
                        % (colour, x, y + 0.10, x + 0.08, y, x, y - 0.10, x - 0.08, y))
    body.append('\\node[lbl, anchor=north] at (%.2f,-0.45) {accepted incorrect code (\\%%)};' % (W / 2))
    body.append('\\node[lbl, rotate=90, anchor=south] at (-0.62,%.2f) {accepted correct code (\\%%)};' % (H / 2))
    lx = W + 0.28
    for i, (judge, label) in enumerate(JUDGES):
        colour, _ = marks[judge]
        yy = H - 0.30 - i * 0.42
        body.append('\\fill[%s] (%.2f,%.2f) circle (2.0pt);' % (colour, lx, yy))
        body.append('\\node[lbl, anchor=west] at (%.2f,%.2f) {%s};' % (lx + 0.16, yy, label))
    open(os.path.join(out, 'figures/fig_seeds.tex'), 'w', encoding='utf-8').write(
        PREAMBLE + '\\begin{tikzpicture}\n' + '\n'.join(body)
        + '\n\\end{tikzpicture}\n' + POSTAMBLE)
    return pts


# --------------------------------------------------------------------------
# F: how many of a family's four roles each judge gets right
# --------------------------------------------------------------------------
def role_hist(fams, judge, split):
    hist = collections.Counter()
    n = 0
    for seed in SEEDS[judge]:
        key = (judge, seed, split)
        if key not in fams:
            continue
        for roles in fams[key].values():
            k = sum(1 for acc, gold in roles.values() if acc == (gold == 'Correct'))
            hist[k] += 1
            n += 1
    return {k: 100.0 * hist.get(k, 0) / n for k in range(5)} if n else None


def fig_failmodes(fams, out):
    split = 'identfam'
    data = [(label, role_hist(fams, judge, split)) for judge, label in JUDGES]
    data = [(l, h) for l, h in data if h]
    if not data:
        return
    W = 5.4
    shades = {4: 'grn!75', 3: 'grn!35', 2: 'gry!35', 1: 'rdd!35', 0: 'rdd!70'}
    body = []
    y = 0.0
    for label, h in data:
        body.append('\\node[lbl, anchor=east] at (-0.12,%.2f) {%s};' % (y, label))
        x = 0.0
        for k in (4, 3, 2, 1, 0):
            w = W * h[k] / 100.0
            if w > 0.001:
                body.append('\\fill[%s] (%.3f,%.2f) rectangle (%.3f,%.2f);'
                            % (shades[k], x, y - 0.17, x + w, y + 0.17))
            x += w
        body.append('\\node[lbl, anchor=west, text=ink!70] at (%.2f,%.2f) {%.0f\\%% all four};'
                    % (W + 0.14, y, h[4]))
        y -= 0.62
    lx = 0.0
    for k in (4, 3, 2, 1, 0):
        body.append('\\fill[%s] (%.2f,%.2f) rectangle (%.2f,%.2f);'
                    % (shades[k], lx, y - 0.02, lx + 0.26, y + 0.20))
        body.append('\\node[lbl, anchor=west] at (%.2f,%.2f) {%d};' % (lx + 0.30, y + 0.09, k))
        lx += 0.74
    body.append('\\node[lbl, anchor=west] at (%.2f,%.2f) {roles judged correctly, of four};'
                % (lx + 0.06, y + 0.09))
    open(os.path.join(out, 'figures/fig_failmodes.tex'), 'w', encoding='utf-8').write(
        PREAMBLE + '\\begin{tikzpicture}\n' + '\n'.join(body)
        + '\n\\end{tikzpicture}\n' + POSTAMBLE)
    return data


# --------------------------------------------------------------------------
# C: acceptance for each of the four family roles
# --------------------------------------------------------------------------
ROLE_ORDER = [('correct_canonical', 'correct, canonical', True),
              ('correct_surface', 'correct, rewritten', True),
              ('error_canonical', 'mutant, canonical', False),
              ('error_surface', 'mutant, rewritten', False)]


def role_rate(fams, judge, split, role):
    vals = []
    for seed in SEEDS[judge]:
        key = (judge, seed, split)
        if key not in fams:
            continue
        for roles in fams[key].values():
            if role in roles:
                vals.append(1.0 if roles[role][0] else 0.0)
    return 100.0 * sum(vals) / len(vals) if vals else float('nan')


def role_macros(fams, out):
    """The role numbers the results prose quotes, so none of them is typed."""
    L = {}
    for judge, tag in (('base', 'Base'), ('sft', 'Sft'),
                       ('continued_sft', 'Csft'), ('aug_sft', 'Aug')):
        cc = role_rate(fams, judge, 'identfam', 'correct_canonical')
        cs = role_rate(fams, judge, 'identfam', 'correct_surface')
        L[tag + 'RoleCC'] = '%.1f' % cc
        L[tag + 'RoleCS'] = '%.1f' % cs
        L[tag + 'RoleGap'] = '%.1f' % (cc - cs)
    open(os.path.join(out, 'tables/generated_figure_numbers.tex'), 'w',
         encoding='utf-8').write(
        '%% Generated by tools/make_figures.py -- do not edit by hand.\n'
        + '\n'.join('\\newcommand{\\n%s}{%s}' % kv for kv in sorted(L.items()))
        + '\n')
    return L


def table_roles(fams, out):
    lines = []
    # the caption states the worst per-seed dispersion instead of widening every
    # cell with a +- column the single-column width cannot hold
    max_sd = 0.0
    for split, pool in (('testfam', 'comment / format'),
                        ('identfam', 'identifier renaming')):
        lines.append('\\multicolumn{5}{l}{\\emph{%s}} \\\\' % pool)
        for judge, label in JUDGES:
            cells = []
            for role, _, _ in ROLE_ORDER:
                per_seed = []
                for seed in SEEDS[judge]:
                    key = (judge, seed, split)
                    if key not in fams:
                        continue
                    vals = [1.0 if roles[role][0] else 0.0
                            for roles in fams[key].values() if role in roles]
                    if vals:
                        per_seed.append(100.0 * sum(vals) / len(vals))
                if not per_seed:
                    cells.append('--')
                    continue
                if len(per_seed) > 1:
                    max_sd = max(max_sd, statistics.stdev(per_seed))
                cells.append('%.1f' % statistics.mean(per_seed))
            lines.append('\\quad %-16s & %s \\\\' % (label, ' & '.join(cells)))
    body = '\n'.join(lines)
    open(os.path.join(out, 'tables/sft_roles.tex'), 'w', encoding='utf-8').write(
        '%% Generated by tools/make_figures.py -- do not edit by hand.\n'
        + r"""\begin{table}[t]
\centering{\small
\begin{tabular}{lcccc}
\toprule
& \multicolumn{2}{c}{correct code $\uparrow$} & \multicolumn{2}{c}{mutant $\downarrow$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Judge & canonical & rewritten & canonical & rewritten \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Per-role acceptance (\%) under renaming, seed means.}
\label{tab:roles}
\end{table}
""".replace('MAXSD', '%.1f' % max_sd))
    return lines


# --------------------------------------------------------------------------
# E: the multilingual pool, by language
# --------------------------------------------------------------------------
REPO_LANG = {
    'preactjs__preact': 'JavaScript', 'axios__axios': 'JavaScript',
    'babel__babel': 'JavaScript', 'expressjs__express': 'JavaScript',
    'projectlombok__lombok': 'Java', 'google__gson': 'Java',
    'apache__druid': 'Java', 'apache__lucene': 'Java',
    'rubocop__rubocop': 'Ruby', 'fluent__fluentd': 'Ruby',
    'fastlane__fastlane': 'Ruby', 'jekyll__jekyll': 'Ruby',
    'caddyserver__caddy': 'Go', 'prometheus__prometheus': 'Go',
    'gohugoio__hugo': 'Go', 'grpc__grpc-go': 'Go',
    'laravel__framework': 'PHP', 'briannesbitt__carbon': 'PHP',
    'phpoffice__phpspreadsheet': 'PHP', 'php-cs-fixer__php-cs-fixer': 'PHP',
    'sharkdp__bat': 'Rust', 'tokio-rs__tokio': 'Rust',
    'astral-sh__ruff': 'Rust', 'tokio-rs__axum': 'Rust',
    'burntsushi__ripgrep': 'Rust', 'clap-rs__clap': 'Rust',
    'redis__redis': 'C', 'jqlang__jq': 'C',
    'fmtlib__fmt': 'C++', 'nlohmann__json': 'C++',
}


def table_lang(root, cfgdir, out):
    resdir = os.path.join(root, 'results/codecritic_scoring/cf/bf16_study')
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    # SAJA-CV joins this table only: its multiling predictions come from the
    # frozen model applied to the zero-shot scores, in the saja_cv directory.
    LJUDGES = JUDGES[:1] + [('saja_cv', 'SAJA-CV')] + JUDGES[1:]
    LSEEDS = dict(SEEDS, saja_cv=['na'])
    for judge, label in LJUDGES:
        for seed in LSEEDS[judge]:
            if judge == 'saja_cv':
                tag = 'base_seedna_multiling'
                path = os.path.join(resdir, 'saja_cv',
                                    'saja_cv_multiling_predictions.jsonl')
            else:
                tag = '%s_seed%s_multiling' % (judge, seed)
                path = os.path.join(resdir, tag + '_predictions.jsonl')
            if not os.path.exists(path):
                continue
            try:
                rows = join(load_jsonl(path),
                            load_jsonl(os.path.join(root, config_input(cfgdir, tag))), tag)
            except (ValueError, OSError, KeyError):
                continue
            for pred, inp in rows:
                parts = str(inp.get('instance_id', '')).split(':')
                repo = parts[1].rsplit('-', 1)[0] if len(parts) > 1 else '?'
                lang = REPO_LANG.get(repo, 'other')
                per[lang][judge].append((gold_of(inp), pred_of(pred)))
    if not per:
        return
    order = sorted(per, key=lambda l: -sum(len(v) for v in per[l].values()))
    lines = []
    for lang in order:
        cells = []
        n = 0
        for judge, _ in LJUDGES:
            obs = per[lang].get(judge, [])
            n = max(n, len(obs) // max(len(LSEEDS[judge]), 1))
            tp = sum(1 for g, p in obs if g == 'Correct' and p == 'Correct')
            fn = sum(1 for g, p in obs if g == 'Correct' and p != 'Correct')
            tn = sum(1 for g, p in obs if g != 'Correct' and p != 'Correct')
            fp = sum(1 for g, p in obs if g != 'Correct' and p == 'Correct')
            if tp + fn == 0 or tn + fp == 0:
                cells.append('--')
            else:
                cells.append('%.1f' % (50.0 * (tp / (tp + fn) + tn / (tn + fp))))
        lines.append('%-12s & %4d & %s \\\\' % (lang, n, ' & '.join(cells)))
    body = '\n'.join(lines)
    open(os.path.join(out, 'tables/sft_lang.tex'), 'w', encoding='utf-8').write(
        '%% Generated by tools/make_figures.py -- do not edit by hand.\n'
        + r"""\begin{table*}[t]
\centering\setlength{\tabcolsep}{4pt}{\small
\begin{tabular}{lrccccc}
\toprule
& & \multicolumn{5}{c}{BAcc (\%) $\uparrow$} \\
\cmidrule(lr){3-7}
Language & rows & \base{} & \sajacv{} & \sft{} & \csft{} & \ours{} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Repository-patch balanced accuracy by project language: chance
everywhere.}
\label{tab:lang}
\end{table*}
""")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results')
    ap.add_argument('--out', default='.')
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'tables'), exist_ok=True)
    cfgdir = os.path.join(args.root, 'experiments/configs/bf16')

    cells, fams, _ = load_all(args.root, cfgdir)
    print('loaded %d cells' % len(cells))

    made = []
    if fig_opgap(fams, args.out):
        made.append('figures/fig_opgap.tex')
    if fig_shift(args.root, cfgdir, args.out):
        made.append('figures/fig_shift.tex')
    if fig_seeds(cells, args.out):
        made.append('figures/fig_seeds.tex')
    if fig_failmodes(fams, args.out):
        made.append('figures/fig_failmodes.tex')
    if role_macros(fams, args.out):
        made.append('tables/generated_figure_numbers.tex')
    if table_roles(fams, args.out):
        made.append('tables/sft_roles.tex')
    if table_lang(args.root, cfgdir, args.out):
        made.append('tables/sft_lang.tex')
    for m in made:
        print('  wrote %s' % m)


if __name__ == '__main__':
    main()

"""Emit every paper table and every number the prose quotes, from raw predictions.

Nothing in the manuscript should be a hand-typed number. This writes the tables
under tables/ and also writes tables/generated_numbers.tex, a file of
\\newcommand definitions that the prose cites by name, so a rerun propagates a
changed result into the sentences as well as the tables.

Metric definitions are imported from analyse_bf16 rather than restated, because
the family splits need their gold label taken from the input rows and a second
implementation of that join is a second chance to get it wrong.

Usage: make_paper_tables.py [--root results] [--out tables]
"""

import argparse
import collections
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse_bf16 import (FAMILY_SPLITS, SPLITS, config_input, endpoint_stats,
                          families, family_stats, gold_of, join, load_jsonl,
                          parse_tag, pred_of)

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BOOT_REPS = 4000
BOOT_SEED = 20260725

# Display names. \base, \sft, \csft, \ours are defined in macros.tex.
JUDGE_LABEL = [
    ('base',          r'\base{}'),
    ('saja_cv',       r'\sajacv{}'),
    ('sft',           r'\sft{}'),
    ('continued_sft', r'\csft{}'),
    ('aug_sft',       r'\ours{}'),
]
ABLATION_LABEL = [
    ('aug_sft',              r'\ours{}'),
    ('ablation_noinvariance', r'objective re-run'),
    ('ablation_noanchor',    r'$-$ anchors'),
    ('ablation_nofamily',    r'$-$ families'),
    ('ablation_nomutant',    r'$-$ mutants'),
    ('ablation_norewrite',   r'$-$ rewrites'),
]
SCALE_LABEL = [
    ('q3b_base',          'zero-shot (3B)'),
    ('q3b_saja_cv',       r'\sajacv{} (3B)'),
    ('q3b_sft',           r'\sft{} (3B)'),
    ('q3b_continued_sft', r'\csft{} (3B)'),
    ('q3b_aug_sft',       r'\ours{} (3B)'),
]


def fmt(mean, sd, digits=2, nseeds=1):
    # Plain seed means everywhere; run-to-run variability is carried by the
    # bootstrap intervals and the artifact, not by per-cell noise.
    if mean != mean:
        return '--'
    return '%.*f' % (digits, mean)


def load_all(root, cfgdir):
    """Every (judge, seed, split) cell, plus the family objects for bootstrap."""
    resdir = os.path.join(root, 'results/codecritic_scoring/cf/bf16_study')
    cells, fams, inputs = {}, {}, {}
    skipped = []

    def ingest(path, judge, seed, split, cfgtag):
        try:
            ipath = config_input(cfgdir, cfgtag)
        except (OSError, KeyError) as exc:
            skipped.append((os.path.basename(path), str(exc)))
            return
        if ipath not in inputs:
            inputs[ipath] = load_jsonl(os.path.join(root, ipath))
        try:
            rows = join(load_jsonl(path), inputs[ipath], cfgtag)
        except ValueError as exc:
            skipped.append((os.path.basename(path), str(exc)))
            return
        cell = endpoint_stats(rows)
        if split in FAMILY_SPLITS:
            f = families(rows)
            cell.update(family_stats(f))
            fams[(judge, seed, split)] = f
        cells[(judge, seed, split)] = cell

    for name in sorted(os.listdir(resdir)):
        if not name.endswith('_predictions.jsonl'):
            continue
        tag = name[: -len('_predictions.jsonl')]
        parsed = parse_tag(tag)
        if parsed is None:
            continue
        judge, seed, split = parsed
        ingest(os.path.join(resdir, name), judge, seed, split, tag)

    # SAJA-CV is a published-baseline head fitted on Base features, so it has no
    # config of its own; it is scored on exactly the Base input splits. The
    # same convention holds per backbone: saja_cv_<bb>/ carries the head fitted
    # on that backbone's zero-shot training-row scores.
    for prefix, judge in (('', 'saja_cv'), ('lm_', 'lm_saja_cv'),
                          ('q14_', 'q14_saja_cv'), ('q3b_', 'q3b_saja_cv')):
        sajadir = os.path.join(resdir, 'saja_cv' + ('_' + prefix.rstrip('_')
                                                    if prefix else ''))
        if not os.path.isdir(sajadir):
            continue
        for name in sorted(os.listdir(sajadir)):
            if not name.endswith('_predictions.jsonl'):
                continue
            split = name[len('saja_cv_'): -len('_predictions.jsonl')]
            if split not in SPLITS:
                continue
            ingest(os.path.join(sajadir, name), judge, 'na', split,
                   '%sbase_seedna_%s' % (prefix, split))

    return cells, fams, skipped


def agg(cells, judge, split, key):
    vals = [c[key] for (j, s, sp), c in cells.items()
            if j == judge and sp == split and key in c and c[key] == c[key]]
    if not vals:
        return float('nan'), float('nan'), 0
    sd = statistics.stdev(vals) if len(vals) > 1 else float('nan')
    return statistics.mean(vals), sd, len(vals)


_IND_CACHE = {}


def indicators(fams, key, metric):
    """Per-family 0/1 outcome for one judge-seed-split, keyed by family id.

    Each of the three family metrics is a mean of a per-family indicator, so a
    bootstrap replicate is an average over sampled ids. Rebuilding a dict of
    families and calling family_stats inside the replicate loop, which is what
    this replaces, made the table generation take minutes for arithmetic that
    takes a fraction of a second.
    """
    ck = (key, metric)
    if ck in _IND_CACHE:
        return _IND_CACHE[ck]
    out = {}
    for fid, roles in fams[key].items():
        if metric == 'allfour':
            v = all(acc == (gold == 'Correct') for acc, gold in roles.values())
        elif metric == 'fr':
            v = roles['correct_canonical'][0] and not roles['correct_surface'][0]
        elif metric == 'fa':
            v = (not roles['error_canonical'][0]) and roles['error_surface'][0]
        elif metric == 'disc':
            # any disagreement on the correct pair, both directions
            v = roles['correct_canonical'][0] != roles['correct_surface'][0]
        elif metric == 'rev':
            # the reverse of fr: canonical rejected, rewrite accepted
            v = (not roles['correct_canonical'][0]) and roles['correct_surface'][0]
        elif metric == 'dise':
            v = roles['error_canonical'][0] != roles['error_surface'][0]
        else:
            raise KeyError(metric)
        out[fid] = 1.0 if v else 0.0
    _IND_CACHE[ck] = out
    return out


def boot(fams, split, a, b, metric):
    """Two-way bootstrap over family clusters and seeds."""
    sa = [s for (j, s, sp) in fams if j == a and sp == split]
    sb = [s for (j, s, sp) in fams if j == b and sp == split]
    if not sa or not sb:
        return None
    fids = sorted(set.intersection(*[set(fams[(j, s, split)])
                                     for j, ss in ((a, sa), (b, sb)) for s in ss]))
    if not fids:
        return None

    ia = {s: indicators(fams, (a, s, split), metric) for s in sa}
    ib = {s: indicators(fams, (b, s, split), metric) for s in sb}

    def stat(fsample, ssa, ssb):
        n = len(fsample)
        ma = sum(sum(ia[s][f] for f in fsample) for s in ssa) / (n * len(ssa))
        mb = sum(sum(ib[s][f] for f in fsample) for s in ssb) / (n * len(ssb))
        return 100.0 * (ma - mb)

    rng = random.Random(BOOT_SEED)
    point = stat(fids, sa, sb)
    reps = sorted(stat([rng.choice(fids) for _ in fids],
                       [rng.choice(sa) for _ in sa],
                       [rng.choice(sb) for _ in sb]) for _ in range(BOOT_REPS))
    lo, hi = reps[int(0.025 * BOOT_REPS)], reps[int(0.975 * BOOT_REPS) - 1]
    return point, lo, hi, (lo > 0) == (hi > 0)


def boot_split_diff(fams, judge, split_a, split_b, metric='fr'):
    """Bootstrap metric(split_a) - metric(split_b) for one judge.

    The two pools are different family sets built from the same tasks by
    different operators, so there is no family-level pairing to exploit and each
    pool is resampled independently. Seeds are held fixed and averaged, because
    the question here is about the operator, not about run-to-run variation.
    """
    ja = [k for k in fams if k[0] == judge and k[2] == split_a]
    jb = [k for k in fams if k[0] == judge and k[2] == split_b]
    if not ja or not jb:
        return None
    A = {k[1]: indicators(fams, k, metric) for k in ja}
    B = {k[1]: indicators(fams, k, metric) for k in jb}
    ka = {s: sorted(A[s]) for s in A}
    kb = {s: sorted(B[s]) for s in B}

    def stat(pick):
        va = []
        for s in A:
            sel = pick(ka[s])
            va.append(100.0 * sum(A[s][f] for f in sel) / len(sel))
        vb = []
        for s in B:
            sel = pick(kb[s])
            vb.append(100.0 * sum(B[s][f] for f in sel) / len(sel))
        return statistics.mean(va) - statistics.mean(vb)

    point = stat(lambda ks: ks)
    rng = random.Random(BOOT_SEED)
    reps = sorted(stat(lambda ks: [rng.choice(ks) for _ in ks])
                  for _ in range(BOOT_REPS))
    lo, hi = reps[int(0.025 * BOOT_REPS)], reps[int(0.975 * BOOT_REPS) - 1]
    return point, lo, hi, (lo > 0) == (hi > 0)


_ENDPOINT_CACHE = {}


def endpoint_cluster_counts(root, cfgdir, judge, seed, split):
    """Per-task-cluster (tp, fn, tn, fp) for one judge-seed on an endpoint split.

    The endpoint contrasts in the paper were means with separate standard
    deviations, which a reviewer rightly read as not establishing the reported
    differences. A paired bootstrap needs row-level outcomes grouped by task, and
    the aggregate cells built above do not keep them, hence this loader.
    """
    key = (judge, seed, split)
    if key in _ENDPOINT_CACHE:
        return _ENDPOINT_CACHE[key]
    tag = '%s_seed%s_%s' % (judge, seed, split)
    resdir = os.path.join(root, 'results/codecritic_scoring/cf/bf16_study')
    path = os.path.join(resdir, tag + '_predictions.jsonl')
    if not os.path.exists(path):
        _ENDPOINT_CACHE[key] = None
        return None
    from analyse_bf16 import gold_of, pred_of
    rows = join(load_jsonl(path),
                load_jsonl(os.path.join(root, config_input(cfgdir, tag))), tag)
    out = {}
    for pred, inp in rows:
        cluster = inp.get('group_id') or inp.get('instance_id')
        gold = gold_of(inp)
        acc = pred_of(pred) == 'Correct'
        tp, fn, tn, fp = out.get(cluster, (0, 0, 0, 0))
        if gold == 'Correct':
            tp, fn = tp + acc, fn + (not acc)
        else:
            fp, tn = fp + acc, tn + (not acc)
        out[cluster] = (tp, fn, tn, fp)
    _ENDPOINT_CACHE[key] = out
    return out


def boot_endpoint(root, cfgdir, split, a, b, metric='bacc',
                  seeds=('42', '7', '2027', '3407')):
    """Two-way bootstrap over task clusters and seeds for an endpoint metric."""
    A = {s: endpoint_cluster_counts(root, cfgdir, a, s, split) for s in seeds}
    B = {s: endpoint_cluster_counts(root, cfgdir, b, s, split) for s in seeds}
    A = {s: v for s, v in A.items() if v}
    B = {s: v for s, v in B.items() if v}
    if not A or not B:
        return None
    clusters = sorted(set.intersection(*[set(v) for v in list(A.values()) + list(B.values())]))

    def score(counts, sample):
        tp = fn = tn = fp = 0
        for c in sample:
            t = counts.get(c)
            if t:
                tp += t[0]; fn += t[1]; tn += t[2]; fp += t[3]
        if metric == 'far':
            return 100.0 * fp / (fp + tn) if fp + tn else float('nan')
        tpr = tp / (tp + fn) if tp + fn else 0.0
        tnr = tn / (tn + fp) if tn + fp else 0.0
        return 100.0 * (tpr + tnr) / 2

    def stat(sample, sa, sb):
        return (statistics.mean(score(A[s], sample) for s in sa)
                - statistics.mean(score(B[s], sample) for s in sb))

    rng = random.Random(BOOT_SEED)
    ka, kb = sorted(A), sorted(B)
    point = stat(clusters, ka, kb)
    reps = sorted(stat([rng.choice(clusters) for _ in clusters],
                       [rng.choice(ka) for _ in ka],
                       [rng.choice(kb) for _ in kb]) for _ in range(BOOT_REPS))
    lo, hi = reps[int(0.025 * BOOT_REPS)], reps[int(0.975 * BOOT_REPS) - 1]
    return point, lo, hi, (lo > 0) == (hi > 0)


HEAD = '%% Generated by tools/make_paper_tables.py -- do not edit by hand.\n'

def paired_row(opname, means):
    """One paired-table row: value plus change-from-zero-shot, ours bolded
    where it has the row's lowest rate."""
    base = means[0]
    cs = []
    for i, m in enumerate(means):
        if m != m:
            cs.append('--')
        elif i == 0 or base != base:
            cs.append('%.2f' % m)
        else:
            # a change that rounds to zero prints as +0.00, never -0.00
            cs.append(('%.2f ($%+.2f$)' % (m, m - base)).replace('$-0.00$', '$+0.00$'))
    finite = [m for m in means if m == m]
    if finite and means[-1] == min(finite):
        cs[-1] = '\\textbf{%s}' % cs[-1]
    return '%-22s & %s \\\\' % (opname, ' & '.join(cs))


def paired_blocks(cells, key):
    """Pool-bucketed rows for the paired tables, each pool closed by its
    unweighted average over the listed operators."""
    pools, order_pools = {}, []
    for split, opname in PAIRED_ORDER:
        pool = 'MBPP+' if split.startswith('mbpp') else 'CodeCriticBench'
        if pool not in pools:
            pools[pool] = []
            order_pools.append(pool)
        means = [agg(cells, judge, split, key)[0] for judge, _ in JUDGE_LABEL]
        pools[pool].append((opname, means))
    lines = []
    for pool in order_pools:
        lines.append('\\multicolumn{6}{c}{\\emph{%s}} \\\\' % pool)
        for opname, means in pools[pool]:
            lines.append(paired_row(opname, means))
        avg = []
        for i in range(len(JUDGE_LABEL)):
            vals = [m[i] for _, m in pools[pool] if m[i] == m[i]]
            avg.append(sum(vals) / len(vals) if vals else float('nan'))
        lines.append(paired_row(r'\emph{average}', avg))
    return '\n'.join(lines)


# One row per rewrite operator, in the operator table's order, so the paired
# tables correspond one-to-one with the operator inventory. The held-out pool
# of the trained operators is split by each family's cf_transform.
PAIRED_ORDER = [('testfam_comment', 'comment insertion'),
                ('testfam_format', 'reformatting'),
                ('identfam', 'generic renaming'),
                ('docfam', 'docstring insertion'),
                ('mbpp_identfam', 'generic renaming'),
                ('mbpp_docfam', 'docstring insertion'),
                ('mbpp_synfam', 'synonym renaming')]


def split_testfam_by_operator(cells, fams, root):
    """Inject testfam_comment / testfam_format pseudo-splits.

    The 112 held-out families of the trained operators live in one prediction
    split; the paired tables report them per operator, so the family objects
    are partitioned by the builder's cf_transform tag and re-aggregated.
    """
    opmap = {}
    path = os.path.join(root, 'data/processed/codecritic_scoring/cf/test_rows.jsonl')
    for r in load_jsonl(path):
        if r.get('cf_family_id') is not None and r.get('cf_transform'):
            opmap[r['cf_family_id']] = r['cf_transform']
    for j, s, sp in [k for k in list(fams) if k[2] == 'testfam']:
        for op, tag in (('comment', 'testfam_comment'),
                        ('format', 'testfam_format')):
            sub = {f: r for f, r in fams[(j, s, 'testfam')].items()
                   if opmap.get(f) == op}
            fams[(j, s, tag)] = sub
            cells[(j, s, tag)] = family_stats(sub)


def table_paired_fa(cells, fams, out):
    """The mirror of the paired-FR table, in full.

    The manuscript stated in prose that no false-acceptance contrast is clear of
    zero; a reviewer cannot inspect a sentence. Same layout, same bootstrap,
    same intervals, so the two directions can be read side by side.
    """
    body = paired_blocks(cells, 'fa')
    open(os.path.join(out, 'sft_paired_fa.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table*}[t]
\centering\setlength{\tabcolsep}{2.5pt}{\small
\begin{tabular}{lccccc}
\toprule
& \multicolumn{5}{c}{paired FA (\%) $\downarrow$} \\
\cmidrule(lr){2-6}
Rewrite operator & \base{} & \sajacv{} & \sft{} & \csft{} & \ours{} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Paired false acceptance (\%), the mirror of the FR table; parentheses give the change from \base{}.}
\label{tab:pairedfa}
\end{table*}
""")


def table_operator_gap(cells, fams, out):
    """Which operator you probe with decides whether you see bias at all."""
    grid = []
    for judge, label in JUDGE_LABEL:
        cs = []
        for split in ('testfam', 'docfam', 'identfam'):
            m, sd, n = agg(cells, judge, split, 'fr')
            cs.append((m, fmt(m, sd, 2, n)))
        g = boot_split_diff(fams, judge, 'identfam', 'testfam')
        ci = ('$%+.2f$ [$%+.2f$, $%+.2f$]%s'
              % (g[0], g[1], g[2], '') if g else '--')
        grid.append((label, cs, ci))
    rows = []
    for label, cs, ci in grid:
        texts = [t for _, t in cs]
        if label == grid[-1][0]:
            for c, (m, t) in enumerate(cs):
                col = [r[1][c][0] for r in grid if r[1][c][0] == r[1][c][0]]
                if col and m == min(col):
                    texts[c] = '\\textbf{%s}' % t
        rows.append('%-10s & %s \\\\' % (label, ' & '.join(texts + [ci])))
    body = '\n'.join(rows)
    open(os.path.join(out, 'sft_operator_gap.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table*}[t]
\centering{\small
\begin{tabular}{lcccc}
\toprule
& \multicolumn{3}{c}{paired FR (\%) by rewrite operator $\downarrow$} & \\
\cmidrule(lr){2-4}
Judge & comment / format & docstring & generic renaming & renaming $-$ comment (95\% CI) \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Paired FR by operator, with the renaming$-$comment gap and its interval.}
\label{tab:opgap}
\end{table*}
""")


def table_main(cells, out):
    # one discrimination column and one reliability column per benchmark;
    # the last element of each spec is the direction a bold "best" follows.
    # Baselines carry their citations here, the paper's headline table.
    MAIN_LABEL = [
        ('base',          r'\base{}~\cite{hui2024qwen25coder}'),
        ('saja_cv',       r'\sajacv{}~\cite{kola2026saja}'),
        ('sft',           r'\sft{}~\cite{zhang2025codecriticbench}'),
        ('continued_sft', r'\csft{}~\cite{gururangan2020dontstop}'),
        ('aug_sft',       r'\ours{}'),
    ]
    cols = (('test', 'bacc', 2, max), ('testfam', 'allfour', 2, max),
            ('mbpp_confirm', 'bacc', 2, max), ('mbpp_identfam', 'fr', 2, min),
            ('humaneval', 'bacc', 2, max), ('humaneval', 'far', 2, min))
    grid = []
    for judge, label in MAIN_LABEL:
        cs = []
        for split, key, d, _ in cols:
            m, sd, n = agg(cells, judge, split, key)
            cs.append((m, fmt(m, sd, d, n)))
        grid.append((label, cs))
    best = []
    for c, (_, _, _, pick) in enumerate(cols):
        vals = [r[1][c][0] for r in grid if r[1][c][0] == r[1][c][0]]
        best.append(pick(vals) if vals else float('nan'))
    rows = []
    for label, cs in grid:
        cells_out = [('\\textbf{%s}' % t) if m == best[c] else t
                     for c, (m, t) in enumerate(cs)]
        rows.append('%-10s & %s \\\\' % (label, ' & '.join(cells_out)))
    body = '\n'.join(rows)
    open(os.path.join(out, 'sft_main.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table*}[t]
\centering\setlength{\tabcolsep}{3.5pt}{\small
\begin{tabular}{lcccccc}
\toprule
& \multicolumn{2}{c}{CodeCriticBench} & \multicolumn{2}{c}{MBPP+} & \multicolumn{2}{c}{HumanEval+} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Judge & BAcc $\uparrow$ & consistency $\uparrow$ & BAcc $\uparrow$ & renaming FR $\downarrow$ & BAcc $\uparrow$ & FPR $\downarrow$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Core results (\%), seed means; best per column in bold.}
\label{tab:main}
\end{table*}
""")


def table_paired(cells, fams, out):
    body = paired_blocks(cells, 'fr')
    open(os.path.join(out, 'sft_paired.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table*}[t]
\centering\setlength{\tabcolsep}{2.5pt}{\small
\begin{tabular}{lccccc}
\toprule
& \multicolumn{5}{c}{paired FR (\%) $\downarrow$} \\
\cmidrule(lr){2-6}
Rewrite operator & \base{} & \sajacv{} & \sft{} & \csft{} & \ours{} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Paired false rejection (\%); parentheses give the change from \base{}.}
\label{tab:paired}
\end{table*}
""")


def table_unseen(cells, fams, out):
    grid = []
    for judge, label in JUDGE_LABEL:
        cs = []
        for split in ('identfam', 'docfam', 'mbpp_identfam', 'mbpp_docfam'):
            m, sd, n = agg(cells, judge, split, 'allfour')
            cs.append((m, fmt(m, sd, 2, n)))
        grid.append((label, cs))
    rows = []
    for label, cs in grid:
        texts = [t for _, t in cs]
        if label == grid[-1][0]:
            for c, (m, t) in enumerate(cs):
                col = [r[1][c][0] for r in grid if r[1][c][0] == r[1][c][0]]
                if col and m == max(col):
                    texts[c] = '\\textbf{%s}' % t
        rows.append('%-10s & %s \\\\' % (label, ' & '.join(texts)))
    body = '\n'.join(rows)
    open(os.path.join(out, 'sft_unseen.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table}[t]
\centering\setlength{\tabcolsep}{3pt}{\small
\begin{tabular}{lcccc}
\toprule
& \multicolumn{4}{c}{consistency (\%) $\uparrow$} \\
\cmidrule(lr){2-5}
& \multicolumn{2}{c}{CodeCriticBench} & \multicolumn{2}{c}{MBPP+} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Judge & ident. & docstr. & ident. & docstr. \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Family consistency (\%) under operators never used in
training.}
\label{tab:unseen}
\end{table}
""")


def table_ablation(cells, out):
    # Plain seed means, like the decompose table; run counts per arm live in
    # the artifact and the single-seed composition arms are named in
    # Limitations, so the cells stay uncluttered.
    grid = []
    dirs = (max, min, max, min, max)
    for judge, label in ABLATION_LABEL:
        cs = []
        for split, key in (('test', 'bacc'), ('test', 'far'),
                           ('testfam', 'allfour'), ('identfam', 'fr'),
                           ('humaneval', 'bacc')):
            m, sd, n = agg(cells, judge, split, key)
            cs.append((m, fmt(m, sd, 2, 1)))
        grid.append((label, cs))
    rows = []
    for i, (label, cs) in enumerate(grid):
        texts = [t for _, t in cs]
        # bold the full method only where it beats every arm
        if i == 0:
            for c, (m, t) in enumerate(cs):
                col = [r[1][c][0] for r in grid if r[1][c][0] == r[1][c][0]]
                if col and m == dirs[c](col):
                    texts[c] = '\\textbf{%s}' % t
        rows.append('%-28s & %s \\\\' % (label, ' & '.join(texts)))
    note = 'Seed means. The $-$ mutants and $-$ rewrites rows use 1 seed.'
    body = '\n'.join(rows)
    # table*, not table: six columns overran the 243pt single column by 140pt
    # and spilled into the neighbouring one, and every cell gains a standard
    # deviation once the extra ablation seeds land
    _write_ablation(out, body, note)


def table_canon(cells, out):
    if not any(sp == 'canonidentfam' for (_, _, sp) in cells):
        return
    grid = []
    for judge, label in (('base', r'\base{}'),
                         ('continued_sft', r'\csft{}'),
                         ('aug_sft', r'\ours{}')):
        for prefix, tag in (('', label), ('canon', r'\quad + normalize')):
            cs = []
            for split, key in (('identfam', 'fr'), ('mbpp_identfam', 'fr'),
                               ('testfam', 'fr'), ('test', 'bacc'),
                               ('humaneval', 'bacc')):
                m, sd, n = agg(cells, judge, prefix + split, key)
                cs.append((m, fmt(m, sd, 1, n)))
            grid.append((tag, judge, prefix, cs))
    dirs = (min, min, min, max, max)
    rows = []
    for tag, judge, prefix, cs in grid:
        texts = [t for _, t in cs]
        # bold the plain \ours{} row only where it beats every listed row
        if judge == 'aug_sft' and prefix == '':
            for c, (m, t) in enumerate(cs):
                col = [r[3][c][0] for r in grid if r[3][c][0] == r[3][c][0]]
                if col and m == dirs[c](col):
                    texts[c] = '\\textbf{%s}' % t
        rows.append('%-24s & %s \\\\' % (tag, ' & '.join(texts)))
    body = '\n'.join(rows)
    open(os.path.join(out, 'sft_canon.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table}[t]
\centering\setlength{\tabcolsep}{2pt}{\small
\begin{tabular}{lccccc}
\toprule
& \multicolumn{3}{c}{paired FR $\downarrow$} & \multicolumn{2}{c}{BAcc $\uparrow$} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
Judge & ident. & MBPP+ id. & style & test & HE+ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Candidates normalized before judging; normalized trained rows are
single runs.}
\label{tab:canon}
\end{table}
""")


def _write_ablation(out, body, note):
    open(os.path.join(out, 'sft_ablation.tex'), 'w', encoding='utf-8').write(
        (HEAD + r"""\begin{table}[t]
\centering\setlength{\tabcolsep}{2pt}{\small
\begin{tabular}{lccccc}
\toprule
& \multicolumn{2}{c}{test} & families & ident. & HE+ \\
\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-5}\cmidrule(lr){6-6}
Variant & BAcc $\uparrow$ & FPR $\downarrow$ & consist.\ $\uparrow$ & FR $\downarrow$ & BAcc $\uparrow$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{One component removed per arm at the fixed budget.
ABLSEEDNOTE}
\label{tab:ablation}
\end{table}
""").replace('ABLSEEDNOTE', note))


def table_scale(cells, out):
    # column order must match the header: BAcc test / HE+, all-four
    # families / MBPP+ id.; both scale blocks share it
    COLS = (('test', 'bacc'), ('humaneval', 'bacc'),
            ('testfam', 'allfour'), ('mbpp_identfam', 'allfour'))

    def block(labels):
        grid = []
        for judge, label in labels:
            cs = []
            for split, key in COLS:
                m, sd, n = agg(cells, judge, split, key)
                cs.append((m, fmt(m, sd, 2, n)))
            grid.append((label, cs))
        got = []
        for label, cs in grid:
            texts = [t for _, t in cs]
            # every column is higher-better; bold ours only where it wins
            if label == grid[-1][0]:
                for c, (m, t) in enumerate(cs):
                    col = [r[1][c][0] for r in grid if r[1][c][0] == r[1][c][0]]
                    if col and m == max(col):
                        texts[c] = '\\textbf{%s}' % t
            got.append('%-18s & %s \\\\' % (label, ' & '.join(texts)))
        return got

    rows = block(SCALE_LABEL)
    # the 14B block appears once its run lands; same columns, same convention
    if any(j == 'q14_aug_sft' for (j, _, _) in cells):
        rows.append(r'\midrule')
        rows += block((('q14_base', 'zero-shot (14B)'),
                       ('q14_saja_cv', r'\sajacv{} (14B)'),
                       ('q14_sft', r'\sft{} (14B)'),
                       ('q14_continued_sft', r'\csft{} (14B)'),
                       ('q14_aug_sft', r'\ours{} (14B)')))
    body = '\n'.join(rows)
    open(os.path.join(out, 'sft_scale.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table}[t]
\centering\setlength{\tabcolsep}{2.5pt}{\small
\begin{tabular}{lcccc}
\toprule
& \multicolumn{2}{c}{BAcc (\%) $\uparrow$} & \multicolumn{2}{c}{consistency (\%) $\uparrow$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Judge & test & HE+ & families & MBPP+ id. \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Scale checks at 3B and 14B, single seed each.}
\label{tab:scale}
\end{table}
""")


def table_decompose(cells, out):
    """All-four split into its correct-pair and error-pair halves.

    Answers the conflation objection with data: if the all-four gain were
    mutant detection on a familiar error class, the error-pair column would
    move; it starts high for every judge and barely moves, while the
    correct-pair column carries the gain.
    """
    POOLS = [('testfam', 'comment/format (CCB)'),
             ('docfam', 'docstring (CCB)'), ('identfam', 'renaming (CCB)'),
             ('mbpp_docfam', 'docstring (MBPP+)'),
             ('mbpp_identfam', 'renaming (MBPP+)')]
    rows = []
    for split, label in POOLS:
        cs = []
        for key in ('cpair', 'epair'):
            tri = []
            for judge in ('base', 'saja_cv', 'continued_sft', 'aug_sft'):
                m, sd, n = agg(cells, judge, split, key)
                tri.append((m, fmt(m, sd, 2, 1)))
            texts = [t for _, t in tri]
            # bold our judge only where it is the best of its three
            finite = [m for m, _ in tri if m == m]
            if finite and tri[-1][0] == max(finite):
                texts[-1] = '\\textbf{%s}' % texts[-1]
            cs.extend(texts)
        rows.append('%-26s & %s \\\\' % (label, ' & '.join(cs)))
    body = '\n'.join(rows)
    open(os.path.join(out, 'sft_decompose.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table*}[t]
\centering\setlength{\tabcolsep}{2.5pt}{\small
\begin{tabular}{lcccccccc}
\toprule
& \multicolumn{4}{c}{correct pair both right (\%) $\uparrow$} & \multicolumn{4}{c}{error pair both right (\%) $\uparrow$} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Family pool & \base{} & \sajacv{} & \csft{} & \ours{} & \base{} & \sajacv{} & \csft{} & \ours{} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{All-four decomposed by pair, seed means.}
\label{tab:decompose}
\end{table*}
""")


def table_backbone_main(cells, out):
    """The Llama block alone, for the main text; the full table stays in the
    supplementary."""
    if not any(j == 'lm_aug_sft' for (j, _, _) in cells):
        return False
    # The renaming-FR column is a null result on this backbone; the full
    # per-metric breakdown, FR included, is the supplement's tab:backbone.
    COLS = (('testfam', 'allfour', max),
            ('humaneval', 'bacc', max), ('humaneval', 'far', min))
    grid = []
    for stage, slabel in BACKBONE_STAGE:
        judge = 'lm_%s' % stage
        grid.append((slabel, [agg(cells, judge, split, key)[0]
                              for split, key, _ in COLS]))
    best = [pick(r[1][c] for r in grid if r[1][c] == r[1][c])
            for c, (_, _, pick) in enumerate(COLS)]
    rows = []
    for slabel, ms in grid:
        ours = slabel == grid[-1][0]
        cs = [('\\textbf{%.2f}' % m) if (ours and m == best[c])
              else ('%.2f' % m) for c, m in enumerate(ms)]
        rows.append('%-12s & %s \\\\' % (slabel, ' & '.join(cs)))
    body = '\n'.join(rows)
    open(os.path.join(out, 'sft_backbone_main.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table}[t]
\centering\setlength{\tabcolsep}{3pt}{\small
\begin{tabular}{lccc}
\toprule
& families & \multicolumn{2}{c}{HE+} \\
\cmidrule(lr){2-2}\cmidrule(lr){3-4}
Judge & consistency $\uparrow$ & BAcc $\uparrow$ & FPR $\downarrow$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{The full pipeline rerun on Llama-3.1-8B-Instruct.}
\label{tab:lmfam}
\end{table}
""")
    return True


def table_direction(cells, out):
    """Both directions of the correct-pair flip, per operator pool.

    The analysis argues from the asymmetry: comment/format flips are roughly
    two-way while renaming flips are one-way. The prose quotes the zero-shot
    numbers; this table carries all four judges so the claim is checkable.
    """
    DLABEL = [
        ('base', r'\base{}~\cite{hui2024qwen25coder}'),
        ('saja_cv', r'\sajacv{}~\cite{kola2026saja}'),
        ('sft', r'\sft{}~\cite{zhang2025codecriticbench}'),
        ('continued_sft', r'\csft{}~\cite{gururangan2020dontstop}'),
        ('aug_sft', r'\ours{}'),
    ]
    grid = []
    for judge, label in DLABEL:
        cs = []
        for split in ('testfam', 'identfam', 'mbpp_identfam'):
            for key in ('fr', 'rev'):
                m, sd, n = agg(cells, judge, split, key)
                cs.append((m, fmt(m, sd, 2, n)))
        grid.append((label, cs))
    # bold the best judge in every column, whoever it is
    ncol = len(grid[0][1])
    best = []
    for c in range(ncol):
        col = [r[1][c][0] for r in grid if r[1][c][0] == r[1][c][0]]
        best.append(min(col) if col else float('nan'))
    rows = []
    for label, cs in grid:
        texts = [('\\textbf{%s}' % t) if m == best[c] else t
                 for c, (m, t) in enumerate(cs)]
        rows.append('%-10s & %s \\\\' % (label, ' & '.join(texts)))
    body = '\n'.join(rows)
    open(os.path.join(out, 'sft_direction.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table*}[t]
\centering\setlength{\tabcolsep}{2.5pt}{\small
\begin{tabular}{lcccccc}
\toprule
& \multicolumn{2}{c}{comment/format (CCB)} & \multicolumn{2}{c}{renaming (CCB)} & \multicolumn{2}{c}{renaming (MBPP+)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Judge & FR $\downarrow$ & reverse $\downarrow$ & FR $\downarrow$ & reverse $\downarrow$ & FR $\downarrow$ & reverse $\downarrow$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Both directions of the correct-pair flip (\%).}
\label{tab:direction}
\end{table*}
""")


# OpenCoder-1.5B ran the same pipeline and collapsed to near-universal
# acceptance in every arm; the supplement reports that boundary in prose
# and the artifact carries its predictions, so the table shows Llama alone.
BACKBONE_LABEL = [
    ('lm', 'Llama-3.1-8B-Instruct'),
]
BACKBONE_STAGE = [
    ('base', 'zero-shot'),
    ('saja_cv', r'\sajacv{}'),
    ('sft', r'\sft{}'),
    ('continued_sft', r'\csft{}'),
    ('aug_sft', r'\ours{}'),
]


def table_backbone(cells, out):
    """Family-diversity check: the full pipeline on two non-Qwen backbones.

    Written only when the predictions exist, so the build does not grow a table
    of dashes while the runs are still on the GPU. The invalid column is
    load-bearing: the small backbone emits no parseable verdict zero-shot, and
    a reader must see that rather than a mysteriously low accuracy.
    """
    have = [(s, l) for s, l in BACKBONE_LABEL
            if any(j == s + '_aug_sft' for (j, _, _) in cells)]
    if not have:
        return False
    rows = []
    dirs = (min, max, min, max, min)
    for short, blabel in have:
        rows.append(r'\multicolumn{6}{c}{\emph{%s}} \\' % blabel)
        grid = []
        for stage, slabel in BACKBONE_STAGE:
            judge = '%s_%s' % (short, stage)
            cs = []
            for split, key in (('test', 'invalid'), ('testfam', 'allfour'),
                               ('identfam', 'fr'), ('humaneval', 'bacc'),
                               ('humaneval', 'far')):
                m, sd, n = agg(cells, judge, split, key)
                cs.append((m, fmt(m, sd, 2, n)))
            grid.append((slabel, cs))
        for slabel, cs in grid:
            texts = [t for _, t in cs]
            # bold ours only where it is the best of its backbone block
            if slabel == grid[-1][0]:
                for c, (m, t) in enumerate(cs):
                    col = [r[1][c][0] for r in grid if r[1][c][0] == r[1][c][0]]
                    if col and m == dirs[c](col):
                        texts[c] = '\\textbf{%s}' % t
            rows.append('\\quad %-12s & %s \\\\' % (slabel, ' & '.join(texts)))
    body = '\n'.join(rows)
    open(os.path.join(out, 'sft_backbone.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table}[t]
\centering\setlength{\tabcolsep}{2pt}{\small
\begin{tabular}{lccccc}
\toprule
& test & families & ident. & \multicolumn{2}{c}{HE+} \\
\cmidrule(lr){2-2}\cmidrule(lr){3-3}\cmidrule(lr){4-4}\cmidrule(lr){5-6}
Judge & invalid $\downarrow$ & consist.\ $\uparrow$ & FR $\downarrow$ & BAcc $\uparrow$ & FPR $\downarrow$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Two backbones outside the main family, full pipeline, single seed;
invalid = rows with no parseable verdict.}
\label{tab:backbone}
\end{table}
""")
    return True


def table_phenomenon(cells, out):
    """The contrast the Results section opens on: fine-tuning raises FR."""
    rows = []
    for judge, label in JUDGE_LABEL:
        cs = []
        for split, key in (('devfam', 'fr'), ('testfam', 'fr'),
                           ('devfam', 'allfour'), ('testfam', 'allfour')):
            m, sd, n = agg(cells, judge, split, key)
            cs.append(fmt(m, sd, 2, n))
        rows.append('%-10s & %s \\\\' % (label, ' & '.join(cs)))
    body = '\n'.join(rows)
    open(os.path.join(out, 'sft_phenomenon.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table}[t]
\centering\setlength{\tabcolsep}{2.5pt}{\small
\begin{tabular}{lcccc}
\toprule
& \multicolumn{2}{c}{paired FR (\%) $\downarrow$} & \multicolumn{2}{c}{consistency (\%) $\uparrow$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Judge & dev & test & dev & test \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Paired FR and family consistency on the \emph{trained} operators.}
\label{tab:phenomenon}
\end{table}
""")


def load_fourbit(root):
    """The earlier 4-bit NF4 pass, retained as a quantization sensitivity check.

    It covers six splits and the four 7B judges only, so it answers the narrow
    question a reviewer actually asks -- would a cheaper decode have changed the
    ranking -- rather than pretending to be a second full study.
    """
    resdir = os.path.join(root, 'results/codecritic_scoring/cf/aug_sft_multiseed')
    cfgdir = os.path.join(root, 'experiments/configs/multiseed')
    if not os.path.isdir(resdir):
        return {}
    cells, inputs = {}, {}
    for name in sorted(os.listdir(resdir)):
        if not name.endswith('_predictions.jsonl'):
            continue
        tag = name[: -len('_predictions.jsonl')]
        parsed = parse_tag(tag)
        if parsed is None:
            continue
        judge, seed, split = parsed
        try:
            ipath = config_input(cfgdir, tag)
        except (OSError, KeyError):
            continue
        if ipath not in inputs:
            inputs[ipath] = load_jsonl(os.path.join(root, ipath))
        try:
            rows = join(load_jsonl(os.path.join(resdir, name)), inputs[ipath], tag)
        except ValueError:
            continue
        cell = endpoint_stats(rows)
        if split in FAMILY_SPLITS:
            cell.update(family_stats(families(rows)))
        cells[(judge, seed, split)] = cell
    # SAJA-CV applied unchanged to the 4-bit Base scores, mirroring the BF16
    # convention: predictions in a saja_cv subdirectory, inputs from Base.
    sajadir = os.path.join(resdir, 'saja_cv')
    if os.path.isdir(sajadir):
        for name in sorted(os.listdir(sajadir)):
            if not name.endswith('_predictions.jsonl'):
                continue
            split = name[len('saja_cv_'): -len('_predictions.jsonl')]
            tag = 'base_seedna_%s' % split
            try:
                ipath = config_input(cfgdir, tag)
            except (OSError, KeyError):
                continue
            if ipath not in inputs:
                inputs[ipath] = load_jsonl(os.path.join(root, ipath))
            try:
                rows = join(load_jsonl(os.path.join(sajadir, name)),
                            inputs[ipath], tag)
            except ValueError:
                continue
            cell = endpoint_stats(rows)
            if split in FAMILY_SPLITS:
                cell.update(family_stats(families(rows)))
            cells[('saja_cv', 'na', split)] = cell
    return cells


def table_quant(cells, q4, out):
    if not q4:
        return
    grid = []
    for judge, label in JUDGE_LABEL:
        cs = []
        for src in (cells, q4):
            for split, key in (('test', 'bacc'), ('testfam', 'allfour')):
                m, sd, n = agg(src, judge, split, key)
                cs.append((m, fmt(m, sd, 2, n)))
        grid.append((label, cs))
    rows = []
    for label, cs in grid:
        texts = [t for _, t in cs]
        if label == grid[-1][0]:
            for c, (m, t) in enumerate(cs):
                col = [r[1][c][0] for r in grid if r[1][c][0] == r[1][c][0]]
                if col and m == max(col):
                    texts[c] = '\\textbf{%s}' % t
        rows.append('%-10s & %s \\\\' % (label, ' & '.join(texts)))
    body = '\n'.join(rows)
    # table*: two protocol groups of mean+-sd columns overflow a single column
    open(os.path.join(out, 'sft_quant.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table*}[t]
\centering{\small
\begin{tabular}{lcccc}
\toprule
& \multicolumn{2}{c}{BF16} & \multicolumn{2}{c}{4-bit NF4} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Judge & BAcc $\uparrow$ & consistency $\uparrow$ & BAcc $\uparrow$ & consistency $\uparrow$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{The BF16 protocol against 4-bit NF4 on the endpoint and held-out
families; all other results use BF16.}
\label{tab:quant}
\end{table*}
""")


# Filled in by main() before macros() runs; the 4-bit pass is optional and
# an empty dict simply renders its macros as dashes.
FOURBIT = {}

# Filled in by main() before macros() runs; boot_endpoint reads rows from disk
# and needs the paths the run was invoked with.
MACRO_ROOT = 'results'
MACRO_CFG = 'results/experiments/configs/bf16'

# Overall scores for the family drawn in Figure 1, filled in by main().
FIGONE = {}
FIG_FAMILY_PREFIX = 'mbppx:0728:'


def load_figure_one(root, cfgdir):
    """The two overall scores the motivation caption quotes."""
    tag = 'base_seedna_mbpp_identfam'
    path = os.path.join(root, 'results/codecritic_scoring/cf/bf16_study',
                        '%s_predictions.jsonl' % tag)
    if not os.path.exists(path):
        return {}
    rows = join(load_jsonl(path),
                load_jsonl(os.path.join(root, config_input(cfgdir, tag))), tag)
    got = {}
    for pred, inp in rows:
        if str(inp.get('cf_family_id', '')).startswith(FIG_FAMILY_PREFIX):
            got[inp['cf_role']] = pred.get('predicted_overall_score')
    if 'correct_canonical' in got and 'correct_surface' in got:
        return {'family': (got['correct_canonical'], got['correct_surface'])}
    return {}


def table_multiling(cells, out):
    """The repository-patch pool, where every judge lands on chance."""
    if not any(k[2] == 'multiling' for k in cells):
        return
    rows = []
    for judge, label in JUDGE_LABEL:
        if judge == 'saja_cv':
            continue
        cs = []
        for key in ('bacc', 'tpr', 'far', 'invalid'):
            m, sd, n = agg(cells, judge, 'multiling', key)
            cs.append(fmt(m, sd, 2, n))
        rows.append('%-10s & %s \\\\' % (label, ' & '.join(cs)))
    body = '\n'.join(rows)
    # table*: five columns of mean+-sd entries overflow the single column even
    # at tight tabcolsep, and a truncated table reads as a rendering failure
    open(os.path.join(out, 'sft_multiling.tex'), 'w', encoding='utf-8').write(
        HEAD + r"""\begin{table*}[t]
\centering{\small
\begin{tabular}{lcccc}
\toprule
Judge & BAcc (\%) & accept correct & accept incorrect & invalid \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Repository-level patch judging across eight languages, 1{,}589
candidate patches over 41 projects. Every judge sits at chance, including the
zero-shot one, and the fine-tuned judges reach it by rejecting almost
everything. The pool differs from training in two ways at once, the unit of
judgment and the language, so it bounds the claim without saying which change is
responsible. Only one row exceeds the input budget, so truncation is not the
explanation.}
\label{tab:multiling}
\end{table*}
""")


def macros(cells, fams, out):
    """\\newcommand for every number the prose quotes."""
    # A dict, not a list: several quantities are requested by more than one
    # caller below and a repeated \newcommand is a LaTeX error, not a warning.
    L = {}

    def put(name, value):
        # TeX control sequences are letters only. A digit ends the name
        # and the remainder becomes typeset text, which surfaces far away
        # as "Missing \begin{document}".
        assert name.isalpha(), 'macro name must be letters only: %r' % name
        L[name] = value

    def num(name, judge, split, key, d=2, sd=False):
        m, s, n = agg(cells, judge, split, key)
        put(name, '--' if m != m else ('%.*f' % (d, m)))
        if sd:
            put(name + 'SD', '--' if s != s else ('%.*f' % (d, s)))
        return m

    def delta(name, a, b, split, key, d=2):
        """Signed difference of two judges' means, so the prose never subtracts."""
        ma, _, _ = agg(cells, a, split, key)
        mb, _, _ = agg(cells, b, split, key)
        put(name, '--' if (ma != ma or mb != mb) else ('$%+.2f$' % (ma - mb)))

    num('BaseFRtestfam', 'base', 'testfam', 'fr')
    num('BaseFRident', 'base', 'identfam', 'fr')
    num('BaseFRmbppident', 'base', 'mbpp_identfam', 'fr')
    # reverse-direction flips on the correct pair: comment/format flips are
    # roughly two-way while renaming flips are one-way, and the analysis
    # section argues from that asymmetry, so both directions must be macros
    num('BaseRevTestfam', 'base', 'testfam', 'rev')
    num('BaseRevIdent', 'base', 'identfam', 'rev')
    num('BaseRevMbppIdent', 'base', 'mbpp_identfam', 'rev')
    num('AugRevIdent', 'aug_sft', 'identfam', 'rev', sd=True)
    num('CsftRevIdent', 'continued_sft', 'identfam', 'rev', sd=True)
    num('AugFRident', 'aug_sft', 'identfam', 'fr', sd=True)
    num('AugFRmbppident', 'aug_sft', 'mbpp_identfam', 'fr', sd=True)
    num('CsftFRident', 'continued_sft', 'identfam', 'fr', sd=True)
    num('SftFRident', 'sft', 'identfam', 'fr', sd=True)

    for tag, judge in (('Base', 'base'), ('Sft', 'sft'),
                       ('Csft', 'continued_sft'), ('Aug', 'aug_sft')):
        num(tag + 'BAccTest', judge, 'test', 'bacc', sd=True)
        num(tag + 'BAccMbpp', judge, 'mbpp_confirm', 'bacc', sd=True)
        num(tag + 'BAccHE', judge, 'humaneval', 'bacc', sd=True)
        num(tag + 'FarHE', judge, 'humaneval', 'far', sd=True)
        num(tag + 'AllFour', judge, 'testfam', 'allfour', sd=True)
        num(tag + 'TPRtest', judge, 'test', 'tpr', sd=True)

    # acceptance of correct code measured inside families, which is the quantity
    # the abstract quotes; the endpoint TPR is a different population
    for tag, judge in (('Base', 'base'), ('Sft', 'sft'),
                       ('Csft', 'continued_sft'), ('Aug', 'aug_sft')):
        num(tag + 'TPRtestfam', judge, 'testfam', 'tpr', sd=True)
        num(tag + 'FarTestfam', judge, 'testfam', 'far', sd=True)
        num(tag + 'FRtestfam', judge, 'testfam', 'fr', sd=True)
        num(tag + 'AllFourIdent', judge, 'identfam', 'allfour', sd=True)
        num(tag + 'AllFourMbppIdent', judge, 'mbpp_identfam', 'allfour', sd=True)
        num(tag + 'FarTest', judge, 'test', 'far', sd=True)

    delta('DeltaBAccTestAugCsft', 'aug_sft', 'continued_sft', 'test', 'bacc')
    delta('DeltaBAccMbppAugCsft', 'aug_sft', 'continued_sft', 'mbpp_confirm', 'bacc')
    delta('DeltaBAccHEAugCsft', 'aug_sft', 'continued_sft', 'humaneval', 'bacc')
    delta('DeltaFarHEAugCsft', 'aug_sft', 'continued_sft', 'humaneval', 'far')
    delta('DeltaBAccTestCsftSft', 'continued_sft', 'sft', 'test', 'bacc')
    delta('DeltaFarTestAugCsft', 'aug_sft', 'continued_sft', 'test', 'far')

    for arm, tag in (('ablation_noanchor', 'NoAnchor'),
                     ('ablation_noinvariance', 'NoInv'),
                     ('ablation_nofamily', 'NoFam'),
                     ('ablation_nomutant', 'NoMutant'),
                     ('ablation_norewrite', 'NoRewrite')):
        num(tag + 'FarTest', arm, 'test', 'far')
        num(tag + 'AllFour', arm, 'testfam', 'allfour')
        num(tag + 'FRident', arm, 'identfam', 'fr')
        num(tag + 'BAccTest', arm, 'test', 'bacc')

    for m3, tag in (('q3b_sft', 'ThreeBSft'), ('q3b_continued_sft', 'ThreeBCsft'),
                    ('q3b_aug_sft', 'ThreeBAug')):
        num(tag + 'AllFour', m3, 'testfam', 'allfour')
        num(tag + 'BAccHE', m3, 'humaneval', 'bacc')
        num(tag + 'FarHE', m3, 'humaneval', 'far')

    if any(j == 'q14_aug_sft' for (j, _, _) in cells):
        for j14, tag in (('q14_base', 'FourteenBBase'),
                         ('q14_sft', 'FourteenBSft'),
                         ('q14_continued_sft', 'FourteenBCsft'),
                         ('q14_aug_sft', 'FourteenBAug')):
            num(tag + 'AllFour', j14, 'testfam', 'allfour')
            num(tag + 'FRident', j14, 'identfam', 'fr')
            num(tag + 'BAccHE', j14, 'humaneval', 'bacc')
            num(tag + 'FarHE', j14, 'humaneval', 'far')
            num(tag + 'BAccTest', j14, 'test', 'bacc')
        b = boot(fams, 'testfam', 'q14_aug_sft', 'q14_continued_sft', 'allfour')
        if b:
            put('FourteenBAugVsCsftAllFour', '$%+.2f$' % b[0])
            put('FourteenBAugVsCsftAllFourCI', '[$%+.2f$, $%+.2f$]' % (b[1], b[2]))
    if any(j == 'ds_base' for (j, _, _) in cells):
        num('DsBaseInvalidTest', 'ds_base', 'test', 'invalid')
        num('DsBaseInvalidTestfam', 'ds_base', 'testfam', 'invalid')

    # family-diversity backbones; emitted only once their predictions exist so
    # check_macros keeps flagging genuinely missing numbers elsewhere
    for short, btag in (('oc', 'Oc'), ('lm', 'Lm')):
        if not any(j == short + '_aug_sft' for (j, _, _) in cells):
            continue
        for stage, stag in (('base', 'Base'), ('sft', 'Sft'),
                            ('continued_sft', 'Csft'), ('aug_sft', 'Aug')):
            judge = '%s_%s' % (short, stage)
            num(btag + stag + 'AllFour', judge, 'testfam', 'allfour')
            num(btag + stag + 'FRident', judge, 'identfam', 'fr')
            num(btag + stag + 'BAccHE', judge, 'humaneval', 'bacc')
            num(btag + stag + 'FarHE', judge, 'humaneval', 'far')
            num(btag + stag + 'InvalidTest', judge, 'test', 'invalid')
        b = boot(fams, 'testfam', short + '_aug_sft', short + '_continued_sft',
                 'allfour')
        if b:
            put(btag + 'AugVsCsftAllFour', '$%+.2f$' % b[0])
            put(btag + 'AugVsCsftAllFourCI', '[$%+.2f$, $%+.2f$]' % (b[1], b[2]))
        b = boot(fams, 'identfam', short + '_aug_sft', short + '_continued_sft',
                 'fr')
        if b:
            put(btag + 'AugVsCsftFRident', '$%+.2f$' % b[0])
            put(btag + 'AugVsCsftFRidentCI', '[$%+.2f$, $%+.2f$]' % (b[1], b[2]))

    # Test-time canonicalisation: parse+unparse plus the deterministic generic
    # renaming applied to every candidate before judging. Removing the
    # presentation axis mechanically is the cheapest defence; these macros
    # carry what it costs on the natural-error endpoint and the transfer
    # benchmark. Canonicalised runs are base (seed-free) plus seed-42 for the
    # trained judges.
    if any(sp == 'canonidentfam' for (_, _, sp) in cells):
        for stage, stag in (('base', 'Base'), ('continued_sft', 'Csft'),
                            ('aug_sft', 'Aug')):
            num('Canon' + stag + 'FRident', stage, 'canonidentfam', 'fr')
            num('Canon' + stag + 'FRmbppident', stage,
                'canonmbpp_identfam', 'fr')
            num('Canon' + stag + 'FRtestfam', stage, 'canontestfam', 'fr')
            num('Canon' + stag + 'AllFour', stage, 'canontestfam', 'allfour')
            num('Canon' + stag + 'BAccTest', stage, 'canontest', 'bacc')
            num('Canon' + stag + 'FarTest', stage, 'canontest', 'far')
            num('Canon' + stag + 'BAccHE', stage, 'canonhumaneval', 'bacc')
            num('Canon' + stag + 'FarHE', stage, 'canonhumaneval', 'far')

    # The synonym-renaming probe: same tasks, same mutants, same gate as the
    # generic pool; only the replacement vocabulary differs. The matched-task
    # generic FR is computed on the synonym pool's task subset so the contrast
    # carries no selection effect, and the base-judge gap gets a paired
    # bootstrap over the shared task clusters.
    try:
        if any(sp == 'mbpp_synfam' for (_, _, sp) in cells):
            num('BaseFRsynfam', 'base', 'mbpp_synfam', 'fr')
            num('AugFRsynfam', 'aug_sft', 'mbpp_synfam', 'fr', sd=True)
            num('CsftFRsynfam', 'continued_sft', 'mbpp_synfam', 'fr', sd=True)
            num('SftFRsynfam', 'sft', 'mbpp_synfam', 'fr', sd=True)
            put('SynFamilies', str(len(fams[('base', 'na', 'mbpp_synfam')])))

            # family ids embed the transform name, so the two pools are
            # matched through the task's group_id carried on the input rows
            def _taskfr(tag):
                pp = os.path.join(MACRO_ROOT,
                    'results/codecritic_scoring/cf/bf16_study/%s_predictions.jsonl' % tag)
                rows = join(load_jsonl(pp),
                            load_jsonl(os.path.join(MACRO_ROOT,
                                                    config_input(MACRO_CFG, tag))), tag)
                byg = {}
                for p, q in rows:
                    g = q.get('group_id')
                    byg.setdefault(g, {})[q.get('cf_role')] = (
                        pred_of(p) == 'Correct')
                out = {}
                for g, roles in byg.items():
                    if len(roles) == 4:
                        out[g] = 1.0 if (roles['correct_canonical']
                                         and not roles['correct_surface']) else 0.0
                return out

            sfr = _taskfr('base_seedna_mbpp_synfam')
            gfr = _taskfr('base_seedna_mbpp_identfam')
            common = sorted(set(sfr) & set(gfr))
            gsub = [gfr[t] for t in common]
            ssub = [sfr[t] for t in common]
            put('BaseFRidentMatched', '%.2f' % (100.0 * sum(gsub) / len(gsub)))
            rng = random.Random(BOOT_SEED)
            diffs = []
            nn = len(common)
            for _ in range(BOOT_REPS):
                idx = [rng.randrange(nn) for _ in range(nn)]
                diffs.append(100.0 * (sum(gsub[i] for i in idx)
                                      - sum(ssub[i] for i in idx)) / nn)
            diffs.sort()
            put('SynGapBase', '$%+.2f$' % (100.0 * (sum(gsub) - sum(ssub)) / nn))
            put('SynGapBaseCI', '[$%+.2f$, $%+.2f$]'
                % (diffs[int(0.025 * BOOT_REPS)], diffs[int(0.975 * BOOT_REPS) - 1]))
    except (OSError, KeyError, ValueError, ZeroDivisionError):
        pass

    # A majority vote over the four seeds is the obvious training-free
    # baseline a reviewer will ask about; it removes noise and keeps the bias,
    # and the numbers proving that are computed here
    try:
        for judge, jtag in (('continued_sft', 'EnsCsft'), ('aug_sft', 'EnsAug')):
            for split, keytag in (('identfam', 'FRident'), ('testfam', 'AllFour'),
                                  ('humaneval', 'BAccHE')):
                per_seed = []
                for seed in ('42', '7', '2027', '3407'):
                    t = '%s_seed%s_%s' % (judge, seed, split)
                    pp = os.path.join(MACRO_ROOT,
                                      'results/codecritic_scoring/cf/bf16_study/%s_predictions.jsonl' % t)
                    per_seed.append(join(load_jsonl(pp),
                                         load_jsonl(os.path.join(MACRO_ROOT,
                                                                 config_input(MACRO_CFG, t))), t))
                ens = []
                for i in range(len(per_seed[0])):
                    votes = sum(pred_of(per_seed[k][i][0]) == 'Correct'
                                for k in range(4))
                    v = 'Correct' if votes >= 3 else 'Error'
                    ens.append(({'predicted_correctness': v, 'parse_valid': True},
                                per_seed[0][i][1]))
                if split == 'humaneval':
                    st = endpoint_stats(ens)
                    put(jtag + 'BAccHE', '%.2f' % st['bacc'])
                    put(jtag + 'FarHE', '%.2f' % st['far'])
                else:
                    fs = family_stats(families(ens))
                    put(jtag + keytag,
                        '%.2f' % (fs['fr'] if keytag == 'FRident' else fs['allfour']))
    except (OSError, KeyError, ValueError):
        pass

    # Which natural errors the method newly accepts, by task difficulty: a
    # reviewer asked, and the answer (they concentrate on hard tasks) is a
    # finding, so it is computed here rather than typed
    try:
        for judge, jtag in (('continued_sft', 'Csft'), ('aug_sft', 'Aug')):
            acc, tot = {}, {}
            for seed in ('42', '7', '2027', '3407'):
                t = '%s_seed%s_test' % (judge, seed)
                pp = os.path.join(MACRO_ROOT,
                                  'results/codecritic_scoring/cf/bf16_study/%s_predictions.jsonl' % t)
                rows = join(load_jsonl(pp),
                            load_jsonl(os.path.join(MACRO_ROOT, config_input(MACRO_CFG, t))), t)
                for p, q in rows:
                    if gold_of(q) != 'Correct':
                        d = {'Meidum': 'Medium'}.get(q.get('difficulty'),
                                                     q.get('difficulty'))
                        tot[d] = tot.get(d, 0) + 1
                        acc[d] = acc.get(d, 0) + (pred_of(p) == 'Correct')
            for d in ('Easy', 'Medium', 'Hard'):
                if tot.get(d):
                    put(jtag + 'FarTest' + d, '%.1f' % (100.0 * acc.get(d, 0) / tot[d]))

        # are the newly accepted natural errors near-misses? a reviewer's
        # hypothesis, answered from the annotated overall scores: they are not
        newly, still = [], []
        for seed in ('42', '7', '2027', '3407'):
            ta = 'aug_sft_seed%s_test' % seed
            tc = 'continued_sft_seed%s_test' % seed
            ra = join(load_jsonl(os.path.join(MACRO_ROOT,
                 'results/codecritic_scoring/cf/bf16_study/%s_predictions.jsonl' % ta)),
                 load_jsonl(os.path.join(MACRO_ROOT, config_input(MACRO_CFG, ta))), ta)
            rc = join(load_jsonl(os.path.join(MACRO_ROOT,
                 'results/codecritic_scoring/cf/bf16_study/%s_predictions.jsonl' % tc)),
                 load_jsonl(os.path.join(MACRO_ROOT, config_input(MACRO_CFG, tc))), tc)
            for (pa, qa), (pc, qc) in zip(ra, rc):
                if gold_of(qa) == 'Correct':
                    continue
                g = qa.get('score')
                if not isinstance(g, (int, float)):
                    continue
                if pred_of(pa) == 'Correct' and pred_of(pc) != 'Correct':
                    newly.append(g)
                elif pred_of(pa) != 'Correct':
                    still.append(g)
        if newly and still:
            put('NewlyAccN', str(len(newly)))
            put('NewlyAccGold', '%.2f' % (sum(newly) / len(newly)))
            put('StillRejGold', '%.2f' % (sum(still) / len(still)))
            put('NewlyAccHiPct', '%.0f' % (100.0 * sum(1 for g in newly if g >= 5) / len(newly)))
            put('StillRejHiPct', '%.0f' % (100.0 * sum(1 for g in still if g >= 5) / len(still)))
    except (OSError, KeyError, ValueError):
        pass

    # The 1.5B SFT judge's HumanEval+ verdicts track the rewrite operator, not
    # the code: correct-role presentations are rejected and mutant presentations
    # accepted almost deterministically. The prose quotes both rates, so they
    # are computed from the predictions like every other number.
    try:
        tag = 'oc_sft_seed123_humaneval'
        pp = os.path.join(MACRO_ROOT,
                          'results/codecritic_scoring/cf/bf16_study/%s_predictions.jsonl' % tag)
        rows = join(load_jsonl(pp),
                    load_jsonl(os.path.join(MACRO_ROOT, config_input(MACRO_CFG, tag))), tag)
        corr = [pred_of(p) == 'Error' for p, q in rows
                if q.get('candidate_variant') in ('canonical', 'comments', 'formatting')]
        mut = [pred_of(p) == 'Correct' for p, q in rows
               if str(q.get('candidate_variant', '')).startswith('mutation')]
        if corr and mut:
            put('OcSftHECorrRej', '%.1f' % (100.0 * sum(corr) / len(corr)))
            put('OcSftHEMutAcc', '%.1f' % (100.0 * sum(mut) / len(mut)))
    except (OSError, KeyError, ValueError):
        pass

    num('SajaBAccTest', 'saja_cv', 'test', 'bacc')
    num('SajaAllFour', 'saja_cv', 'testfam', 'allfour')
    num('SajaFRident', 'saja_cv', 'identfam', 'fr')
    num('SajaMCCTest', 'saja_cv', 'test', 'mcc', d=3)
    num('CsftFRmbppident', 'continued_sft', 'mbpp_identfam', 'fr', sd=True)
    num('SftFRmbppident', 'sft', 'mbpp_identfam', 'fr', sd=True)

    # protocol constants the prose quotes; kept here so the manuscript has one
    # source for them rather than three hand-typed copies
    for judge, tag in (('base', 'Base'), ('sft', 'Sft'),
                       ('continued_sft', 'Csft'), ('aug_sft', 'Aug')):
        m, _, _ = agg(FOURBIT, judge, 'test', 'bacc')
        put(tag + 'BAccTestQFour', '--' if m != m else '%.2f' % m)
        m, _, _ = agg(FOURBIT, judge, 'testfam', 'allfour')
        put(tag + 'AllFourQFour', '--' if m != m else '%.2f' % m)

    # The single case drawn in Figure 1. Read back from the prediction file
    # rather than transcribed: the caption quotes these two numbers, and a
    # hand-typed pair would be the one place in the paper that a rerun could not
    # correct.
    fam = FIGONE.get('family')
    if fam:
        put('BaseFlipScoreA', '%.1f' % fam[0])
        put('BaseFlipScoreB', '%.1f' % fam[1])
    for judge, tag in (('base','Base'),('sft','Sft'),
                       ('continued_sft','Csft'),('aug_sft','Aug')):
        num(tag + 'BAccMultiling', judge, 'multiling', 'bacc', sd=True)
        num(tag + 'TPRMultiling', judge, 'multiling', 'tpr')
        num(tag + 'FarMultiling', judge, 'multiling', 'far')
    put('MultilingRows', '1{,}589')
    put('MultilingRepos', '41')
    put('MultilingLangs', 'eight')
    put('BudgetSteps', '94')
    put('BudgetExposures', '3{,}008')

    for judge, tag in (('base', 'Base'), ('sft', 'Sft'),
                       ('continued_sft', 'Csft'), ('aug_sft', 'Aug')):
        g = boot_split_diff(fams, judge, 'identfam', 'testfam')
        if g:
            put(tag + 'OpGap', '$%+.2f$' % g[0])
            put(tag + 'OpGapCI', '[$%+.2f$, $%+.2f$]' % (g[1], g[2]))
        d = boot_split_diff(fams, judge, 'docfam', 'testfam')
        if d:
            put(tag + 'DocGap', '$%+.2f$' % d[0])
            put(tag + 'DocGapCI', '[$%+.2f$, $%+.2f$]' % (d[1], d[2]))
        # does fine-tuning itself raise FR? reported because it does not
        if judge != 'base':
            for split, st in (('testfam', 'Testfam'), ('devfam', 'Devfam'),
                              ('identfam', 'Ident')):
                b = boot(fams, split, judge, 'base', 'fr')
                if b:
                    put(tag + st + 'VsBaseFR', '$%+.2f$' % b[0])
                    put(tag + st + 'VsBaseFRCI', '[$%+.2f$, $%+.2f$]' % (b[1], b[2]))

    # Endpoint contrasts with paired intervals: the differences Table 1 shows as
    # separate means. The dispersion display invited the reading that +1.16 on
    # the endpoint is established; the interval says whether it is.
    for split, tag in (('test', 'EndTest'), ('mbpp_confirm', 'EndMbpp'),
                       ('humaneval', 'EndHE')):
        r = boot_endpoint(MACRO_ROOT, MACRO_CFG, split, 'aug_sft', 'continued_sft')
        if r:
            put(tag + 'AugCsft', '$%+.2f$' % r[0])
            put(tag + 'AugCsftCI', '[$%+.2f$, $%+.2f$]' % (r[1], r[2]))
            put(tag + 'AugCsftSig', 'yes' if r[3] else 'no')
    r = boot_endpoint(MACRO_ROOT, MACRO_CFG, 'humaneval', 'aug_sft',
                      'continued_sft', metric='far')
    if r:
        put('EndHEFarAugCsft', '$%+.2f$' % r[0])
        put('EndHEFarAugCsftCI', '[$%+.2f$, $%+.2f$]' % (r[1], r[2]))

    # Total disagreement rates, both directions pooled: a reviewer asked for
    # P(can != rew) on correct and on incorrect pairs, which the directional
    # FR/FA figures do not give on their own.
    for split, stag in (('identfam', 'Ident'), ('mbpp_identfam', 'MbppIdent'),
                        ('testfam', 'Testfam')):
        for judge, jtag in (('base', 'Base'), ('sft', 'Sft'),
                            ('continued_sft', 'Csft'), ('aug_sft', 'Aug')):
            for metric, mtag in (('disc', 'DisCorrect'), ('dise', 'DisError')):
                vals = []
                for (j, s, sp) in fams:
                    if j == judge and sp == split:
                        ind = indicators(fams, (j, s, sp), metric)
                        vals.append(100.0 * sum(ind.values()) / len(ind))
                if vals:
                    put(jtag + mtag + stag, '%.2f' % statistics.mean(vals))

    # Per-seed paired deltas for the two headline contrasts, so the reader can
    # see every seed rather than a mean of four.
    def per_seed(judge_a, judge_b, split, metric):
        out = []
        for seed in ('42', '7', '2027', '3407'):
            ka, kb = (judge_a, seed, split), (judge_b, seed, split)
            if ka not in fams or kb not in fams:
                continue
            ia = indicators(fams, ka, metric)
            ib = indicators(fams, kb, metric)
            da = 100.0 * sum(ia.values()) / len(ia)
            db = 100.0 * sum(ib.values()) / len(ib)
            out.append('%+.1f' % (da - db))
        return ', '.join(out)

    put('PerSeedMbppIdentFR', per_seed('aug_sft', 'continued_sft',
                                       'mbpp_identfam', 'fr'))

    def per_seed_endpoint(split, metric='bacc'):
        out = []
        for seed in ('42', '7', '2027', '3407'):
            a = endpoint_cluster_counts(MACRO_ROOT, MACRO_CFG, 'aug_sft', seed, split)
            b = endpoint_cluster_counts(MACRO_ROOT, MACRO_CFG, 'continued_sft', seed, split)
            if not a or not b:
                continue
            def bacc(cnt):
                tp = sum(v[0] for v in cnt.values()); fn = sum(v[1] for v in cnt.values())
                tn = sum(v[2] for v in cnt.values()); fp = sum(v[3] for v in cnt.values())
                return 100.0 * ((tp / (tp + fn) if tp + fn else 0)
                                + (tn / (tn + fp) if tn + fp else 0)) / 2
            out.append('%+.1f' % (bacc(a) - bacc(b)))
        return ', '.join(out)

    put('PerSeedHEBAcc', per_seed_endpoint('humaneval'))

    put('NSeeds', '4')
    put('BootReps', '4{,}000')

    for split, tag in (('identfam', 'Ident'), ('mbpp_identfam', 'MbppIdent'),
                       ('testfam', 'Testfam'), ('docfam', 'Doc'),
                       ('mbpp_docfam', 'MbppDoc'), ('devfam', 'Devfam')):
        for base, btag in (('continued_sft', 'Csft'), ('base', 'Base')):
            # FA as well as FR: the paper states that the false-acceptance side
            # does not move to pay for the false-rejection reduction, and that
            # sentence needs its own interval rather than an assertion
            for metric, mtag in (('fr', 'FR'), ('allfour', 'AF'), ('fa', 'FA')):
                b = boot(fams, split, 'aug_sft', base, metric)
                stem = '%s%s%s' % (tag, btag, mtag)
                if b is None:
                    put(stem, '--'); put(stem + 'CI', '--'); continue
                put(stem, '$%+.2f$' % b[0])
                put(stem + 'CI', '[$%+.2f$, $%+.2f$]' % (b[1], b[2]))
                put(stem + 'Sig', 'yes' if b[3] else 'no')

    # invalid rate across every cell, reported as a protocol fact
    inv = [c['invalid'] for c in cells.values()
           if 'invalid' in c and c['invalid'] == c['invalid']]
    put('InvalidRate', '%.3f' % (sum(inv) / len(inv)) if inv else '--')
    put('NCells', str(len(cells)))

    open(os.path.join(out, 'generated_numbers.tex'), 'w', encoding='utf-8').write(
        '%% Generated by tools/make_paper_tables.py -- do not edit by hand.\n'
        '%% Every number the prose quotes is defined here, so a rerun of the\n'
        '%% analysis propagates into the sentences and not only into the tables.\n'
        + '\n'.join('\\newcommand{\\n%s}{%s}' % kv for kv in sorted(L.items()))
        + '\n')
    return len(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results')
    ap.add_argument('--out', default='tables')
    # The per-question entry points regenerate only the tables their question
    # owns. Loading the predictions dominates the runtime, so this is about
    # showing a reader exactly which files a question rests on, not speed.
    ap.add_argument('--tables', default=None,
                    help='comma-separated table names, e.g. sft_main,'
                         'sft_decompose; default is every table plus the '
                         'macro file the prose quotes')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    want = None
    if args.tables:
        want = {t.strip() for t in args.tables.split(',') if t.strip()}
    cfgdir = os.path.join(args.root, 'experiments/configs/bf16')

    cells, fams, skipped = load_all(args.root, cfgdir)
    split_testfam_by_operator(cells, fams, args.root)
    print('loaded %d cells, %d family sets, %d skipped'
          % (len(cells), len(fams), len(skipped)))
    for name, why in skipped[:10]:
        print('   SKIPPED %s: %s' % (name, why))

    judges = sorted({j for j, _, _ in cells})
    print('judges: %s' % ', '.join(judges))
    for j in judges:
        seeds = sorted({s for jj, s, _ in cells if jj == j})
        splits = sorted({sp for jj, _, sp in cells if jj == j})
        print('   %-24s seeds=%-22s splits=%d' % (j, ','.join(seeds), len(splits)))

    q4 = load_fourbit(args.root) if want is None else {}
    if want is None:
        print('4-bit sensitivity: %d cells' % len(q4))

    BUILDERS = [
        ('sft_phenomenon',   lambda: table_phenomenon(cells, args.out)),
        ('sft_quant',        lambda: table_quant(cells, q4, args.out)),
        ('sft_lang',         lambda: table_multiling(cells, args.out)),
        ('sft_operator_gap', lambda: table_operator_gap(cells, fams, args.out)),
        ('sft_main',         lambda: table_main(cells, args.out)),
        ('sft_paired',       lambda: table_paired(cells, fams, args.out)),
        ('sft_unseen',       lambda: table_unseen(cells, fams, args.out)),
        ('sft_ablation',     lambda: table_ablation(cells, args.out)),
        ('sft_canon',        lambda: table_canon(cells, args.out)),
        ('sft_scale',        lambda: table_scale(cells, args.out)),
        ('sft_direction',    lambda: table_direction(cells, args.out)),
        ('sft_decompose',    lambda: table_decompose(cells, args.out)),
        ('sft_backbone',     lambda: table_backbone(cells, args.out)),
        ('sft_backbone_main', lambda: table_backbone_main(cells, args.out)),
        ('sft_paired_fa',    lambda: table_paired_fa(cells, fams, args.out)),
    ]
    known = {name for name, _ in BUILDERS}
    if want is not None:
        for name in sorted(want - known):
            print('   unknown table: %s' % name)
    for name, build in BUILDERS:
        if want is not None and name not in want:
            continue
        build()
        if want is not None:
            print('   wrote %s/%s.tex' % (args.out, name))

    if want is None:
        globals()['FOURBIT'] = q4
        globals()['FIGONE'] = load_figure_one(args.root, cfgdir)
        globals()['MACRO_ROOT'] = args.root
        globals()['MACRO_CFG'] = cfgdir
        print('figure-1 scores: %s' % (FIGONE.get('family'),))
        n = macros(cells, fams, args.out)
        print('wrote %d macros and the tables into %s/' % (n, args.out))


if __name__ == '__main__':
    main()

"""Paired false rejection at a matched operating point.

The strongest objection available against the renaming result is that Aug-SFT
also accepts more code overall, so its lower paired false rejection could be a
threshold moved toward acceptance rather than anything learned about
presentation. The verdict is discrete, but every prediction carries an overall
score in [0, 10], which gives each judge a full operating curve: accept iff
score >= t. Sweeping t traces canonical-acceptance against paired FR, and
comparing judges at the same canonical acceptance removes the threshold from
the comparison entirely.

Writes tables/sft_matchedop.tex and appends macros the prose quotes.

Usage: matched_op.py [--root results] [--out tables]
"""

import argparse
import collections
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse_bf16 import config_input, join, load_jsonl

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

JUDGES = [('base', ['na']), ('saja_cv', ['na']),
          ('sft', ['42', '7', '2027', '3407']),
          ('continued_sft', ['42', '7', '2027', '3407']),
          ('aug_sft', ['42', '7', '2027', '3407'])]
LABEL = {'base': r'\base{}', 'saja_cv': r'\sajacv{}', 'sft': r'\sft{}',
         'continued_sft': r'\csft{}', 'aug_sft': r'\ours{}'}


def load_pairs(root, cfgdir, judge, seed, split):
    """(canonical_score, rewritten_score) per correct family, plus mutant pairs."""
    tag = '%s_seed%s_%s' % (judge, seed, split)
    resdir = os.path.join(root, 'results/codecritic_scoring/cf/bf16_study')
    if judge == 'saja_cv':
        # SAJA's predictions live in their own directory without a seed tag;
        # the input rows are the same ones the zero-shot judge scored.
        path = os.path.join(resdir, 'saja_cv',
                            'saja_cv_%s_predictions.jsonl' % split)
        tag = 'base_seedna_%s' % split
    else:
        path = os.path.join(resdir, tag + '_predictions.jsonl')
    if not os.path.exists(path):
        return None
    rows = join(load_jsonl(path),
                load_jsonl(os.path.join(root, config_input(cfgdir, tag))), tag)
    fam = collections.defaultdict(dict)
    for pred, inp in rows:
        fid, role = inp.get('cf_family_id'), inp.get('cf_role')
        if fid is None or role is None:
            continue
        score = pred.get('predicted_overall_score')
        fam[fid][role] = score if isinstance(score, (int, float)) else -1.0
    out = []
    for roles in fam.values():
        if all(r in roles for r in ('correct_canonical', 'correct_surface')):
            out.append((roles['correct_canonical'], roles['correct_surface']))
    return out


def curve(pairs, thresholds):
    """At each threshold: (canonical acceptance %, paired FR %)."""
    pts = []
    n = len(pairs)
    for t in thresholds:
        acc = sum(1 for c, _ in pairs if c >= t)
        fr = sum(1 for c, r in pairs if c >= t and r < t)
        pts.append((100.0 * acc / n, 100.0 * fr / n))
    return pts


def fr_at_acceptance(pts, target):
    """Linear interpolation of paired FR at a given canonical acceptance."""
    pts = sorted(set(pts))
    below = [p for p in pts if p[0] <= target]
    above = [p for p in pts if p[0] >= target]
    if not below or not above:
        return None
    lo = max(below)
    hi = min(above)
    if hi[0] == lo[0]:
        return (lo[1] + hi[1]) / 2
    w = (target - lo[0]) / (hi[0] - lo[0])
    return lo[1] + w * (hi[1] - lo[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results')
    ap.add_argument('--out', default='tables')
    args = ap.parse_args()
    cfgdir = os.path.join(args.root, 'results/experiments/configs/bf16')
    if not os.path.isdir(cfgdir):
        cfgdir = os.path.join(args.root, 'experiments/configs/bf16')

    thresholds = [x / 2.0 for x in range(0, 21)]
    targets = (60.0, 70.0, 80.0)
    table = {}
    for split in ('identfam', 'mbpp_identfam'):
        for judge, seeds in JUDGES:
            per_target = {t: [] for t in targets}
            for seed in seeds:
                pairs = load_pairs(args.root, cfgdir, judge, seed, split)
                if not pairs:
                    continue
                pts = curve(pairs, thresholds)
                for t in targets:
                    v = fr_at_acceptance(pts, t)
                    if v is not None:
                        per_target[t].append(v)
            table[(split, judge)] = {
                t: (statistics.mean(v) if v else float('nan'),
                    statistics.stdev(v) if len(v) > 1 else float('nan'))
                for t, v in per_target.items()}

    def block(split):
        # bold our judge per threshold only where it has the pool's lowest FR
        best = {t: min(table[(split, j)][t][0] for j, _ in JUDGES
                       if table[(split, j)][t][0] == table[(split, j)][t][0])
                for t in targets}
        rows = []
        for judge, seeds in JUDGES:
            cs = []
            for t in targets:
                m, sd = table[(split, judge)][t]
                if m != m:
                    cs.append('--')
                else:
                    cs.append('%.1f' % m)
                if judge == 'aug_sft' and m == best[t] and cs[-1] != '--':
                    cs[-1] = '\\textbf{%s}' % cs[-1]
            rows.append('%-10s & %s \\\\' % (LABEL[judge], ' & '.join(cs)))
        return rows

    HEADER = r"""\centering\setlength{\tabcolsep}{2.5pt}{\footnotesize
\begin{tabular}{lccc}
\toprule
& \multicolumn{3}{c}{paired FR (\%) at matched accept.\ $\downarrow$} \\
\cmidrule(lr){2-4}
Judge & 60\% & 70\% & 80\% \\
\midrule
"""
    # The main text carries the execution-verified pool alone; the annotated
    # pool, whose raw gap mostly closes at matched acceptance, lives in the
    # supplementary version with both pools side by side.
    open(os.path.join(args.out, 'sft_matchedop.tex'), 'w', encoding='utf-8').write(
        '%% Generated by tools/matched_op.py -- do not edit by hand.\n'
        + '\\begin{table}[!htbp]\n' + HEADER
        + '\n'.join(block('mbpp_identfam')) + r"""
\bottomrule
\end{tabular}}
\caption{Paired FR at matched canonical acceptance on the execution-verified MBPP+ pool.}
\label{tab:matchedop}
\end{table}
""")
    full = (['\\multicolumn{4}{c}{\\emph{CodeCriticBench}} \\\\']
            + block('identfam')
            + ['\\multicolumn{4}{c}{\\emph{MBPP+}} \\\\']
            + block('mbpp_identfam'))
    open(os.path.join(args.out, 'sft_matchedop_full.tex'), 'w', encoding='utf-8').write(
        '%% Generated by tools/matched_op.py -- do not edit by hand.\n'
        + '\\begin{table}[!htbp]\n' + HEADER
        + '\n'.join(full) + r"""
\bottomrule
\end{tabular}}
\caption{Paired FR at matched canonical acceptance, both renaming pools.}
\label{tab:matchedopfull}
\end{table}
""")

    # macros for the prose
    L = {}
    for split, tag in (('identfam', 'Ident'), ('mbpp_identfam', 'MbppIdent')):
        for judge, jt in (('aug_sft', 'Aug'), ('continued_sft', 'Csft'),
                          ('base', 'Base'), ('sft', 'Sft')):
            m, sd = table[(split, judge)][70.0]
            if m == m:
                L['%sMatchedFR%s' % (jt, tag)] = '%.1f' % m
    with open(os.path.join(args.out, 'generated_figure_numbers.tex'), 'a',
              encoding='utf-8') as fh:
        fh.write('\n'.join('\\newcommand{\\n%s}{%s}' % kv for kv in sorted(L.items())) + '\n')

    print('matched operating point, paired FR at 70% canonical acceptance:')
    for split in ('identfam', 'mbpp_identfam'):
        for judge, _ in JUDGES:
            m, sd = table[(split, judge)][70.0]
            print('  %-14s %-14s %6.2f' % (split, judge, m))


if __name__ == '__main__':
    main()

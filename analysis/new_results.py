"""The hosted commercial judge comparison and the unseen-defect-class table.

Both tables are recomputed from the shipped prediction files and written to
tables/sft_commercial.tex and tables/sft_unseen_defects.tex.

A family's 4 candidates share one instance_id, so predictions are joined to
their input rows by position and the join is checked row by row. A record that
failed to parse counts as wrong for its row's gold label.

Usage (from the repository root): python analysis/new_results.py [--out tables]
"""
import argparse
import collections
import glob
import json
import os
import statistics

from analyse_bf16 import endpoint_stats, join

D = 'data/processed/codecritic_scoring/'
R = 'results/codecritic_scoring/cf/'
SEEDS = ('42', '7', '2027', '3407')


def load(path):
    return [json.loads(line) for line in open(path, encoding='utf-8')]


def families(rows, preds, tag=''):
    assert len(rows) == len(preds), (len(rows), len(preds))
    fam = collections.defaultdict(dict)
    for p, r in zip(preds, rows):
        assert p['instance_id'] == r['instance_id']
        accepted = (p['predicted_correctness'] == 'Correct' if p['parse_valid']
                    else r['cf_gold_verdict'] != 'Correct')
        fam[tag + r['cf_family_id']][r['cf_role']] = accepted
    return {k: v for k, v in fam.items() if len(v) == 4}


def consistent(f):
    return (f['correct_canonical'] and f['correct_surface']
            and not f['error_canonical'] and not f['error_surface'])


def consistency(fams):
    return 100 * sum(consistent(f) for f in fams.values()) / len(fams)


def endpoint(rows, preds):
    st = endpoint_stats(join(preds, rows, 'endpoint'))
    return {'BAcc': st['bacc'], 'TPR': st['tpr'], 'FPR': st['far']}


def paper_runs(judge, split):
    return [R + 'bf16_study/%s_seed%s_%s_predictions.jsonl' % (judge, s, split) for s in SEEDS]


def commercial(out):
    test = load(D + 'test.jsonl')
    ident = load(D + 'cf/test_identifier_rows.jsonl')
    ds = endpoint(test, load(R + 'api_study/deepseek_seedna_test_predictions.jsonl'))
    ds['cons'] = consistency(families(ident, load(R + 'api_study/deepseek_seedna_identfam_predictions.jsonl')))
    runs = [endpoint(test, load(p)) for p in paper_runs('aug_sft', 'test')]
    ours = {k: statistics.mean(r[k] for r in runs) for k in runs[0]}
    ours['cons'] = statistics.mean(consistency(families(ident, load(p))) for p in paper_runs('aug_sft', 'identfam'))
    cols = ('BAcc', 'TPR', 'FPR', 'cons')
    tex = r"""\begin{table}[!tb]
\centering\setlength{\tabcolsep}{3pt}{\small
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{3}{c}{CCB test} & renaming \\
\cmidrule(lr){2-4}\cmidrule(lr){5-5}
Judge & BAcc $\uparrow$ & TPR $\uparrow$ & FPR $\downarrow$ & consist.\ $\uparrow$ \\
\midrule
DeepSeek-V4.1-Flash & %s \\
\ours{}             & %s \\
\bottomrule
\end{tabular}}
\caption{\ours{} versus zero-shot DeepSeek-V4.1-Flash.}
\label{tab:commercial}
\end{table}
""" % (' & '.join('%.2f' % ds[c] for c in cols), ' & '.join('\\textbf{%.2f}' % ours[c] for c in cols))
    open(os.path.join(out, 'sft_commercial.tex'), 'w', encoding='utf-8', newline='\n').write(tex)
    print('Hosted commercial judge, CodeCriticBench (%d test programs, %d renaming families)'
          % (len(test), len(families(ident, load(paper_runs('aug_sft', 'identfam')[0])))))
    print('  %-22s %s' % ('', '  '.join('%7s' % c for c in ('BAcc', 'TPR', 'FPR', 'consist.'))))
    for name, v in (('DeepSeek-V4.1-Flash', ds), ('Aug-SFT, 4-seed mean', ours)):
        print('  %-22s %s' % (name, '  '.join('%7.2f' % v[c] for c in cols)))


def unseen(out):
    groups = (('comparison flip', ('test_compare', 'mbpp_compare')),
              ('integer off-by-one', ('test_constant', 'mbpp_constant')),
              ('both combined', ('test_compare', 'mbpp_compare', 'test_constant', 'mbpp_constant')))
    files = {'test_compare': 'cf_compare/test_compare_rows', 'mbpp_compare': 'cf_compare/mbppall_compare_rows',
             'test_constant': 'cf_compare/test_constant_rows', 'mbpp_constant': 'cf_compare/mbppall_constant_rows'}
    rows = {p: load(D + f + '.jsonl') for p, f in files.items()}

    def mean(judge, pools):
        vals, n = [], 0
        for s in SEEDS:
            fam = {}
            for p in pools:
                fam.update(families(rows[p], load(R + 'unseen_defects/%s_seed%s_%s_predictions.jsonl' % (judge, s, p)), p + '|'))
            vals.append(consistency(fam))
            n = len(fam)
        return statistics.mean(vals), n, vals

    body = []
    print('\nUnseen defect classes, family consistency (%), 4-seed means')
    for name, pools in groups:
        c, n, cv = mean('continued_sft', pools)
        a, _, av = mean('aug_sft', pools)
        body.append('%-18s & %-3d & %.2f & \\textbf{%.2f} & $%+.2f$ \\\\' % (name, n, c, a, a - c))
        print('  %-19s %3d families  Continued-SFT %.2f  Aug-SFT %.2f  difference %+.2f' % (name, n, c, a, a - c))
        print('      per seed  Continued-SFT %s | Aug-SFT %s' % (' '.join('%.2f' % v for v in cv), ' '.join('%.2f' % v for v in av)))
    tex = r"""\begin{table}[!tb]
\centering\setlength{\tabcolsep}{2pt}{\small
\begin{tabular}{lcccc}
\toprule
Mutant class & fam. & \csft{} $\uparrow$ & \ours{} $\uparrow$ & $\Delta$ \\
\midrule
%s
\bottomrule
\end{tabular}}
\caption{Family consistency (\%%) on unseen defect classes.}
\label{tab:unseen-defects}
\end{table}
""" % '\n'.join(body)
    open(os.path.join(out, 'sft_unseen_defects.tex'), 'w', encoding='utf-8', newline='\n').write(tex)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='tables')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    commercial(args.out)
    unseen(args.out)

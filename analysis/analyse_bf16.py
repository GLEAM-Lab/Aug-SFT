"""Aggregate the BF16 judge study into the numbers the paper reports.

Run on the server, where the predictions and their input splits both live.

One thing this has to get right and a naive reading gets wrong: on the family
splits the prediction records carry gold_correctness == "Correct" for every row,
including the mutants. The real label is cf_gold_verdict in the input split, so
every file is joined back to its input by row order and the join is checked
instance_id by instance_id before anything is counted. Scoring against the
prediction's own gold field would report every mutant as a false rejection.

Endpoints (dev, test, mbpp_explore, mbpp_confirm, humaneval) get balanced
accuracy and the two acceptance rates. Family splits additionally get:

  all-four   the fraction of families whose four members are all judged right,
             which is the consistency claim stated at family granularity
  FR         P(canonical judged Correct, rewritten judged Error | gold Correct)
  FA         P(canonical judged Error, rewritten judged Correct | gold Error)

FR and FA are paired within a family, which removes between-task variance; the
marginal difference of acceptance rates is the same quantity with the pairing
thrown away and is badly underpowered by comparison.

Invalid outputs are never dropped. A row whose JSON did not parse counts as
wrong for that row's gold label, and the invalid rate is reported separately.

Usage: analyse_bf16.py RESULTS_DIR CONFIG_DIR PROJECT_ROOT [--json OUT]
"""

import argparse
import collections
import json
import os
import random
import statistics
import sys

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

FAMILY_SPLITS = {'devfam', 'testfam', 'identfam', 'docfam',
                 'mbpp_identfam', 'mbpp_docfam', 'mbpp_synfam',
                 'canontestfam', 'canonidentfam', 'canonmbpp_identfam'}
SPLITS = ['dev', 'devfam', 'test', 'testfam', 'identfam', 'docfam',
          'mbpp_explore', 'mbpp_confirm', 'mbpp_identfam', 'mbpp_docfam',
          'mbpp_synfam',
          # the same pools with every candidate canonicalised before judging:
          # the test-time defence the training-based method is compared against
          'canontest', 'canontestfam', 'canonidentfam', 'canonmbpp_identfam',
          'canonhumaneval',
          'humaneval',
          # repository-level patches across seven languages; the rest of the
          # study is function-level Python, and this is the pool that says
          # whether any of it survives outside that setting
          'multiling']
BOOT_REPS = 4000
BOOT_SEED = 20260725


def load_jsonl(path):
    with open(path, encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


def config_input(cfg_dir, tag):
    """The input split a prediction file was produced from."""
    path = os.path.join(cfg_dir, 'infer_%s.yaml' % tag)
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('input:'):
                return line.split(':', 1)[1].strip()
    raise KeyError('no input: field in %s' % path)


def join(preds, inputs, tag):
    """Pair predictions with their input rows, refusing a mismatched join."""
    if len(preds) != len(inputs):
        raise ValueError('%s: %d predictions vs %d input rows'
                         % (tag, len(preds), len(inputs)))
    for k, (p, q) in enumerate(zip(preds, inputs)):
        if p.get('instance_id') != q.get('instance_id'):
            raise ValueError('%s: instance_id differs at row %d: %r vs %r'
                             % (tag, k, p.get('instance_id'), q.get('instance_id')))
    return list(zip(preds, inputs))


def gold_of(inp):
    return inp.get('cf_gold_verdict') or inp.get('correctness')


def pred_of(p):
    """Predicted verdict, with an unparseable record forced to the wrong side."""
    if not p.get('parse_valid', True):
        return None
    return p.get('predicted_correctness')


def endpoint_stats(rows):
    tp = fn = tn = fp = invalid = 0
    for p, q in rows:
        gold = gold_of(q)
        yhat = pred_of(p)
        if yhat is None:
            invalid += 1
        acc = (yhat == 'Correct')
        if gold == 'Correct':
            if acc:
                tp += 1
            else:
                fn += 1
        else:
            if acc:
                fp += 1
            else:
                tn += 1
    tpr = tp / (tp + fn) if tp + fn else float('nan')
    tnr = tn / (tn + fp) if tn + fp else float('nan')
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = ((tp * tn - fp * fn) / den) if den else float('nan')
    return {
        'n': len(rows),
        'bacc': 100.0 * (tpr + tnr) / 2,
        'mcc': mcc,
        'tpr': 100.0 * tpr,          # correct code accepted
        'far': 100.0 * (fp / (fp + tn)) if fp + tn else float('nan'),
        'invalid': 100.0 * invalid / len(rows) if rows else float('nan'),
    }


def families(rows):
    """Group joined rows into families keyed by cf_family_id."""
    byfam = collections.defaultdict(dict)
    for p, q in rows:
        fid = q.get('cf_family_id')
        role = q.get('cf_role')
        if fid is None or role is None:
            continue
        byfam[fid][role] = (pred_of(p) == 'Correct', gold_of(q))
    return {f: r for f, r in byfam.items() if len(r) == 4}


def family_stats(fams):
    allfour = fr = fa = rev = cpair = epair = 0
    for roles in fams.values():
        ok = all((acc == (gold == 'Correct')) for acc, gold in roles.values())
        allfour += ok
        cc, cs = roles['correct_canonical'][0], roles['correct_surface'][0]
        ec, es = roles['error_canonical'][0], roles['error_surface'][0]
        fr += (cc and not cs)
        fa += (not ec and es)
        # the other direction on the correct pair: canonical rejected, rewrite
        # accepted. FR against rev is what separates a two-way style preference
        # from a one-way loss of evidence, so it is reported, not folded away.
        rev += (not cc and cs)
        # all-four decomposed by pair: whether the gain is presentation
        # consistency on correct code or just mutant detection is exactly the
        # objection a reviewer raised, so both halves are first-class stats
        cpair += (cc and cs)
        epair += (not ec and not es)
    n = len(fams)
    return {
        'families': n,
        'allfour': 100.0 * allfour / n if n else float('nan'),
        'fr': 100.0 * fr / n if n else float('nan'),
        'fa': 100.0 * fa / n if n else float('nan'),
        'rev': 100.0 * rev / n if n else float('nan'),
        'cpair': 100.0 * cpair / n if n else float('nan'),
        'epair': 100.0 * epair / n if n else float('nan'),
    }


def parse_tag(tag):
    """Split a prediction tag into judge, seed and split."""
    for s in sorted(SPLITS, key=len, reverse=True):
        if tag.endswith('_' + s):
            judge_seed = tag[: -len(s) - 1]
            break
    else:
        return None
    if '_seed' not in judge_seed:
        return None
    judge, seed = judge_seed.rsplit('_seed', 1)
    return judge, seed, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('configs')
    ap.add_argument('root')
    ap.add_argument('--json', default=None)
    args = ap.parse_args()

    cells = {}
    famcache = {}
    skipped = []
    inputs_cache = {}

    for name in sorted(os.listdir(args.results)):
        if not name.endswith('_predictions.jsonl'):
            continue
        tag = name[: -len('_predictions.jsonl')]
        parsed = parse_tag(tag)
        if parsed is None:
            skipped.append((tag, 'unrecognised tag'))
            continue
        judge, seed, split = parsed
        try:
            ipath = config_input(args.configs, tag)
        except (OSError, KeyError) as exc:
            skipped.append((tag, str(exc)))
            continue
        if ipath not in inputs_cache:
            full = ipath if os.path.isabs(ipath) else os.path.join(args.root, ipath)
            try:
                inputs_cache[ipath] = load_jsonl(full)
            except OSError as exc:
                skipped.append((tag, str(exc)))
                continue
        try:
            rows = join(load_jsonl(os.path.join(args.results, name)),
                        inputs_cache[ipath], tag)
        except ValueError as exc:
            skipped.append((tag, str(exc)))
            continue

        cell = endpoint_stats(rows)
        if split in FAMILY_SPLITS:
            fams = families(rows)
            cell.update(family_stats(fams))
            famcache[(judge, seed, split)] = fams
        cells[(judge, seed, split)] = cell

    # ---- point estimates, averaged over seeds -----------------------------
    bysplit = collections.defaultdict(lambda: collections.defaultdict(list))
    for (judge, seed, split), cell in cells.items():
        bysplit[split][judge].append((seed, cell))

    print('=' * 100)
    print('BF16 study: %d cells, %d skipped' % (len(cells), len(skipped)))
    for tag, why in skipped:
        print('   SKIPPED %s: %s' % (tag, why))
    print('=' * 100)

    out = {'cells': {'|'.join(k): v for k, v in cells.items()}, 'summary': {}}

    for split in SPLITS:
        if split not in bysplit:
            continue
        fam = split in FAMILY_SPLITS
        print()
        print('--- %s ---' % split)
        header = '%-28s %5s  %7s %7s %7s %7s' % (
            'judge', 'seeds', 'BAcc', 'Acc@ok', 'FA-rate', 'invalid')
        if fam:
            header += ' %8s %7s %7s' % ('all-four', 'FR', 'FA')
        print(header)
        for judge in sorted(bysplit[split]):
            entries = sorted(bysplit[split][judge])
            def agg(key):
                vals = [c[key] for _, c in entries if c.get(key) == c.get(key)]
                if not vals:
                    return float('nan'), float('nan')
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                return statistics.mean(vals), sd
            row = '%-28s %5d ' % (judge, len(entries))
            for key in ('bacc', 'tpr', 'far', 'invalid'):
                m, _ = agg(key)
                row += ' %7.2f' % m
            if fam:
                for key in ('allfour', 'fr', 'fa'):
                    m, _ = agg(key)
                    row += ' %8.2f' % m
            b_m, b_sd = agg('bacc')
            row += '   (BAcc sd %.2f)' % b_sd
            print(row)
            out['summary']['%s|%s' % (split, judge)] = {
                k: agg(k)[0] for k in
                ('bacc', 'tpr', 'far', 'invalid', 'allfour', 'fr', 'fa')
                if any(k in c for _, c in entries)
            }

    # ---- two-way bootstrap for the contrasts that carry the claim ---------
    print()
    print('=' * 100)
    print('Two-way bootstrap over families and seeds, %d reps, percentile CI' % BOOT_REPS)
    print('=' * 100)
    contrasts = [('aug_sft', 'continued_sft'), ('aug_sft', 'sft'), ('aug_sft', 'base')]
    for split in sorted(FAMILY_SPLITS):
        for a, b in contrasts:
            seeds_a = [s for (j, s, sp) in famcache if j == a and sp == split]
            seeds_b = [s for (j, s, sp) in famcache if j == b and sp == split]
            if not seeds_a or not seeds_b:
                continue
            fids = sorted(set.intersection(*[
                set(famcache[(j, s, split)])
                for j, ss in ((a, seeds_a), (b, seeds_b)) for s in ss]))
            if not fids:
                continue
            rng = random.Random(BOOT_SEED)
            for metric in ('allfour', 'fr', 'fa'):
                # A bootstrap resample contains duplicates, and building a dict
                # from it silently collapses them: every replicate became a
                # ~63% subsample with unit weights instead of a resample with
                # multiplicity, which understates the variance and produced
                # intervals narrow enough to make some contrasts look clear of
                # zero when they are not. Sum over the list, keeping repeats.
                def ind(judge, seed):
                    fams = famcache[(judge, seed, split)]
                    out = {}
                    for fid, roles in fams.items():
                        if metric == 'allfour':
                            v = all(acc == (gold == 'Correct')
                                    for acc, gold in roles.values())
                        elif metric == 'fr':
                            v = (roles['correct_canonical'][0]
                                 and not roles['correct_surface'][0])
                        else:
                            v = (not roles['error_canonical'][0]
                                 and roles['error_surface'][0])
                        out[fid] = 1.0 if v else 0.0
                    return out

                inds = {(j, s): ind(j, s)
                        for j, ss in ((a, seeds_a), (b, seeds_b)) for s in ss}

                def stat(fsample, sa, sb):
                    n = len(fsample)
                    ma = statistics.mean(
                        [sum(inds[(a, s)][f] for f in fsample) / n for s in sa])
                    mb = statistics.mean(
                        [sum(inds[(b, s)][f] for f in fsample) / n for s in sb])
                    return 100.0 * (ma - mb)

                point = stat(fids, seeds_a, seeds_b)
                reps = []
                for _ in range(BOOT_REPS):
                    fs = [rng.choice(fids) for _ in fids]
                    sa = [rng.choice(seeds_a) for _ in seeds_a]
                    sb = [rng.choice(seeds_b) for _ in seeds_b]
                    reps.append(stat(fs, sa, sb))
                reps.sort()
                lo = reps[int(0.025 * len(reps))]
                hi = reps[int(0.975 * len(reps)) - 1]
                star = '*' if (lo > 0) == (hi > 0) else ' '
                print('%-14s %-24s %-8s  %+7.2f  [%+7.2f, %+7.2f] %s'
                      % (split, '%s - %s' % (a, b), metric, point, lo, hi, star))
                out.setdefault('bootstrap', {})['%s|%s-%s|%s' % (split, a, b, metric)] = \
                    {'point': point, 'lo': lo, 'hi': hi, 'significant': star == '*'}

    if args.json:
        with open(args.json, 'w', encoding='utf-8') as fh:
            json.dump(out, fh, indent=1, sort_keys=True)
        print()
        print('wrote %s' % args.json)


if __name__ == '__main__':
    main()

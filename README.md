# Aug-SFT: Counterfactual Family Supervision for LLM Code Judges

Code, data, and every judge output for the AAAI 2027 paper
**"When Correct Code Looks Wrong: Counterfactual Family Supervision for LLM Code Judges"**
by Boyang Yang, Hai Jiang, and Haoye Tian.

An LLM that judges code can accept a correct program and then reject the same
program after its variables are renamed. Aug-SFT measures this failure with
execution-checked program families and then trains the judge on those same
families. The trained judge flips far less often and also becomes more accurate
on a benchmark it never saw.

<p align="center">
  <img src="assets/motivation.png" width="420" alt="A judge accepts a correct program, rejects it after renaming, and accepts a broken one">
</p>

## Highlights

- **A countable failure.** Each *counterfactual family* holds 4 programs for
  one task: a correct program, a mutant, and the same rewrite applied to both.
  A family is kept only when the task's own tests pass both correct programs
  and fail both mutants. Accepting a program while rejecting its rewrite is
  then a paired error that can be counted.
- **A simple fix.** Aug-SFT is plain supervised fine-tuning on these families
  with anchor replay. It needs no preference pairs, no reference model, no
  reward signal, and no new loss.
- **Large gains at a fixed training budget.** All numbers below are for
  Qwen2.5-Coder-7B-Instruct, averaged over 4 seeds.

| Judge | CodeCriticBench BAcc ↑ | CodeCriticBench family consistency ↑ | MBPP+ BAcc ↑ | MBPP+ renaming FR ↓ | HumanEval+ BAcc ↑ | HumanEval+ FPR ↓ |
|---|---|---|---|---|---|---|
| Zero-shot | 68.57 | 50.89 | 81.75 | 16.44 | 79.86 | 26.87 |
| SAJA-CV | 75.03 | 49.11 | 82.16 | 17.81 | 79.55 | 31.34 |
| SFT | 82.11 | 41.52 | 84.39 | 16.27 | 84.08 | 22.29 |
| Continued-SFT | 82.27 | 41.07 | 83.74 | 17.12 | 84.60 | 19.22 |
| **Aug-SFT** | **83.43** | **74.78** | **89.97** | **9.42** | **89.72** | **8.77** |

FR is the paired false rejection rate: the judge accepts a correct program and
rejects its rewrite. Family consistency is the share of families whose 4
programs are all judged correctly. Against the budget-matched Continued-SFT
control, Aug-SFT cuts paired false rejection under renaming on MBPP+ by 45.0%
and raises family consistency on CodeCriticBench by 82.1%. Renaming is never
used in training.

- **It transfers.** HumanEval+ shares no task with training. Aug-SFT gains
  5.12 balanced-accuracy points there and cuts acceptance of incorrect code
  by 54.4%.
- **It holds on other backbones.** On Llama-3.1-8B-Instruct, family
  consistency rises from 22.32% to 65.18%.
- **It holds on defect classes never used in training.** Family consistency
  rises by 12.15 points over the control on comparison-flip and integer
  off-by-one mutants.
- **A 7B judge next to a hosted commercial judge.** On CodeCriticBench,
  Aug-SFT reaches 83.43% balanced accuracy and 9.39% FPR. Zero-shot
  DeepSeek-V4.1-Flash reaches 72.41% and 23.27%.

<p align="center">
  <img src="assets/pipeline.png" width="820" alt="The Aug-SFT pipeline: counterfactual families, absolute judging, verdict cross-entropy with anchor replay">
</p>

## Reproduce every number in minutes, without a GPU

The repository ships each judge's output, one JSON record per evaluated
program. Reproducing the paper is a recomputation over these files. Python
3.11 or newer and the standard library are enough.

```bash
git clone https://github.com/GLEAM-Lab/Aug-SFT.git
cd Aug-SFT
bash rq1.sh        # how presentation changes a verdict
bash rq2.sh        # does family supervision fix it, and at what cost
bash rq3.sh        # unseen operators, an untouched benchmark, other backbones,
                   # a hosted commercial judge, unseen defect classes
bash rq4.sh        # which components carry the effect, training-free defenses
bash rq0_setup.sh  # corpus and coverage statistics of the setup section
```

Each script takes one to three minutes, prints its tables, and writes them to
`tables/` as the `.tex` files the paper includes. `rq1.sh` alone shows the
effect the paper is about.

Numbers that the paper states in prose are printed as rows of a metric report
with a header naming each column. The report is saved to
`tables/metrics_report.txt` and lists every judge against every split.

Two details help when reading the code. The gold verdict of a family split
comes from `cf_gold_verdict` on the input row. A record that failed to parse is
kept and counted as wrong for its row's gold label, and its share is reported
as the invalid rate.

## Train your own judge

```bash
MODEL_DIR=/path/to/Qwen2.5-Coder-7B-Instruct SEED=42 bash pipeline.sh
```

`pipeline.sh` runs the whole loop for one seed: it rebuilds the
execution-gated families from the training split, trains the supervised
initialization and then Aug-SFT on top of it, judges every evaluation split,
and recomputes the numbers. It is also the readable index of the pipeline. The
control, the ablation arms, the evaluation pools, and the calibration baseline
are each one command against a different config, written out in comments in
the order they run.

Requirements for training: one GPU with 48 GiB, a local copy of the base
model, and PyTorch, Transformers, PEFT, PyYAML, NumPy, and scikit-learn. One
seed takes several GPU-hours. The paper averages seeds 42, 7, 2027, and 3407.
The supervised-initialization configs in `experiments/configs/multiseed/`
cover seeds 42, 2027, and 3407.

The execution gate runs each task's tests on your machine, so a different OS,
Python version, or timeout can admit a different set of families. The rebuild
is therefore written to `rebuild/` for comparison, and training uses the
shipped families, which are the ones the paper trained on. Everything after the
gate is deterministic, decoding included.

To use the method on your own data you need three things: programs with tests,
a mutation that makes a program fail its tests, and a rewrite that keeps it
passing. `experiments/scripts/build_counterfactual_families.py` is the builder,
and `experiments/scripts/train_cresft.py` is the trainer.

## What is in the repository

```
rq0_setup.sh, rq1.sh .. rq4.sh   entry points that recompute the paper's tables
pipeline.sh                      the full training and judging loop for one seed
analysis/                        metrics, table generators, setup statistics
experiments/
    codecritic_scoring.py        the scorer: prompt serialization and parsing
    scripts/                     trainer, family builder, rewrite operators,
                                 calibration baseline, hosted-judge client
    configs/                     one file per trained judge and per judged split
    build_unseen_defect_pools.sh builder of the unseen-defect pools
data/processed/codecritic_scoring/
    train.jsonl, test.jsonl, ...      judging corpus and evaluation endpoints
    cf/                               counterfactual families: training set and
                                      evaluation pools, with construction
                                      manifests that record why the gate
                                      rejected each discarded candidate
    cf_compare/                       unseen-defect evaluation pools
results/codecritic_scoring/cf/
    bf16_study/                       one prediction file per judge and split
    unseen_defects/                   Aug-SFT and Continued-SFT, 4 seeds each,
                                      on the unseen-defect pools
    api_study/                        DeepSeek-V4.1-Flash predictions
training_logs/                   one log per trained judge
```

A prediction record carries `instance_id`, the parsed `predicted_correctness`,
10 `predicted_criterion_scores`, `predicted_overall_score`, the raw model
output, and `parse_valid`.

The judges in `unseen_defects/` come from a separate set of 4 training runs
that use the same recipe and seeds as the main study. The hosted judge was
scored by `experiments/scripts/run_api_judge.py` with the same prompt and
parser as every other judge.

Model weights and trained adapters are not included because of their size.
Every hyperparameter is in `experiments/configs/`.

## Data sources

The corpus and pools are built from CodeCriticBench, MBPP+ and HumanEval+ from
EvalPlus, and Multi-SWE-bench. Please cite these benchmarks and follow their
licenses when you use the derived data.

## License

The code, the counterfactual families, and the judge outputs in this repository
are released under the [MIT License](LICENSE) and are free to use, modify, and
redistribute. The source benchmarks listed above keep their own licenses.

## Citation

```bibtex
@inproceedings{yang2027augsft,
  title     = {When Correct Code Looks Wrong: Counterfactual Family Supervision for {LLM} Code Judges},
  author    = {Yang, Boyang and Jiang, Hai and Tian, Haoye},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Questions and requests are welcome in the issue tracker.

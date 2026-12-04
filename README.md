# NBA Shotcall

COGS 188 final project by Rangganatha Siregar and Veyna Karanth.

**Main submission:** [Final notebook](FinalProject_NBA_Shotcall.ipynb). The notebook follows the instructor's final-project template section order exactly. [Editable report](NBA_Shotcall_Report.docx) is an editable companion report.

Repository: https://github.com/VeynaK/COGS188-Final-Proejct

## Read the results

The committed notebook contains executed tables and figures. Run all cells with `REBUILD = False` to display the saved analysis. No raw player-level data is committed.

## Reproduce from source

Use Python 3.12 and an environment with the pinned packages:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_project.py --data-dir data --output results --episodes 300000
python -m unittest discover -p 'test_*.py'
```

Alternatively set `REBUILD = True` in the notebook. The first run downloads eight seasons each of possession, event and shot-detail archives. Internet access and several GB of free memory/disk are recommended. The full run includes model selection, full-state value iteration checks, six final learner runs, six smaller tuning runs, 50,000 policy-evaluation episodes, game-outcome calibration, and a second MDP at two-second resolution. Runtime depends on hardware. The saved results use the full state model.

## Model scope

State contains time, clipped score margin, possession, both teams' foul-to-give flags, both teams' timeout counts, and a fresh/rebound shot-clock class. It preserves all seven proposed state components and adds the clock class. Timeouts follow an empirical fixed behavior policy because the proposal does not include a timeout-choice action. The opponent is a fixed league-average environment, not an adversarial optimal agent.

Offensive actions are quick 2, quick 3, normal and hold; defensive actions are defend and intentional foul. Logistic GLMs estimate shot success, turnover, shooting fouls, and-one, rebounds and free throws. Poisson regression models timing. The shot-location model integrates over training-only location distributions before an action is evaluated. Quick actions can turn the ball over; their turnover probability is not fitted from successful-shot labels.

The nominal full state space has 84,816 states at four-second resolution. Dynamic programming is exact for this finite approximation, not for actual basketball. Dead-ball events and free throws are bundled into a single chance transition. Four-second timing, score clipping, binary foul status, saturated timeout counts, inferred labels and fixed-opponent behavior are substantive approximations.

## Data and validation

Source: https://github.com/shufinskiy/nba_data

Train: 2016–17 through 2021–22. Evaluation: 2022–23 and 2023–24. Cross-validation is grouped by game. The evaluation seasons were inspected during earlier development; this is held-out-from-fitting evaluation, not a pristine confirmatory experiment.

Exact event duplicates are removed. Shot/event keys must join one-to-one. Possessions adjacent to inconsistent score transitions are excluded. Timeout reconstruction uses the home/away event description because team abbreviation fields are often empty on timeout rows. Same-clock possession boundaries, mandatory-timeout timing and historical rules remain approximations.

`results/sample_review.json` records an AI-assisted reading of 50 event transcripts. It is not an independent human audit and does not establish accuracy of inferred coaching intentions. Source transcripts remain in the local data cache.

## File map

- `data.py`: archive download and possession cleaning.
- `context.py`: historical event context and shot-detail joins.
- `research.py`: transition GLMs, metrics and simulation helpers; reduced-model implementation retained for technical comparison.
- `full_model.py`: full-state MDP, DP/value iteration checks, MC/Q-learning, baselines and sensitivity.
- `measure_ft_rebound.py`: league rate from observed final missed free throws.
- `run_project.py`: complete reproduction entry point.
- `render_results.py`: regenerates final figures and compact report tables.
- `test_research.py`: data, probability, rules and state-encoding tests.
- `results/`: final numerical results, charts and audit metadata.

## Interpretation

The project compares algorithms within an estimated model. Policy values and confidence intervals do not establish that real teams would win more by adopting the policy. Confidence intervals on simulated performance cover simulation sampling; game Brier intervals bootstrap games. Neither interval includes all uncertainty in transition models, labels or rules.

The report explains label bias, limited state coverage, generalization limits and ethics. The team should review the narrative and confirm the course's submission deadline and AI-assistance disclosure requirements before submitting. AI tools assisted implementation, analysis and report drafting; no claim is made that named team members independently performed particular tasks.

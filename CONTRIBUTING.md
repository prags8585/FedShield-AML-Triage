# Working together on FedShield

Five people push to this repo. `main` always holds working, reviewed code.

## Rules
1. **Never push to `main` directly.** Create a branch, open a pull request (PR), get one teammate's review, then merge.
2. **Branch names:** `<area>/<short-description>`, e.g. `models/fed-transformer`, `eval/harness`, `docs/part1-report`.
3. **Link the Linear issue** (e.g. `298-24`) in the PR title or description. One owner per issue.
4. **Run `pytest` before opening a PR.** CI runs it again.
5. **Never commit data, secrets or model checkpoints.** `.gitignore` blocks them. Data lives in GitHub Releases (see below).
6. **The dataset `hi-medium-v1` is frozen.** Do not edit `configs/data_*.yaml`, `scripts/build_v1.py` or `src/fedshield/data/` to change its contents. A real data error is fixed by a new version (`v2`) with an entry in `docs/decisions.md` and all results re-run. Changes to those paths need the data owner's review (see `CODEOWNERS`).
7. **Decisions go in `docs/decisions.md`.** If you change a definition, split, metric or budget, log it there in the same PR.
8. **Models read the frozen data; they do not modify it.** Build model-specific inputs ("views") in `src/fedshield/data/views.py` from `hi-medium-v1`.
9. **Every result must be reproducible:** a config file, a seed, and the dataset version. Results go in `results/runs/<run_id>/` (tables are committed, large prediction files are not).

## Getting started
```bash
git clone https://github.com/prags8585/FedShield-AML-Triage.git && cd FedShield-AML-Triage
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest
gh auth login                          # once; the repository and its data release are private
python scripts/fetch_data.py --raw     # downloads hi-medium-v1 (+ raw IBM files) from the GitHub Release, verifies checksums
```

## Branch / PR flow
```bash
git checkout main && git pull
git checkout -b models/fed-transformer
# ...work, commit often...
git push -u origin models/fed-transformer
gh pr create --fill                  # then ask a teammate to review
```
Use `git pull --rebase` to pick up others' work. Keep PRs small.

## Who owns what
See `CODEOWNERS`. Owners are asked to review PRs touching their area; they do not own the code exclusively.

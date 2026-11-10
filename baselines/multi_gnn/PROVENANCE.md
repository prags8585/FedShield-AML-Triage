# Provenance of the vendored Multi-GNN code

These files are an unmodified copy of **IBM/Multi-GNN** (https://github.com/IBM/Multi-GNN), the reference code of
Egressy et al., "Provably Powerful Graph Neural Networks for Directed Multigraphs" (AAAI 2024).

- Commit: `252b025` ("Fixed major bug with reverse MP, please refork or copy changes."), 2024-02-13
- Licence: Apache License 2.0 (see `LICENSE`); copyright IBM
- Modifications: **none**. The files are kept byte-for-byte so the baseline reproduction runs the authors' code.
  Everything we add (data adapter, runner, log parser, aggregation) lives outside this folder, in `scripts/` and `baselines/`.

How we use it: `python main.py --data <dataset-folder> --model gin --testing --seed <seed>` with no adaptations (plain GIN), run from a
per-run working directory that contains the two JSON files the code reads from the current directory (`data_config.json`,
`model_settings.json`). See `docs/gin_repro.md`.

# MixWeaver

Research code for automatic DJ transition generation between two songs.

Given an outgoing track `A` and an incoming track `B`, the project analyzes musical structure, tempo, key, loudness, and stems, then searches for a transition window and per-stem gain curves that produce a smoother handoff. The current main workflow is the GA-based search pipeline in `searching/` and `experiments/`.

## What the pipeline does

1. Analyze each source track:
   - beat grid and BPM
   - key
   - intro/outro and structure segments
   - integrated loudness
   - Demucs stems
2. Time-stretch track `A` to match track `B` when needed.
3. Extract beat-synchronous stem features.
4. Search over transition candidates with soft scoring and GA optimization.
5. Render the final mix and export summaries, plots, and experiment artifacts.

## Repository layout

- `analysis/`: audio analysis modules for beats, boundaries, key, loudness, tonality, and stem separation
- `modify/`: tempo, pitch, and loudness modification utilities
- `mixer/`: offline rendering utilities and gain-curve definitions
- `searching/`: candidate generation, scoring, and GA search
- `precompute/`: batch scripts for offline analysis and stem extraction
- `experiments/`: candidate and fitness ablations, reporting, and visualization
- `tools/`: utility scripts for output folders and figure regeneration
- `feature_extract.py`: beat-synchronous stem feature extraction
- `trackInfo.py`: the shared `Track` data container used across the pipeline
- `results/`: curated tables and figures reported with the research artifact
- `output/`: generated runs, rendered mixes, JSON summaries, and plots (ignored by Git)

## Data layout and caches

This project assumes the audio library lives outside the repository. The common setup is:

```text
<DJ_ROOT>/
  Genre A/
    track1.mp3
    track2.mp3
  Genre B/
    ...
```

By default, derived data is stored in sibling cache directories. You can also
set either cache root explicitly:

```text
<ANALYSIS_ROOT>/{genre}/{optional-subdirectory}/{track_stem}_{extension}.json
<STEMS_ROOT>/{genre}/{optional-subdirectory}/{track_stem}_{extension}/
  drums.wav
  vocals.wav
  bass.wav
  other.wav
```

If only `--dj-root` is supplied, `<ANALYSIS_ROOT>` defaults to `Analysis` next
to `<DJ_ROOT>`, and `<STEMS_ROOT>` defaults to `Stems` next to `<DJ_ROOT>`.
The precompute scripts and runtime use the same mapping. Replace all angle-bracket
placeholders below with real local paths.

## Main entry points

### 1. Precompute track analysis

Computes beat grids, BPM, key, and MSAF-based intro/outro / segment information, then writes JSON files under `Analysis/`.

```bash
python precompute/precompute_track_analysis.py --dj-root <DJ_ROOT>
python precompute/precompute_track_analysis.py --dj-root <DJ_ROOT> --genre "EDM Progressive House" --force
```

Useful flags:

- `--analysis-root`
- `--genre`
- `--force`
- `--fail-fast`
- `--limit`

### 2. Precompute stems

Runs Demucs separation and stores per-track stem folders under `Stems/`.

```bash
python precompute/precompute_track_stems.py --dj-root <DJ_ROOT>
python precompute/precompute_track_stems.py --dj-root <DJ_ROOT> --genre "Bass House" --device auto --force
```

Useful flags:

- `--stems-root`
- `--genre`
- `--force`
- `--fail-fast`
- `--limit`
- `--device {auto,cuda,cpu}` (`auto` uses CUDA when available, otherwise CPU)

### 3. Run the single-pair GA search pipeline

Run the module from the repository root; no source-code edits are needed:

```bash
python -m searching.searching_pipeline \
  --track-a "<DJ_ROOT>/Genre A/Track A.wav" \
  --track-b "<DJ_ROOT>/Genre B/Track B.wav" \
  --dj-root "<DJ_ROOT>" \
  --analysis-root "<ANALYSIS_ROOT>" \
  --stems-root "<STEMS_ROOT>" \
  --device auto
```

`--analysis-root` and `--stems-root` are optional when using the sibling-cache
defaults described above. Both require `--dj-root` when supplied. The command
validates that both tracks are inside `--dj-root` and writes a timestamped run
under `output/` by default. Use `--help` for seeds, output directory, run name,
and source-copy options.

### 4. Run batch experiments

Create a private local manifest from the public template, replace both audio
placeholders, and set `enabled` to `true` for every pair you want to run:

```bash
cp experiments/data/song_pairs.template.json experiments/data/song_pairs.local.json
```

Local `song_pairs*.json` manifests are ignored by Git; the template remains
tracked. Run either experiment from the repository root:

```bash
python -m experiments.candidate_ablation.run \
  --manifest experiments/data/song_pairs.local.json \
  --dj-root "<DJ_ROOT>" --device auto

python -m experiments.fitness_ablation.run \
  --manifest experiments/data/song_pairs.local.json \
  --dj-root "<DJ_ROOT>" --device auto
```

Add `--analysis-root` and `--stems-root` when you do not use the sibling-cache
defaults. Use `--pair-id`, `--seeds`, `--max-workers`, and `--resume-run-dir`
to select or resume batch work.

Important batch functions include:

- `run_candidate_ablation(...)`
- `run_candidate_ablation_from_manifest(...)`
- `run_fitness_ablation(...)`
- `run_fitness_ablation_from_manifest(...)`

## Visualization and utility scripts

Useful tools in `tools/`:

- `redraw_boxplots_from_output_json.py`: redraw boxplots from saved batch JSON
- `redraw_winrate_from_output_json.py`: redraw win-rate plots from saved batch JSON
- `delete_output_stems.py`: remove generated stem WAV files from output directories

Examples:

```bash
python tools/redraw_boxplots_from_output_json.py output/some_batch_dir --title "Candidate Ablation"
python tools/redraw_winrate_from_output_json.py output/some_batch_dir --title "Win Rate"
```

## Outputs

Generated artifacts are typically written under:

```text
output/run_YYYYMMDD_HHMMSS*/
```

Depending on the workflow, a run directory may contain:

- rendered transition audio
- copied source tracks
- JSON summaries
- CSV exports
- GA convergence plots
- boxplots and win-rate plots

Generated `output/`, analysis caches, stems, audio files, model weights, and
private song-pair manifests are excluded by `.gitignore`. Curated, publication-ready
tables and figures belong under `results/` and remain tracked.

## Core implementation notes

- Stem order is consistently `("drums", "vocals", "bass", "other")`.
- Beat grids use shape `(N, 2)`, where column `0` is time in seconds and column `1` is beat type.
- Gain values and loudness values are handled in dB.
- Track `A` is the outgoing track and is typically tempo-matched to track `B`.
- The current search workflow is soft-scoring-driven.

## License

Unless otherwise noted, the MixWeaver source code is licensed under the
[GNU Affero General Public License v3.0 or later](LICENSE)
(`AGPL-3.0-or-later`). See `LICENSE` for the complete terms.

Parts of this project are adapted from, or depend on, third-party software.
Their copyright and license notices are documented in
`THIRD_PARTY_NOTICES.md` and remain applicable.

The project license applies to the MixWeaver source code only. It does not
grant rights to third-party music recordings, separated stems, rendered audio,
datasets, experiment responses, or model weights unless those materials are
explicitly accompanied by their own license.

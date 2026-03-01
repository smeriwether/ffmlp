# Fantasy Football MLP

A neural network for predicting next-season fantasy football points per game for QB/RB/WR/TE players.

## Setup

Requires Python 3.10+ and [uv](https://github.com/astral-sh/uv).

Install dependencies (creates a virtual environment automatically):

```bash
uv sync
```

## Usage

Train the model:

```bash
uv run python train.py
```

Evaluate on test data:

```bash
uv run python predict.py
```

## Data

Place CSV files in `inputs/`:

- `fantasy_data_wr_te.csv` - WR/TE player stats
- `fantasy_data_combined.csv` - All positions (used for team-level stats)

Required columns: `Key`, `Year`, `Tm`, `birth_date`, `Pass_Yds`, `Pass_TD`, `Pass_Int`, `Pass_Att`, `Rush_Yds`, `Rush_TD`, `Rush_Att`, `Rec_Yds`, `Rec_TD`, `Rec_Rec`, `Rec_Tgt`, `Rec_Catch%`, `FmbLost`, `G`, `GS`, `ProBowl`, `AllPro`, `draft_pick`

## Features

The model uses 17 features:

| Feature | Description |
|---------|-------------|
| Rec_Rec_per_game | Receptions per game |
| Rec_TD_per_game | Receiving TDs per game |
| Rec_Yds_per_game | Receiving yards per game |
| Rec_Catch% | Catch percentage |
| Rec_Tgt_per_game | Targets per game |
| Rec_Tgt_Total_Pass_Attempts% | Target share of team pass attempts |
| Fmb_per_game | Fumbles per game |
| games_played_pct | Games played percentage |
| games_started_pct | Games started percentage |
| ProBowl | Pro Bowl selection (binary) |
| AllPro | All-Pro selection (binary) |
| draft_pick | Draft position (300 for undrafted) |
| age | Age at season start (Sept 1) |
| Did_Change_Team | Changed teams next season (binary) |
| Team_Pass_Attempts | Team total pass attempts |
| Team_Rush_Attempts | Team total rush attempts |
| Team_Pass_Rate | Team pass attempts / total plays |

## Scoring

PPR fantasy scoring:

- Passing: 1 pt / 25 yds, 4 pts / TD, -2 pts / INT
- Rushing: 1 pt / 10 yds, 6 pts / TD
- Receiving: 1 pt / 10 yds, 6 pts / TD, 1 pt / reception
- Fumbles: -2 pts

## Reproducibility

Both `train.py` and `predict.py` accept a `--seed` flag (default: `42`) that sets Python, NumPy, and PyTorch random seeds for reproducible results:

```bash
uv run python train.py --seed 123
uv run python predict.py --seed 123
```

## Model

3-layer MLP (64 → 32 → 1) with ReLU activations, trained using Smooth L1 loss with early stopping.

Data splits:
- Train: 1970-2014
- Validation: 2015-2019
- Test: 2020-2024

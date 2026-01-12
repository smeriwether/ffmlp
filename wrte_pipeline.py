from utils.feature_pipeline import build_feature_pipeline

WRTE_FEATURES = [
    "Rec_Rec_per_game",
    "Rec_TD_per_game",
    "Rec_Yds_per_game",
    "Rec_Catch%",
    "Rec_Tgt_per_game",
    "Rec_Tgt_Total_Pass_Attempts%",
    "Fmb_per_game",
    "games_played_pct",
    "games_started_pct",
    "ProBowl",
    "AllPro",
    "draft_pick",
    "age",
    "Did_Change_Team",
    "Team_Pass_Attempts",
    "Team_Rush_Attempts",
    "Team_Pass_Rate",
]


TEAM_STATS_CSV = "inputs/fantasy_data_combined.csv"


def build_wrte_dataset(
    csv_path: str,
    start_year: int | None = None,
    end_year: int | None = None,
    means: list[float] | None = None,
    stds: list[float] | None = None,
    team_stats_csv_path: str = TEAM_STATS_CSV,
) -> tuple[list[tuple[list[float], float]], list[float], list[float]]:
    """Build standardized WR/TE feature vectors with next season fantasy scores.

    Args:
        csv_path: Path to the fantasy data CSV
        start_year: Include rows from this year onwards (inclusive)
        end_year: Include rows up to this year (inclusive)
        means: Pre-computed means for standardization (e.g., from training data)
        stds: Pre-computed stds for standardization (e.g., from training data)
        team_stats_csv_path: Path to combined CSV for team-level stats (pass attempts)

    Returns:
        Tuple of (data, means, stds) where data is list of (feature_vector, next_season_score).
    """
    return build_feature_pipeline(
        csv_path,
        feature_columns=WRTE_FEATURES,
        default_values={"draft_pick": 300, "age": 25},
        start_year=start_year,
        end_year=end_year,
        means=means,
        stds=stds,
        team_stats_csv_path=team_stats_csv_path,
    )

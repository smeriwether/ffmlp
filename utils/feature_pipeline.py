import statistics

from .parse_fantasy_data import parse_fantasy_data_csv


def build_feature_pipeline(
    csv_path: str,
    feature_columns: list[str],
    default_values: dict[str, float] | None = None,
    start_year: int | None = None,
    end_year: int | None = None,
    means: list[float] | None = None,
    stds: list[float] | None = None,
    team_stats_csv_path: str | None = None,
) -> tuple[list[tuple[list[float], float]], list[float], list[float]]:
    """Build standardized feature vectors paired with next season fantasy scores.

    Args:
        csv_path: Path to the CSV file
        feature_columns: List of column names to extract as features
        default_values: Optional defaults for missing/empty values
        start_year: Include rows from this year onwards (inclusive)
        end_year: Include rows up to this year (inclusive)
        means: Pre-computed means for standardization (e.g., from training data)
        stds: Pre-computed stds for standardization (e.g., from training data)
        team_stats_csv_path: Path to CSV with all positions for team-level stats

    Returns:
        Tuple of (data, means, stds) where data is list of (feature_vector, next_season_score).
        Feature vectors are standardized (zero mean, unit variance).
    """
    if default_values is None:
        default_values = {}

    rows = parse_fantasy_data_csv(csv_path, team_stats_csv_path)

    # Filter to rows with next season score and within year range
    filtered_rows = []
    for r in rows:
        if r["next_season_score"] <= 0:
            continue
        year = int(r["Year"])
        if start_year is not None and year < start_year:
            continue
        if end_year is not None and year > end_year:
            continue
        filtered_rows.append(r)

    # Extract raw feature values
    raw_features: list[list[float]] = []
    targets: list[float] = []

    for row in filtered_rows:
        features = []
        for col in feature_columns:
            val = row[col]
            if val == "" or val is None:
                features.append(default_values.get(col, 0.0))
            else:
                features.append(float(val))
        raw_features.append(features)
        targets.append(row["next_season_score"])

    # Compute mean and std for each feature (if not provided)
    num_features = len(feature_columns)
    if means is None or stds is None:
        means = []
        stds = []
        for i in range(num_features):
            col_values = [f[i] for f in raw_features]
            means.append(statistics.mean(col_values))
            stds.append(statistics.stdev(col_values) if len(col_values) > 1 else 1.0)

    # Standardize features
    result: list[tuple[list[float], float]] = []

    for features, target in zip(raw_features, targets):
        standardized = []
        for i, val in enumerate(features):
            std = stds[i] if stds[i] != 0 else 1.0
            standardized.append((val - means[i]) / std)
        result.append((standardized, target))

    return result, means, stds

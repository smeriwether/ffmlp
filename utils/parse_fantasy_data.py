import csv
from datetime import date

from .age import compute_age
from .fantasy_score import compute_fantasy_score


def parse_fantasy_data_csv(csv_path: str, team_stats_csv_path: str | None = None) -> list[dict]:
    """Parse fantasy data CSV and add next season fantasy score for each row.

    Args:
        csv_path: Path to the CSV file
        team_stats_csv_path: Path to CSV with all positions for team stats (defaults to csv_path)

    Returns:
        List of row dicts with new 'next_season_score' column.
        Value is 0 if player has no next season in dataset.
    """
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Load team stats from combined file if provided (needed for team pass attempts)
    if team_stats_csv_path:
        with open(team_stats_csv_path) as f:
            reader = csv.DictReader(f)
            team_stats_rows = list(reader)
    else:
        team_stats_rows = rows

    # Build lookup: {(Key, Year): fantasy_points_per_game}
    score_lookup: dict[tuple[str, int], float] = {}
    for row in rows:
        key = row["Key"]
        year = int(row["Year"])
        games = int(row["G"]) if row["G"] else 0
        if games == 0:
            continue
        score = compute_fantasy_score(
            passing_yards=float(row["Pass_Yds"]),
            passing_tds=int(row["Pass_TD"]),
            passing_ints=int(row["Pass_Int"]),
            rushing_yards=float(row["Rush_Yds"]),
            rushing_tds=int(row["Rush_TD"]),
            carries=int(row["Rush_Att"]),
            receiving_yards=float(row["Rec_Yds"]),
            receiving_tds=int(row["Rec_TD"]),
            receptions=int(float(row["Rec_Rec"])),
            fumbles=int(float(row["FmbLost"])),
        )
        score_lookup[(key, year)] = score / games

    # Build lookup: {(Team, Year): total_pass_attempts} from team stats file
    team_pass_attempts: dict[tuple[str, int], int] = {}
    team_rush_attempts: dict[tuple[str, int], int] = {}
    for row in team_stats_rows:
        team = row["Tm"]
        year = int(row["Year"])
        pass_att = int(row["Pass_Att"])
        rush_att = int(row["Rush_Att"])
        team_pass_attempts[(team, year)] = team_pass_attempts.get((team, year), 0) + pass_att
        team_rush_attempts[(team, year)] = team_rush_attempts.get((team, year), 0) + rush_att

    # Build lookup: {(Key, Year): Team} for team change detection
    player_team_lookup: dict[tuple[str, int], str] = {}
    for row in rows:
        key = row["Key"]
        year = int(row["Year"])
        team = row["Tm"]
        player_team_lookup[(key, year)] = team

    # Add computed features to each row
    for row in rows:
        key = row["Key"]
        year = int(row["Year"])
        team = row["Tm"]

        # next_season_score
        next_year_score = score_lookup.get((key, year + 1), 0)
        row["next_season_score"] = next_year_score

        # age at start of NFL season (September 1)
        birth_date = row.get("birth_date", "")
        if birth_date:
            season_start = date(year+1, 9, 1)
            row["age"] = compute_age(birth_date, season_start)
        else:
            row["age"] = ""

        # Rec_Tgt_Total_Pass_Attempts%: targets / team total pass attempts
        targets = float(row["Rec_Tgt"]) if row["Rec_Tgt"] else 0
        total_pass_att = team_pass_attempts.get((team, year), 0)
        total_rush_att = team_rush_attempts.get((team, year), 0)
        if total_pass_att > 0:
            row["Rec_Tgt_Total_Pass_Attempts%"] = targets / total_pass_att
        else:
            row["Rec_Tgt_Total_Pass_Attempts%"] = 0

        # Team-level stats
        row["Team_Pass_Attempts"] = total_pass_att
        row["Team_Rush_Attempts"] = total_rush_att
        total_plays = total_pass_att + total_rush_att
        row["Team_Pass_Rate"] = total_pass_att / total_plays if total_plays > 0 else 0

        # Did_Change_Team: 1 if changed teams next year, 0 otherwise
        next_year_team = player_team_lookup.get((key, year + 1))
        if next_year_team is None:
            row["Did_Change_Team"] = 0  # No next year data, assume no change
        elif next_year_team != team:
            row["Did_Change_Team"] = 1
        else:
            row["Did_Change_Team"] = 0

    return rows

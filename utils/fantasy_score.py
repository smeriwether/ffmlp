# Scoring constants
PASSING_YARDS_PER_POINT = 25
PASSING_TD_POINTS = 4
INTERCEPTION_POINTS = -2

RUSHING_YARDS_PER_POINT = 10
RUSHING_TD_POINTS = 6
CARRY_POINTS = 0

RECEIVING_YARDS_PER_POINT = 10
RECEIVING_TD_POINTS = 6
RECEPTION_POINTS = 1

FUMBLE_POINTS = -2


def compute_fantasy_score(
    passing_yards: float = 0,
    passing_tds: int = 0,
    passing_ints: int = 0,
    receiving_yards: float = 0,
    receiving_tds: int = 0,
    receptions: int = 0,
    carries: int = 0,
    rushing_yards: float = 0,
    rushing_tds: int = 0,
    fumbles: int = 0,
) -> float:
    """Compute fantasy football score from player stats.

    Args:
        passing_yards: Total passing yards
        passing_tds: Number of passing touchdowns
        passing_ints: Number of interceptions thrown
        receiving_yards: Total receiving yards
        receiving_tds: Number of receiving touchdowns
        receptions: Number of receptions
        carries: Number of rushing attempts
        rushing_yards: Total rushing yards
        rushing_tds: Number of rushing touchdowns
        fumbles: Number of fumbles lost

    Returns:
        Total fantasy points as a float.
    """
    passing_score = (
        passing_yards / PASSING_YARDS_PER_POINT
        + passing_tds * PASSING_TD_POINTS
        + passing_ints * INTERCEPTION_POINTS
    )

    rushing_score = (
        rushing_yards / RUSHING_YARDS_PER_POINT
        + rushing_tds * RUSHING_TD_POINTS
        + carries * CARRY_POINTS
    )

    receiving_score = (
        receiving_yards / RECEIVING_YARDS_PER_POINT
        + receiving_tds * RECEIVING_TD_POINTS
        + receptions * RECEPTION_POINTS
    )

    fumble_score = fumbles * FUMBLE_POINTS

    return passing_score + rushing_score + receiving_score + fumble_score

from datetime import date


def compute_age(birth_date_str: str, reference_date: date | None = None) -> int:
    """Compute numeric age from a birth date string.

    Args:
        birth_date_str: Birth date in YYYY-MM-DD format (e.g., "1993-06-13")
        reference_date: Date to compute age as of. Defaults to today.

    Returns:
        Age in years as an integer.
    """
    if reference_date is None:
        reference_date = date.today()

    year, month, day = map(int, birth_date_str.split("-"))
    birth_date = date(year, month, day)

    age = reference_date.year - birth_date.year
    if (reference_date.month, reference_date.day) < (birth_date.month, birth_date.day):
        age -= 1

    return age

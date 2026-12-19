def average(values):
    filtered = [v for v in values if v is not None]
    if not filtered:
        raise ValueError("no valid values")
    return sum(filtered) / len(filtered)

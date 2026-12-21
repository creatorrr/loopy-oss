"""Choose six pose-stamped exposures while retaining context before a quick turn."""


def six_exposures(rows):
    earlier = rows[:-4]
    context = [earlier[0], earlier[len(earlier) // 2]] if len(earlier) >= 2 else earlier
    return context + rows[-4:]

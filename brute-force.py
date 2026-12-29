"""
Brute-force solver for the mixed medley relay team-selection problem.

This is a plain, fully-exhaustive version (no pruning or optimisation
tricks) meant to be easy to read and check by eye against the ILP in
main.py. It should produce the same objective value.

How it works
------------
1. For every age band, try every possible (2 men, 2 women) team whose
   combined age fits the band's range, and every way of assigning
   those 4 swimmers to the 4 strokes. Keep the fastest valid one.
2. Then try every combination of "field this band with its team" /
   "leave this band empty" across all age bands, skipping any
   combination that reuses a swimmer, and keep whichever combination
   gives the lowest total cost.
"""

from itertools import combinations, permutations

import pandas as pd

from swimmer import Swimmer

STROKES = ['freestyle', 'back', 'breast', 'fly']
PRINT_ORDER = ['back', 'breast', 'fly', 'freestyle']


# region Data loading (identical to main.py)

def read_swimmer_data(path="brute-force.xls", sheet_name="mixed"):
    df = pd.read_excel(path, sheet_name=sheet_name)
    swimmers = []
    for _, row in df.iterrows():
        swimmer = Swimmer(int(row['Number']),
                           row['Sex'],
                           int(row['Age']),
                           clean_time(row['Freestyle']),
                           clean_time(row['Back']),
                           clean_time(row['Breast']),
                           clean_time(row['Fly']))
        swimmers.append(swimmer)
    return swimmers


def read_record_data(path="brute-force.xls", sheet_name="records"):
    df = pd.read_excel(path, sheet_name=sheet_name)
    records = []
    for _, row in df.iterrows():
        records.append(float(row['RecordSeconds']))
    return records


def clean_time(value):
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

# endregion


def fastest_stroke_assignment(four_swimmers, times):
    """
    Try all 24 ways of assigning these 4 swimmers to the 4 strokes and
    return the fastest one that's fully valid (every swimmer has a
    recorded time for the stroke they're assigned).

    Returns (total_time, {stroke: swimmer_number}), or None if no
    assignment of these 4 swimmers is valid.
    """
    best_time = None
    best_assignment = None

    for ordering in permutations(four_swimmers):
        assignment = dict(zip(STROKES, ordering))

        total_time = 0.0
        valid = True
        for stroke, swimmer_number in assignment.items():
            swimmer_time = times[swimmer_number][stroke]
            if swimmer_time is None:
                valid = False
                break
            total_time += swimmer_time

        if valid and (best_time is None or total_time < best_time):
            best_time = total_time
            best_assignment = assignment

    if best_assignment is None:
        return None
    return best_time, best_assignment


def find_teams_for_band(age_low, age_high, men, women, times):
    """
    Every valid team for one age band: every (2 men, 2 women)
    combination whose ages sum to within [age_low, age_high], paired
    with its fastest valid stroke assignment.

    Returns a list of (total_time, four_swimmers, stroke_assignment).
    """
    teams = []

    for two_men in combinations(men, 2):
        for two_women in combinations(women, 2):
            four_swimmers = two_men + two_women
            total_age = sum(swimmer.age for swimmer in four_swimmers)

            if total_age < age_low or total_age > age_high:
                continue

            swimmer_numbers = tuple(swimmer.number for swimmer in four_swimmers)
            result = fastest_stroke_assignment(swimmer_numbers, times)
            if result is not None:
                total_time, assignment = result
                teams.append((total_time, swimmer_numbers, assignment))

    return teams


def find_best_overall_selection(band_teams, records, num_bands, penalty):
    """
    Try every combination of "field this band" / "leave it empty"
    across all bands, skipping combinations that reuse a swimmer, and
    return the one with the lowest total cost.

    band_teams[j] is the list of valid teams for band j (1-indexed).
    A "choice" is a list of (band_number, team_or_None) pairs, where
    team_or_None is either None (band left empty) or
    (swimmer_numbers, stroke_assignment, total_time).
    """
    best_cost = float("inf")
    best_choice = None

    def try_band(band_number, used_swimmers, cost_so_far, choice_so_far):
        nonlocal best_cost, best_choice

        if band_number > num_bands:
            if cost_so_far < best_cost:
                best_cost = cost_so_far
                best_choice = list(choice_so_far)
            return

        # Option A: leave this band empty
        choice_so_far.append((band_number, None))
        try_band(band_number + 1, used_swimmers, cost_so_far + penalty, choice_so_far)
        choice_so_far.pop()

        # Option B: field this band with each of its valid teams
        for total_time, swimmer_numbers, assignment in band_teams[band_number]:
            if any(number in used_swimmers for number in swimmer_numbers):
                continue  # a swimmer in this team is already used elsewhere

            for number in swimmer_numbers:
                used_swimmers.add(number)

            choice_so_far.append((band_number, (swimmer_numbers, assignment, total_time)))
            band_cost = total_time - records[band_number - 1]
            try_band(band_number + 1, used_swimmers, cost_so_far + band_cost, choice_so_far)
            choice_so_far.pop()

            for number in swimmer_numbers:
                used_swimmers.discard(number)

    try_band(1, set(), 0.0, [])
    return best_cost, best_choice


def print_solution(swimmers_by_number, records, age_bands_tuple, best_cost, best_choice, penalty):
    print(f"\nBrute-force objective value: {best_cost:.2f}\n")
    fielded_count = 0

    for band_number, team in best_choice:
        low, high = age_bands_tuple[band_number - 1]

        if team is None:
            print(f"Age band {band_number} ({low}-{high}): not fielded\n")
            continue

        fielded_count += 1
        swimmer_numbers, assignment, total_time = team
        print(f"Age band {band_number} ({low}-{high}): FIELDED")

        for stroke in PRINT_ORDER:
            swimmer_number = assignment[stroke]
            swimmer = swimmers_by_number[swimmer_number]
            print(f"  {stroke.capitalize()}: Swimmer {swimmer_number} ({swimmer.sex}, {swimmer.age}): "
                  f"{swimmer.get_time(stroke):.2f}s")

        record = records[band_number - 1]
        diff = total_time - record
        print(f"  Team total: {total_time:.2f}s | Record: {record:.2f}s | Difference: {diff:+.2f}s\n")

    total_diff = best_cost - penalty * (len(age_bands_tuple) - fielded_count)
    print(f"Cumulative time difference: {total_diff:+.2f}s")


def main():
    swimmers = read_swimmer_data('brute-force.xls', 'mixed')
    records = read_record_data('brute-force.xls', 'records')
    age_bands_tuple = [(72, 99), (100, 119), (120, 159), (160, 199),
                        (200, 239), (240, 279), (280, 319), (320, 359)]
    penalty = 1000

    men = [s for s in swimmers if s.sex == "M"]
    women = [s for s in swimmers if s.sex == "F"]
    times = {s.number: {stroke: s.get_time(stroke) for stroke in STROKES} for s in swimmers}
    swimmers_by_number = {s.number: s for s in swimmers}

    print(f"Loaded {len(swimmers)} swimmers ({len(men)} men, {len(women)} women)\n")

    band_teams = {}
    for band_number, (age_low, age_high) in enumerate(age_bands_tuple, start=1):
        band_teams[band_number] = find_teams_for_band(age_low, age_high, men, women, times)
        print(f"Age band {band_number} ({age_low}-{age_high}): {len(band_teams[band_number])} valid teams")

    best_cost, best_choice = find_best_overall_selection(band_teams, records, len(age_bands_tuple), penalty)
    print_solution(swimmers_by_number, records, age_bands_tuple, best_cost, best_choice, penalty)


if __name__ == "__main__":
    main()
from swimmer import Swimmer
import pandas as pd
import gurobipy as gp


def main():
    swimmers = read_swimmer_data('freestyle-test-data.xls', 'mixed')  # read the swimmer data from the Excel file
    # Getting all the sets that we will need for the ILP Model
    penalty = 1000 # penalty for not fielding a team in an age band
    M = [s.get_number() for s in swimmers if s.get_sex() == "M"]  # a list of all the male swimmers
    F = [s.get_number() for s in swimmers if s.get_sex() == "F"]  # a list of all the female swimmers
    S = ['freestyle', 'back', 'breast', 'fly'] # a list of all the strokes
    A = list(range(1, 9)) # a list of all the age bands (1=76-99, 2=100-119, 3=120-159, 4=160-199, 5=200-239, 6=240-279, 7=280-319, 8=320-359)
    age_bands_tuple = [(72,99), (100, 119), (120, 159), (160, 199), (200, 239), (240, 279), (280, 319), (320, 359)]
    ages = [s.age for s in swimmers] # a list of all the ages of the swimmers
    records = read_record_data('freestyle-test-data.xls', 'records') # a list of the record times for each stroke
    times = {swimmer.number : {stroke: swimmer.get_time(stroke) for stroke in S} for swimmer in swimmers} # a dictionary of the times for each swimmer and stroke
    '''
    swimmer i :
        {
            'freestyle': ...,
            'back': ...,
            'breast': ..,
            'fly': ...
        }
    '''
    print(f"Loaded {len(times)} times\n")
    print(f"Loaded {len(M)} men\n")
    print(f"Loaded {len(F)} women\n")


    # Setting up the ILP for the mixed medley selection problem
    model = gp.Model("mixed_medley_selection")

    # Add our decision variables
    x = model.addVars([(s.number,band, stroke) for s in swimmers for band in A for stroke in S if times[s.number][stroke] is not None], vtype=gp.GRB.BINARY, name="x")
    y = model.addVars(A, vtype=gp.GRB.BINARY, name="y") # represents whether an age band has a team fielded or not

    # Set the objective function according to the methodology
    model.setObjective(
        gp.quicksum(
            gp.quicksum(times[i][k] * x[i, j, k]  for i in times.keys() for k in S if (i, j, k) in x) - y[j] * records[j - 1] + penalty * (1 - y[j]) for j in A), 
                sense=gp.GRB.MINIMIZE
    )

    # Adding the constraints to the model
    # Constraint 1: Each swimmer is included at most once for team selection
    model.addConstrs(
        gp.quicksum(x[i, j, k] for j in A for k in S if (i, j, k) in x) <= 1 for i in times.keys()
    )

    # Constraint 2: Each age band must have either 4 or 0 swimmers fielded
    # THIS CONSTRAINT IS REDUNDANT BECAUSE OF CONSTRAINTS 3 AND 4, BUT I WILL LEAVE IT IN FOR EXPLANATORY PURPOSES
    '''model.addConstrs(
        gp.quicksum(x[i, j, k] for i in times.keys() for k in S if (i, j, k) in x) == 4 * y[j] for j in A
    )'''

    # Constraint 3: There must be 2 men in a team, or none
    model.addConstrs(
        gp.quicksum(x[i, j, k] for i in M for k in S if (i, j, k) in x) == 2 * y[j] for j in A
    )

    # Constraint 4: There must be 2 women in a team, or none
    model.addConstrs(
        gp.quicksum(x[i, j, k] for i in F for k in S if (i, j, k) in x) == 2 * y[j] for j in A
    )

    # Constraint 5: Each swimmer can only be assigned to one age band and one stroke
    model.addConstrs(
        gp.quicksum(x[i, j, k] for i in times.keys() if (i, j, k) in x) == y[j] for j in A for k in S 
    )

    # Constraint 6: The cumulative age of swimmers in an age band must be below the upper limit of the age band
    model.addConstrs(
        gp.quicksum(x[i, j, k] * ages[i - 1] for i in times.keys() for k in S if (i, j, k) in x) <= age_bands_tuple[j-1][1] * y[j] for j in A
    )

    # Constraint 7: The cumulative age of swimmers in an age band must be above the lower limit of the age band
    model.addConstrs(
        gp.quicksum(x[i, j, k] * ages[i - 1] for i in times.keys() for k in S if (i, j, k) in x) >= age_bands_tuple[j-1][0] * y[j] for j in A
    )

    model.optimize()

    # --- Search the solution pool for the target assignment ---
    target = {
        (1, 2, 'back'),    (2, 2, 'breast'),  (33, 2, 'fly'),  (38, 2, 'freestyle'),
        (4, 3, 'back'),    (7, 3, 'breast'),  (34, 3, 'fly'),  (36, 3, 'freestyle'),
        (8, 4, 'back'),    (12, 4, 'breast'), (40, 4, 'fly'),  (45, 4, 'freestyle'),
        (11, 5, 'back'),   (16, 5, 'breast'), (46, 5, 'fly'),  (48, 5, 'freestyle'),
        (20, 6, 'back'),   (23, 6, 'breast'), (51, 6, 'fly'),  (54, 6, 'freestyle'),
        (26, 7, 'back'),   (28, 7, 'breast'), (62, 7, 'fly'),  (65, 7, 'freestyle'),
        (27, 8, 'back'),   (32, 8, 'breast'), (66, 8, 'fly'),  (67, 8, 'freestyle'),
    }

    STROKE_ORDER = ['back', 'breast', 'fly', 'freestyle']
    stroke_rank = {stroke: idx for idx, stroke in enumerate(STROKE_ORDER)}

    print(f"\nObjective value: {model.ObjVal}\n")

    for j in A:
        if y[j].X > 0.5:
            print(f"Age band {j} ({age_bands_tuple[j-1][0]}-{age_bands_tuple[j-1][1]}): FIELDED")
            band_time = 0.0

            # collect this band's assignments first, then sort by stroke order
            band_assignments = [
                (i, jj, k) for (i, jj, k) in x.keys()
                if jj == j and x[i, jj, k].X > 0.5
            ]
            band_assignments.sort(key=lambda ijk: stroke_rank[ijk[2]])

            for (i, jj, k) in band_assignments:
                swimmer_time = times[i][k]
                band_time += swimmer_time
                print(f"  {k.capitalize()}: Swimmer {i} ({swimmers[i-1].sex}, {swimmers[i-1].age}): {swimmer_time:.2f}s")

            record = records[j - 1]
            diff = band_time - record
            print(f"  Team total: {band_time:.2f}s | Record: {record:.2f}s | Difference: {diff:+.2f}s\n")
        else:
            print(f"Age band {j} ({age_bands_tuple[j-1][0]}-{age_bands_tuple[j-1][1]}): not fielded\n")

    num_fielded = sum(y[j].X for j in A)
    total_diff = model.ObjVal - penalty * (len(A) - num_fielded)

    print(f"Cumulative time difference: {total_diff:+.2f}s")
    




def print_times(times):
    for i in range(1,len(times) + 1):
        print(f"Times for swimmer {i}:\n")
        print(f"")
        for stroke in ['freestyle', 'back', 'breast', 'fly']:
            if times[i][stroke] is not None:
                print(f"Time for stroke {stroke}: {times[i][stroke]}")

 # region Read swimmer data from Excel file

def read_swimmer_data(path="data.xls", sheet_name="mixed"):

    df = pd.read_excel(path, sheet_name=sheet_name) # read file into a data frame

    swimmers = []

    for _, row in df.iterrows():  # loop over each row of the data frame

        swimmer = Swimmer(int(row['Number']),
                        row['Sex'],
                        int(row['Age']),
                        clean_time(row['Freestyle']),
                        clean_time(row['Back']),
                        clean_time(row['Breast']),
                        clean_time(row['Fly']))

        swimmers.append(swimmer) # add the swimmer to the list

    return swimmers

def read_record_data(path="data.xls", sheet_name="records"):
    df = pd.read_excel(path, sheet_name=sheet_name)
    records = []
    for _, row in df.iterrows():
        records.append(float(row['RecordSeconds']))

    for r in records:
        print(f"Record time: {r}")
    return records

def clean_time(value):
    if pd.isna(value): # check if the value is missing
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

if __name__ == "__main__":
    main()
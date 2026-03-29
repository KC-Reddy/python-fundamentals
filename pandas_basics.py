import pandas as pd

# ── 1. Create DataFrame ────────────────────────────────────────────────────────
data = {
    "name":     ["Krishna", "Arjun", "Priya", "Sneha", "Rahul"],
    "age":      [23, 25, 22, 24, 26],
    "city":     ["Bangalore", "Hyderabad", "Chennai", "Pune", "Mumbai"],
    "cgpa":     [8.4, 7.2, 9.1, 6.8, 7.8],
    "employed": [True, False, True, False, True],
}

df = pd.DataFrame(data)

# ── 2. Basic Exploration ───────────────────────────────────────────────────────
print("=" * 50)
print("BASIC EXPLORATION")
print("=" * 50)

print("\n--- head() — first 5 rows ---")
print(df.head())

print("\n--- shape — (rows, columns) ---")
print(df.shape)

print("\n--- columns ---")
print(df.columns.tolist())

print("\n--- dtypes — data type of each column ---")
print(df.dtypes)

print("\n--- describe() — stats for numeric columns ---")
print(df.describe())

# ── 3. Column Selection ────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("COLUMN SELECTION")
print("=" * 50)

print("\n--- Single column: cgpa ---")
print(df["cgpa"])

print("\n--- Multiple columns: name + cgpa ---")
print(df[["name", "cgpa"]])

# ── 4. Filter: cgpa > 7.5 ─────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("FILTERING")
print("=" * 50)

print("\n--- Students with CGPA above 7.5 ---")
high_cgpa = df[df["cgpa"] > 7.5]
print(high_cgpa)

# ── 5. Filter: employed == True ───────────────────────────────────────────────
print("\n--- Employed students ---")
employed_students = df[df["employed"] == True]
print(employed_students)

# ── 6. Add grade column ────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("NEW COLUMN: GRADE")
print("=" * 50)

def assign_grade(cgpa):
    if cgpa > 8.0:
        return "Distinction"
    elif cgpa > 7.0:
        return "First Class"
    else:
        return "Second Class"

df["grade"] = df["cgpa"].apply(assign_grade)

print("\n--- DataFrame with grade column ---")
print(df[["name", "cgpa", "grade"]])

# ── 7. Sort by cgpa descending ────────────────────────────────────────────────
print("\n" + "=" * 50)
print("SORTED BY CGPA (descending)")
print("=" * 50)

df_sorted = df.sort_values("cgpa", ascending=False)
print(df_sorted[["name", "cgpa", "grade"]].to_string(index=False))

# ── 8. Group by employed → mean cgpa ─────────────────────────────────────────
print("\n" + "=" * 50)
print("GROUP BY: mean CGPA by employment status")
print("=" * 50)

grouped = df.groupby("employed")["cgpa"].mean().reset_index()
grouped.columns = ["employed", "mean_cgpa"]
grouped["employed"] = grouped["employed"].map({True: "Employed", False: "Not Employed"})
print(grouped.to_string(index=False))

print("\n" + "=" * 50)
print("Done.")
print("=" * 50)

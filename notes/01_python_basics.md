# Python Basics — Study Notes
**Covers:** Days 1–3 | Variables, Functions, f-strings, Lists, Dicts, Loops, zip, List Comprehension, NumPy

---

## 1. Variables and Data Types

**What it is:** A variable is a named container that stores a value. Python automatically detects the type — no need to declare it explicitly.

**Core types:**
| Type | Example | Notes |
|------|---------|-------|
| `int` | `age = 25` | Whole numbers |
| `float` | `gpa = 3.8` | Decimal numbers |
| `str` | `name = "Krishna"` | Text |
| `bool` | `is_student = True` | True or False |
| `list` | `scores = [90, 85, 78]` | Ordered, mutable |
| `dict` | `{"name": "Krishna"}` | Key-value pairs |

```python
age = 25               # int
gpa = 3.8              # float
name = "Krishna"       # str
is_student = True      # bool

print(type(age))       # <class 'int'>
print(type(gpa))       # <class 'float'>
```

**Why it matters in ML:** Every dataset column has a data type. Knowing types matters because ML models only accept numbers — strings and booleans must be converted (encoded) before training.

---

## 2. Functions

**What it is:** A reusable block of code. You define it once with `def`, give it a name, optionally pass inputs (parameters), and optionally return an output.

```python
# Basic structure
def function_name(parameter1, parameter2):
    # do something
    return result

# Example
def calculate_gpa(total_marks, subjects):
    return total_marks / subjects

gpa = calculate_gpa(380, 5)
print(gpa)  # 76.0

# Default parameters
def greet(name, role="Student"):
    return f"Hello {name}, you are a {role}"

print(greet("Krishna"))               # Hello Krishna, you are a Student
print(greet("Krishna", "Data Sci"))   # Hello Krishna, you are a Data Sci
```

**Why it matters in ML:** Almost everything in ML is a function call — `model.fit()`, `model.predict()`, `train_test_split()`. Writing your own functions for data preprocessing keeps code clean and reusable across projects.

---

## 3. f-strings

**What it is:** A clean way to embed variables or expressions directly inside a string. Prefix the string with `f` and wrap variables in `{}`.

```python
name = "Krishna"
score = 95.5
rank = 1

# Old way (ugly)
print("Name: " + name + ", Score: " + str(score))

# f-string way (clean)
print(f"Name: {name}, Score: {score}, Rank: #{rank}")
# Output: Name: Krishna, Score: 95.5, Rank: #1

# Expressions inside {}
print(f"Score percentage: {score / 100:.2%}")  # 95.50%
print(f"Double score: {score * 2}")            # 191.0
```

**Why it matters in ML/interviews:** Used constantly for logging model metrics, printing training progress, formatting output. Clean code = readable code = better interviews.

---

## 4. Lists

**What it is:** An ordered, mutable (changeable) collection of items. Can hold mixed types, but in ML you usually store one type per list.

```python
scores = [85, 92, 78, 95, 88]

# Indexing (0-based)
print(scores[0])    # 85  (first)
print(scores[-1])   # 88  (last)
print(scores[1:3])  # [92, 78]  (slicing — index 1 up to but NOT including 3)

# Common operations
scores.append(91)           # add to end → [85, 92, 78, 95, 88, 91]
scores.remove(78)           # remove value → [85, 92, 95, 88, 91]
print(len(scores))          # 5 — number of elements
print(sorted(scores))       # [85, 88, 91, 92, 95] — sorted copy
print(max(scores))          # 95
print(min(scores))          # 85

# List of dicts (very common in ML)
students = [
    {"name": "Krishna", "score": 95},
    {"name": "Arjun", "score": 88}
]
print(students[0]["name"])  # Krishna
```

**When to use:** When order matters and you need to loop over items — e.g., storing batch predictions, feature names, model results.

**Why it matters in ML:** Pandas columns, feature lists, label arrays all start as lists. Indexing and slicing directly translates to selecting rows/columns in DataFrames.

---

## 5. Dictionaries

**What it is:** An unordered collection of key-value pairs. Keys must be unique. You look up values by key, not by position.

```python
student = {
    "name": "Krishna",
    "age": 23,
    "gpa": 3.9,
    "skills": ["Python", "SQL", "ML"]
}

# Accessing values
print(student["name"])          # Krishna
print(student.get("age"))       # 23 — safer (no error if key missing)
print(student.get("phone", "N/A"))  # N/A — default if key missing

# Modifying
student["gpa"] = 4.0            # update
student["university"] = "Pitt"  # add new key

# Looping over a dict
for key, value in student.items():
    print(f"{key}: {value}")

# Dict of lists (common data format)
dataset = {
    "age":    [23, 25, 22, 28],
    "salary": [50000, 70000, 45000, 90000],
    "hired":  [1, 1, 0, 1]
}
```

**When to use:** When data has labels (names, keys). Think of a dict as one row in a spreadsheet — each column name maps to its value.

**Why it matters in ML:** Pandas DataFrames are essentially dicts under the hood. Model hyperparameters are passed as dicts (`{"n_estimators": 100, "max_depth": 5}`). Knowing dicts deeply = understanding Pandas naturally.

---

## 6. Loops

**What it is:** Loops repeat a block of code. `for` loops iterate over a sequence. `while` loops run until a condition becomes False.

```python
# for loop — iterate over a list
scores = [85, 92, 78, 95]
for score in scores:
    print(score)

# for loop with index — enumerate()
for i, score in enumerate(scores):
    print(f"Student {i+1}: {score}")

# range() — generates numbers
for i in range(5):          # 0, 1, 2, 3, 4
    print(i)

for i in range(1, 6):       # 1, 2, 3, 4, 5
    print(i)

for i in range(0, 10, 2):   # 0, 2, 4, 6, 8 (step=2)
    print(i)

# while loop — runs until condition is False
count = 0
while count < 3:
    print(f"Epoch {count + 1}")
    count += 1
# Output: Epoch 1, Epoch 2, Epoch 3
```

**Why it matters in ML:** Training loops are literally `for epoch in range(num_epochs)`. Data preprocessing loops through every row. Understanding loops = understanding how models train.

---

## 7. zip() and List Comprehension

### zip()
**What it is:** Combines two or more lists into pairs (tuples), element by element. Like a zipper on a jacket.

```python
names  = ["Krishna", "Arjun", "Priya"]
scores = [95, 88, 92]

# zip pairs them up
for name, score in zip(names, scores):
    print(f"{name}: {score}")
# Output:
# Krishna: 95
# Arjun: 88
# Priya: 92

# Create a dict from two lists using zip
student_dict = dict(zip(names, scores))
print(student_dict)  # {'Krishna': 95, 'Arjun': 88, 'Priya': 92}
```

### List Comprehension
**What it is:** A one-line shortcut to build a new list by applying an expression to each item in an existing list. Replaces a 3-line for loop with 1 line.

```python
scores = [85, 92, 78, 95, 88]

# Traditional loop
passed = []
for s in scores:
    if s >= 80:
        passed.append(s)

# Same thing with list comprehension
passed = [s for s in scores if s >= 80]
print(passed)  # [85, 92, 95, 88]

# Transform values
scaled = [s / 100 for s in scores]
print(scaled)  # [0.85, 0.92, 0.78, 0.95, 0.88]

# General syntax:
# [expression for item in iterable if condition]
```

**Why it matters in ML:** Used constantly to filter features, transform columns, build label lists. Interviewers love list comprehension — it shows Python fluency.

---

## 8. NumPy

### Arrays vs Lists

**What it is:** NumPy arrays are like Python lists but built for math. Every element must be the same type, enabling fast vectorized operations.

```python
import numpy as np

python_list = [1, 2, 3, 4, 5]
np_array    = np.array([1, 2, 3, 4, 5])

# Python list — math doesn't broadcast
print(python_list * 2)   # [1,2,3,4,5,1,2,3,4,5] — repeats!

# NumPy array — math applies to every element
print(np_array * 2)      # [ 2  4  6  8 10] — correct!
print(np_array + 10)     # [11 12 13 14 15]
print(np_array ** 2)     # [ 1  4  9 16 25]
```

---

### Vectorization

**What it is:** Performing an operation on the entire array at once instead of looping element by element. NumPy does this in C under the hood — extremely fast.

```python
data = np.array([10, 20, 30, 40, 50])

# No loop needed — applies to all elements at once
print(data * 2)          # [20 40 60 80 100]
print(np.sqrt(data))     # [3.16 4.47 5.48 6.32 7.07]
print(np.log(data))      # log of each element

# Speed comparison: NumPy is ~100x faster than Python loops for large arrays
```

**Why it matters in ML:** All matrix math in ML (dot products, gradient calculations) uses vectorization. It's why deep learning is feasible on large datasets.

---

### Shape and 2D Arrays

**What it is:** Shape tells you the dimensions of an array — `(rows, columns)`. A 2D array is like a spreadsheet/matrix.

```python
# 1D array — shape (5,)
arr1d = np.array([1, 2, 3, 4, 5])
print(arr1d.shape)   # (5,)

# 2D array — shape (3, 4) = 3 rows, 4 columns
arr2d = np.array([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12]
])
print(arr2d.shape)       # (3, 4)
print(arr2d[0])          # [1 2 3 4]  — first row
print(arr2d[1][2])       # 7          — row 1, col 2
print(arr2d[:, 0])       # [1 5 9]    — all rows, column 0

# Dataset analogy: rows = samples, columns = features
# 1000 rows, 10 features → shape (1000, 10)
```

---

### Boolean Indexing (Masking)

**What it is:** Using a True/False condition to filter array elements. The condition creates a boolean mask, and only `True` positions are selected.

```python
scores = np.array([55, 72, 88, 45, 91, 63, 79])

# Step 1: condition creates a boolean array
mask = scores >= 70
print(mask)   # [False  True  True False  True False  True]

# Step 2: use mask to filter
passing = scores[mask]
print(passing)  # [72 88 91 79]

# One-liner
top_scores = scores[scores >= 80]
print(top_scores)  # [88 91]
```

**Why it matters in ML:** This is how you filter datasets — "give me all rows where label == 1" or "remove outliers where value > threshold". Pandas uses the same pattern.

---

### Type Casting

**What it is:** Converting array elements from one data type to another using `.astype()`.

```python
labels = np.array([1, 0, 1, 1, 0])
print(labels.dtype)          # int64 (default)

# Convert to float (needed for some ML models)
labels_float = labels.astype(float)
print(labels_float)          # [1. 0. 1. 1. 0.]
print(labels_float.dtype)    # float64

# Convert to bool
labels_bool = labels.astype(bool)
print(labels_bool)           # [ True False  True  True False]
```

**Why it matters in ML:** Neural networks require `float32` or `float64` inputs. Target labels need to be integers for classification. Type mismatches cause silent bugs.

---

### Standard Deviation — and Why It Matters in ML

**What it is:** Standard deviation (std) measures how spread out values are from the mean. Small std = data is clustered. Large std = data is spread out.

```python
tight_data  = np.array([48, 49, 50, 51, 52])
spread_data = np.array([10, 30, 50, 70, 90])

print(np.mean(tight_data),  np.std(tight_data))   # 50.0  1.41
print(np.mean(spread_data), np.std(spread_data))  # 50.0  28.28

# Same mean — but completely different spread!
```

**Why it matters in ML:**
- Features with large std dominate models that use distance (KNN, SVM, neural nets)
- Std is used in **standardization**: `(x - mean) / std` → puts all features on equal footing
- Interview question: "Why normalize features?" → Because unequal scales bias gradient descent

---

### Feature Scaling (Normalization vs Standardization)

**What it is:** Rescaling features so they're on the same scale. Without this, a feature with range [0–100000] will dominate one with range [0–1].

```python
age    = np.array([22, 25, 28, 35, 45])
salary = np.array([30000, 50000, 70000, 90000, 120000])

# Min-Max Normalization → scales to [0, 1]
def min_max_normalize(arr):
    return (arr - arr.min()) / (arr.max() - arr.min())

age_norm    = min_max_normalize(age)
salary_norm = min_max_normalize(salary)

print(age_norm)     # [0.    0.13  0.26  0.57  1.  ]
print(salary_norm)  # [0.    0.22  0.44  0.67  1.  ]
# Now both are on [0, 1] scale — fair comparison

# Standardization (Z-score) → mean=0, std=1
def standardize(arr):
    return (arr - arr.mean()) / arr.std()

age_std = standardize(age)
print(age_std)   # [-1.46 -0.87 -0.29  0.58  2.04]
print(f"Mean: {age_std.mean():.2f}, Std: {age_std.std():.2f}")  # Mean: 0.00, Std: 1.00
```

**When to use which:**
| Method | Use When |
|--------|----------|
| Min-Max | You need values in [0,1], no outliers |
| Standardization | Neural nets, SVM, PCA — assumes normal distribution |

**Why it matters in ML:** This is one of the most common preprocessing steps. Scikit-learn's `StandardScaler` and `MinMaxScaler` do this under the hood. Understanding the math = understanding what the library does for you.

---

## Quick Reference Cheatsheet

```python
# Variables
x = 10; name = "Krishna"; flag = True

# Function
def fn(a, b=5): return a + b

# f-string
f"Value: {x:.2f}"

# List
lst = [1,2,3]; lst.append(4); lst[0]; lst[-1]; lst[1:3]

# Dict
d = {"k": "v"}; d["k"]; d.get("k", default)

# Loop
for i in range(n): ...
for i, v in enumerate(lst): ...
for a, b in zip(lst1, lst2): ...

# List comprehension
[x*2 for x in lst if x > 0]

# NumPy
import numpy as np
a = np.array([1,2,3])
a.shape; a.dtype; a.mean(); a.std()
a[a > 2]          # boolean indexing
a.astype(float)   # type casting
(a - a.mean()) / a.std()  # standardization
```

---

## 9. Pandas

### DataFrame and Series — the core building blocks

**What they are:**
- **Series** — a single column of data with an index. Like a NumPy array with labels.
- **DataFrame** — a table of rows and columns. Like an Excel sheet in Python. Each column is a Series.

```python
import pandas as pd

# Creating a DataFrame from a dict — most common pattern
data = {
    "name":     ["Krishna", "Arjun", "Priya", "Sneha", "Rahul"],
    "age":      [23, 25, 22, 24, 26],
    "cgpa":     [8.4, 7.2, 9.1, 6.8, 7.8],
    "employed": [True, False, True, False, True],
}
df = pd.DataFrame(data)

# A single column IS a Series
print(type(df["cgpa"]))   # <class 'pandas.core.series.Series'>
print(df["cgpa"])
# 0    8.4
# 1    7.2
# ...
# Name: cgpa, dtype: float64
```

**Why it matters in ML:** Every real-world dataset is loaded as a DataFrame. Understanding the DataFrame/Series distinction is fundamental — Scikit-learn models expect arrays, so you'll constantly convert between the two.

---

### Exploration — know your data before touching it

**What it is:** A set of quick methods to understand the shape, types, and statistics of your data. Always run these first on any new dataset.

```python
df.head()         # first 5 rows — sanity check
df.head(10)       # first 10 rows
df.shape          # (5, 4) → 5 rows, 4 columns
df.columns        # Index(['name', 'age', 'cgpa', 'employed'])
df.columns.tolist()  # ['name', 'age', 'cgpa', 'employed']

df.dtypes
# name         str
# age        int64
# cgpa     float64
# employed    bool

df.describe()
# Auto-computes count, mean, std, min, 25%, 50%, 75%, max
# for every numeric column — gives you a statistical snapshot
```

**What `describe()` tells you:**
| Stat | What to look for |
|------|-----------------|
| `count` | Missing values — if count < total rows, there are NaNs |
| `mean` | Average — is it where you'd expect? |
| `std` | Spread — high std means wide range of values |
| `min` / `max` | Outliers — does the range make sense? |
| `50%` (median) | If mean ≠ median, distribution is skewed |

**Why it matters in ML:** You cannot build a good model on data you don't understand. `describe()` catches outliers, wrong dtypes, and missing values in seconds — before they silently corrupt your model.

---

### Filtering Rows

**What it is:** Selecting only rows that meet a condition. Pandas uses boolean indexing — same concept as NumPy but on DataFrames.

```python
# Single condition
high_cgpa = df[df["cgpa"] > 7.5]

# Multiple conditions — use & (and) | (or), wrap each condition in ()
high_and_employed = df[(df["cgpa"] > 7.5) & (df["employed"] == True)]
not_employed      = df[(df["employed"] == False) | (df["cgpa"] < 7.0)]

# Filter by string value
bangalore = df[df["city"] == "Bangalore"]

print(high_cgpa[["name", "cgpa"]])
#       name  cgpa
# 0  Krishna   8.4
# 2    Priya   9.1
# 4    Rahul   7.8
```

**Why it matters in ML:** Filtering is how you remove outliers, isolate a class for inspection, or split data by category. The `&` / `|` syntax (not Python's `and` / `or`) is a common interview gotcha.

---

### apply() — transform a column with a function

**What it is:** Applies a function to every element in a column (or row). Lets you create new columns based on logic, without writing a loop.

```python
# Define the logic as a function
def assign_grade(cgpa):
    if cgpa > 8.0:
        return "Distinction"
    elif cgpa > 7.0:
        return "First Class"
    else:
        return "Second Class"

# Apply it to every row in the cgpa column
df["grade"] = df["cgpa"].apply(assign_grade)

# Lambda shorthand for simple transforms
df["cgpa_scaled"] = df["cgpa"].apply(lambda x: round(x / 10, 2))

print(df[["name", "cgpa", "grade"]])
#       name  cgpa         grade
# 0  Krishna   8.4   Distinction
# 1    Arjun   7.2   First Class
# 2    Priya   9.1   Distinction
# 3    Sneha   6.8  Second Class
# 4    Rahul   7.8   First Class
```

**Why it matters in ML:** Feature engineering — creating new columns from existing ones — is one of the highest-impact things you can do before training. `apply()` is your main tool for custom transformations. A good feature engineer beats a fancier model almost every time.

---

### sort_values() — rank your data

**What it is:** Sorts the DataFrame by one or more columns. Returns a new sorted DataFrame (original unchanged unless `inplace=True`).

```python
# Sort by cgpa descending (highest first)
df_sorted = df.sort_values("cgpa", ascending=False)
print(df_sorted[["name", "cgpa"]])
#     name  cgpa
# 2  Priya   9.1
# 0  Krishna  8.4
# 4  Rahul   7.8
# 1  Arjun   7.2
# 3  Sneha   6.8

# Sort by multiple columns
df.sort_values(["employed", "cgpa"], ascending=[False, False])
```

**Why it matters in ML:** Used in EDA to find top/bottom performers, spot anomalies, and understand distribution. Also used when reporting model predictions ranked by confidence score.

---

### groupby() — aggregate by category

**What it is:** Splits the DataFrame into groups based on a column's values, then applies an aggregation (mean, sum, count, etc.) to each group. The SQL `GROUP BY` equivalent.

```python
# Mean cgpa by employment status
grouped = df.groupby("employed")["cgpa"].mean()
print(grouped)
# employed
# False    7.000000
# True     8.433333

# Multiple aggregations at once
df.groupby("employed")["cgpa"].agg(["mean", "min", "max", "count"])

# Group by, aggregate, and reset index (makes result a clean DataFrame)
result = df.groupby("grade")["cgpa"].mean().reset_index()
print(result)
#          grade     cgpa
# 0  Distinction  8.750
# 1  First Class  7.500
# 2 Second Class  6.800
```

**Why it matters in ML:** This is how you detect class imbalance, understand feature distributions per label, and spot data quality issues. In interviews: "How would you analyze which customer segment churns most?" → `groupby()`.

---

### Why EDA Matters in ML

**EDA = Exploratory Data Analysis.** It's the step before any model training where you deeply understand your data using statistics and visualization.

**The core EDA workflow:**
```python
# Step 1 — Understand structure
df.shape          # how many rows and columns?
df.dtypes         # are types correct?
df.head()         # does the data look right?

# Step 2 — Check for problems
df.isnull().sum()          # missing values per column
df.duplicated().sum()      # duplicate rows
df.describe()              # outliers, range issues

# Step 3 — Understand distributions
df["cgpa"].value_counts()  # frequency of each value
df["cgpa"].hist()          # visual distribution (with matplotlib)

# Step 4 — Understand relationships
df.groupby("employed")["cgpa"].mean()   # does employment correlate with cgpa?
df.corr(numeric_only=True)             # correlation matrix — which features move together?
```

**Why skipping EDA destroys ML projects:**
| Problem missed in EDA | Consequence in model |
|---|---|
| Missing values (NaN) | Model crashes or produces wrong predictions |
| Wrong dtypes (e.g., numbers stored as strings) | Model can't train |
| Outliers (e.g., age = 999) | Skews mean, corrupts feature scaling |
| Class imbalance (99% class 0, 1% class 1) | Model predicts majority class always |
| Correlated features | Adds noise, slows training, hurts interpretability |

**The rule:** Garbage in → garbage out. No model fixes bad data. EDA is what separates data scientists from people who just run `.fit()`.

---

## Quick Reference Cheatsheet

```python
# Variables
x = 10; name = "Krishna"; flag = True

# Function
def fn(a, b=5): return a + b

# f-string
f"Value: {x:.2f}"

# List
lst = [1,2,3]; lst.append(4); lst[0]; lst[-1]; lst[1:3]

# Dict
d = {"k": "v"}; d["k"]; d.get("k", default)

# Loop
for i in range(n): ...
for i, v in enumerate(lst): ...
for a, b in zip(lst1, lst2): ...

# List comprehension
[x*2 for x in lst if x > 0]

# NumPy
import numpy as np
a = np.array([1,2,3])
a.shape; a.dtype; a.mean(); a.std()
a[a > 2]          # boolean indexing
a.astype(float)   # type casting
(a - a.mean()) / a.std()  # standardization

# Pandas
import pandas as pd
df = pd.DataFrame({"col": [1,2,3]})
df.head(); df.shape; df.dtypes; df.describe()
df["col"]                          # select column (Series)
df[["col1", "col2"]]               # select multiple columns
df[df["col"] > 2]                  # filter rows
df["new"] = df["col"].apply(fn)    # add computed column
df.sort_values("col", ascending=False)
df.groupby("col")["other"].mean()
df.isnull().sum()                  # check missing values
```

---

*Notes by Krishna Chaitanya Reddy | ML Learning Journey | Day 1–4*

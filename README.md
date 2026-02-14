# Will the Customer Accept the Coupon?

Data analysis project exploring factors that influence whether a driver accepts a location-based coupon (restaurant, bar, coffee house, etc.) delivered to their phone.

## Overview

The goal is to use visualizations and probability distributions to distinguish between customers who accepted a driving coupon versus those who did not. The analysis is based on survey data describing driving scenarios (destination, time, weather, passenger, coupon type) and whether the respondent would accept the coupon.

**Data source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/) — collected via Amazon Mechanical Turk.

**Target:** `Y = 1` (accept: drive there right away or later before expiry), `Y = 0` (do not want the coupon).

**Coupon types:** Less expensive restaurant (&lt;$20), coffee house, carry out & take away, bar, more expensive restaurant ($20–$50).

## Setup

**Requirements:** Python 3.9+

```bash
# Optional: use a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# Install dependencies
pip install pandas numpy matplotlib seaborn
```

## Data

Place the dataset at:

- `Data/coupons.csv`

If you don’t have it, obtain the “In-vehicle coupon recommendation” dataset from the [UCI ML Repository](https://archive.ics.uci.edu/dataset/603/in+vehicle+coupon+recommendation) and save the coupons file as `Data/coupons.csv`.

## Run the analysis

```bash
python prompt_sunit.py
```

### Sample console output

```
============================================================
1. MISSING VALUES ANALYSIS
============================================================

Total missing values per column:
              Missing Count  Missing Percentage
car                    12576              99.15
Bar                       46               0.36
CoffeeHouse                2               0.02
...

============================================================
MISSING DATA HANDLING STRATEGY
============================================================

Strategy 1: Drop 'car' column
  Reason: 99.15% missing - column is essentially empty and not useful for analysis
  ✓ Dropped 'car' column

Strategy 2: Replace missing values in frequency columns with 'never'
  ✓ Bar: Replaced 46 missing values with 'never'
  ...

============================================================
COUPON ACCEPTANCE ANALYSIS
============================================================

Total observations: 12,684

Accepted (Y = 1): 7,210
Not Accepted (Y = 0): 5,474

PROPORTIONS:
Proportion that ACCEPTED the coupon: 0.5686 (56.86%)
Proportion that DID NOT ACCEPT the coupon: 0.4314 (43.14%)

============================================================
ANSWER: 56.86% of observations accepted the coupon
============================================================

Coupon Type Distribution:
Restaurant(<20)    3992
Coffee House       3992
...

============================================================
BAR COUPON ACCEPTANCE ANALYSIS
============================================================

Total bar coupon observations: 2,017
Bar coupons ACCEPTED (Y = 1): 827
Proportion of bar coupons ACCEPTED: 0.4095 (40.95%)
...

============================================================
ACCEPTANCE RATE COMPARISON
============================================================

Group 1 (Bar >1x/month AND Age >25):
  Acceptance rate: 0.6932 (69.32%)
Group 2 (All others):
  Acceptance rate: 0.3489 (34.89%)
DIFFERENCE: +0.3443 (+34.43 percentage points)
...
```

Figures are saved to the `images/` folder (e.g. `coupon_distribution.png`, `temperature_distribution.png`).

## What the code does

The script runs the following steps in order:

### 1. Load data
- Reads `Data/coupons.csv` into a pandas DataFrame and shows the first rows.

### 2. Data quality checks
- **Missing values:** Counts and percentages of NaN/None per column.
- **Empty strings:** Detects empty or whitespace-only strings in object columns.
- **Dataset info:** Shape, dtypes, and column list.
- **Duplicates:** Counts duplicate rows.
- **Numerical summary:** `describe()` for numeric columns.
- **Categorical inspection:** Unique values (and sample values) per categorical column.
- **Quality flags:** Highlights mostly-empty columns (e.g. `car`) and fully empty columns.
- **Missing-data sample:** Shows example rows that contain missing values.

### 3. Missing data handling
- **Drops** the `car` column (very high missing rate).
- **Fills** missing values in frequency columns (`Bar`, `CoffeeHouse`, `CarryAway`, `RestaurantLessThan20`, `Restaurant20To50`) with `'never'`.
- Verifies no missing values remain and reports final shape.

### 4. Overall acceptance rate
- Computes proportion of observations that accepted the coupon (`Y == 1` vs `Y == 0`).
- Prints counts, proportions, percentages, and a small summary table.

### 5. Visualizations (full dataset)
- **Bar plot:** Distribution of coupon types (counts per coupon type).
- **Histogram:** Distribution of `temperature` (30°F, 55°F, 80°F).

### 6. Bar-coupon subset
- Builds a `bar_coupons` DataFrame (only rows where coupon is bar-related).
- Computes proportion of bar coupons accepted and compares to overall acceptance rate.

### 7. Bar-coupon comparisons (acceptance by group)
- **Bar visit frequency:** Compares acceptance rate for “bar 3 or fewer times/month” vs “more than 3 times/month”.
- **Bar + age:** Compares “bar more than once a month and age &gt; 25” vs all others.
- **Bar + passenger + occupation:** Compares “bar &gt;1×/month, passenger not kid, occupation not farming/fishing/forestry” vs all others.
- **Multi-condition (OR):** Compares drivers who meet *any* of:
  - bar &gt;1×/month, passenger not kid, not widowed; or
  - bar &gt;1×/month and age &lt; 30; or
  - cheap restaurant &gt;4×/month and income &lt; $50K  
  vs all others.
- For each comparison: prints group sizes, accepted counts, acceptance rates, difference, and a comparison table.

### 8. Hypothesis and conclusions
- Prints a written hypothesis on who accepts bar coupons (bar visit frequency, age, passenger type, marital status, occupation, income/restaurant use).
- Summarizes possible mechanisms (habit, social context, demographics, price sensitivity) and mentions confounders (time, destination, weather, expiration, distance, direction).

All results are printed to the console; plots are shown via `plt.show()`.

## Project structure

```
uc/
├── README.md
├── config.py          # Paths and settings (DATA_PATH, IMAGES_DIR, etc.)
├── prompt_sunit.py    # Main analysis script
├── Data/
│   └── coupons.csv    # Survey data (add this file if missing)
├── images/            # Saved figures (created when script runs)
└── .venv/             # Optional virtual environment
```

## Deliverables

The analysis supports a short report on differences between customers who did and did not accept coupons, suitable for a public portfolio (e.g., GitHub).

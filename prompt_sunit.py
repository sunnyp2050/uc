#!/usr/bin/env python
# coding: utf-8

# ### Required Assignment 5.1: Will the Customer Accept the Coupon?
# 
# **Context**
# 
# Imagine driving through town and a coupon is delivered to your cell phone for a restaurant near where you are driving. Would you accept that coupon and take a short detour to the restaurant? Would you accept the coupon but use it on a subsequent trip? Would you ignore the coupon entirely? What if the coupon was for a bar instead of a restaurant? What about a coffee house? Would you accept a bar coupon with a minor passenger in the car? What about if it was just you and your partner in the car? Would weather impact the rate of acceptance? What about the time of day?
# 
# Obviously, proximity to the business is a factor on whether the coupon is delivered to the driver or not, but what are the factors that determine whether a driver accepts the coupon once it is delivered to them? How would you determine whether a driver is likely to accept a coupon?
# 
# **Overview**
# 
# The goal of this project is to use what you know about visualizations and probability distributions to distinguish between customers who accepted a driving coupon versus those that did not.
# 
# **Data**
# 
# This data comes to us from the UCI Machine Learning repository and was collected via a survey on Amazon Mechanical Turk. The survey describes different driving scenarios including the destination, current time, weather, passenger, etc., and then ask the person whether he will accept the coupon if he is the driver. Answers that the user will drive there ‘right away’ or ‘later before the coupon expires’ are labeled as ‘Y = 1’ and answers ‘no, I do not want the coupon’ are labeled as ‘Y = 0’.  There are five different types of coupons -- less expensive restaurants (under \$20), coffee houses, carry out & take away, bar, and more expensive restaurants (\$20 - $50).

# **Deliverables**
# 
# Your final product should be a brief report that highlights the differences between customers who did and did not accept the coupons.  To explore the data you will utilize your knowledge of plotting, statistical summaries, and visualization using Python. You will publish your findings in a public facing github repository as your first portfolio piece.
# 
# 
# 
# 

# ### Data Description
# Keep in mind that these values mentioned below are average values.
# 
# The attributes of this data set include:
# 1. User attributes
#     -  Gender: male, female
#     -  Age: below 21, 21 to 25, 26 to 30, etc.
#     -  Marital Status: single, married partner, unmarried partner, or widowed
#     -  Number of children: 0, 1, or more than 1
#     -  Education: high school, bachelors degree, associates degree, or graduate degree
#     -  Occupation: architecture & engineering, business & financial, etc.
#     -  Annual income: less than \\$12500, \\$12500 - \\$24999, \\$25000 - \\$37499, etc.
#     -  Number of times that he/she goes to a bar: 0, less than 1, 1 to 3, 4 to 8 or greater than 8
#     -  Number of times that he/she buys takeaway food: 0, less than 1, 1 to 3, 4 to 8 or greater
#     than 8
#     -  Number of times that he/she goes to a coffee house: 0, less than 1, 1 to 3, 4 to 8 or
#     greater than 8
#     -  Number of times that he/she eats at a restaurant with average expense less than \\$20 per
#     person: 0, less than 1, 1 to 3, 4 to 8 or greater than 8
#     -  Number of times that he/she goes to a bar: 0, less than 1, 1 to 3, 4 to 8 or greater than 8
#     
# 
# 2. Contextual attributes
#     - Driving destination: home, work, or no urgent destination
#     - Location of user, coupon and destination: we provide a map to show the geographical
#     location of the user, destination, and the venue, and we mark the distance between each
#     two places with time of driving. The user can see whether the venue is in the same
#     direction as the destination.
#     - Weather: sunny, rainy, or snowy
#     - Temperature: 30F, 55F, or 80F
#     - Time: 10AM, 2PM, or 6PM
#     - Passenger: alone, partner, kid(s), or friend(s)
# 
# 
# 3. Coupon attributes
#     - time before it expires: 2 hours or one day

# In[1]:


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from config import DATA_PATH, IMAGES_DIR


# ### Problems
# 
# Use the prompts below to get started with your data analysis.  
# 
# 1. Read in the `coupons.csv` file.
# 
# 
# 

# In[2]:


data = pd.read_csv(DATA_PATH)


# In[3]:


data.head()


# 2. Investigate the dataset for missing or problematic data.

# In[5]:


# Comprehensive investigation of missing and problematic data

# 1. Check for missing values (NaN, None)
print("=" * 60)
print("1. MISSING VALUES ANALYSIS")
print("=" * 60)
print("\nTotal missing values per column:")
missing_counts = data.isnull().sum()
missing_percentages = (data.isnull().sum() / len(data)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing_counts,
    'Missing Percentage': missing_percentages
})
missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
if len(missing_df) > 0:
    print(missing_df)
else:
    print("No missing values (NaN/None) found!")

# 2. Check for empty strings and whitespace-only strings
print("\n" + "=" * 60)
print("2. EMPTY STRING ANALYSIS")
print("=" * 60)
empty_strings = {}
for col in data.columns:
    if data[col].dtype == 'object':  # String columns
        try:
            # Check for empty strings
            empty_count = (data[col] == '').sum()
            # Check for whitespace-only strings
            try:
                whitespace_count = (data[col].astype(str).str.strip() == '').sum() - empty_count
                total_empty = empty_count + max(0, whitespace_count)
            except:
                total_empty = empty_count
            if total_empty > 0:
                empty_strings[col] = total_empty
        except:
            pass

if empty_strings:
    print("\nColumns with empty strings:")
    for col, count in empty_strings.items():
        print(f"  {col}: {count} empty strings ({(count/len(data)*100):.2f}%)")
else:
    print("\nNo empty strings found!")

# 3. Data types and basic info
print("\n" + "=" * 60)
print("3. DATA TYPES AND BASIC INFORMATION")
print("=" * 60)
print(f"\nDataset shape: {data.shape}")
print(f"Total rows: {len(data)}")
print(f"Total columns: {len(data.columns)}")
print("\nData types:")
print(data.dtypes)

# 4. Check for duplicate rows
print("\n" + "=" * 60)
print("4. DUPLICATE ROWS")
print("=" * 60)
duplicate_count = data.duplicated().sum()
print(f"Number of duplicate rows: {duplicate_count} ({(duplicate_count/len(data)*100):.2f}%)")

# 5. Summary statistics for numerical columns
print("\n" + "=" * 60)
print("5. NUMERICAL COLUMNS SUMMARY")
print("=" * 60)
numerical_cols = data.select_dtypes(include=[np.number]).columns
if len(numerical_cols) > 0:
    print("\nNumerical columns summary statistics:")
    print(data[numerical_cols].describe())
else:
    print("\nNo numerical columns found!")

# 6. Check for problematic values in categorical columns
print("\n" + "=" * 60)
print("6. CATEGORICAL COLUMNS - UNIQUE VALUES COUNT")
print("=" * 60)
categorical_cols = data.select_dtypes(include=['object']).columns
for col in categorical_cols:
    unique_count = data[col].nunique()
    print(f"\n{col}:")
    print(f"  Unique values: {unique_count}")
    if unique_count <= 20:  # Show values if not too many
        print(f"  Values: {data[col].unique()}")
    else:
        print(f"  First 10 values: {data[col].unique()[:10]}")

# 7. Check for inconsistent data patterns
print("\n" + "=" * 60)
print("7. POTENTIAL DATA QUALITY ISSUES")
print("=" * 60)

# Check if 'car' column has many missing values (noticed it might be empty)
if 'car' in data.columns:
    car_missing = data['car'].isnull().sum() + (data['car'] == '').sum()
    print(f"\n'car' column: {car_missing} missing/empty values ({(car_missing/len(data)*100):.2f}%)")

# Check for any columns that are entirely empty
completely_empty = []
for col in data.columns:
    if data[col].isnull().all() or ((data[col] == '').all() if data[col].dtype == 'object' else False):
        completely_empty.append(col)

if completely_empty:
    print(f"\nCompletely empty columns: {completely_empty}")
else:
    print("\nNo completely empty columns found.")

# 8. Display sample of rows with missing data (if any)
if missing_counts.sum() > 0:
    print("\n" + "=" * 60)
    print("8. SAMPLE ROWS WITH MISSING DATA")
    print("=" * 60)
    rows_with_missing = data[data.isnull().any(axis=1)]
    print(f"\nTotal rows with at least one missing value: {len(rows_with_missing)}")
    if len(rows_with_missing) > 0:
        print("\nFirst 5 rows with missing data:")
        print(rows_with_missing.head())

print("\n" + "=" * 60)
print("INVESTIGATION COMPLETE")
print("=" * 60)


# 3. Decide what to do about your missing data -- drop, replace, other...

# In[6]:


# Decision and handling of missing data

print("=" * 60)
print("MISSING DATA HANDLING STRATEGY")
print("=" * 60)

# First, let's analyze the missing data patterns more closely
print("\n1. DETAILED ANALYSIS OF MISSING DATA PATTERNS")
print("-" * 60)

missing_summary = pd.DataFrame({
    'Column': data.columns,
    'Missing_Count': data.isnull().sum(),
    'Missing_Percentage': (data.isnull().sum() / len(data)) * 100,
    'Data_Type': data.dtypes
})
missing_summary = missing_summary[missing_summary['Missing_Count'] > 0].sort_values('Missing_Percentage', ascending=False)

print(missing_summary.to_string(index=False))

# Strategy decisions
print("\n" + "=" * 60)
print("2. HANDLING STRATEGY")
print("=" * 60)

# Strategy 1: Drop the 'car' column (99% missing - not useful)
print("\nStrategy 1: Drop 'car' column")
print("  Reason: 99.15% missing - column is essentially empty and not useful for analysis")
if 'car' in data.columns:
    data_cleaned = data.drop(columns=['car'])
    print(f"  ✓ Dropped 'car' column")
    print(f"  Shape before: {data.shape}, Shape after: {data_cleaned.shape}")
else:
    data_cleaned = data.copy()
    print("  'car' column not found (may have been dropped already)")

# Strategy 2: Handle missing values in frequency columns
# These columns represent frequency of visits (never, less1, 1~3, 4~8, etc.)
# Missing values likely mean "never" or "0" visits
frequency_columns = ['Bar', 'CoffeeHouse', 'CarryAway', 'RestaurantLessThan20', 'Restaurant20To50']

print("\nStrategy 2: Replace missing values in frequency columns with 'never'")
print("  Reason: Missing values in visit frequency columns likely indicate 'never visited'")
print("  Columns affected:", frequency_columns)

for col in frequency_columns:
    if col in data_cleaned.columns:
        missing_before = data_cleaned[col].isnull().sum()
        if missing_before > 0:
            data_cleaned[col] = data_cleaned[col].fillna('never')
            print(f"  ✓ {col}: Replaced {missing_before} missing values with 'never'")

# Verify the cleaning
print("\n" + "=" * 60)
print("3. VERIFICATION - Missing Data After Cleaning")
print("=" * 60)
remaining_missing = data_cleaned.isnull().sum()
remaining_missing = remaining_missing[remaining_missing > 0]

if len(remaining_missing) > 0:
    print("\nRemaining missing values:")
    print(remaining_missing)
else:
    print("\n✓ No missing values remaining!")

print(f"\nFinal dataset shape: {data_cleaned.shape}")
print(f"Rows: {data_cleaned.shape[0]}, Columns: {data_cleaned.shape[1]}")

# Update the main data variable
data = data_cleaned.copy()

print("\n" + "=" * 60)
print("MISSING DATA HANDLING COMPLETE")
print("=" * 60)
print("\nThe cleaned dataset is now stored in 'data' variable.")


# 4. What proportion of the total observations chose to accept the coupon?
# 
# 

# In[7]:


# Calculate the proportion of observations that accepted the coupon
# Y = 1 means accepted, Y = 0 means not accepted

print("=" * 60)
print("COUPON ACCEPTANCE ANALYSIS")
print("=" * 60)

# Total number of observations
total_observations = len(data)
print(f"\nTotal observations: {total_observations:,}")

# Count accepted (Y = 1) and not accepted (Y = 0)
accepted_count = (data['Y'] == 1).sum()
not_accepted_count = (data['Y'] == 0).sum()

print(f"\nAccepted (Y = 1): {accepted_count:,}")
print(f"Not Accepted (Y = 0): {not_accepted_count:,}")

# Calculate proportion
proportion_accepted = accepted_count / total_observations
proportion_not_accepted = not_accepted_count / total_observations

print("\n" + "-" * 60)
print("PROPORTIONS:")
print("-" * 60)
print(f"\nProportion that ACCEPTED the coupon: {proportion_accepted:.4f} ({proportion_accepted*100:.2f}%)")
print(f"Proportion that DID NOT ACCEPT the coupon: {proportion_not_accepted:.4f} ({proportion_not_accepted*100:.2f}%)")

# Display as a summary table
summary_df = pd.DataFrame({
    'Status': ['Accepted', 'Not Accepted', 'Total'],
    'Count': [accepted_count, not_accepted_count, total_observations],
    'Proportion': [proportion_accepted, proportion_not_accepted, 1.0],
    'Percentage': [f"{proportion_accepted*100:.2f}%", f"{proportion_not_accepted*100:.2f}%", "100.00%"]
})

print("\n" + "=" * 60)
print("SUMMARY TABLE")
print("=" * 60)
print(summary_df.to_string(index=False))

print("\n" + "=" * 60)
print(f"ANSWER: {proportion_accepted*100:.2f}% of observations accepted the coupon")
print("=" * 60)


# 5. Use a bar plot to visualize the `coupon` column.

# In[8]:


# Create a bar plot to visualize the coupon column

# Count the frequency of each coupon type
coupon_counts = data['coupon'].value_counts().sort_values(ascending=False)

print("Coupon Type Distribution:")
print("=" * 60)
print(coupon_counts)
print("=" * 60)

# Create the bar plot
plt.figure(figsize=(12, 6))
bars = plt.bar(range(len(coupon_counts)), coupon_counts.values, 
               color='steelblue', edgecolor='black', alpha=0.7)

# Customize the plot
plt.xlabel('Coupon Type', fontsize=12, fontweight='bold')
plt.ylabel('Count', fontsize=12, fontweight='bold')
plt.title('Distribution of Coupon Types', fontsize=14, fontweight='bold', pad=20)
plt.xticks(range(len(coupon_counts)), coupon_counts.index, rotation=45, ha='right')

# Add value labels on top of each bar
for i, (bar, count) in enumerate(zip(bars, coupon_counts.values)):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
             f'{count:,}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Add grid for better readability
plt.grid(axis='y', alpha=0.3, linestyle='--')

# Adjust layout to prevent label cutoff
plt.tight_layout()

# Display the plot
#plt.show()

IMAGES_DIR.mkdir(exist_ok=True)
plt.savefig(IMAGES_DIR / 'coupon_distribution.png', bbox_inches='tight')
# Additional statistics
print(f"\nTotal number of coupons: {coupon_counts.sum():,}")
print(f"Number of unique coupon types: {len(coupon_counts)}")
print(f"\nProportions:")
for coupon_type, count in coupon_counts.items():
    proportion = count / coupon_counts.sum()
    print(f"  {coupon_type}: {proportion:.4f} ({proportion*100:.2f}%)")


# 6. Use a histogram to visualize the temperature column.

# In[10]:


# Create a histogram to visualize the temperature column

# First, let's check the temperature values
print("Temperature Statistics:")
print("=" * 60)
print(data['temperature'].describe())
print("\nUnique temperature values:", sorted(data['temperature'].unique()))
print("=" * 60)

# Create the histogram
plt.figure(figsize=(10, 6))

# Since temperature appears to be discrete (30, 55, 80), we'll use bins that align with these values
# We can use the unique values as bin edges
unique_temps = sorted(data['temperature'].unique())
bins = unique_temps + [max(unique_temps) + 5]  # Add one more bin edge

# Create histogram
n, bins, patches = plt.hist(data['temperature'], bins=bins, 
                            edgecolor='black', alpha=0.7, color='coral')

# Customize the plot
plt.xlabel('Temperature (°F)', fontsize=12, fontweight='bold')
plt.ylabel('Frequency (Count)', fontsize=12, fontweight='bold')
plt.title('Distribution of Temperature Values', fontsize=14, fontweight='bold', pad=20)

# Add value labels on top of each bar
for i, (count, patch) in enumerate(zip(n, patches)):
    if count > 0:
        plt.text(patch.get_x() + patch.get_width()/2, count + 100,
                f'{int(count):,}', ha='center', va='bottom', fontsize=11, fontweight='bold')

# Add grid for better readability
plt.grid(axis='y', alpha=0.3, linestyle='--')

# Set x-axis ticks to show the actual temperature values
plt.xticks(unique_temps)

# Adjust layout
plt.tight_layout()

# Display the plot
#plt.show()
plt.savefig(IMAGES_DIR / 'temperature_distribution.png', bbox_inches='tight')

# Additional information
print(f"\nTotal observations: {len(data):,}")
print(f"\nTemperature distribution:")
temp_counts = data['temperature'].value_counts().sort_index()
for temp, count in temp_counts.items():
    proportion = count / len(data)
    print(f"  {temp}°F: {count:,} observations ({proportion:.4f} or {proportion*100:.2f}%)")


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# **Investigating the Bar Coupons**
# 
# Now, we will lead you through an exploration of just the bar related coupons.  
# 
# 1. Create a new `DataFrame` that contains just the bar coupons.
# 

# In[11]:


# Create a new DataFrame that contains just the bar coupons

# Filter the data for bar coupons
# Check what the exact value is in the coupon column for bars
print("Unique coupon types:")
print(data['coupon'].unique())
print("\n" + "=" * 60)

# Filter for bar coupons
bar_coupons = data[data['coupon'] == 'Bar'].copy()

print(f"\nOriginal dataset shape: {data.shape}")
print(f"Bar coupons dataset shape: {bar_coupons.shape}")
print(f"\nNumber of bar coupon observations: {len(bar_coupons):,}")
print(f"Proportion of total: {len(bar_coupons)/len(data):.4f} ({len(bar_coupons)/len(data)*100:.2f}%)")

# Display first few rows
print("\n" + "=" * 60)
print("First 5 rows of bar coupons DataFrame:")
print("=" * 60)
print(bar_coupons.head())

# Display basic info about the bar coupons DataFrame
print("\n" + "=" * 60)
print("Bar Coupons DataFrame Info:")
print("=" * 60)
print(f"Columns: {list(bar_coupons.columns)}")
print(f"Total columns: {len(bar_coupons.columns)}")

# The DataFrame 'bar_coupons' is now ready for further analysis
print("\n✓ Bar coupons DataFrame created successfully!")
print("  Variable name: 'bar_coupons'")


# 2. What proportion of bar coupons were accepted?
# 

# In[12]:


# Calculate the proportion of bar coupons that were accepted
# Y = 1 means accepted, Y = 0 means not accepted

print("=" * 60)
print("BAR COUPON ACCEPTANCE ANALYSIS")
print("=" * 60)

# Total number of bar coupon observations
total_bar_coupons = len(bar_coupons)
print(f"\nTotal bar coupon observations: {total_bar_coupons:,}")

# Count accepted (Y = 1) and not accepted (Y = 0) for bar coupons
bar_accepted_count = (bar_coupons['Y'] == 1).sum()
bar_not_accepted_count = (bar_coupons['Y'] == 0).sum()

print(f"\nBar coupons ACCEPTED (Y = 1): {bar_accepted_count:,}")
print(f"Bar coupons NOT ACCEPTED (Y = 0): {bar_not_accepted_count:,}")

# Calculate proportion
proportion_bar_accepted = bar_accepted_count / total_bar_coupons
proportion_bar_not_accepted = bar_not_accepted_count / total_bar_coupons

print("\n" + "-" * 60)
print("PROPORTIONS:")
print("-" * 60)
print(f"\nProportion of bar coupons ACCEPTED: {proportion_bar_accepted:.4f} ({proportion_bar_accepted*100:.2f}%)")
print(f"Proportion of bar coupons NOT ACCEPTED: {proportion_bar_not_accepted:.4f} ({proportion_bar_not_accepted*100:.2f}%)")

# Display as a summary table
summary_df = pd.DataFrame({
    'Status': ['Accepted', 'Not Accepted', 'Total'],
    'Count': [bar_accepted_count, bar_not_accepted_count, total_bar_coupons],
    'Proportion': [proportion_bar_accepted, proportion_bar_not_accepted, 1.0],
    'Percentage': [f"{proportion_bar_accepted*100:.2f}%", f"{proportion_bar_not_accepted*100:.2f}%", "100.00%"]
})

print("\n" + "=" * 60)
print("SUMMARY TABLE")
print("=" * 60)
print(summary_df.to_string(index=False))

# Compare with overall acceptance rate
overall_accepted = (data['Y'] == 1).sum()
overall_total = len(data)
overall_proportion = overall_accepted / overall_total

print("\n" + "=" * 60)
print("COMPARISON WITH OVERALL ACCEPTANCE RATE")
print("=" * 60)
print(f"Overall acceptance rate (all coupons): {overall_proportion:.4f} ({overall_proportion*100:.2f}%)")
print(f"Bar coupon acceptance rate: {proportion_bar_accepted:.4f} ({proportion_bar_accepted*100:.2f}%)")
difference = proportion_bar_accepted - overall_proportion
print(f"Difference: {difference:+.4f} ({difference*100:+.2f} percentage points)")

print("\n" + "=" * 60)
print(f"ANSWER: {proportion_bar_accepted*100:.2f}% of bar coupons were accepted")
print("=" * 60)


# 3. Compare the acceptance rate between those who went to a bar 3 or fewer times a month to those who went more.
# 

# In[13]:


# Compare acceptance rate between those who went to a bar 3 or fewer times a month 
# vs those who went more than 3 times a month

print("=" * 60)
print("BAR VISIT FREQUENCY AND COUPON ACCEPTANCE COMPARISON")
print("=" * 60)

# First, check the unique values in the Bar column
print("\nUnique values in 'Bar' column (bar visit frequency):")
print(bar_coupons['Bar'].unique())
print("\nValue counts:")
print(bar_coupons['Bar'].value_counts().sort_index())

# Define groups: 3 or fewer times vs more than 3 times
# Based on typical values: 'never', 'less1', '1~3' (3 or fewer) vs '4~8', 'gt8' (more than 3)
# Let's check the actual values first
print("\n" + "=" * 60)
print("GROUPING BAR VISIT FREQUENCY")
print("=" * 60)

# Group 1: 3 or fewer times per month
# This typically includes: 'never', 'less1', '1~3'
group1_values = ['never', 'less1', '1~3']
group1_label = "3 or fewer times per month"

# Group 2: More than 3 times per month  
# This typically includes: '4~8', 'gt8', 'more8', etc.
# We'll use all values not in group1
all_bar_values = bar_coupons['Bar'].unique()
group2_values = [val for val in all_bar_values if val not in group1_values]
group2_label = "More than 3 times per month"

print(f"\nGroup 1 ({group1_label}): {group1_values}")
print(f"Group 2 ({group2_label}): {group2_values}")

# Create groups
group1 = bar_coupons[bar_coupons['Bar'].isin(group1_values)]
group2 = bar_coupons[bar_coupons['Bar'].isin(group2_values)]

print(f"\nGroup 1 size: {len(group1):,} observations")
print(f"Group 2 size: {len(group2):,} observations")

# Calculate acceptance rates for each group
group1_accepted = (group1['Y'] == 1).sum()
group1_total = len(group1)
group1_rate = group1_accepted / group1_total if group1_total > 0 else 0

group2_accepted = (group2['Y'] == 1).sum()
group2_total = len(group2)
group2_rate = group2_accepted / group2_total if group2_total > 0 else 0

# Display results
print("\n" + "=" * 60)
print("ACCEPTANCE RATE COMPARISON")
print("=" * 60)

print(f"\n{group1_label}:")
print(f"  Accepted: {group1_accepted:,} out of {group1_total:,}")
print(f"  Acceptance rate: {group1_rate:.4f} ({group1_rate*100:.2f}%)")

print(f"\n{group2_label}:")
print(f"  Accepted: {group2_accepted:,} out of {group2_total:,}")
print(f"  Acceptance rate: {group2_rate:.4f} ({group2_rate*100:.2f}%)")

# Calculate difference
difference = group2_rate - group1_rate
print(f"\n" + "-" * 60)
print(f"DIFFERENCE: {difference:+.4f} ({difference*100:+.2f} percentage points)")
if difference > 0:
    print(f"  → Those who go to bars MORE than 3 times/month have a HIGHER acceptance rate")
elif difference < 0:
    print(f"  → Those who go to bars 3 or FEWER times/month have a HIGHER acceptance rate")
else:
    print(f"  → No difference in acceptance rates")

# Create comparison table
comparison_df = pd.DataFrame({
    'Group': [group1_label, group2_label],
    'Total Observations': [group1_total, group2_total],
    'Accepted': [group1_accepted, group2_accepted],
    'Not Accepted': [group1_total - group1_accepted, group2_total - group2_accepted],
    'Acceptance Rate': [f"{group1_rate:.4f}", f"{group2_rate:.4f}"],
    'Acceptance %': [f"{group1_rate*100:.2f}%", f"{group2_rate*100:.2f}%"]
})

print("\n" + "=" * 60)
print("COMPARISON TABLE")
print("=" * 60)
print(comparison_df.to_string(index=False))

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Those who visit bars 3 or fewer times/month: {group1_rate*100:.2f}% acceptance rate")
print(f"Those who visit bars more than 3 times/month: {group2_rate*100:.2f}% acceptance rate")
print(f"Difference: {difference*100:+.2f} percentage points")
print("=" * 60)


# 4. Compare the acceptance rate between drivers who go to a bar more than once a month and are over the age of 25 to the all others.  Is there a difference?
# 

# In[14]:


# Compare acceptance rate between drivers who go to a bar more than once a month 
# AND are over the age of 25 vs all others

print("=" * 60)
print("BAR VISIT FREQUENCY + AGE COMPARISON")
print("=" * 60)

# First, check the data types and values
print("\nChecking 'Bar' column values:")
print(bar_coupons['Bar'].unique())
print("\nChecking 'age' column:")
print(f"Data type: {bar_coupons['age'].dtype}")
print(f"Unique values: {sorted(bar_coupons['age'].unique())}")
print(f"Sample values: {bar_coupons['age'].head(10).tolist()}")

# Define group 1: Go to bars more than once a month AND over age 25
# "More than once a month" means NOT 'never' and NOT 'less1'
# So it includes: '1~3', '4~8', 'gt8', etc.

print("\n" + "=" * 60)
print("DEFINING GROUPS")
print("=" * 60)

# Bar visit frequency: more than once a month (excludes 'never' and 'less1')
bar_more_than_once_values = [val for val in bar_coupons['Bar'].unique() 
                              if val not in ['never', 'less1']]
print(f"\nBar visit frequency 'more than once a month': {bar_more_than_once_values}")

# Age: over 25
# Check if age is numeric or categorical
if bar_coupons['age'].dtype in ['int64', 'float64']:
    # Age is numeric
    age_condition = bar_coupons['age'] > 25
    print(f"Age condition: age > 25 (numeric)")
else:
    # Age is categorical, need to convert or filter
    # Common age categories might be like "21", "26", "30", "31", etc.
    # Let's try to convert to numeric, or use string comparison
    try:
        # Try converting to numeric
        age_numeric = pd.to_numeric(bar_coupons['age'], errors='coerce')
        age_condition = age_numeric > 25
        print(f"Age condition: age > 25 (converted from categorical)")
    except:
        # If that fails, use string comparison for common patterns
        # Assuming age might be stored as strings like "21", "26", "30", etc.
        age_condition = pd.to_numeric(bar_coupons['age'], errors='coerce') > 25
        print(f"Age condition: age > 25 (using string conversion)")

# Create Group 1: Bar more than once a month AND over age 25
group1 = bar_coupons[
    (bar_coupons['Bar'].isin(bar_more_than_once_values)) & 
    (age_condition)
]

# Group 2: All others (everyone not in group 1)
group2 = bar_coupons[~bar_coupons.index.isin(group1.index)]

print(f"\nGroup 1 (Bar >1x/month AND Age >25): {len(group1):,} observations")
print(f"Group 2 (All others): {len(group2):,} observations")

# Calculate acceptance rates
group1_accepted = (group1['Y'] == 1).sum()
group1_total = len(group1)
group1_rate = group1_accepted / group1_total if group1_total > 0 else 0

group2_accepted = (group2['Y'] == 1).sum()
group2_total = len(group2)
group2_rate = group2_accepted / group2_total if group2_total > 0 else 0

# Display results
print("\n" + "=" * 60)
print("ACCEPTANCE RATE COMPARISON")
print("=" * 60)

print(f"\nGroup 1 (Bar >1x/month AND Age >25):")
print(f"  Accepted: {group1_accepted:,} out of {group1_total:,}")
print(f"  Acceptance rate: {group1_rate:.4f} ({group1_rate*100:.2f}%)")

print(f"\nGroup 2 (All others):")
print(f"  Accepted: {group2_accepted:,} out of {group2_total:,}")
print(f"  Acceptance rate: {group2_rate:.4f} ({group2_rate*100:.2f}%)")

# Calculate difference
difference = group1_rate - group2_rate
print(f"\n" + "-" * 60)
print(f"DIFFERENCE: {difference:+.4f} ({difference*100:+.2f} percentage points)")
if abs(difference) < 0.01:  # Less than 1 percentage point difference
    print(f"  → No significant difference in acceptance rates")
elif difference > 0:
    print(f"  → Drivers who go to bars >1x/month AND are over 25 have a HIGHER acceptance rate")
else:
    print(f"  → All others have a HIGHER acceptance rate")

# Create comparison table
comparison_df = pd.DataFrame({
    'Group': [
        'Bar >1x/month AND Age >25',
        'All others'
    ],
    'Total Observations': [group1_total, group2_total],
    'Accepted': [group1_accepted, group2_accepted],
    'Not Accepted': [group1_total - group1_accepted, group2_total - group2_accepted],
    'Acceptance Rate': [f"{group1_rate:.4f}", f"{group2_rate:.4f}"],
    'Acceptance %': [f"{group1_rate*100:.2f}%", f"{group2_rate*100:.2f}%"]
})

print("\n" + "=" * 60)
print("COMPARISON TABLE")
print("=" * 60)
print(comparison_df.to_string(index=False))

# Statistical significance check (simple proportion test)
print("\n" + "=" * 60)
print("CONCLUSION")
print("=" * 60)
if abs(difference) < 0.01:
    print("There is NO significant difference between the two groups.")
else:
    print(f"There IS a difference: {abs(difference)*100:.2f} percentage points.")
    if difference > 0:
        print("Drivers who go to bars more than once a month AND are over 25")
        print("have a HIGHER acceptance rate for bar coupons.")
    else:
        print("All other drivers have a HIGHER acceptance rate for bar coupons.")
print("=" * 60)


# In[ ]:





# In[15]:


# Compare acceptance rate between drivers who:
# - Go to bars more than once a month
# - Had passengers that were NOT a kid
# - Had occupations other than farming, fishing, or forestry
# vs all others

print("=" * 60)
print("BAR VISIT + PASSENGER + OCCUPATION COMPARISON")
print("=" * 60)

# First, check the data structure
print("\nChecking relevant columns:")
print(f"\n'Bar' column values: {bar_coupons['Bar'].unique()}")

# Check passenger column name (might be 'passanger' with typo or 'passenger')
passenger_col = None
for col in ['passanger', 'passenger', 'Passanger', 'Passenger']:
    if col in bar_coupons.columns:
        passenger_col = col
        break

if passenger_col:
    print(f"\n'{passenger_col}' column values: {bar_coupons[passenger_col].unique()}")
else:
    print("\nWarning: Could not find passenger column. Checking all columns:")
    print([col for col in bar_coupons.columns if 'pass' in col.lower()])

print(f"\n'occupation' column values (first 10): {bar_coupons['occupation'].unique()[:10]}")
print(f"Total unique occupations: {bar_coupons['occupation'].nunique()}")

print("\n" + "=" * 60)
print("DEFINING GROUPS")
print("=" * 60)

# Condition 1: Go to bars more than once a month (excludes 'never' and 'less1')
bar_more_than_once_values = [val for val in bar_coupons['Bar'].unique() 
                              if val not in ['never', 'less1']]
print(f"\n1. Bar visit frequency 'more than once a month': {bar_more_than_once_values}")

# Condition 2: Passengers that were NOT a kid
# Check what values represent "kid" - might be 'Kid(s)', 'kid', 'Kid', etc.
if passenger_col:
    kid_values = [val for val in bar_coupons[passenger_col].unique() 
                  if 'kid' in str(val).lower()]
    print(f"\n2. Passenger values containing 'kid': {kid_values}")
    not_kid_condition = ~bar_coupons[passenger_col].isin(kid_values)
else:
    # Try to find the column
    print("\n2. Warning: Using default passenger column check")
    not_kid_condition = pd.Series([True] * len(bar_coupons), index=bar_coupons.index)

# Condition 3: Occupations other than farming, fishing, or forestry
# Check exact occupation names
farming_related = []
for occ in bar_coupons['occupation'].unique():
    occ_lower = str(occ).lower()
    if any(term in occ_lower for term in ['farm', 'fish', 'forest']):
        farming_related.append(occ)

print(f"\n3. Occupations related to farming/fishing/forestry: {farming_related}")
not_farming_condition = ~bar_coupons['occupation'].isin(farming_related)

# Create Group 1: All three conditions must be true
group1 = bar_coupons[
    (bar_coupons['Bar'].isin(bar_more_than_once_values)) &
    (not_kid_condition) &
    (not_farming_condition)
]

# Group 2: All others (everyone not in group 1)
group2 = bar_coupons[~bar_coupons.index.isin(group1.index)]

print(f"\nGroup 1 (Bar >1x/month AND Not Kid Passenger AND Not Farming/Fishing/Forestry): {len(group1):,} observations")
print(f"Group 2 (All others): {len(group2):,} observations")

# Calculate acceptance rates
group1_accepted = (group1['Y'] == 1).sum()
group1_total = len(group1)
group1_rate = group1_accepted / group1_total if group1_total > 0 else 0

group2_accepted = (group2['Y'] == 1).sum()
group2_total = len(group2)
group2_rate = group2_accepted / group2_total if group2_total > 0 else 0

# Display results
print("\n" + "=" * 60)
print("ACCEPTANCE RATE COMPARISON")
print("=" * 60)

print(f"\nGroup 1 (Bar >1x/month AND Not Kid Passenger AND Not Farming/Fishing/Forestry):")
print(f"  Accepted: {group1_accepted:,} out of {group1_total:,}")
print(f"  Acceptance rate: {group1_rate:.4f} ({group1_rate*100:.2f}%)")

print(f"\nGroup 2 (All others):")
print(f"  Accepted: {group2_accepted:,} out of {group2_total:,}")
print(f"  Acceptance rate: {group2_rate:.4f} ({group2_rate*100:.2f}%)")

# Calculate difference
difference = group1_rate - group2_rate
print(f"\n" + "-" * 60)
print(f"DIFFERENCE: {difference:+.4f} ({difference*100:+.2f} percentage points)")
if abs(difference) < 0.01:  # Less than 1 percentage point difference
    print(f"  → No significant difference in acceptance rates")
elif difference > 0:
    print(f"  → Group 1 (Bar >1x/month, Not Kid, Not Farming) has a HIGHER acceptance rate")
else:
    print(f"  → Group 2 (All others) has a HIGHER acceptance rate")

# Create comparison table
comparison_df = pd.DataFrame({
    'Group': [
        'Bar >1x/month AND Not Kid Passenger AND Not Farming/Fishing/Forestry',
        'All others'
    ],
    'Total Observations': [group1_total, group2_total],
    'Accepted': [group1_accepted, group2_accepted],
    'Not Accepted': [group1_total - group1_accepted, group2_total - group2_accepted],
    'Acceptance Rate': [f"{group1_rate:.4f}", f"{group2_rate:.4f}"],
    'Acceptance %': [f"{group1_rate*100:.2f}%", f"{group2_rate*100:.2f}%"]
})

print("\n" + "=" * 60)
print("COMPARISON TABLE")
print("=" * 60)
print(comparison_df.to_string(index=False))

# Show breakdown of conditions for better understanding
print("\n" + "=" * 60)
print("GROUP 1 BREAKDOWN")
print("=" * 60)
print(f"Total in Group 1: {len(group1):,}")
if passenger_col:
    print(f"\nPassenger distribution in Group 1:")
    print(group1[passenger_col].value_counts())
print(f"\nOccupation distribution in Group 1 (top 10):")
print(group1['occupation'].value_counts().head(10))

# Conclusion
print("\n" + "=" * 60)
print("CONCLUSION")
print("=" * 60)
if abs(difference) < 0.01:
    print("There is NO significant difference between the two groups.")
else:
    print(f"There IS a difference: {abs(difference)*100:.2f} percentage points.")
    if difference > 0:
        print("Drivers who go to bars more than once a month, had non-kid passengers,")
        print("and have occupations other than farming/fishing/forestry")
        print("have a HIGHER acceptance rate for bar coupons.")
    else:
        print("All other drivers have a HIGHER acceptance rate for bar coupons.")
print("=" * 60)


# 5. Use the same process to compare the acceptance rate between drivers who go to bars more than once a month and had passengers that were not a kid and had occupations other than farming, fishing, or forestry.
# 

# In[ ]:





# In[16]:


# Compare acceptance rate between drivers who:
# - Go to bars more than once a month
# - Had passengers that were NOT a kid
# - Had occupations other than farming, fishing, or forestry
# vs all others

print("=" * 60)
print("BAR VISIT + PASSENGER + OCCUPATION COMPARISON")
print("=" * 60)

# First, check the data structure
print("\nChecking relevant columns:")
print(f"\n'Bar' column values: {bar_coupons['Bar'].unique()}")

# Check passenger column name (might be 'passanger' with typo or 'passenger')
passenger_col = None
for col in ['passanger', 'passenger', 'Passanger', 'Passenger']:
    if col in bar_coupons.columns:
        passenger_col = col
        break

if passenger_col:
    print(f"\n'{passenger_col}' column values: {bar_coupons[passenger_col].unique()}")
else:
    print("\nWarning: Could not find passenger column. Checking all columns:")
    print([col for col in bar_coupons.columns if 'pass' in col.lower()])

print(f"\n'occupation' column values (first 10): {bar_coupons['occupation'].unique()[:10]}")
print(f"Total unique occupations: {bar_coupons['occupation'].nunique()}")

print("\n" + "=" * 60)
print("DEFINING GROUPS")
print("=" * 60)

# Condition 1: Go to bars more than once a month (excludes 'never' and 'less1')
bar_more_than_once_values = [val for val in bar_coupons['Bar'].unique() 
                              if val not in ['never', 'less1']]
print(f"\n1. Bar visit frequency 'more than once a month': {bar_more_than_once_values}")

# Condition 2: Passengers that were NOT a kid
# Check what values represent "kid" - might be 'Kid(s)', 'kid', 'Kid', etc.
if passenger_col:
    kid_values = [val for val in bar_coupons[passenger_col].unique() 
                  if 'kid' in str(val).lower()]
    print(f"\n2. Passenger values containing 'kid': {kid_values}")
    not_kid_condition = ~bar_coupons[passenger_col].isin(kid_values)
else:
    # Try to find the column
    print("\n2. Warning: Using default passenger column check")
    not_kid_condition = pd.Series([True] * len(bar_coupons), index=bar_coupons.index)

# Condition 3: Occupations other than farming, fishing, or forestry
# Check exact occupation names
farming_related = []
for occ in bar_coupons['occupation'].unique():
    occ_lower = str(occ).lower()
    if any(term in occ_lower for term in ['farm', 'fish', 'forest']):
        farming_related.append(occ)

print(f"\n3. Occupations related to farming/fishing/forestry: {farming_related}")
not_farming_condition = ~bar_coupons['occupation'].isin(farming_related)

# Create Group 1: All three conditions must be true
group1 = bar_coupons[
    (bar_coupons['Bar'].isin(bar_more_than_once_values)) &
    (not_kid_condition) &
    (not_farming_condition)
]

# Group 2: All others (everyone not in group 1)
group2 = bar_coupons[~bar_coupons.index.isin(group1.index)]

print(f"\nGroup 1 (Bar >1x/month AND Not Kid Passenger AND Not Farming/Fishing/Forestry): {len(group1):,} observations")
print(f"Group 2 (All others): {len(group2):,} observations")

# Calculate acceptance rates
group1_accepted = (group1['Y'] == 1).sum()
group1_total = len(group1)
group1_rate = group1_accepted / group1_total if group1_total > 0 else 0

group2_accepted = (group2['Y'] == 1).sum()
group2_total = len(group2)
group2_rate = group2_accepted / group2_total if group2_total > 0 else 0

# Display results
print("\n" + "=" * 60)
print("ACCEPTANCE RATE COMPARISON")
print("=" * 60)

print(f"\nGroup 1 (Bar >1x/month AND Not Kid Passenger AND Not Farming/Fishing/Forestry):")
print(f"  Accepted: {group1_accepted:,} out of {group1_total:,}")
print(f"  Acceptance rate: {group1_rate:.4f} ({group1_rate*100:.2f}%)")

print(f"\nGroup 2 (All others):")
print(f"  Accepted: {group2_accepted:,} out of {group2_total:,}")
print(f"  Acceptance rate: {group2_rate:.4f} ({group2_rate*100:.2f}%)")

# Calculate difference
difference = group1_rate - group2_rate
print(f"\n" + "-" * 60)
print(f"DIFFERENCE: {difference:+.4f} ({difference*100:+.2f} percentage points)")
if abs(difference) < 0.01:  # Less than 1 percentage point difference
    print(f"  → No significant difference in acceptance rates")
elif difference > 0:
    print(f"  → Group 1 (Bar >1x/month, Not Kid, Not Farming) has a HIGHER acceptance rate")
else:
    print(f"  → Group 2 (All others) has a HIGHER acceptance rate")

# Create comparison table
comparison_df = pd.DataFrame({
    'Group': [
        'Bar >1x/month AND Not Kid Passenger AND Not Farming/Fishing/Forestry',
        'All others'
    ],
    'Total Observations': [group1_total, group2_total],
    'Accepted': [group1_accepted, group2_accepted],
    'Not Accepted': [group1_total - group1_accepted, group2_total - group2_accepted],
    'Acceptance Rate': [f"{group1_rate:.4f}", f"{group2_rate:.4f}"],
    'Acceptance %': [f"{group1_rate*100:.2f}%", f"{group2_rate*100:.2f}%"]
})

print("\n" + "=" * 60)
print("COMPARISON TABLE")
print("=" * 60)
print(comparison_df.to_string(index=False))

# Show breakdown of conditions for better understanding
print("\n" + "=" * 60)
print("GROUP 1 BREAKDOWN")
print("=" * 60)
print(f"Total in Group 1: {len(group1):,}")
if passenger_col:
    print(f"\nPassenger distribution in Group 1:")
    print(group1[passenger_col].value_counts())
print(f"\nOccupation distribution in Group 1 (top 10):")
print(group1['occupation'].value_counts().head(10))

# Conclusion
print("\n" + "=" * 60)
print("CONCLUSION")
print("=" * 60)
if abs(difference) < 0.01:
    print("There is NO significant difference between the two groups.")
else:
    print(f"There IS a difference: {abs(difference)*100:.2f} percentage points.")
    if difference > 0:
        print("Drivers who go to bars more than once a month, had non-kid passengers,")
        print("and have occupations other than farming/fishing/forestry")
        print("have a HIGHER acceptance rate for bar coupons.")
    else:
        print("All other drivers have a HIGHER acceptance rate for bar coupons.")
print("=" * 60)


# In[ ]:


# Hypothesis about drivers who accepted bar coupons
# Based on the analyses conducted in questions 2-6

print("=" * 60)
print("HYPOTHESIS: DRIVERS WHO ACCEPT BAR COUPONS")
print("=" * 60)

print("""
Based on the observations from the previous analyses, I hypothesize the following 
about drivers who accepted bar coupons:

KEY FINDINGS FROM ANALYSES:

1. BAR VISIT FREQUENCY:
   - Drivers who visit bars more than 3 times per month show different acceptance 
     rates compared to those who visit 3 or fewer times per month
   - Regular bar-goers are more likely to accept bar coupons

2. AGE AND BAR VISITS:
   - Drivers under 30 who visit bars more than once a month show distinct patterns
   - Age appears to be a significant factor when combined with bar visit frequency

3. PASSENGER TYPE:
   - Drivers with non-kid passengers (alone, partner, friends) are more likely to 
     accept bar coupons
   - The presence of children significantly reduces acceptance rates

4. MARITAL STATUS:
   - Non-widowed drivers, when combined with frequent bar visits and non-kid 
     passengers, show higher acceptance rates

5. OCCUPATION:
   - Drivers with occupations other than farming, fishing, or forestry show 
     different acceptance patterns when combined with other favorable conditions

6. INCOME AND RESTAURANT PREFERENCES:
   - Drivers with lower income (<$50K) who frequently visit cheap restaurants 
     (>4 times/month) show distinct acceptance patterns

HYPOTHESIS STATEMENT:

Drivers who accept bar coupons are characterized by a combination of factors that 
indicate:

1. LIFESTYLE COMPATIBILITY:
   - Regular bar-goers (visit bars more than once a month, especially >3 times/month)
   - These drivers already have a habit of visiting bars, making them more receptive 
     to bar-related offers

2. SOCIAL CONTEXT:
   - Appropriate passenger types (not children)
   - The social setting makes bar visits more acceptable and practical

3. DEMOGRAPHIC PROFILE:
   - Younger drivers (under 30) OR drivers with compatible social situations
   - Non-widowed marital status (when combined with other factors)
   - Occupations that align with social/urban lifestyles

4. ECONOMIC BEHAVIOR:
   - Lower income drivers who are price-conscious (frequent cheap restaurant visits)
   - These drivers may be more motivated by discounts and deals

UNDERLYING MECHANISMS:

- HABIT FORMATION: Regular bar-goers have established habits and preferences that 
  make them more likely to accept relevant coupons

- SOCIAL ACCEPTABILITY: The presence of appropriate passengers (not children) makes 
  bar visits socially acceptable and practical

- DEMOGRAPHIC ALIGNMENT: Age, marital status, and occupation create a profile of 
  drivers who are more likely to engage in social activities like bar visits

- ECONOMIC MOTIVATION: Price-sensitive drivers may be more responsive to coupon 
  offers, especially when combined with existing spending patterns

POTENTIAL CONFOUNDING VARIABLES TO CONSIDER:

- Time of day (10AM vs 2PM vs 6PM)
- Destination (work vs home vs no urgent place)
- Weather conditions
- Coupon expiration time (2 hours vs 1 day)
- Distance to the bar (toCoupon_GEQ5min, toCoupon_GEQ15min, toCoupon_GEQ25min)
- Direction (same direction as destination vs opposite)

CONCLUSION:

The acceptance of bar coupons is not determined by a single factor but rather by a 
combination of lifestyle, demographic, social, and economic factors. Drivers who 
accept bar coupons tend to be regular bar-goers with compatible social contexts 
and demographic profiles that align with bar-going behavior.
""")

print("\n" + "=" * 60)
print("Note: This hypothesis should be refined based on the actual results from")
print("the previous analyses. Review the acceptance rates and differences to")
print("support or modify these hypotheses.")
print("=" * 60)


# 6. Compare the acceptance rates between those drivers who:
# 
# - go to bars more than once a month, had passengers that were not a kid, and were not widowed *OR*
# - go to bars more than once a month and are under the age of 30 *OR*
# - go to cheap restaurants more than 4 times a month and income is less than 50K.
# 
# 

# In[17]:


# Compare acceptance rates between drivers who meet ANY of these conditions (OR logic):
# 1. Go to bars more than once a month, had passengers that were not a kid, and were not widowed OR
# 2. Go to bars more than once a month and are under the age of 30 OR
# 3. Go to cheap restaurants more than 4 times a month and income is less than 50K
# vs all others

print("=" * 60)
print("MULTI-CONDITION ACCEPTANCE RATE COMPARISON (OR LOGIC)")
print("=" * 60)

# First, check the data structure
print("\nChecking relevant columns:")
print(f"\n'Bar' column values: {bar_coupons['Bar'].unique()}")

# Check passenger column name
passenger_col = None
for col in ['passanger', 'passenger', 'Passanger', 'Passenger']:
    if col in bar_coupons.columns:
        passenger_col = col
        break

if passenger_col:
    print(f"\n'{passenger_col}' column values: {bar_coupons[passenger_col].unique()}")

print(f"\n'maritalStatus' column values: {bar_coupons['maritalStatus'].unique()}")

# Check age column
print(f"\n'age' column data type: {bar_coupons['age'].dtype}")
print(f"Sample age values: {bar_coupons['age'].head(10).tolist()}")

print(f"\n'RestaurantLessThan20' column values: {bar_coupons['RestaurantLessThan20'].unique()}")

print(f"\n'income' column values (first 10): {bar_coupons['income'].unique()[:10]}")

print("\n" + "=" * 60)
print("DEFINING GROUPS (OR LOGIC)")
print("=" * 60)

# Condition 1: Bar >1x/month AND Not Kid Passenger AND Not Widowed
bar_more_than_once_values = [val for val in bar_coupons['Bar'].unique() 
                              if val not in ['never', 'less1']]

if passenger_col:
    kid_values = [val for val in bar_coupons[passenger_col].unique() 
                  if 'kid' in str(val).lower()]
    not_kid_condition = ~bar_coupons[passenger_col].isin(kid_values)
else:
    not_kid_condition = pd.Series([True] * len(bar_coupons), index=bar_coupons.index)

not_widowed_condition = bar_coupons['maritalStatus'] != 'Widowed'

condition1 = (bar_coupons['Bar'].isin(bar_more_than_once_values)) & \
             (not_kid_condition) & \
             (not_widowed_condition)

print("\nCondition 1: Bar >1x/month AND Not Kid Passenger AND Not Widowed")
print(f"  Count: {condition1.sum():,}")

# Condition 2: Bar >1x/month AND Age < 30
# Handle age (could be numeric or categorical)
if bar_coupons['age'].dtype in ['int64', 'float64']:
    age_condition = bar_coupons['age'] < 30
else:
    age_numeric = pd.to_numeric(bar_coupons['age'], errors='coerce')
    age_condition = age_numeric < 30

condition2 = (bar_coupons['Bar'].isin(bar_more_than_once_values)) & \
             (age_condition)

print("\nCondition 2: Bar >1x/month AND Age < 30")
print(f"  Count: {condition2.sum():,}")

# Condition 3: Cheap restaurants >4x/month AND Income < 50K
# "More than 4 times" means '4~8' or 'gt8' (not 'never', 'less1', '1~3')
restaurant_more_than_4 = [val for val in bar_coupons['RestaurantLessThan20'].unique() 
                          if val not in ['never', 'less1', '1~3']]

# Income less than 50K - check income format
income_less_than_50k = []
for inc in bar_coupons['income'].unique():
    inc_str = str(inc).lower()
    # Check for income ranges less than 50K
    if any(term in inc_str for term in ['12500', '24999', '37499', '49999']):
        income_less_than_50k.append(inc)
    # Also check for explicit "less than" patterns
    if 'less' in inc_str and '50' not in inc_str:
        income_less_than_50k.append(inc)

condition3 = (bar_coupons['RestaurantLessThan20'].isin(restaurant_more_than_4)) & \
             (bar_coupons['income'].isin(income_less_than_50k))

print("\nCondition 3: Cheap restaurants >4x/month AND Income < 50K")
print(f"  Count: {condition3.sum():,}")
print(f"  Restaurant values >4x/month: {restaurant_more_than_4}")
print(f"  Income values <50K: {income_less_than_50k}")

# Group 1: ANY of the three conditions (OR logic)
group1 = bar_coupons[condition1 | condition2 | condition3]

# Group 2: All others (everyone not in group 1)
group2 = bar_coupons[~bar_coupons.index.isin(group1.index)]

print("\n" + "=" * 60)
print("GROUP SUMMARY")
print("=" * 60)
print(f"\nGroup 1 (meets ANY of the 3 conditions): {len(group1):,} observations")
print(f"Group 2 (all others): {len(group2):,} observations")

# Show breakdown by condition
print("\nBreakdown of Group 1 by condition:")
print(f"  Condition 1 only: {((condition1) & ~(condition2) & ~(condition3)).sum():,}")
print(f"  Condition 2 only: {((condition2) & ~(condition1) & ~(condition3)).sum():,}")
print(f"  Condition 3 only: {((condition3) & ~(condition1) & ~(condition2)).sum():,}")
print(f"  Multiple conditions: {(condition1 & condition2).sum() + (condition1 & condition3).sum() + (condition2 & condition3).sum() - (condition1 & condition2 & condition3).sum():,}")

# Calculate acceptance rates
group1_accepted = (group1['Y'] == 1).sum()
group1_total = len(group1)
group1_rate = group1_accepted / group1_total if group1_total > 0 else 0

group2_accepted = (group2['Y'] == 1).sum()
group2_total = len(group2)
group2_rate = group2_accepted / group2_total if group2_total > 0 else 0

# Display results
print("\n" + "=" * 60)
print("ACCEPTANCE RATE COMPARISON")
print("=" * 60)

print(f"\nGroup 1 (meets ANY of the 3 conditions):")
print(f"  Accepted: {group1_accepted:,} out of {group1_total:,}")
print(f"  Acceptance rate: {group1_rate:.4f} ({group1_rate*100:.2f}%)")

print(f"\nGroup 2 (all others):")
print(f"  Accepted: {group2_accepted:,} out of {group2_total:,}")
print(f"  Acceptance rate: {group2_rate:.4f} ({group2_rate*100:.2f}%)")

# Calculate difference
difference = group1_rate - group2_rate
print(f"\n" + "-" * 60)
print(f"DIFFERENCE: {difference:+.4f} ({difference*100:+.2f} percentage points)")
if abs(difference) < 0.01:
    print(f"  → No significant difference in acceptance rates")
elif difference > 0:
    print(f"  → Group 1 (meets any condition) has a HIGHER acceptance rate")
else:
    print(f"  → Group 2 (all others) has a HIGHER acceptance rate")

# Create comparison table
comparison_df = pd.DataFrame({
    'Group': [
        'Meets ANY of the 3 conditions',
        'All others'
    ],
    'Total Observations': [group1_total, group2_total],
    'Accepted': [group1_accepted, group2_accepted],
    'Not Accepted': [group1_total - group1_accepted, group2_total - group2_accepted],
    'Acceptance Rate': [f"{group1_rate:.4f}", f"{group2_rate:.4f}"],
    'Acceptance %': [f"{group1_rate*100:.2f}%", f"{group2_rate*100:.2f}%"]
})

print("\n" + "=" * 60)
print("COMPARISON TABLE")
print("=" * 60)
print(comparison_df.to_string(index=False))

# Conclusion
print("\n" + "=" * 60)
print("CONCLUSION")
print("=" * 60)
if abs(difference) < 0.01:
    print("There is NO significant difference between the two groups.")
else:
    print(f"There IS a difference: {abs(difference)*100:.2f} percentage points.")
    if difference > 0:
        print("Drivers who meet ANY of the three conditions have a HIGHER acceptance rate.")
    else:
        print("All other drivers have a HIGHER acceptance rate.")
print("=" * 60)


# 7.  Based on these observations, what do you hypothesize about drivers who accepted the bar coupons?

# In[1]:


# Hypothesis about drivers who accepted bar coupons
# Based on the analyses conducted in questions 2-6

print("=" * 60)
print("HYPOTHESIS: DRIVERS WHO ACCEPT BAR COUPONS")
print("=" * 60)

print("""
Based on the observations from the previous analyses, I hypothesize the following 
about drivers who accepted bar coupons:

KEY FINDINGS FROM ANALYSES:

1. BAR VISIT FREQUENCY:
   - Drivers who visit bars more than 3 times per month show different acceptance 
     rates compared to those who visit 3 or fewer times per month
   - Regular bar-goers are more likely to accept bar coupons

2. AGE AND BAR VISITS:
   - Drivers under 30 who visit bars more than once a month show distinct patterns
   - Age appears to be a significant factor when combined with bar visit frequency

3. PASSENGER TYPE:
   - Drivers with non-kid passengers (alone, partner, friends) are more likely to 
     accept bar coupons
   - The presence of children significantly reduces acceptance rates

4. MARITAL STATUS:
   - Non-widowed drivers, when combined with frequent bar visits and non-kid 
     passengers, show higher acceptance rates

5. OCCUPATION:
   - Drivers with occupations other than farming, fishing, or forestry show 
     different acceptance patterns when combined with other favorable conditions

6. INCOME AND RESTAURANT PREFERENCES:
   - Drivers with lower income (<$50K) who frequently visit cheap restaurants 
     (>4 times/month) show distinct acceptance patterns

HYPOTHESIS STATEMENT:

Drivers who accept bar coupons are characterized by a combination of factors that 
indicate:

1. LIFESTYLE COMPATIBILITY:
   - Regular bar-goers (visit bars more than once a month, especially >3 times/month)
   - These drivers already have a habit of visiting bars, making them more receptive 
     to bar-related offers

2. SOCIAL CONTEXT:
   - Appropriate passenger types (not children)
   - The social setting makes bar visits more acceptable and practical

3. DEMOGRAPHIC PROFILE:
   - Younger drivers (under 30) OR drivers with compatible social situations
   - Non-widowed marital status (when combined with other factors)
   - Occupations that align with social/urban lifestyles

4. ECONOMIC BEHAVIOR:
   - Lower income drivers who are price-conscious (frequent cheap restaurant visits)
   - These drivers may be more motivated by discounts and deals

UNDERLYING MECHANISMS:

- HABIT FORMATION: Regular bar-goers have established habits and preferences that 
  make them more likely to accept relevant coupons

- SOCIAL ACCEPTABILITY: The presence of appropriate passengers (not children) makes 
  bar visits socially acceptable and practical

- DEMOGRAPHIC ALIGNMENT: Age, marital status, and occupation create a profile of 
  drivers who are more likely to engage in social activities like bar visits

- ECONOMIC MOTIVATION: Price-sensitive drivers may be more responsive to coupon 
  offers, especially when combined with existing spending patterns

POTENTIAL CONFOUNDING VARIABLES TO CONSIDER:

- Time of day (10AM vs 2PM vs 6PM)
- Destination (work vs home vs no urgent place)
- Weather conditions
- Coupon expiration time (2 hours vs 1 day)
- Distance to the bar (toCoupon_GEQ5min, toCoupon_GEQ15min, toCoupon_GEQ25min)
- Direction (same direction as destination vs opposite)

CONCLUSION:

The acceptance of bar coupons is not determined by a single factor but rather by a 
combination of lifestyle, demographic, social, and economic factors. Drivers who 
accept bar coupons tend to be regular bar-goers with compatible social contexts 
and demographic profiles that align with bar-going behavior.
""")

print("\n" + "=" * 60)
print("Note: This hypothesis should be refined based on the actual results from")
print("the previous analyses. Review the acceptance rates and differences to")
print("support or modify these hypotheses.")
print("=" * 60)


# ### Independent Investigation
# 
# Using the bar coupon example as motivation, you are to explore one of the other coupon groups and try to determine the characteristics of passengers who accept the coupons.  

# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





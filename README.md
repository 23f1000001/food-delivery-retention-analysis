<div align="center">

# Food Delivery Retention Analysis

**What makes customers leave? In this dataset, nothing does, and the checks show why.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-statistics-8CAAE6?logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white)

[**Findings**](#findings) · [**Method**](#method) · [**What I learned**](#what-i-learned) · [**Run it**](#run-it)

<br />

<img src="images/churn_by_segment.png" alt="Inactive share for each customer group, all close to the 49.7% average" width="85%" />

</div>

> Individual capstone project for Business Data Management, IIT Madras BS in Data Science and Applications.

## The question

A food delivery platform wants to know why customers go inactive. I looked at three possible causes across
6,000 customers and two years of orders (August 2023 to August 2025):

1. **Engagement:** do people who order often, or hold more loyalty points, stay longer?
2. **Service:** do late or cancelled deliveries drive people away?
3. **Revenue:** does the business depend on a small group of customers?

## Findings

**1. Nothing here explains churn.** About half of customers (49.7%) are inactive, and every group sits close to that.
I ran 18 statistical tests, and none found a real link (the lowest p-value was 0.105). Two prediction models scored
0.51 on a scale where 0.5 is a coin flip.

**2. Service quality shows no effect.** Customers with cancelled, late and on-time orders are inactive at almost the same
rate (49% to 50%). Their ratings don't differ either.

**3. Revenue is evenly spread.** Each quarter of customers, from the least to the most frequent, brings in 23% to 26%.

**4. The data doesn't behave like a real business.** It is simulated, and many rows contradict themselves:

<img src="images/impossible_records.png" alt="Share of rows failing each check: 50% ordered before signing up" width="85%" />

### What I'd tell the business

Don't launch a loyalty or delivery campaign based on this data. First get real records with a full order history
for each customer and a clear definition of "inactive", then repeat the analysis.

## Method

| Step | What I did |
|---|---|
| **Check** | Missing values, date order and labels that don't fit |
| **Prepare** | Revenue, days since last order, and four equal tiers for order frequency and loyalty points |
| **Test** | Chi-squared tests for groups and Mann-Whitney tests for numbers |
| **Model** | Logistic regression and a random forest, scored with 5-fold cross-validation |

With about 1,500 customers in each tier, a real gap of around 5 percentage points would probably have shown up.
On the chart, 5-star ratings sit slightly above average. With 16 groups, one near miss like that is expected by chance,
and the overall test for ratings finds nothing.

## What I learned

My original report compared averages and read meaning into small gaps, such as 44% against 55% in one heatmap.
Going back with proper tests showed that gaps of that size are what chance produces when you split customers into 16 groups.

- **Check that the data makes sense before analysing it.** Four quick checks explained everything that followed.
- **Test a difference before explaining it.**
- **"We can't tell from this data" is a useful answer**, because it stops money going to the wrong fix.

## Run it

1. Download the [Foodpanda dataset from Kaggle](https://www.kaggle.com/datasets/ayeshaimran1619/foodpanda-data-analysis)
   and save it here as `Foodpanda_raw.csv`. It isn't included in this repo.
2. Then run:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe analysis.py
```

It prints every number above and saves both charts in `images/`.

The notebook from the course project is in [`original/`](original/exploratory_analysis.ipynb), with its first charts and outputs.

---

Built by [Zuhair Khatib](https://www.linkedin.com/in/zuhair-khatib) in February and March 2026.
Statistical tests and data checks added in December 2026 with Claude Code as a coding assistant.
This is a course project and isn't connected to Foodpanda.

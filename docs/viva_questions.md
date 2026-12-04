# Viva Questions and Short Answers

**Project:** Retail Sales EDA and Insights Dashboard (EDA)  
**Author:** [arshxaryan](https://github.com/arshxaryan)

## 1. What is EDA and why did you do it?
**Answer:** EDA (Exploratory Data Analysis) is the process of examining data using summaries and visualizations to understand patterns, errors, and relationships. I did it to clean the retail data, find what drives sales and profit, and support business recommendations with evidence.

## 2. Why is cleaning data important before analysis?
**Answer:** Dirty data gives wrong results. Missing values, duplicates, wrong data types, and outliers can distort averages, charts, and decisions. Cleaning makes the analysis trustworthy and reproducible.

## 3. How did you handle missing values?
**Answer:** I dropped rows missing critical fields like Sales, Quantity, Profit, or Order Date because they cannot support key calculations. I filled missing Discount with 0 and missing categorical labels with "Unknown" so useful rows were not lost unnecessarily.

## 4. Why did you use the IQR method for outliers?
**Answer:** The IQR method is a simple, robust rule: values below `Q1 - 1.5*IQR` or above `Q3 + 1.5*IQR` are flagged as unusual. I capped Sales, Quantity, and Profit outliers instead of deleting them to reduce distortion while keeping business records.

## 5. Why didn't you cap Discount as an outlier?
**Answer:** A high discount is usually a business decision, not a data-entry error. Since the project studies discount impact, capping it would hide the very behavior we need to analyze.

## 6. What features did you engineer and why?
**Answer:** I created Year, Month, Quarter, and Day of Week for trend/seasonality analysis; Profit Margin to measure profitability relative to sales; and Delivery Days only when Ship Date exists. These features turn raw dates and amounts into business-ready metrics.

## 7. What is the difference between Sales and Profit?
**Answer:** Sales is the revenue from an order. Profit is what remains after costs. A product can have high sales but low or negative profit if discounts or costs are too high, which is why both metrics must be analyzed together.

## 8. What did the correlation heatmap tell you?
**Answer:** It shows how numeric variables move together. In retail data, Discount often has a negative relationship with Profit or Profit Margin, meaning higher discounts can be associated with lower profitability. Correlation does not prove causation.

## 9. Why did you build a Streamlit dashboard?
**Answer:** A notebook is good for analysis, but a dashboard is better for stakeholders. Streamlit lets users filter by date, region, category, and segment, see KPIs and interactive charts, and download filtered data without touching code.

## 10. What are the limitations and future improvements?
**Answer:** This is observational EDA on a static CSV, so it cannot prove cause-and-effect. Delivery time is unavailable without Ship Date. Future improvements include sales forecasting, discount simulation, RFM customer segmentation, automated data validation, and connecting to a live database.

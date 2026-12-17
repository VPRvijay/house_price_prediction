# House Price Prediction Using Multiple Linear Regression

**Assigned by:** Niranjani  
**Data note:** No instructor-provided CSV was present when this project was prepared. `house_data.csv` is a synthetic practice dataset (240 rows), created to make the example runnable. Replace it with the assigned data before presenting results.

## Goal and method
Predict sale price in lakhs from floor area (sq ft), bedrooms, bathrooms, house age (years), and distance from city center (km). The script inspects and cleans the data, reports descriptive statistics and IQR outlier counts, saves a four-panel dashboard, then makes a reproducible 80/20 holdout split (random state 42) and fits scikit-learn `LinearRegression`.

## Five observations to discuss
1. The dataset has 240 sample records and six numeric columns: five inputs and one target.
2. The target is `price_lakhs`; area and room counts are expected to have positive associations with price.
3. House age and distance are expected to have negative associations, reflecting depreciation and location convenience.
4. The histogram reveals the spread and skew of prices; the area and distance scatter plots show whether those trends appear approximately linear.
5. The correlation heatmap helps compare linear associations and identify overlap between inputs. Correlation is not causation, and correlated inputs can make individual coefficients unstable.

## Cleaning, model and interpretation
Exact duplicate rows are removed, numeric fields are coerced, incomplete records are dropped, and physically invalid nonpositive area/price or negative counts/age/distance are excluded. IQR fences flag unusual observations for review; flagged values are reported rather than automatically deleted. The model's coefficients estimate the expected price change per one-unit feature increase with other inputs fixed. A positive coefficient raises the estimate; a negative coefficient lowers it.

## Evaluation and use
See `evaluation_results.txt` for MAE, MSE, RMSE, R², and fitted coefficients, generated after running the script. MAE/RMSE are in lakhs; MSE is in squared lakhs. R² is the share of test-set price variation explained by the model. Run `python -m pip install -r requirements.txt`, then `python house_price_prediction.py` from this folder. Enter features when prompted; result is displayed in lakhs. Treat predictions as estimates: a small synthetic dataset cannot represent actual market prices.


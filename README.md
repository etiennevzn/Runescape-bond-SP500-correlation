# RuneScape 3 Bonds vs S&P 500 Correlation Analysis

## Project Overview

This project was created to test an internet theory claiming that price returns of **Bonds** (an in-game item from the MMORPG RuneScape 3) could predict movements in the **S&P 500** stock market index.

The hypothesis suggests that player behavior in virtual economies might correlate with or even predict real-world financial markets, potentially due to overlapping player demographics who participate in both markets.

## What is a RuneScape Bond?

A Bond in RuneScape 3 (RS3) is a tradeable in-game item that can be purchased with real money, traded for in-game gold (GP) or redeemed for membership or premium features

Bonds represent a key intersection between real-world economics and virtual economies, making them an interesting subject for correlation studies.

## Data Sources

- **RuneScape Bond Prices**: Retrieved from [Weird Gloop Exchange API](https://api.weirdgloop.org/exchange/)
- **S&P 500 Data**: Downloaded via Yahoo Finance API (yfinance)
- **Time Period**: 2014-2026 (aligned overlapping dates)

## Methodology

### Data acquisition and processing : 

Daily prices extracted via the data sources and saved in local files to avoid calling the APIs each time the program is ran. Inner join then performed on the data to ensure alignment. Log returns and MA-90 calculated.

### Data analysis :

1. **Descriptive Statistics** - Mean, volatility, skewness, and kurtosis of returns
2. **Stationarity Tests** - Augmented Dickey-Fuller (ADF) test
3. **Correlation Analysis** - Pearson and Spearman correlations with significance testing
4. **Lagged Correlations** - Testing if S&P 500 influences Bonds with time delays
5. **Linear Regression** - OLS model to measure explanatory power (R²)
6. **Granger Causality Test** - Testing bidirectional predictive relationships
7. **Rolling Correlation Analysis** - Time-varying correlation over 30, 90, 180, and 365-day windows
8. **Visual Analysis** - Distribution plots, scatter plots, time series, and autocorrelation

## Results & Conclusion

### **The theory is FALSE - RuneScape Bonds CANNOT predict the S&P 500**

After rigorous statistical analysis, the findings conclusively show:

**No meaningful predictive relationship exists**

**Key Evidence:**
- **Weak Correlation**: The observed correlation is either negligible or weak (typically |r| < 0.3)
- **Poor Explanatory Power**: R² values are very low, meaning Bond returns explain less than 10% of S&P 500 variance
- **No Granger Causality**: Statistical tests show Bonds do not "Granger-cause" S&P 500 movements
- **Not Statistically Robust**: Any observed correlation is likely spurious or driven by common external factors (e.g., general economic sentiment, internet trends)

### Why the theory seemed plausible:
- Both markets involve discretionary spending
- Player demographics may overlap with retail investors
- Virtual economies can reflect real-world economic stress

### Why it doesn't hold up:
- Market scales are vastly different (RS3 is tiny compared to global markets)
- No causal mechanism for virtual game items to influence trillion-dollar indices
- Timing and liquidity differences make any relationship coincidental

## Technologies Used

- **Python 3.x**
- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **matplotlib** - Visualization
- **scipy** - Statistical tests
- **statsmodels** - Econometric analysis (regression, Granger causality, ADF tests)
- **yfinance** - S&P 500 data retrieval

## Installation

```bash
# Create conda environment
conda env create -f environment.yml
conda activate runescapecorrelation

# Or install dependencies manually
conda install pandas numpy matplotlib scipy statsmodels seaborn requests
conda install -c conda-forge yfinance
```

## Usage


```bash
python model.py
```

This will:
1. Download the Bond and S&P 500 data into local files and load them into Dataframes
2. Compute log returns
3. Run all statistical analyses
4. Print detailed results to console
5. Display visualization figures

NB : after the first run, you can comment lines 72-76 to avoid calling the APIs when you run the programm again. 

## Disclaimer

**This is a data science experiment for educational purposes only. Do NOT use any findings for trading decisions.** The lack of correlation makes this especially irrelevant for investment strategies, but even if a correlation existed, it would not constitute financial advice.



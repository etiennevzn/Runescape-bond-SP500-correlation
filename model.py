import numpy as np 
import pandas as pd
import matplotlib as mpl 
import matplotlib.pyplot as plt
import requests
import json
import yfinance as yf
import datetime
from scipy.stats import pearsonr, spearmanr
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.graphics.tsaplots import plot_acf
import statsmodels.api as sm

### DATA ACQUISITION AND PROCESSING

def getRsPrice(item_name):
    url = 'https://api.weirdgloop.org/exchange/history/rs/all?name='+item_name 
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json() 
        file_name = item_name+'_daily_price_data.json'
        with open(file_name, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Data for {item_name} successfully retrieved into {file_name}")
    else :
        print("Error while retrieving the data. Response status code : ", response.status_code)

def loadJsonRsPrice(file_name):
    with open(file_name, 'r') as f:
        data = json.load(f)

    item_key = list(data.keys())[0]
    df = pd.DataFrame(data[item_key])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df['timestamp'] = df['timestamp'].dt.floor('D')
    df.set_index('timestamp', inplace=True)
    if(int(df.iloc[0]['id']) == 29492):
        df = df.drop(columns=['volume', 'id'])
    return df

def getStockPrice(start, end, interval, ticker = '^GSPC'):
    data = yf.download(ticker, start, end, interval, auto_adjust=False)
    if isinstance(data.columns, pd.MultiIndex): data.columns = data.columns.droplevel(1)
    file_name = f'{ticker}_stock_data.csv'
    data.to_csv(file_name)
    print(f"Data for {ticker} successfully saved to {file_name}")

def loadCsvStockPrice(file_name):
    df = pd.read_csv(file_name, parse_dates=["Date"], index_col = "Date")
    return df

def normalize(series):
    return (series - series.min()) / (series.max() - series.min())

def joinData(df1, df2):
    #Perform an inner join on the dates to ensure data alignment
    full_data = pd.merge(
        df1[['price']], 
        df2[['Adj Close']], 
        left_index=True, 
        right_index=True, 
        how='inner'
    )
    full_data.columns = ['Bond_Price', 'SP500_Price']
    full_data['Bond_Price_Normalized'] = normalize(full_data['Bond_Price'])
    full_data['SP500_Price_Normalized'] = normalize(full_data['SP500_Price'])
    full_data['Bond_Price_Normalized_MA90'] = full_data['Bond_Price_Normalized'].rolling(window=90).mean()
    full_data['SP500_Price_Normalized_MA90'] = full_data['SP500_Price_Normalized'].rolling(window=90).mean()
    return full_data

#Generate the files containing the prices, this can be commented after first run
getRsPrice("bond")
start = "2014-01-01"     
end = datetime.date.today().isoformat()
interval = "1d"   
getStockPrice(start,end,interval)


#Load the prices into df
rs_bond_prices = loadJsonRsPrice('bond_daily_price_data.json')
sp500_prices = loadCsvStockPrice('^GSPC_stock_data.csv')

#Display both price series
fig, axes = plt.subplots(2, 1, figsize=(10, 8))

axes[0].plot(rs_bond_prices.index, rs_bond_prices['price'])
axes[0].set_title('Runescape Bond Price')
axes[0].set_ylabel('Price')

axes[1].plot(sp500_prices.index, sp500_prices['Adj Close'])
axes[1].set_title('S&P 500')
axes[1].set_ylabel('Price')

plt.tight_layout()
plt.show()


#Combine them into one df
combined_df = joinData(rs_bond_prices, sp500_prices).dropna()

#Display the 90-day moving averages
plt.plot(combined_df.index, combined_df['Bond_Price_Normalized_MA90'], label='Bond 90-day MA', linewidth=2, color='darkblue')
plt.plot(combined_df.index, combined_df['SP500_Price_Normalized_MA90'], label='S&P 500 90-day MA', linewidth=2, color='darkred')
plt.xlabel('Date')
plt.ylabel('Normalized Price (0-1)')
plt.title('Bond vs S&P 500 - Normalized with 90-day Moving Average')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


#Compute log returns
combined_df['Bond_Returns'] = np.log(combined_df['Bond_Price']/combined_df['Bond_Price'].shift())
combined_df['SP500_Returns'] = np.log(combined_df['SP500_Price']/combined_df['SP500_Price'].shift())
combined_df = combined_df.dropna()

### DATA ANALYSIS ###

print("="*80)
print("CORRELATION ANALYSIS - RS3 BOND vs S&P 500")
print("="*80)
print(f"\nAnalysis Period: {combined_df.index[0].date()} to {combined_df.index[-1].date()}")
print(f"Number of Observations: {len(combined_df)}")

# 1. DESCRIPTIVE STATISTICS
print("\n" + "="*80)
print("1. DESCRIPTIVE STATISTICS OF RETURNS")
print("="*80)
print("\nBond Returns:")
print(f"  Mean:     {combined_df['Bond_Returns'].mean():.6f}")
print(f"  Std Dev:  {combined_df['Bond_Returns'].std():.6f}")
print(f"  Min:      {combined_df['Bond_Returns'].min():.6f}")
print(f"  Max:      {combined_df['Bond_Returns'].max():.6f}")
print(f"  Skewness: {combined_df['Bond_Returns'].skew():.4f}")
print(f"  Kurtosis: {combined_df['Bond_Returns'].kurtosis():.4f}")

print("\nS&P 500 Returns:")
print(f"  Mean:     {combined_df['SP500_Returns'].mean():.6f}")
print(f"  Std Dev:  {combined_df['SP500_Returns'].std():.6f}")
print(f"  Min:      {combined_df['SP500_Returns'].min():.6f}")
print(f"  Max:      {combined_df['SP500_Returns'].max():.6f}")
print(f"  Skewness: {combined_df['SP500_Returns'].skew():.4f}")
print(f"  Kurtosis: {combined_df['SP500_Returns'].kurtosis():.4f}")

# 2. STATIONARITY TESTS (ADF)
print("\n" + "="*80)
print("2. STATIONARITY TESTS (Augmented Dickey-Fuller)")
print("="*80)

adf_bond = adfuller(combined_df['Bond_Returns'].dropna())
print("\nBond Returns:")
print(f"  ADF Statistic: {adf_bond[0]:.6f}")
print(f"  p-value: {adf_bond[1]:.6f}")
print(f"  Stationary: {'YES (p < 0.05)' if adf_bond[1] < 0.05 else 'NO (p >= 0.05)'}")

adf_sp500 = adfuller(combined_df['SP500_Returns'].dropna())
print("\nS&P 500 Returns:")
print(f"  ADF Statistic: {adf_sp500[0]:.6f}")
print(f"  p-value: {adf_sp500[1]:.6f}")
print(f"  Stationary: {'YES (p < 0.05)' if adf_sp500[1] < 0.05 else 'NO (p >= 0.05)'}")

# 3. BASIC CORRELATIONS
print("\n" + "="*80)
print("3. BASIC CORRELATIONS")
print("="*80)

pearson_corr, pearson_pval = pearsonr(combined_df['Bond_Returns'], combined_df['SP500_Returns'])
print(f"\nPearson Correlation: {pearson_corr:.6f}")
print(f"  p-value: {pearson_pval:.6f}")
print(f"  Significant: {'YES (p < 0.05)' if pearson_pval < 0.05 else 'NO (p >= 0.05)'}")

spearman_corr, spearman_pval = spearmanr(combined_df['Bond_Returns'], combined_df['SP500_Returns'])
print(f"\nSpearman Correlation: {spearman_corr:.6f}")
print(f"  p-value: {spearman_pval:.6f}")
print(f"  Significant: {'YES (p < 0.05)' if spearman_pval < 0.05 else 'NO (p >= 0.05)'}")

# 4. LAGGED CORRELATIONS
print("\n" + "="*80)
print("4. LAGGED CORRELATIONS")
print("="*80)
print("\n(Effect of S&P 500 on Bonds with different lags)")

for lag in [1, 5, 10, 20, 30]:
    bond_lagged = combined_df['Bond_Returns'].iloc[lag:]
    sp500_current = combined_df['SP500_Returns'].iloc[:-lag] if lag > 0 else combined_df['SP500_Returns']
    if len(bond_lagged) > 0 and len(sp500_current) > 0:
        corr, pval = pearsonr(sp500_current, bond_lagged)
        print(f"  Lag {lag:2d} days: Corr = {corr:7.4f}, p-value = {pval:.4f}")

# 5. LINEAR REGRESSION
print("\n" + "="*80)
print("5. LINEAR REGRESSION")
print("="*80)
print("\nModel: Bond_Returns = β₀ + β₁ × SP500_Returns + ε")

X = sm.add_constant(combined_df['SP500_Returns'])
y = combined_df['Bond_Returns']
model = sm.OLS(y, X).fit()

print(f"\nCoefficients:")
print(f"  Intercept (β₀): {model.params['const']:.8f} (p-value: {model.pvalues['const']:.4f})")
print(f"  Beta (β₁):      {model.params['SP500_Returns']:.8f} (p-value: {model.pvalues['SP500_Returns']:.4f})")
print(f"\nR²:               {model.rsquared:.6f}")
print(f"Adjusted R²:      {model.rsquared_adj:.6f}")
print(f"F-statistic:      {model.fvalue:.4f} (p-value: {model.f_pvalue:.4e})")
print(f"Durbin-Watson:    {sm.stats.stattools.durbin_watson(model.resid):.4f}")

# 6. GRANGER CAUSALITY TEST
print("\n" + "="*80)
print("6. GRANGER CAUSALITY TEST")
print("="*80)

maxlag = 10
granger_data = combined_df[['Bond_Returns', 'SP500_Returns']].dropna()

print("\nHypothesis: Does S&P 500 Granger-cause RS3 Bonds?")
try:
    granger_sp500_to_bond = grangercausalitytests(granger_data[['Bond_Returns', 'SP500_Returns']], maxlag=maxlag, verbose=False)
    print("\nP-values by lag (F-test):")
    for lag in range(1, maxlag + 1):
        pval = granger_sp500_to_bond[lag][0]['ssr_ftest'][1]
        print(f"  Lag {lag:2d}: p-value = {pval:.4f} {'***' if pval < 0.01 else '**' if pval < 0.05 else '*' if pval < 0.1 else ''}")
except:
    print("  Unable to compute (insufficient data)")

print("\nHypothesis: Do RS3 Bonds Granger-cause S&P 500?")
try:
    granger_bond_to_sp500 = grangercausalitytests(granger_data[['SP500_Returns', 'Bond_Returns']], maxlag=maxlag, verbose=False)
    print("\nP-values by lag (F-test):")
    significant_lags = []
    for lag in range(1, maxlag + 1):
        pval = granger_bond_to_sp500[lag][0]['ssr_ftest'][1]
        significance = '***' if pval < 0.01 else '**' if pval < 0.05 else '*' if pval < 0.1 else ''
        print(f"  Lag {lag:2d}: p-value = {pval:.4f} {significance}")
        if pval < 0.05:
            significant_lags.append(lag)
except:
    print("  Unable to compute (insufficient data)")
    significant_lags = []

# 7. ROLLING CORRELATION ANALYSIS
print("\n" + "="*80)
print("7. ROLLING CORRELATION ANALYSIS")
print("="*80)

window_sizes = [30, 90, 180, 365]
rolling_corrs = {}

for window in window_sizes:
    rolling_corr = combined_df['Bond_Returns'].rolling(window).corr(combined_df['SP500_Returns'])
    rolling_corrs[window] = rolling_corr
    mean_corr = rolling_corr.mean()
    std_corr = rolling_corr.std()
    print(f"\nWindow of {window} days:")
    print(f"  Mean Correlation: {mean_corr:.4f}")
    print(f"  Std Dev:          {std_corr:.4f}")
    print(f"  Min:              {rolling_corr.min():.4f}")
    print(f"  Max:              {rolling_corr.max():.4f}")

# 8. VISUALIZATIONS
print("\n" + "="*80)
print("8. GENERATING VISUALIZATIONS")
print("="*80)

# Figure 1: Return distributions
fig1, axes = plt.subplots(2, 2, figsize=(14, 10))
fig1.suptitle('Return Distributions', fontsize=16, fontweight='bold')

axes[0, 0].hist(combined_df['Bond_Returns'], bins=50, edgecolor='black', alpha=0.7)
axes[0, 0].set_title('Distribution - Bond Returns')
axes[0, 0].set_xlabel('Return')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].axvline(0, color='red', linestyle='--', linewidth=2)

axes[0, 1].hist(combined_df['SP500_Returns'], bins=50, edgecolor='black', alpha=0.7, color='orange')
axes[0, 1].set_title('Distribution - S&P 500 Returns')
axes[0, 1].set_xlabel('Return')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].axvline(0, color='red', linestyle='--', linewidth=2)

sm.qqplot(combined_df['Bond_Returns'], line='45', ax=axes[1, 0])
axes[1, 0].set_title('Q-Q Plot - Bond Returns')

sm.qqplot(combined_df['SP500_Returns'], line='45', ax=axes[1, 1])
axes[1, 1].set_title('Q-Q Plot - S&P 500 Returns')

plt.tight_layout()
print("  ✓ Figure 1: Distributions created")

# Figure 2: Scatter plot with regression
fig2, ax = plt.subplots(figsize=(10, 8))
ax.scatter(combined_df['SP500_Returns'], combined_df['Bond_Returns'], alpha=0.5, s=10)
ax.plot(combined_df['SP500_Returns'], model.predict(X), color='red', linewidth=2, label=f'Regression (R²={model.rsquared:.4f})')
ax.set_xlabel('S&P 500 Returns', fontsize=12)
ax.set_ylabel('Bond Returns', fontsize=12)
ax.set_title(f'Bond vs S&P 500 Correlation\nPearson r = {pearson_corr:.4f} (p = {pearson_pval:.4e})', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=10)
ax.axhline(0, color='black', linewidth=0.5)
ax.axvline(0, color='black', linewidth=0.5)
plt.tight_layout()
print("  ✓ Figure 2: Scatter plot with regression created")

# Figure 3: Rolling correlations
fig3, ax = plt.subplots(figsize=(14, 8))
for window in window_sizes:
    ax.plot(rolling_corrs[window].index, rolling_corrs[window], label=f'{window} days', linewidth=2, alpha=0.8)
ax.axhline(0, color='black', linestyle='--', linewidth=1)
ax.axhline(pearson_corr, color='red', linestyle='--', linewidth=2, label=f'Global corr. ({pearson_corr:.4f})')
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Correlation', fontsize=12)
ax.set_title('Rolling Correlation - Bond vs S&P 500', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
print("  ✓ Figure 3: Rolling correlations created")

# Figure 4: Time series of returns
fig4, axes = plt.subplots(2, 1, figsize=(14, 10))
fig4.suptitle('Time Series of Returns', fontsize=16, fontweight='bold')

axes[0].plot(combined_df.index, combined_df['Bond_Returns'], linewidth=0.8, color='darkblue')
axes[0].axhline(0, color='red', linestyle='--', linewidth=1)
axes[0].set_title('Bond Returns')
axes[0].set_ylabel('Return')
axes[0].grid(True, alpha=0.3)

axes[1].plot(combined_df.index, combined_df['SP500_Returns'], linewidth=0.8, color='darkorange')
axes[1].axhline(0, color='red', linestyle='--', linewidth=1)
axes[1].set_title('S&P 500 Returns')
axes[1].set_xlabel('Date')
axes[1].set_ylabel('Return')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
print("  ✓ Figure 4: Time series created")

# Figure 5: Autocorrelation
fig5, axes = plt.subplots(2, 1, figsize=(12, 8))
fig5.suptitle('Return Autocorrelation', fontsize=16, fontweight='bold')

plot_acf(combined_df['Bond_Returns'].dropna(), lags=40, ax=axes[0])
axes[0].set_title('Bond Returns - Autocorrelation')

plot_acf(combined_df['SP500_Returns'].dropna(), lags=40, ax=axes[1])
axes[1].set_title('S&P 500 Returns - Autocorrelation')

plt.tight_layout()
print("  ✓ Figure 5: Autocorrelation created")

# FINAL CONCLUSION
print("\n" + "="*80)
print("9. CONCLUSION: CAN RS3 BONDS PREDICT THE S&P 500?")
print("="*80)

print("\nBased on the comprehensive statistical analysis:")
print("\n1. CORRELATION STRENGTH:")
print(f"   - Pearson correlation: {pearson_corr:.4f} (p-value: {pearson_pval:.4f})")
if abs(pearson_corr) < 0.1:
    corr_strength = "NEGLIGIBLE"
elif abs(pearson_corr) < 0.3:
    corr_strength = "WEAK"
elif abs(pearson_corr) < 0.5:
    corr_strength = "MODERATE"
elif abs(pearson_corr) < 0.7:
    corr_strength = "STRONG"
else:
    corr_strength = "VERY STRONG"
print(f"   - Strength: {corr_strength}")

print("\n2. LINEAR REGRESSION:")
print(f"   - R² = {model.rsquared:.4f} (only {model.rsquared*100:.2f}% of S&P 500 variance explained)")
print(f"   - Beta coefficient: {model.params['SP500_Returns']:.4f}")

print("\n3. GRANGER CAUSALITY:")
try:
    sig_count = sum(1 for lag in range(1, maxlag + 1) if granger_bond_to_sp500[lag][0]['ssr_ftest'][1] < 0.05)
    if sig_count > 0:
        print(f"   - {sig_count}/{maxlag} lags show Bond→S&P 500 causality (p < 0.05)")
        print(f"   → WEAK evidence of predictive power")
    else:
        print(f"   - 0/{maxlag} lags show Bond→S&P 500 causality (p < 0.05)")
        print(f"   → NO evidence of predictive power")
except:
    print("   - Unable to determine causality")

print("\n" + "─"*80)
print("FINAL VERDICT:")
print("─"*80)

can_predict = False
if pearson_pval < 0.05 and abs(pearson_corr) > 0.3 and model.rsquared > 0.10:
    try:
        if sum(1 for lag in range(1, maxlag + 1) if granger_bond_to_sp500[lag][0]['ssr_ftest'][1] < 0.05) >= 2:
            can_predict = True
    except:
        pass

if can_predict:
    print("✓ RS3 Bond returns MAY have SOME predictive value for S&P 500 returns.")
    print("  However, the relationship is WEAK and should NOT be relied upon for")
    print("  trading decisions. The low R² indicates most S&P 500 variance is")
    print("  unexplained by Bond prices.")
else:
    print("✗ RS3 Bond returns DO NOT have meaningful predictive value for S&P 500.")
    print("  ")
    print("  Reasons:")
    if pearson_pval >= 0.05:
        print("  • Correlation is NOT statistically significant")
    if abs(pearson_corr) <= 0.3:
        print("  • Correlation is too weak (|r| ≤ 0.3)")
    if model.rsquared <= 0.10:
        print(f"  • R² is very low ({model.rsquared:.4f}), indicating poor explanatory power")
    try:
        if sum(1 for lag in range(1, maxlag + 1) if granger_bond_to_sp500[lag][0]['ssr_ftest'][1] < 0.05) < 2:
            print("  • Granger causality test shows no significant predictive relationship")
    except:
        pass
    print("\n  Conclusion: Any observed correlation is likely SPURIOUS or driven by")
    print("  common external factors rather than a true causal relationship.")

print("\n" + "="*80)
print("ANALYSIS COMPLETE - Displaying charts...")
print("="*80)

plt.show()


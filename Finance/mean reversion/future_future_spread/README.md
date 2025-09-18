# 📑 Mean Reversion Strategy

![alt text](<data/images/daily_raw_data to z-score process method-coint.png>)

## 1. Introduction:
**Mean Reversion:**
A Mean Reversion Strategy is based on the principle that spreads(can be any kind of linear relationship b/w securities) between related securities tend to revert to their long-term mean over time. 
When the price deviates significantly from its historical(or rolling) average, the strategy takes positions anticipating a return toward the mean.

### 📈 Trading Plan: Testing Mean Reversion in F&O Spreads

 **🌟 Background**  
In the Futures & Options (F&O) market (NSE,BSE), every stock comes with three futures contracts:  
- **Current Month**  
- **Next Month**  
- **Far Month**  

These contracts are naturally linked, but the question is: **can their relationships be traded profitably?**

---

**🔍 Core Idea** 
- The spread between the **next month** and the **current month** futures:  

\[
\text{Spread}_t = \text{Next Future Price}_t - \text{Current Future Price}_t
\]

- The spread may exhibit **mean-reverting behavior**.  
- If this is true, then large deviations from the mean should eventually revert, creating potential trading opportunities.  

---

#### 🎯 Final Goal
- To uncover whether F&O spreads hold a **consistent trading edge** not just on paper, but in a way that translates into **real, actionable trades**.  
- This is about blending **statistical rigor** with **market practicality**.  

---
## 2. Requirements
### 2.1 libraries
- pandas
- numpy
- matplotlib/seaborn
- statsmodels
- concurrent.futures(ThreadPoolExecutor, as_completed)
### 2.2 Concepts
- Seasonality, Trend, Residual
- Stationarity
- Augmented Dickey-Fuller (ADF) test
- Engle Grenger test
- Cointegration
- Auto-Regressive and Auto-Corelation
- AR(1) and AR(2)
- Half-life

## 3. Data Preparation

### 3.1 Data Source

- Data retrieved from PostgreSQL database (mention schema, table, or query if needed).

- Frequency: 1Min

- Instruments: Current and next Future of all FNO Stocks

- Time period covered: 2024-05-02 to 2025-05-06.
**Image for data extraction code block**

### 3.2 Data Extraction & Loading

- Connected using SQLAlchemy / pandas.read_sql.

### 3.3 Data Cleaning
- Datetime Handling
- Handled incorrect values (e.g., 0 prices, negative volumes).

- Adjusted for corporate actions (splits, dividends, rollovers if futures).
- **Make sure the index is datetime and should be in datetime format,** very eiificient for merging, ploting etc.

### 3.4 Outlier Handling

- Detected extreme price spikes using IQR method.
- Replaced or removed outliers after cross-checking with exchange data.
- Reindexing & Alignment and handle missing timestamps

- Reindexed to a continuous trading calendar (removed holidays/weekends).

- Forward-filled  missing values.

- Aligned both series to ensure same timestamps for **cointegration testing**.

### 3.5 Final Dataset

Two synchronized time series ready for analysis.

![alt text](data/images/data_head_tail.png)


![alt text](<data/images/time series plot.png>)

## 4. Stationarity Check

Method: Augmented Dickey-Fuller (ADF), KPSS test.

**Augmented Dickey-Fuller (ADF)**:

Null Hypothesis (H0): Data has a unit root (non-stationary).

- if p-value < 0.05 then Reject Null(H0) Hypothesis => series is stationary.
- if p-value >= 0.05 then Fail to Reject Null Hypothesis => Series is non-stationary.
Result Summary:

test statistic:
![alt text](<data/images/3.1 adf test result.png>)

## 5. Cointegration Check

Cointegration is a statistical property of a set of time series where two or more time series are said to be cointegrated if they are individually non-stationary (follow random walk over time, e.g., like stock prices), but **some linear combination of them is stationary** (mean-reverting).

Method: **Engle-Granger Test**

Steps:

- Run regression (assetA = α + β * assetsB).

- Test residuals for stationarity.
- Test Statistics:

![angle grenger test](<data/images/4.1 engle granger test result.png>)
- Look at the last row in the above image that conclusion made if p-value for both residual and p-value from (coint_t, coint_p, coint_crit = coint(x, y)) tests y ~ x is less then 0.05 then The Bothe the time series (here current and next month future contract) is cointregated.
- Means We can further make analysis for Mean Reversion, Other wise Stop Here (Means Both sries can't use for mean reversion strategy).

## 6. Half-Life Calculation

- Model: Fit AR(1) or AR(p) on spread.

- Selection Rule: Choose AR(1), AR(2), … based on lowest AIC/BIC.

- Formula: Half-life = -ln(2)/ln(1+φ) (φ = AR coefficient).

- Result: Half-life = 4 days.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.stats.diagnostic import acorr_ljungbox

def analyze_ar_and_compute_halflife(spread, max_ar=6, ic="aic", LjungBox_lags=10, plot=True, verbose=True):
    """
    Analyze AR structure of a spread (residuals) series and estimate half-life.
    
    Parameters
    ----------
    spread : pd.Series
        The spread / residual series (indexed by time).
    max_ar : int
        Maximum AR order to try (1..max_ar).
    ic : {"aic","bic"}
        Information criterion used for model selection.
    LjungBox_lags : int or list
        Lags to use in Ljung-Box test on residuals (if int, uses range 1..LjungBox_lags).
    plot : bool
        If True, plot ACF/PACF and impulse response (if needed).
    verbose : bool
        Print diagnostics.
    
    Returns
    -------
    results : dict
        {
          "best_order": int,
          "ic_table": DataFrame with columns ["order","aic","bic"],
          "model": fitted AutoRegResults,
          "ljungbox": DataFrame of Ljung-Box p-values,
          "half_life": float or np.nan,
          "method": "AR(1_formula)" or "impulse_response",
          "impulse_response": np.array (if computed)
        }
    """
    # --- prepare series
    s = spread.dropna().astype(float)
    n = len(s)
    if n < 10:
        raise ValueError("Not enough observations (need >10).")
    
    # --- plot ACF / PACF
    if plot:
        fig, ax = plt.subplots(2,1, figsize=(10,6))
        plot_acf(s, lags=min(40, n-1), ax=ax[0], zero=False)
        ax[0].set_title("ACF of spread")
        plot_pacf(s, lags=min(40, n-1), ax=ax[1], method="ywm")
        ax[1].set_title("PACF of spread (Yule-Walker / YWM method)")
        plt.tight_layout()
        plt.show()
    
    # --- fit AutoReg for orders 1..max_ar and collect criteria
    ic_rows = []
    fitted_models = {}
    for p in range(1, max_ar+1):
        try:
            # use 'old_names' default? recent statsmodels: use AutoReg(..., old_names=False) if warnings
            model = AutoReg(s, lags=p, old_names=False).fit()
            aic = model.aic
            bic = model.bic
            ic_rows.append({"order": p, "aic": aic, "bic": bic})
            fitted_models[p] = model
            if verbose:
                print(f"Fitted AR({p}): aic={aic:.3f}, bic={bic:.3f}")
        except Exception as e:
            if verbose:
                print(f"AR({p}) failed: {e}")
    
    ic_df = pd.DataFrame(ic_rows).sort_values("order").reset_index(drop=True)
    
    # --- choose best order by IC
    if ic.lower() == "aic":
        best_order = int(ic_df.loc[ic_df["aic"].idxmin(), "order"])
    else:
        best_order = int(ic_df.loc[ic_df["bic"].idxmin(), "order"])
    best_model = fitted_models[best_order]
    if verbose:
        print(f"\nSelected AR({best_order}) by {ic.upper()}")
    
    # --- Ljung-Box test on residuals
    if isinstance(LjungBox_lags, int):
        lags = list(range(1, LjungBox_lags+1))
    else:
        lags = sorted(list(LjungBox_lags))
    lb = acorr_ljungbox(best_model.resid, lags=lags, return_df=True)
    if verbose:
        print("\nLjung-Box test on residuals (small p-values -> residuals not white):")
        print(lb)
    
    # return best_order
    half_life = np.nan
    method = None
    impulse_response = None
    
    # --- If AR(1), standard formula
    if best_order == 1:
        # model.params: const, L1.y  (or similar names)
        # AutoReg stores params: 'const' then lag coeffs in order
        params = best_model.params
        # lag coefficient is second param
        phi = params[1]
        # check phi in (0,1) for meaningful half-life
        if phi <= 0 or phi >= 1:
            if verbose:
                print(f"AR(1) phi={phi:.6f} not in (0,1): half-life undefined.")
            half_life = np.nan
        else:
            half_life = -np.log(2.0) / np.log(phi)
            method = "AR(1_formula)"
            if verbose:
                print(f"AR(1) phi = {phi:.6f} -> half-life = {half_life:.3f} periods")
    else:
        # For AR(2) and higher
        # For AR(p), compute the impulse response (IRF) to a unit shock,
        # then find the period when absolute IRF <= 0.5 (half) of initial.
        # This is intuitive and robust for higher-order models.
        coeffs = best_model.params.values
        # drop intercept if present to get lag coefficients only
        # statsmodels AutoReg usually stores params as [const, L1.y, L2.y, ...] if trend='c'
        if best_model.model.trend in ["c", "ct", "t"]:
            lag_coeffs = coeffs[1:1+best_order]
        else:
            lag_coeffs = coeffs[:best_order]
        lag_coeffs = np.asarray(lag_coeffs).flatten()
        if verbose:
            print(f"AR({best_order}) coefficients: {lag_coeffs}")
        
        # simulate impulse response: set y0 = 1 (shock), y<0 = 0. Use recursion y_t = sum(phi_i * y_{t-i})
        ir_horizon = int(max(200, min(2000, 10 * n)))  # reasonably long horizon
        ir = np.zeros(ir_horizon)
        ir[0] = 1.0
        for t in range(1, ir_horizon):
            # sum over available lags
            val = 0.0
            for j in range(1, best_order+1):
                if t-j >= 0:
                    val += lag_coeffs[j-1] * ir[t-j]
            ir[t] = val
        impulse_response = ir
        # find first time when abs(ir[t]) <= 0.5 * abs(ir[0])
        half_threshold = 0.5 * abs(ir[0])
        # ignore t=0
        idx = np.where(np.abs(ir[1:]) <= half_threshold)[0]
        if idx.size == 0:
            half_life = np.nan
            method = "impulse_response (not decayed within horizon)"
            if verbose:
                print("Impulse response did not decay to half within simulation horizon.")
        else:
            half_life = float(idx[0] + 1)  # +1 because we used ir[1:]
            method = "impulse_response"
            if verbose:
                print(f"Impulse-response half-life ≈ {half_life:.1f} periods (first t with |IRF| ≤ 0.5)")
        # plot IRF if requested
        if plot:
            plt.figure(figsize=(8,3))
            plt.plot(ir[:200], label="Impulse response")
            plt.axhline(0.5, linestyle="--", label="0.5")
            plt.axhline(-0.5, linestyle="--")
            plt.title(f"Impulse response (first 200 periods) for AR({best_order})")
            plt.legend()
            plt.tight_layout()
            plt.show()
    
    return {
        "best_order": best_order,
        "ic_table": ic_df,
        "model": best_model,
        "ljungbox": lb,
        "half_life": half_life,
        "method": method,
        "impulse_response": impulse_response
    }

```

## 7. Rolling Window Selection

- Guideline: Lookback ≈ 3–4 × half-life.

- Chosen Window: 25 days

- Rolling Window Selection

  - Chosen Window: e.g., 60 trading days

- **Justification**:

- The rolling lookback period is set to approximately 3–4 × the half-life of mean reversion.

- A shorter window would make the z-score too reactive to noise, generating frequent false signals.

- A longer window would make the z-score too sluggish, causing delayed entries and exits.

- Therefore, the selected window length provides a balance between responsiveness (capturing real deviations quickly) and stability (filtering out random fluctuations).

## 8. Backtesting Framework
### 8.1 Signal Generation

- Entry: z-score >= ±2.0

- Exit: z-score <= ±0.5

- Position sizing: Equal for each signal

### 8.2 Performance Metrics

- **Equity Curve:**

![alt text](data/images/equity_curve.png)



- **Key Performance Indicators (KPIs):**


## 9. Signal Validation & Noise Filtering

- Rollover adjustments (if futures).
  - Filter those trades, who squared off after the expiry(rollover).

![alt text](data/images/zscore.png)

- In the **z-score chart above**, we can see around **8 trade signals**, each triggered when the z-score crosses the threshold and then reverts.  
- However, when we **overlay the rollover dates** on the below chart, it becomes clear that **7 out of 8 trades are false signals**, caused by significant price jumps that occur around rollover.  
- This highlights the importance of **filtering out false signals** that arise from structural events like rollover, rather than genuine mean reversion.  
- After applying such filters, the strategy becomes more **robust** and avoids trades that are unlikely to revert profitably.  


![alt text](<data/images/zscore_with expiry.png>)




- Transaction cost/slippage assumptions.


## 10. Final Conclusion

**Building a Mean Reversion Strategy (Beyond Correlation)**

- When we build a mean reversion strategy, just looking at **correlation** is not enough.  
- Two stocks can move together and still not give a stable trading edge.  
What really matters is whether their **spread** (price difference or regression-based relation) is **cointegrated** and **stationary**.  
- Only then can we trust that the spread will keep coming back to its mean.

---

**Important Practical Considerations**

- **Rollover Days**  
  In futures, rollover often creates artificial jumps in the spread.  
  If we don’t filter them out, we’ll end up with false signals and bad trades.

- **Half-life & Lookback**  
  Choose your rolling period wisely:  
  - Too short → catches noise.  
  - Too long → misses opportunities.

- **Noise Filters**  
  Stay away from:  
  - Illiquid hours  
  - Sudden spikes  
  - Very calm markets

- **Risk Management**  
  Always factor in:  
  - Transaction costs  
  - Slippage  
  - Smart position sizing (Kelly, volatility-based, etc.)

- **Robust Testing**  
  Don’t rely only on in-sample results.  
  Validate out-of-sample and across different timeframes.

---

**Key Takeaway:**

- A good **mean reversion strategy** is not just about math and cointegration.  
- It’s also about **practical trading sense**.  
- Blend both, and you’ll get something that is not only statistically solid but also works in the real market.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss

from statsmodels.tsa.stattools import adfuller, coint
from scipy import stats
import matplotlib.dates as mdates

def stationarity_check(s :pd.Series):
    #Check Stationarity (Mean-Reversion Test) for the dataset (spread_clean)
    #Use ADF (Augmented Dickey-Fuller) and KPASS test.
    if len(s) < 10:
        raise print(f"No Sufficent Data \n Length of data entered for Stationarity Check: {len(s)}")
    
    adf_p = adfuller(s, autolag='AIC')[1] if len(s)>10 else np.nan

    kpss_p = kpss(s, regression='c', nlags='auto')[1] if len(s)>10 else np.nan

    if adf_p < 0.05 and kpss_p >=0.05:
        print(f"✅ The Data is Passed the Statinory Test with")
        print(f"ADF: {adf_p} \n KPSS: {kpss_p}")
    elif adf_p < 0.05 and kpss_p <= 0.05:
        print(f"❌Data Pass Stationariy check with \n \
              ADF:{adf_p} \n\
                But Data Did not pass the statinory test for KPSS with \
            KPSS:{kpss_p}")
    elif adf_p >= 0.05 and kpss_p >= 0.05:
        print(f"❌Data Did not Pass Stationariy check with \n \
              ADF:{adf_p} \n\
                But Data pass the statinory test for KPSS with \
            KPSS:{kpss_p}")
    else:
        print(f"❌Data did not pass the stationary test for Both \
              ADF : {adf_p} and KPSS : {kpss_p}")






def test_cointegration(series1, series2,
                       name1 = 'Series1', name2='Series2', ce_list = None,
                       plot=True, adf_diff_max_lag=12,
                       engle_garnger_signif=0.05):
    """
     Test cointegration between two price series.
    
    Parameters
    ----------
    series1, series2 : pandas.Series
        Indexed by datetime (or any index). Values are prices (floats).
    name1, name2 : str
        Names used in printed output / plots.
    plot : bool
        If True, plots series, spread and z-score.
    adf_diff_maxlag : int
        maxlag argument for adfuller when testing residuals.
    engle_granger_signif : float
        significance level to decide cointegration (default 0.05).
    
    Returns
    -------
    results : dict
        Dictionary containing aligned data, regression params, ADF results and cointegration decision. 
    
    """

    #aline and drop missing values
    df = pd.concat([series1.rename(name1), series2.rename(name2)], axis=1).dropna()
    if df.shape[0] < 30:
        print("Warning: Leaa then 30 aligned observations - test may be unreliable")
    
    # #check data
    # if df.empty:
    #     raise ValueError("❌ DataFrame is Empty")
    # elif df.shape[0] < 30:
    #     raise ValueError ("❌ Size of Data is not sufficient for analysis")
    # else:
    #     print("✅ Data Pass it's test.")

    x = df[name1]
    y = df[name2]

    # 1) check unit roots (optional): ADF on levels and 1st differences
    def adf_fuller_test(series, title='Series'):
        res = adfuller(series, autolag='AIC')
        return {
            'adf_stat': res[0],
            'pvalue': res[1],
            'used_lag': res[2],
            'nobs': res[3],
            'crit_value': res[4]
        }

    adf_x_level = adf_fuller_test(x)
    adf_y_level = adf_fuller_test(y)
    adf_x_diff = adf_fuller_test(x.diff().dropna())
    adf_y_diff = adf_fuller_test(x.diff().dropna())

    print(f"{"="*15} ADFuller Test {"="*15}")
    print(f"ADF test (level) {name1}: stat={adf_x_level['adf_stat']:.4f}, p={adf_x_level['pvalue']:.4f}")
    print(f"ADF test (level) {name2}: stat={adf_y_level['adf_stat']:.4f}, p={adf_y_level['pvalue']:.4f}")
    print(f"ADF test (1st diff) {name1}: stat={adf_x_diff['adf_stat']:.4f}, p={adf_x_diff['pvalue']:.4f}")
    print(f"ADF test (1st diff) {name2}: stat={adf_y_diff['adf_stat']:.4f}, p={adf_y_diff['pvalue']:.4f}")
    print()
    print("Interpretation : ")

    tss1 = (adf_x_level['pvalue'] < engle_garnger_signif)
    if tss1:
        print(f"{name1} time series is Stationarity")
    else:
        print(f"{name1} time series is Non-Stationarity")

    tss2 = (adf_y_level['pvalue'] < engle_garnger_signif)
    if tss2:
        print(f"{name2} time series is Stationarity")
    else:
        print(f"{name2} time series is Non-Stationarity")
    #Difference interpretation
    diff1 = (adf_x_diff['pvalue'] < engle_garnger_signif)
    if diff1:
        print(f"Diff of {name1} time series is Stationarity")
    else:
        print(f"Diff of {name1} time series is Non-Stationarity")

    diff2 = (adf_y_diff['pvalue'] < engle_garnger_signif)
    if diff2:
        print(f"Diff of {name2} time series is Stationarity")
    else:
        print(f"Diff of {name2} time series is Non-Stationarity")

    print("="*30)

    # 2) Engle-Granger: Statsmodels coint (return t-statics, p-value, critical values)
    coint_t, coint_p, coint_crit = coint(x, y) # tests y ~ x
    print(f"{"="*10} Engle-Granger (statsmodels.tsa.statstools.coint):{"="*10}")
    # print("\nEngle-Granger (statsmodels.tsa.statstools.coint):")
    # return coint_crit
    print("Cointegration Components:")
    print(f"  t-statistic = {coint_t:.4f}")
    print(f"  p-value     = {coint_p:.4f}")
    print(f"  critical values:{coint_crit}")
    if coint_p < engle_garnger_signif:
        print(f"Both the time series is cointegrated with {engle_garnger_signif * 100}% significance.")
    else:
        print(f"Both series is not cointegrated with {engle_garnger_signif*100}% significance.")
    print("="*30)
    # for k, v in coint_crit.items():
    #     print(f"    {k}: {v:.4f}")

    # 3) Two-step Engle-Granger manual: Regress y ~ x, then ADF on residuals
    X_const = sm.add_constant(x)
    ols_res = sm.OLS(y, X_const).fit()

    resid = ols_res.resid
    adf_resid = adfuller(resid, maxlag=adf_diff_max_lag, autolag='AIC')
    # return adf_resid
    resid_adf_stat = adf_resid[0]
    resid_adf_p = adf_resid[1]
    resid_adf_crit = adf_resid[4]
    
    print(f"{"="*10} Engle-Granger (two-step) — OLS residual ADF test:{"="*10}")
    # print("\nEngle-Granger (two-step) — OLS residual ADF test:")
    print(f"  regression: {name2} = alpha + beta*{name1} + eps")
    print(f"  estimated beta = {ols_res.params[name1]:.6f}, alpha = {ols_res.params['const']:.6f}")
    print(f"  ADF on residuals: stat = {resid_adf_stat:.4f}, p = {resid_adf_p:.4f}")
    print("  critical values (ADF on residuals):")
    for k, v in resid_adf_crit.items():
        print(f"    {k}: {v:.4f}")
    print("="*30)
    

    # Deision
    decision = {}
    decision['coint_test_pvalue'] = coint_p
    decision['resid_adf_pvalue'] = resid_adf_p
    # we will declare cointegrated if both test show stationarity of the residuals (small p value)
    
    print(f"{"="*10} Decision Based on {"="*10}")
    print(f"coint pvalue: {coint_p: .4f}")
    print(f"residual ADF test pvalue: {resid_adf_p: .4f}")

    cointegrated = (coint_p < engle_garnger_signif) and (resid_adf_p < engle_garnger_signif)
    decision['cointegrated'] = bool(cointegrated)
    if cointegrated:
        print(f"\n=> Conclusion: **The two series appear cointegrated** (significance {engle_garnger_signif}).")
    else:
        print(f"\n=> Conclusion: The to series do NOT appear cointegrated at significance {engle_garnger_signif}.")
    print("="*30)
    #Prepare spread and zscore
    spread = resid 
    spread_mean = spread.mean()
    spread_std = spread.std(ddof=0)
    zscore = (spread - spread_mean) / spread_std



    if len(ce_list) == 0:
        raise ValueError("Current_expiry column is empty")
        

    if plot:
        fig, ax = plt.subplots(nrows=3, ncols=1, figsize=(15,6),sharex = True)
        ax[0].plot(df.index, x, label='name1')
        ax[0].plot(df.index, y, label='name2')
        ax[0].set_title(f"{name1} and {name2} (prices)")
        ax[0].legend()

        ax[1].plot(df.index, spread)
        ax[1].axhline(0, color='k', linestyle='--')
        ax[1].set_title("spread (residuals from regression)")
       
        ax[2].plot(df.index, zscore)
        ax[2].axhline(0, color='k', linestyle='--')
        ax[2].axhline(2, color='r', linestyle='--')
        ax[2].axhline(-2, color='r', linestyle='--')
        ax[2].axhline(0.5, color='g', linestyle='--')
        ax[2].axhline(-0.5, color='g', linestyle='--')
        for exp in ce_list:
            ax[2].axvline(pd.to_datetime(exp), color='gray', linestyle='--')
        ax[2].set_title("Spread z-score (mean=0, std=1)")

        # Format x-axis dates
        ax[2].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))  # full YYYY-MM-DD
        plt.setp(ax[2].xaxis.get_majorticklabels(), rotation=45, ha='right')

        plt.tight_layout()
        plt.show()

    return {
        'aligned_df' : df,
        'ols_results': ols_res,
        'residuals': resid,
        'resid_adf': {'stat': resid_adf_stat, 'pvalue':resid_adf_p, 'crit_vals': resid_adf_crit},
        'coint': {'t_stat': coint_t, 'pvalue': coint_p, 'crit_vals': coint_crit},
        'decision': decision,
        'zscore': zscore

    }
















# def stationarity_diagnosis(series, name='series', rolling_window=30*6):
#     """
#     series: pd.Series with DatetimeIndex (minute data)
#     rolling_window: window in minutes for rolling ADF p-values (default ~3 hours if minutes)
#     """
#     s = series.dropna().copy()
#     if not isinstance(s.index, pd.DatetimeIndex):
#         s.index = pd.to_datetime(s.index)

#     print(f"Input length: {len(series)}, non-null: {len(s)}\n")

#     # 1) Deseasonalize by minute-of-day
#     minute_key = s.index.strftime('%H:%M')
#     intraday_median = s.groupby(minute_key).transform('median')
#     s_deseason = s - intraday_median
#     s_deseason = s_deseason.dropna()
#     print("Deseasonalized (minute-of-day median removed).")

#     # 2) Linear detrend (remove linear time trend)
#     t = np.arange(len(s_deseason))
#     ols = sm.OLS(s_deseason.values, sm.add_constant(t)).fit()
#     s_detrended = pd.Series(ols.resid, index=s_deseason.index)
#     print("Linear trend removed (OLS).")

#     # helper to print ADF & KPSS nicely
#     def run_tests(x, label):
#         adf_res = adfuller(x, autolag='AIC')
#         try:
#             kpss_res = kpss(x, regression='c', nlags='auto')
#         except Exception as e:
#             # fallback: try fewer lags if warning/error
#             kpss_res = kpss(x, regression='c', nlags=10)
#         print(f"\n--- {label} ---")
#         print(f"ADF stat: {adf_res[0]:.6f}, p-value: {adf_res[1]:.6g}")
#         print("ADF crit:", adf_res[4])
#         print(f"KPSS stat: {kpss_res[0]:.6f}, p-value: {kpss_res[1]:.6g}")
#         print("KPSS crit:", kpss_res[3])

#     # 3) Tests on original deseasonalized and detrended
#     run_tests(s_deseason, "Deseasonalized")
#     run_tests(s_detrended, "Deseasonalized + Detrended")

#     # 4) First-difference test (if I(1))
#     s_diff = s_deseason.diff().dropna()
#     if len(s_diff) > 20:
#         run_tests(s_diff, "1st Difference of Deseasonalized")

#     # 5) Half-life (AR(1)) estimate — gives mean-reversion speed
#     lagged = s_deseason.shift(1).dropna()
#     delta = s_deseason.diff().dropna()
#     common_index = lagged.index.intersection(delta.index)
#     if len(common_index) > 10:
#         X = sm.add_constant(lagged.loc[common_index].values)
#         model = sm.OLS(delta.loc[common_index].values, X).fit()
#         beta = model.params[1]    # coefficient on lagged
#         phi = 1 + beta
#         if phi <= 0 or phi >= 1:
#             half_life = np.nan
#         else:
#             half_life = -np.log(2) / np.log(phi)
#         print(f"\nAR(1) phi estimate: {phi:.6f}, half-life (minutes): {half_life}")
#     else:
#         print("\nNot enough data for half-life calculation.")

#     # 6) Rolling ADF p-values to check time-variation in stationarity
#     window = int(rolling_window)
#     adf_p_roll = []
#     idxs = []
#     for start in range(0, len(s_deseason) - window + 1, max(1, window // 4)):
#         chunk = s_deseason.iloc[start:start+window].dropna()
#         if len(chunk) > max(50, window//4):
#             p = adfuller(chunk, autolag='AIC')[1]
#             adf_p_roll.append(p)
#             idxs.append(chunk.index[-1])
#     if len(adf_p_roll) > 0:
#         adf_p_roll = pd.Series(adf_p_roll, index=idxs)
#         fig, ax = plt.subplots(2, 1, figsize=(10,6), sharex=True)
#         s_deseason.plot(ax=ax[0], title=f"{name} (deseasonalized)")
#         adf_p_roll.plot(ax=ax[1], title="Rolling ADF p-value (lower => more stationary)")
#         ax[1].axhline(0.05, color='k', linestyle='--', linewidth=0.7)
#         plt.tight_layout()
#         plt.show()
#     else:
#         print("Rolling ADF: not enough data/windows to compute rolling ADF p-values.")

#     # Short verdict heuristics
#     adf_p = adfuller(s_deseason.dropna(), autolag='AIC')[1]
#     k_stat, k_p, _, _ = kpss(s_deseason.dropna(), regression='c', nlags='auto')
#     print("\n=== Summary verdict (on deseasonalized series) ===")
#     print(f"ADF p={adf_p:.4g}, KPSS p={k_p:.4g}")
#     if adf_p < 0.05 and k_p > 0.05:
#         print("=> Strong evidence of stationarity (agree).")
#     elif adf_p >= 0.05 and k_p <= 0.05:
#         print("=> Strong evidence of non-stationarity (agree).")
#     else:
#         print("=> Tests conflict: ambiguous. Consider detrending, checking breaks, or differencing before concluding.")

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
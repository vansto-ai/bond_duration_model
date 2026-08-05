import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
import statsmodels.api as sm

def fit_pca(term_returns: pd.DataFrame, n_components: int = 4, standardize: bool = True):
    """
    Fit PCA on term_returns (T x 7). Return dict with pca, scaler (or None), components (n_components x 7).
    """
    X = term_returns.values
    scaler = None
    if standardize:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
    else:
        Xs = X
    pca = PCA(n_components=n_components)
    pca.fit(Xs)
    components = pca.components_  # shape (n_components, n_assets)
    return {"pca": pca, "scaler": scaler, "components": components}

def transform_factors(term_returns: pd.DataFrame, pca_obj: dict):
    """
    Project term_returns to PCA factor time series F (T x n_components).
    """
    X = term_returns.values
    scaler = pca_obj["scaler"]
    if scaler is not None:
        Xs = scaler.transform(X)
    else:
        Xs = X
    F = pca_obj["pca"].transform(Xs)  # shape (T, n_components)
    F_df = pd.DataFrame(F, index=term_returns.index, columns=[f"PC{i+1}" for i in range(F.shape[1])])
    return F_df

def rolling_factor_regression(fund_returns: pd.Series, factors: pd.DataFrame, window: int):
    """
    Rolling OLS regression of fund_returns on factors (no intercept or with intercept).
    Returns DataFrame of betas (aligned to the right, index at the last day of window).
    """
    assert len(fund_returns) == len(factors)
    T = len(fund_returns)
    k = factors.shape[1]
    betas = []
    idx = []
    for end in range(window - 1, T):
        start = end - window + 1
        y = fund_returns.iloc[start:end+1].values
        X = factors.iloc[start:end+1].values
        # include intercept if desired:
        X_ = sm.add_constant(X)
        model = sm.OLS(y, X_).fit()
        # discard intercept, keep factor coefficients
        betas.append(model.params[1:])  # shape (k,)
        idx.append(fund_returns.index[end])
    betas_df = pd.DataFrame(np.vstack(betas), index=idx, columns=factors.columns)
    return betas_df

def recover_weights_from_exposures(components: np.ndarray, exposures: np.ndarray,
                                   sum_to_one: bool = True, lb: float = 0.0, ub: float = 1.0,
                                   eps: float = 1e-8):
    """
    Solve min_w ||components @ w - exposures||^2 subject to bounds and optional sum-to-one.
    components: (n_components, n_assets)
    exposures: (n_components,)  (the b vector from rolling regression)
    Returns w (n_assets,)
    """
    n_comp, n_assets = components.shape
    assert exposures.shape[0] == n_comp

    # objective
    def obj(w):
        r = components.dot(w) - exposures
        return float(r.dot(r))

    # gradient for speed
    def grad(w):
        r = components.dot(w) - exposures
        return 2.0 * components.T.dot(r)

    # bounds
    bounds = [(lb, ub)] * n_assets

    # initial guess: least squares, then clip/normalize
    try:
        w0, *_ = np.linalg.lstsq(components, exposures, rcond=None)
    except Exception:
        w0 = np.repeat(1.0 / n_assets, n_assets)
    # ensure shape
    w0 = np.asarray(w0).reshape(-1)
    # clip
    w0 = np.clip(w0, lb, ub)
    if sum_to_one:
        s = w0.sum()
        if s <= eps:
            w0 = np.repeat(1.0 / n_assets, n_assets)
        else:
            w0 = w0 / w0.sum()

    constraints = ()
    if sum_to_one:
        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0,
                        'jac': lambda w: np.ones_like(w)} ,)

    res = minimize(obj, w0, jac=grad, bounds=bounds, constraints=constraints, method='SLSQP',
                   options={'ftol': 1e-9, 'maxiter': 1000})
    if not res.success:
        # fallback: try least squares then project to feasible region
        w = np.clip(w0, lb, ub)
        if sum_to_one:
            s = w.sum()
            if s <= eps:
                w = np.repeat(1.0 / n_assets, n_assets)
            else:
                w = w / s
        return w
    return res.x

def rolling_recover_weights(components: np.ndarray, betas_df: pd.DataFrame,
                            sum_to_one: bool = True, lb: float = 0.0, ub: float = 1.0):
    """
    Given components (n_components x n_assets) and rolling betas DataFrame (index time -> factors),
    compute weights per timestamp.
    Returns DataFrame of weights (index = betas_df.index, columns = asset indices 0..6).
    """
    assets = [f"asset_{i}" for i in range(components.shape[1])]
    weights = []
    for t in betas_df.index:
        b = betas_df.loc[t].values  # shape (n_components,)
        w = recover_weights_from_exposures(components, b, sum_to_one=sum_to_one, lb=lb, ub=ub)
        weights.append(w)
    weights_df = pd.DataFrame(np.vstack(weights), index=betas_df.index, columns=assets)
    return weights_df

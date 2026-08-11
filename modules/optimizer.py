"""
期限权重优化模块（PCA 因子回归 -> 载荷反推期限权重，含 L2 正则）
并行化 per-fund 处理以加速计算

更新：加入软约束 (sum 偏离目标) 与时间平滑惩罚，支持 alpha (soft-sum 强度)、
target_leverage（目标总仓位）和 beta（时间平滑强度）。保持与之前的尺度提取兼容性。
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import logging
from multiprocessing import Pool, cpu_count

logger = logging.getLogger(__name__)


def _ols_with_intercept_worker(Y, X):
    """最小二乘带截距（返回 coef_intercept, coef_factors, R2） - module level for worker use"""
    X_ = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(X_, Y, rcond=None)
    intercept = coef[0]
    betas = coef[1:]
    y_pred = X_.dot(coef)
    ss_res = np.sum((Y - y_pred) ** 2)
    ss_tot = np.sum((Y - Y.mean()) ** 2)
    r2 = 0.0 if ss_tot == 0 else max(0.0, 1.0 - ss_res / ss_tot)
    return intercept, betas, r2


def _recover_weights_worker(A_scaled, b, prev_w, min_leverage, max_leverage, lambda_reg,
                            alpha=0.0, target_leverage=1.0, beta=0.0):
    """
    Worker version of recover weights with soft-sum penalty and temporal smoothing.
    Returns (w, success)

    Parameters:
    - A_scaled: (n_components, n_terms)
    - b: exposures vector (n_components,)
    - prev_w: previous weights (n_terms,) or None
    - min_leverage, max_leverage: hard bounds on sum(w) still enforced as inequalities
    - lambda_reg: L2 regularization weight
    - alpha: penalty weight for (sum(w) - target_leverage)^2
    - target_leverage: desired total leverage (e.g., 1.0)
    - beta: temporal smoothing weight for ||w - prev_w||^2
    """
    n_comp, n_terms = A_scaled.shape

    def obj(w):
        r = A_scaled.dot(w) - b
        rss = float(r.dot(r))
        reg = lambda_reg * float(w.dot(w)) if lambda_reg > 0 else 0.0
        pen_sum = alpha * float((w.sum() - target_leverage) ** 2) if alpha != 0.0 else 0.0
        pen_temp = float(beta * np.sum((w - prev_w) ** 2)) if (beta != 0.0 and prev_w is not None) else 0.0
        return rss + reg + pen_sum + pen_temp

    def grad(w):
        r = A_scaled.dot(w) - b
        g = 2.0 * A_scaled.T.dot(r)
        if lambda_reg > 0:
            g = g + 2.0 * lambda_reg * w
        if alpha != 0.0:
            # derivative of alpha*(sum(w)-target)^2 wrt w is 2*alpha*(sum(w)-target)*1_vector
            g = g + 2.0 * alpha * (w.sum() - target_leverage) * np.ones_like(w)
        if beta != 0.0 and prev_w is not None:
            g = g + 2.0 * beta * (w - prev_w)
        return g

    # initial guess (least squares or uniform)
    try:
        w0, *_ = np.linalg.lstsq(A_scaled, b, rcond=None)
        w0 = np.asarray(w0).reshape(-1)
    except Exception:
        w0 = np.ones(n_terms) / n_terms

    if prev_w is not None and len(prev_w) == n_terms:
        w0 = prev_w.copy()

    w0 = np.clip(w0, 0.0, None)
    s = w0.sum()
    if s <= 0:
        w0 = np.ones(n_terms) / n_terms

    bounds = [(0.0, None)] * n_terms
    constraints = [
        {'type': 'ineq', 'fun': lambda w: np.sum(w) - min_leverage},
        {'type': 'ineq', 'fun': lambda w: max_leverage - np.sum(w)}
    ]

    try:
        res = minimize(obj, w0, method='SLSQP', jac=grad, bounds=bounds, constraints=constraints,
                       options={'ftol': 1e-9, 'maxiter': 1000})
        if res.success:
            return res.x, True
        else:
            logger.debug(f"SLSQP failed in worker: {res.message}; falling back to projection")
    except Exception as e:
        logger.exception(f"Optimization exception in worker: {e}")

    # fallback least-squares + projection
    try:
        w_ls, *_ = np.linalg.lstsq(A_scaled, b, rcond=None)
        w = np.clip(w_ls.reshape(-1), 0.0, None)
        s = w.sum()
        if s <= 0:
            w = np.ones(n_terms) / n_terms
        else:
            if s < min_leverage:
                w = w / s * min_leverage
            elif s > max_leverage:
                w = w / s * max_leverage
        return w, False
    except Exception:
        w = np.ones(n_terms) / n_terms
        w = w / w.sum() * max(min_leverage, min(max_leverage, 1.0))
        return w, False


def _process_fund_task(args):
    """
    args tuple:
      (fund_id, group_df, A_scaled, terms, n_components, window_size, min_leverage,
       max_leverage, lambda_reg, alpha, target_leverage, beta)
    Returns DataFrame for the fund
    """
    (fund_id, group_df, A_scaled, terms, n_components, window_size,
     min_leverage, max_leverage, lambda_reg, alpha, target_leverage, beta) = args
    group = group_df.sort_values('date').reset_index(drop=True)
    T = len(group)
    results = []
    if T < window_size:
        logger.warning(f"基金{fund_id}数据不足{window_size}天，跳过 (worker)")
        return pd.DataFrame(results)

    prev_w = None
    for end in range(window_size - 1, T):
        start = end - window_size + 1
        window = group.iloc[start:end+1]
        y_window = window['nav_return'].values
        F_window = window[[f'PC{i+1}' for i in range(n_components)]].values

        _, b_vec, r2_factor = _ols_with_intercept_worker(y_window, F_window)
        w, success = _recover_weights_worker(A_scaled, b_vec, prev_w,
                                             min_leverage, max_leverage, lambda_reg,
                                             alpha=alpha, target_leverage=target_leverage, beta=beta)

        if all(term in window.columns for term in terms):
            X_window = window[terms].values
            y_pred_recon = X_window.dot(w)
            ss_res = np.sum((y_window - y_pred_recon) ** 2)
            ss_tot = np.sum((y_window - y_window.mean()) ** 2)
            r2_recon = 0.0 if ss_tot == 0 else max(0.0, 1.0 - ss_res / ss_tot)
        else:
            r2_recon = np.nan

        row = {
            'date': window['date'].iloc[-1],
            'fund_id': fund_id,
            'total_position': float(np.sum(w)),
            'R2_factor': float(r2_factor),
            'R2_reconstruction': float(r2_recon) if not np.isnan(r2_recon) else None,
            'optimization_success': bool(success)
        }
        for j, term in enumerate(terms):
            row[term] = float(w[j])
        results.append(row)
        prev_w = w.copy()

    if len(results) == 0:
        return pd.DataFrame(results)
    df = pd.DataFrame(results)
    return df


class WeightOptimizer:
    """权重优化类（基于 PCA 因子回归 + 载荷反推），支持并行化"""

    def __init__(self, window_size=60, min_leverage=0.8, max_leverage=1.4, lambda_reg=0.0, n_jobs=None,
                 target_leverage=1.0, alpha=0.0, beta=0.0):
        """
        Args:
            window_size: 滚动窗口大小（交易日）
            min_leverage, max_leverage: 仓位上下界（sum(weights)）
            lambda_reg: L2 正则强度（对原始权重 w）
            n_jobs: 并行进程数，None 表示 cpu_count()-1（至少1）
            target_leverage: 软约束目标总仓位（例如 1.0）
            alpha: 软约束强度（0 表示关闭）
            beta: 时间平滑强度（0 表示关闭）
        """
        self.window_size = int(window_size)
        self.min_leverage = float(min_leverage)
        self.max_leverage = float(max_leverage)
        self.lambda_reg = float(lambda_reg)
        if n_jobs is None:
            self.n_jobs = max(1, cpu_count() - 1)
        else:
            self.n_jobs = int(n_jobs)
        self.target_leverage = float(target_leverage)
        self.alpha = float(alpha)
        self.beta = float(beta)

    def optimize_all_funds(self, fund_df, factors_df, pca_info, cbond_df=None):
        """
        并行化主流程：将每只基金的处理分发到进程池
        see previous docstring for parameter meanings
        """
        if 'components' not in pca_info or 'terms' not in pca_info:
            raise ValueError("pca_info must contain 'components' and 'terms'")

        components = np.asarray(pca_info['components'])
        terms = list(pca_info['terms'])
        n_components, n_terms = components.shape
        if len(terms) != n_terms:
            raise ValueError("length of pca_info['terms'] must equal number of columns in components")

        # Robust scale extraction: support StandardScaler (scale_ as std) or fallback to computing std from cbond_df.
        scaler = pca_info.get('scaler', None)
        if scaler is not None:
            # If scaler has scale_ (StandardScaler), use it directly.
            if hasattr(scaler, 'scale_') and hasattr(scaler, 'mean_'):
                scale = np.asarray(scaler.scale_).reshape(-1)
            else:
                # For non-Standard scalers (e.g. MinMaxScaler), derive an approximate scale from raw cbond_df if available.
                # We prefer the empirical std as the meaningful "scale" for mapping back to raw returns.
                if cbond_df is not None:
                    scale = cbond_df[terms].std(ddof=0).values.reshape(-1)
                else:
                    raise ValueError("pca_info contains a non-standard scaler; cbond_df is required to compute std")
        else:
            # No scaler provided: compute std from cbond_df
            if cbond_df is not None:
                scale = cbond_df[terms].std(ddof=0).values.reshape(-1)
            else:
                raise ValueError("pca_info must include scaler or cbond_df must be provided to compute std")

        # Protect against zeros in scale (tiny epsilon)
        eps = 1e-12
        scale = np.where(scale <= 0, eps, scale)

        # IMPORTANT: components are for the standardized space; to map to raw-return coefficients
        # we must divide components by the per-term scale (not multiply).
        # components shape: (n_components, n_terms)
        A_scaled = components / scale.reshape(1, -1)

        merged_all = fund_df.merge(factors_df, on='date', how='inner')

        groups = [(fid, g.copy()) for fid, g in merged_all.groupby('fund_id')]

        # prepare tasks for pool
        tasks = []
        for fid, g in groups:
            tasks.append((fid, g, A_scaled, terms, n_components, self.window_size,
                          self.min_leverage, self.max_leverage, self.lambda_reg,
                          self.alpha, self.target_leverage, self.beta))

        results = []
        if len(tasks) == 0:
            cols = ['date', 'fund_id'] + terms + ['total_position', 'R2_factor', 'R2_reconstruction', 'optimization_success']
            return pd.DataFrame(columns=cols)

        # choose serial or parallel
        if self.n_jobs == 1 or len(tasks) == 1:
            for task in tasks:
                df = _process_fund_task(task)
                if not df.empty:
                    results.append(df)
        else:
            pool_size = min(self.n_jobs, len(tasks))
            with Pool(pool_size) as pool:
                for df in pool.imap_unordered(_process_fund_task, tasks):
                    if df is not None and not df.empty:
                        results.append(df)

        if len(results) == 0:
            cols = ['date', 'fund_id'] + terms + ['total_position', 'R2_factor', 'R2_reconstruction', 'optimization_success']
            return pd.DataFrame(columns=cols)

        result_df = pd.concat(results, ignore_index=True)
        result_df = result_df.sort_values(['fund_id', 'date']).reset_index(drop=True)
        return result_df

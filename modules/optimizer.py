"""
期限权重优化模块（PCA 因子回归 -> 载荷反推期限权重，含 L2 正则）
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import logging

logger = logging.getLogger(__name__)

class WeightOptimizer:
    """权重优化类（基于 PCA 因子回归 + 载荷反推）"""

    def __init__(self, window_size=60, min_leverage=0.8, max_leverage=1.4, lambda_reg=0.0):
        """
        Args:
            window_size: 滚动窗口大小（交易日）
            min_leverage, max_leverage: 仓位上下界（sum(weights)）
            lambda_reg: L2 正则强度（对原始权重 w）
        """
        self.window_size = int(window_size)
        self.min_leverage = float(min_leverage)
        self.max_leverage = float(max_leverage)
        self.lambda_reg = float(lambda_reg)

    def _ols_with_intercept(self, Y, X):
        """最小二乘带截距（返回 coef_intercept, coef_factors, R2）"""
        # X: (T, k) , Y: (T,)
        X_ = np.column_stack([np.ones(len(X)), X])
        coef, *_ = np.linalg.lstsq(X_, Y, rcond=None)
        intercept = coef[0]
        betas = coef[1:]
        y_pred = X_.dot(coef)
        ss_res = np.sum((Y - y_pred) ** 2)
        ss_tot = np.sum((Y - Y.mean()) ** 2)
        r2 = 0.0 if ss_tot == 0 else max(0.0, 1.0 - ss_res / ss_tot)
        return intercept, betas, r2

    def _recover_weights(self, A_scaled, b, prev_w=None):
        """
        求解带约束的最小二乘 + L2：min_w ||A_scaled @ w - b||^2 + lambda * ||w||^2
        约束：w_i >= 0， min_leverage <= sum(w) <= max_leverage
        返回 w (n_terms,) 和 success flag
        """
        n_comp, n_terms = A_scaled.shape
        # objective & grad
        def obj(w):
            r = A_scaled.dot(w) - b
            rss = float(r.dot(r))
            reg = self.lambda_reg * float(w.dot(w)) if self.lambda_reg > 0 else 0.0
            return rss + reg

        def grad(w):
            r = A_scaled.dot(w) - b
            g = 2.0 * A_scaled.T.dot(r)
            if self.lambda_reg > 0:
                g = g + 2.0 * self.lambda_reg * w
            return g

        # initial guess: least squares on A_scaled @ w = b
        try:
            w0, *_ = np.linalg.lstsq(A_scaled, b, rcond=None)
            w0 = np.asarray(w0).reshape(-1)
        except Exception:
            w0 = np.ones(n_terms) / n_terms

        # warm start: prefer previous weights if provided
        if prev_w is not None and len(prev_w) == n_terms:
            w0 = prev_w.copy()

        # clip to non-negative
        w0 = np.clip(w0, 0.0, None)
        s = w0.sum()
        if s <= 0:
            w0 = np.ones(n_terms) / n_terms
            s = 1.0

        # bounds and constraints
        bounds = [(0.0, None)] * n_terms

        constraints = [
            {'type': 'ineq', 'fun': lambda w: np.sum(w) - self.min_leverage},
            {'type': 'ineq', 'fun': lambda w: self.max_leverage - np.sum(w)}
        ]

        try:
            res = minimize(obj, w0, method='SLSQP', jac=grad, bounds=bounds, constraints=constraints,
                           options={'ftol': 1e-9, 'maxiter': 1000})
            if res.success:
                w = res.x
                return w, True
            else:
                logger.debug(f"SLSQP failed: {res.message}; falling back to projection")
        except Exception as e:
            logger.exception(f"Optimization exception: {e}")

        # fallback: project least squares solution to feasible domain
        try:
            w_ls, *_ = np.linalg.lstsq(A_scaled, b, rcond=None)
            w = np.clip(w_ls.reshape(-1), 0.0, None)
            s = w.sum()
            if s <= 0:
                w = np.ones(n_terms) / n_terms
            else:
                # scale into [min_leverage, max_leverage] by proportional scaling
                if s < self.min_leverage:
                    w = w / s * self.min_leverage
                elif s > self.max_leverage:
                    w = w / s * self.max_leverage
            return w, False
        except Exception:
            # ultimate fallback: equal weights scaled to min_leverage
            w = np.ones(n_terms) / n_terms
            w = w / w.sum() * max(self.min_leverage, min(self.max_leverage, 1.0))
            return w, False

    def optimize_all_funds(self, fund_df, factors_df, pca_info, cbond_df=None):
        """
        主流程：
          - fund_df: 包含 date, fund_id, nav_return
          - factors_df: PCA 因子时间序列，列 ['date','PC1',...]
          - pca_info: dict 包含 at least:
                'components' -> np.array shape (n_components, n_terms)
                'terms' -> list of term names in order (length n_terms)
            推荐 pca_info 同时包含 'scaler'，其 scaler.scale_ 可用于标度；若没有，则可传入 cbond_df 来计算 std。
          - cbond_df: 可选，原始 7 档期限收益表，用于计算 std
        返回：
          position_df 遵循原有格式（包含期限列、date、fund_id、total_position、R2_factor、R2_reconstruction、optimization_success）
        """
        # 验证 pca_info
        if 'components' not in pca_info or 'terms' not in pca_info:
            raise ValueError("pca_info must contain 'components' and 'terms'")

        components = np.asarray(pca_info['components'])  # shape (n_components, n_terms)
        terms = list(pca_info['terms'])
        n_components, n_terms = components.shape
        if len(terms) != n_terms:
            raise ValueError("length of pca_info['terms'] must equal number of columns in components")

        # 获取标准差向量（scale），优先从 pca_info['scaler']，否则从 cbond_df 计算
        if 'scaler' in pca_info and hasattr(pca_info['scaler'], 'scale_'):
            scale = np.asarray(pca_info['scaler'].scale_).reshape(-1)
        elif cbond_df is not None:
            # 取 cbond_df 中的列顺序与 terms 对齐
            scale = cbond_df[terms].std(ddof=0).values.reshape(-1)
        else:
            raise ValueError("pca_info must include scaler or cbond_df must be provided to compute std")

        # 构造 A_scaled = components * scale （按列缩放 components，使得 A_scaled @ w_original = b）
        # components shape: (n_components, n_terms) ; scale shape: (n_terms,)
        A_scaled = components * scale.reshape(1, -1)  # shape (n_components, n_terms)

        # 把 factors_df（含 date）与 fund_df 合并，以便按基金分组并对齐日期
        # 先确保 factors_df 的 date 列为同一类型
        merged_all = fund_df.merge(factors_df, on='date', how='inner')

        results = []
        grouped = merged_all.groupby('fund_id')
        for fund_id, group in grouped:
            group = group.sort_values('date').reset_index(drop=True)
            T = len(group)
            if T < self.window_size:
                logger.warning(f"基金{fund_id}数据不足{self.window_size}天，跳过")
                continue

            prev_w = None
            for end in range(self.window_size - 1, T):
                start = end - self.window_size + 1
                window = group.iloc[start:end+1]
                y_window = window['nav_return'].values
                F_window = window[[f'PC{i+1}' for i in range(n_components)]].values  # shape (window, n_components)

                # 1) 因子回归（带截距）
                _, b_vec, r2_factor = self._ols_with_intercept(y_window, F_window)  # b_vec shape (n_components,)

                # 2) 用 A_scaled 反推原始期限权重 w（solve A_scaled @ w = b）
                w, success = self._recover_weights(A_scaled, b_vec, prev_w)

                # 3) 计算重构 R2：用原始期限收益 X_window @ w 与 y_window 的拟合程度
                # 需要原始期限收益 X_window（在 merged_all 中应包含这些列)
                if all(term in window.columns for term in terms):
                    X_window = window[terms].values  # raw term returns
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
            cols = ['date', 'fund_id'] + terms + ['total_position', 'R2_factor', 'R2_reconstruction', 'optimization_success']
            return pd.DataFrame(columns=cols)

        result_df = pd.DataFrame(results)
        result_df = result_df.sort_values(['fund_id', 'date']).reset_index(drop=True)
        return result_df

"""
期限权重优化模块
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from multiprocessing import Pool, cpu_count
import logging

logger = logging.getLogger(__name__)


class WeightOptimizer:
    """权重优化类"""
    
    CBOND_TERMS = ['0-1Y', '1-3Y', '3-5Y', '5-7Y', '7-10Y', '10-25Y', '30Y']
    
    def __init__(self, window_size=60, min_leverage=0.8, max_leverage=1.4):
        """
        初始化优化器
        
        Args:
            window_size: 滚动窗口大小
            min_leverage: 最低债券仓位
            max_leverage: 最高债券仓位
        """
        self.window_size = window_size
        self.min_leverage = min_leverage
        self.max_leverage = max_leverage
    
    def objective_function(self, weights, X, y):
        """
        目标函数：最小化残差平方和
        
        Args:
            weights: 权重向量
            X: 特征矩阵（期限收益）
            y: 目标向量（基金收益）
            
        Returns:
            float: 残差平方和
        """
        y_pred = X @ weights
        residuals = y - y_pred
        return np.sum(residuals ** 2)
    
    def calculate_r2(self, weights, X, y):
        """
        计算R²
        
        Args:
            weights: 权重向量
            X: 特征矩阵
            y: 目标向量
            
        Returns:
            float: R²值
        """
        y_pred = X @ weights
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        
        if ss_tot == 0:
            return 0
        
        r2 = 1 - (ss_res / ss_tot)
        return max(0, r2)  # 避免负R²
    
    def optimize_fund(self, fund_data):
        """
        优化单个基金的期限权重
        
        Args:
            fund_data: 单个基金的数据（包含日期、收益、期限指数）
            
        Returns:
            pd.DataFrame: 优化结果（日期、权重、R²）
        """
        fund_id = fund_data['fund_id'].iloc[0]
        
        # 准备数据
        y = fund_data['nav_return'].values
        X = fund_data[self.CBOND_TERMS].values
        dates = fund_data['date'].values
        
        n_samples = len(y)
        n_terms = len(self.CBOND_TERMS)
        
        results = []
        
        # 滚动窗口优化
        for i in range(self.window_size - 1, n_samples):
            # 获取窗口数据
            start_idx = max(0, i - self.window_size + 1)
            X_window = X[start_idx:i+1, :]
            y_window = y[start_idx:i+1]
            
            # 初始权重（平均分布）
            x0 = np.ones(n_terms) / n_terms
            
            # 约束条件
            # 1. 权重非负：w_i >= 0
            bounds = [(0, None) for _ in range(n_terms)]
            
            # 2. 仓位限制：min_leverage <= sum(w_i) <= max_leverage
            def constraint_min(w):
                return np.sum(w) - self.min_leverage
            
            def constraint_max(w):
                return self.max_leverage - np.sum(w)
            
            constraints = [
                {'type': 'ineq', 'fun': constraint_min},
                {'type': 'ineq', 'fun': constraint_max}
            ]
            
            # 优化
            result = minimize(
                self.objective_function,
                x0,
                args=(X_window, y_window),
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'ftol': 1e-9, 'maxiter': 1000}
            )
            
            # 提取结果
            weights = result.x
            total_position = np.sum(weights)
            r2 = self.calculate_r2(weights, X_window, y_window)
            
            # 保存结果
            row = {
                'date': dates[i],
                'fund_id': fund_id,
                'total_position': total_position,
                'R2': r2,
                'optimization_success': result.success
            }
            
            for j, term in enumerate(self.CBOND_TERMS):
                row[term] = weights[j]
            
            results.append(row)
        
        logger.info(f"基金{fund_id}优化完成：{len(results)}个数据点")
        
        return pd.DataFrame(results)
    
    def optimize_all_funds(self, fund_df, cbond_df):
        """
        优化所有基金的期限权重
        
        Args:
            fund_df: 基金数据
            cbond_df: 中债数据
            
        Returns:
            pd.DataFrame: 所有基金的优化结果
        """
        # 合并数据
        merged = fund_df.merge(cbond_df, on='date', how='inner')
        
        # 按基金分组
        all_results = []
        
        for fund_id, group in merged.groupby('fund_id'):
            group = group.sort_values('date').reset_index(drop=True)
            
            # 检查数据是否足够
            if len(group) < self.window_size:
                logger.warning(f"基金{fund_id}数据不足{self.window_size}天，跳过")
                continue
            
            # 优化该基金
            fund_result = self.optimize_fund(group)
            all_results.append(fund_result)
        
        result_df = pd.concat(all_results, ignore_index=True)
        result_df = result_df.sort_values(['fund_id', 'date']).reset_index(drop=True)
        
        logger.info(f"所有基金优化完成：{result_df['fund_id'].nunique()}个基金")
        
        return result_df

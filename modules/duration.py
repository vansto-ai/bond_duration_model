"""
久期计算模块
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class DurationCalculator:
    """久期计算类"""
    
    CBOND_TERMS = ['0-1Y', '1-3Y', '3-5Y', '5-7Y', '7-10Y', '10-25Y', '30Y']
    
    # 默认期限久期映射
    DEFAULT_DURATION_MAPPING = {
        '0-1Y': 0.5,
        '1-3Y': 2.0,
        '3-5Y': 4.0,
        '5-7Y': 6.0,
        '7-10Y': 8.5,
        '10-25Y': 15.0,
        '30Y': 25.0
    }
    
    def __init__(self, duration_mapping=None):
        """
        初始化久期计算器
        
        Args:
            duration_mapping: 期限-久期映射字典，如果为None则使用默认映射
        """
        self.duration_mapping = duration_mapping or self.DEFAULT_DURATION_MAPPING.copy()
        
        logger.info(f"久期映射设置完成：{self.duration_mapping}")
    
    def calculate_bond_duration(self, weights):
        """
        计算债券组合久期
        
        公式: D_bond = sum(w_i * D_i) / sum(w_i)
        
        Args:
            weights: 各期限权重字典或Series
            
        Returns:
            float: 债券组合久期
        """
        total_weight = 0
        weighted_duration = 0
        
        for term in self.CBOND_TERMS:
            weight = weights.get(term, 0) if isinstance(weights, dict) else weights[term]
            duration = self.duration_mapping[term]
            
            total_weight += weight
            weighted_duration += weight * duration
        
        if total_weight == 0:
            return 0
        
        bond_duration = weighted_duration / total_weight
        return bond_duration
    
    def calculate_nav_duration(self, weights):
        """
        计算基金净值久期
        
        公式: D_nav = sum(w_i * D_i)
        
        Args:
            weights: 各期限权重字典或Series
            
        Returns:
            float: 基金净值久期
        """
        nav_duration = 0
        
        for term in self.CBOND_TERMS:
            weight = weights.get(term, 0) if isinstance(weights, dict) else weights[term]
            duration = self.duration_mapping[term]
            
            nav_duration += weight * duration
        
        return nav_duration
    
    def calculate_fund_durations(self, position_row):
        """
        计算单条记录的久期
        
        Args:
            position_row: 单行数据（包含权重）
            
        Returns:
            tuple: (债券久期, 净值久期)
        """
        weights = {term: position_row[term] for term in self.CBOND_TERMS}
        
        bond_duration = self.calculate_bond_duration(weights)
        nav_duration = self.calculate_nav_duration(weights)
        
        return bond_duration, nav_duration
    
    def calculate_all_durations(self, position_df):
        """
        计算所有基金的久期
        
        Args:
            position_df: 期限配置DataFrame
            
        Returns:
            pd.DataFrame: 包含久期的DataFrame
        """
        result = position_df.copy()
        
        # 计算久期
        durations = []
        for idx, row in position_df.iterrows():
            bond_duration, nav_duration = self.calculate_fund_durations(row)
            durations.append({
                'bond_duration': bond_duration,
                'nav_duration': nav_duration
            })
        
        durations_df = pd.DataFrame(durations)
        result = pd.concat([result, durations_df], axis=1)
        
        logger.info(f"久期计算完成：{len(result)}条记录")
        
        return result

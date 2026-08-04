"""
模型验证和异常检测模块
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class ModelValidator:
    """模型验证类"""
    
    # 异常检测阈值
    LOW_R2_THRESHOLD = 0.5
    EXTREME_WEIGHT_THRESHOLD = 0.8
    HIGH_LEVERAGE_THRESHOLD = 1.3
    
    def __init__(self):
        """初始化验证器"""
        pass
    
    def calculate_quality_metrics(self, position_df):
        """
        计算模型质量指标
        
        Args:
            position_df: 期限配置DataFrame
            
        Returns:
            pd.DataFrame: 基金级别的质量指标
        """
        quality_data = []
        
        for fund_id in position_df['fund_id'].unique():
            fund_data = position_df[position_df['fund_id'] == fund_id]
            
            r2_values = fund_data['R2'].values
            total_position = fund_data['total_position'].values
            
            quality_data.append({
                'fund_id': fund_id,
                'average_R2': np.mean(r2_values),
                'minimum_R2': np.min(r2_values),
                'std_R2': np.std(r2_values),
                'max_leverage': np.max(total_position),
                'avg_leverage': np.mean(total_position)
            })
        
        quality_df = pd.DataFrame(quality_data)
        
        logger.info(f"质量指标计算完成：{len(quality_df)}个基金")
        
        return quality_df
    
    def detect_anomalies(self, position_df, duration_df):
        """
        检测异常情况
        
        Args:
            position_df: 期限配置DataFrame
            duration_df: 久期DataFrame
            
        Returns:
            pd.DataFrame: 异常警告列表
        """
        warnings = []
        
        # 异常1：R²过低
        low_r2_records = position_df[position_df['R2'] < self.LOW_R2_THRESHOLD]
        for idx, row in low_r2_records.iterrows():
            warnings.append({
                'date': row['date'],
                'fund_id': row['fund_id'],
                'warning_type': 'R²过低',
                'warning_detail': f"R² = {row['R2']:.4f} (阈值：{self.LOW_R2_THRESHOLD})"
            })
        
        # 异常2：期限权重极端（某个期限权重过高）
        term_columns = ['0-1Y', '1-3Y', '3-5Y', '5-7Y', '7-10Y', '10-25Y', '30Y']
        
        for idx, row in position_df.iterrows():
            for term in term_columns:
                if row[term] > self.EXTREME_WEIGHT_THRESHOLD:
                    warnings.append({
                        'date': row['date'],
                        'fund_id': row['fund_id'],
                        'warning_type': '期限权重极端',
                        'warning_detail': f"{term}权重 = {row[term]:.4f} (阈值：{self.EXTREME_WEIGHT_THRESHOLD})"
                    })
        
        # 异常3：高杠杆
        high_leverage = position_df[position_df['total_position'] > self.HIGH_LEVERAGE_THRESHOLD]
        for idx, row in high_leverage.iterrows():
            warnings.append({
                'date': row['date'],
                'fund_id': row['fund_id'],
                'warning_type': '高杠杆仓位',
                'warning_detail': f"总仓位 = {row['total_position']:.2%} (阈值：{self.HIGH_LEVERAGE_THRESHOLD:.0%})"
            })
        
        # 异常4：连续低R²（超过5个交易日）
        for fund_id in position_df['fund_id'].unique():
            fund_data = position_df[position_df['fund_id'] == fund_id].sort_values('date')
            
            consecutive_low_r2 = 0
            for idx, row in fund_data.iterrows():
                if row['R2'] < self.LOW_R2_THRESHOLD:
                    consecutive_low_r2 += 1
                    
                    if consecutive_low_r2 >= 5:
                        warnings.append({
                            'date': row['date'],
                            'fund_id': row['fund_id'],
                            'warning_type': '连续低R²',
                            'warning_detail': f"连续{consecutive_low_r2}个交易日R²<{self.LOW_R2_THRESHOLD}"
                        })
                        break
                else:
                    consecutive_low_r2 = 0
        
        warnings_df = pd.DataFrame(warnings)
        
        if len(warnings_df) > 0:
            warnings_df = warnings_df.drop_duplicates()
            logger.info(f"发现异常警告：{len(warnings_df)}条")
        else:
            logger.info("未发现异常情况")
        
        return warnings_df

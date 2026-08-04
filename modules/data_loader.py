"""
数据加载和验证模块
"""

import pandas as pd
import numpy as np
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """数据加载和验证类"""
    
    # 中债期限指数的期限列表
    CBOND_TERMS = ['0-1Y', '1-3Y', '3-5Y', '5-7Y', '7-10Y', '10-25Y', '30Y']
    
    def __init__(self):
        """初始化数据加载器"""
        pass
    
    def load_fund_data(self, df):
        """
        加载和验证基金净值数据
        
        Args:
            df: 基金数据DataFrame
            
        Returns:
            pd.DataFrame: 清洗后的基金数据
        """
        df = df.copy()
        
        # 转换日期格式
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        # 检查日期列
        if df['date'].isna().any():
            logger.warning("存在无法转换的日期，已删除")
            df = df.dropna(subset=['date'])
        
        # 检查必要列
        required_cols = ['date', 'fund_id', 'nav_return']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"缺少必需列：{missing_cols}")
        
        # 转换数据类型
        df['fund_id'] = df['fund_id'].astype(str)
        df['nav_return'] = pd.to_numeric(df['nav_return'], errors='coerce')
        
        # 删除缺失值
        initial_rows = len(df)
        df = df.dropna()
        logger.info(f"删除缺失值：{initial_rows - len(df)}行")
        
        # 删除重复记录
        initial_rows = len(df)
        df = df.drop_duplicates(subset=['date', 'fund_id'])
        logger.info(f"删除重复记录：{initial_rows - len(df)}行")
        
        # 排序
        df = df.sort_values(['fund_id', 'date']).reset_index(drop=True)
        
        # 检查异常收益率
        mean_ret = df['nav_return'].mean()
        std_ret = df['nav_return'].std()
        threshold = mean_ret + 5 * std_ret
        
        outliers = df[df['nav_return'] > threshold]
        if len(outliers) > 0:
            logger.warning(f"发现{len(outliers)}个异常收益率（超过5倍标准差）")
        
        logger.info(f"基金数据加载完成：{df['fund_id'].nunique()}个基金，"
                    f"{df['date'].nunique()}个交易日")
        
        return df
    
    def load_cbond_data(self, df):
        """
        加载和验证中债期限指数数据
        
        Args:
            df: 中债数据DataFrame
            
        Returns:
            pd.DataFrame: 清洗后的中债数据
        """
        df = df.copy()
        
        # 转换日期格式
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        if df['date'].isna().any():
            logger.warning("存在无法转换的日期，已删除")
            df = df.dropna(subset=['date'])
        
        # 检查期限列
        missing_terms = [term for term in self.CBOND_TERMS if term not in df.columns]
        if missing_terms:
            raise ValueError(f"缺少期限列：{missing_terms}")
        
        # 转换数据类型
        for term in self.CBOND_TERMS:
            df[term] = pd.to_numeric(df[term], errors='coerce')
        
        # 删除缺失值
        initial_rows = len(df)
        df = df.dropna(subset=['date'] + self.CBOND_TERMS)
        logger.info(f"删除缺失值：{initial_rows - len(df)}行")
        
        # 删除重复记录
        initial_rows = len(df)
        df = df.drop_duplicates(subset=['date'])
        logger.info(f"删除重复记录：{initial_rows - len(df)}行")
        
        # 排序
        df = df.sort_values('date').reset_index(drop=True)
        
        logger.info(f"中债数据加载完成：{len(df)}个交易日")
        
        return df
    
    def merge_data(self, fund_df, cbond_df):
        """
        合并基金和中债数据
        
        Args:
            fund_df: 基金数据
            cbond_df: 中债数据
            
        Returns:
            dict: 按基金分组的合并数据
        """
        merged = fund_df.merge(cbond_df, on='date', how='inner')
        
        logger.info(f"数据合并完成，共{merged['date'].nunique()}个公共交易日")
        
        # 按基金分组
        grouped = {}
        for fund_id, group in merged.groupby('fund_id'):
            group = group.sort_values('date').reset_index(drop=True)
            grouped[fund_id] = group
        
        return grouped

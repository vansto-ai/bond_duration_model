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
    
    CBOND_TERMS = ['0-1Y', '1-3Y', '3-5Y', '5-7Y', '7-10Y', '10-25Y', '30Y']
    
    def __init__(self):
        pass
    
    def load_fund_data(self, df):
        """
        加载和验证基金净值数据
        
        支持两种格式：
        1. nav_return 列（直接是收益率）
        2. nav 列（净值，需要转换）
        
        Args:
            df: 基金数据DataFrame
            
        Returns:
            pd.DataFrame: 清洗后的基金数据
        """
        df = df.copy()
        
        # 转换日期格式
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        if df['date'].isna().any():
            logger.warning("存在无法转换的日期，已删除")
            df = df.dropna(subset=['date'])
        
        # 检查必要列
        if 'fund_id' not in df.columns:
            raise ValueError("缺少'fund_id'列")
        
        # 检查是否有nav_return或nav列
        if 'nav_return' in df.columns:
            logger.info("检测到nav_return列，直接使用")
        elif 'nav' in df.columns:
            logger.info("检测到nav列，自动转换为收益率")
            df = self._convert_nav_to_return(df)
        else:
            raise ValueError("缺少'nav_return'或'nav'列")
        
        # 转换数据类型
        df['fund_id'] = df['fund_id'].astype(str)
        df['nav_return'] = pd.to_numeric(df['nav_return'], errors='coerce')
        
        # 删除缺失值
        initial_rows = len(df)
        df = df.dropna(subset=['nav_return'])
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
        if std_ret > 0:
            threshold = mean_ret + 5 * std_ret
            outliers = df[df['nav_return'] > threshold]
            if len(outliers) > 0:
                logger.warning(f"发现{len(outliers)}个异常收益率（超过5倍标准差）")
        
        logger.info(f"基金数据加载完成：{df['fund_id'].nunique()}个基金，{df['date'].nunique()}个交易日")
        
        return df
    
    def _convert_nav_to_return(self, df):
        """
        从净值转换为收益率
        
        Args:
            df: 包含nav列的DataFrame
            
        Returns:
            pd.DataFrame: 包含nav_return列的DataFrame
        """
        df = df.sort_values(['fund_id', 'date']).reset_index(drop=True)
        
        # 转换nav为数值
        df['nav'] = pd.to_numeric(df['nav'], errors='coerce')
        
        # 删除nav为NaN的行
        df = df.dropna(subset=['nav'])
        
        # 计算每个基金的日收益率
        df['nav_return'] = df.groupby('fund_id')['nav'].pct_change()
        
        # 第一个交易日的收益率设为0（因为无法计算）
        df.loc[df.groupby('fund_id').cumcount() == 0, 'nav_return'] = 0
        
        logger.info("净值转收益率完成")
        
        # 删除原nav列，保留nav_return
        df = df.drop('nav', axis=1)
        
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

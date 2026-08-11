"""
PCA主成分分析模块
（扩展：在返回信息中包含 pca.components_ 和 explained_variance_，以便其它模块使用）

说明更新：将原先的 MinMaxScaler 替换为 StandardScaler（零均值单位方差标准化），以便保留可逆的尺度信息（scaler.scale_、scaler.mean_），便于在 optimizer 中正确恢复原始收益尺度，从而保留杠杆/仓位含义。
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import logging

logger = logging.getLogger(__name__)


class PCAModel:
    """PCA模型类"""
    
    CBOND_TERMS = ['0-1Y', '1-3Y', '3-5Y', '5-7Y', '7-10Y', '10-25Y', '30Y']
    
    def __init__(self, n_components=4):
        """
        初始化PCA模型
        
        Args:
            n_components: 保留的主成分数量
        """
        self.n_components = n_components
        self.pca = None
        self.scaler = None
        self.variance_ratio = None
        self.cumsum_ratio = None
        self.loadings = None
        self.components = None
        self.explained_variance = None
    
    def fit_transform(self, cbond_df):
        """
        拟合PCA模型并转换数据
        
        Args:
            cbond_df: 中债期限指数数据（包含日期与期限列）
            
        Returns:
            tuple: (转换后的数据, PCA信息字典)
        """
        # 提取期限收益数据
        X = cbond_df[self.CBOND_TERMS].values
        
        # 标准化（零均值、单位方差），便于在 optimizer 中用 scaler.scale_ 恢复原始尺度
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # PCA分析
        self.pca = PCA(n_components=self.n_components)
        X_pca = self.pca.fit_transform(X_scaled)
        
        # 计算方差解释比例
        self.variance_ratio = self.pca.explained_variance_ratio_
        self.cumsum_ratio = np.cumsum(self.variance_ratio)
        self.explained_variance = self.pca.explained_variance_
        self.components = self.pca.components_  # shape (n_components, n_terms)
        
        # 获取因子载荷（保留原有 loadings 计算以兼容旧代码）
        self.loadings = self.components.T * np.sqrt(self.explained_variance)
        
        # 创建输出DataFrame
        pca_df = pd.DataFrame(
            X_pca,
            columns=[f'PC{i+1}' for i in range(self.n_components)]
        )
        pca_df['date'] = cbond_df['date'].values
        pca_df = pca_df[['date'] + [f'PC{i+1}' for i in range(self.n_components)]]
        
        logger.info(f"PCA分析完成：保留{self.n_components}个主成分")
        logger.info(f"累计方差解释比例：{self.cumsum_ratio[-1]:.4f}")
        
        # 返回PCA结果和详细信息
        info = {
            'variance_ratio': self.variance_ratio,
            'cumsum_ratio': self.cumsum_ratio,
            'loadings': self.loadings,             # shape (n_terms, n_components)
            'components': self.components,         # shape (n_components, n_terms)
            'explained_variance': self.explained_variance,
            'terms': self.CBOND_TERMS,
            'n_components': self.n_components,
            'scaler': self.scaler
        }
        
        return pca_df, info
    
    def get_info_df(self):
        """
        获取PCA信息DataFrame
        
        Returns:
            pd.DataFrame: PCA信息表
        """
        info_data = []
        
        for i in range(self.n_components):
            row = {
                'component': f'PC{i+1}',
                'variance_ratio': self.variance_ratio[i],
                'cumsum_ratio': self.cumsum_ratio[i]
            }
            
            # 添加各期限的因子载荷
            for j, term in enumerate(self.CBOND_TERMS):
                row[f'loading_{term}'] = self.loadings[j, i]
            
            info_data.append(row)
        
        return pd.DataFrame(info_data)

"""
工具函数模块
"""

import os
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def setup_output_directory(output_dir='output'):
    """
    创建输出目录
    
    Args:
        output_dir: 输出目录路径
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    logger.info(f"输出目录已设置：{output_dir}")


def save_results(results, output_dir='output'):
    """
    保存分析结果到CSV文件
    
    Args:
        results: 结果字典
        output_dir: 输出目录
    """
    setup_output_directory(output_dir)
    
    # 1. 保存久期数据
    duration_file = os.path.join(output_dir, 'fund_duration_daily.csv')
    results['duration'].to_csv(duration_file, index=False, encoding='utf-8-sig')
    logger.info(f"久期数据已保存：{duration_file}")
    
    # 2. 保存期限配置
    position_file = os.path.join(output_dir, 'fund_position_daily.csv')
    results['position'].to_csv(position_file, index=False, encoding='utf-8-sig')
    logger.info(f"期限配置已保存：{position_file}")
    
    # 3. 保存质量指标
    quality_file = os.path.join(output_dir, 'model_quality.csv')
    results['quality'].to_csv(quality_file, index=False, encoding='utf-8-sig')
    logger.info(f"质量指标已保存：{quality_file}")
    
    # 4. 保存PCA信息
    pca_file = os.path.join(output_dir, 'pca_result.csv')
    
    pca_info = results['pca_info']
    pca_data = []
    
    for i in range(len(pca_info['variance_ratio'])):
        row = {
            'component': f"PC{i+1}",
            'variance_ratio': pca_info['variance_ratio'][i],
            'cumsum_ratio': pca_info['cumsum_ratio'][i]
        }
        
        for j, term in enumerate(pca_info['terms']):
            row[f'loading_{term}'] = pca_info['loadings'][j, i]
        
        pca_data.append(row)
    
    pca_df = pd.DataFrame(pca_data)
    pca_df.to_csv(pca_file, index=False, encoding='utf-8-sig')
    logger.info(f"PCA结果已保存：{pca_file}")
    
    # 5. 保存警告列表
    warning_file = os.path.join(output_dir, 'warning_list.csv')
    if len(results['warnings']) > 0:
        results['warnings'].to_csv(warning_file, index=False, encoding='utf-8-sig')
    else:
        # 创建空的警告文件
        pd.DataFrame().to_csv(warning_file, index=False, encoding='utf-8-sig')
    logger.info(f"警告列表已保存：{warning_file}")
    
    logger.info(f"所有结果已保存到{output_dir}目录")


def load_sample_data():
    """
    加载示例数据
    
    Returns:
        tuple: (基金数据, 中债数据)
    """
    # 这里可以加载示例数据
    pass

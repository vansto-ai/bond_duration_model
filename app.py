import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import os
from io import BytesIO
from datetime import datetime
from modules.data_loader import DataLoader
from modules.pca_model import PCAModel
from modules.optimizer import WeightOptimizer
from modules.duration import DurationCalculator
from modules.validation import ModelValidator
from modules.utils import setup_output_directory, save_results

# Page configuration
st.set_page_config(
    page_title="利率债基金日度久期估算系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .header-title {
        font-size: 2.5rem;
        color: #1f77b4;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize all session state variables"""
    defaults = {
        'analysis_done': False,
        'results': None,
        'selected_fund': None,
        'window_size': 60,
        'n_components': 4,
        'min_leverage': 0.8,
        'max_leverage': 1.4,
        'lambda_reg': 0.001,
        'duration_mapping': {
            "0-1Y": 0.5, "1-3Y": 2, "3-5Y": 4, "5-7Y": 6,
            "7-10Y": 8.5, "10-25Y": 15, "30Y": 25
        },
        # new optimizer tuning params
        'target_leverage': 1.0,
        'alpha': 0.0,
        'beta': 0.0
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main():
    # Initialize session state
    initialize_session_state()
    
    # Header
    st.markdown('<div class="header-title">📊 利率债基金日度久期估算系统</div>', 
                unsafe_allow_html=True)
    st.markdown("---")
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📁 数据上传", "⚙️ 参数设置", "🚀 运行分析", "📈 结果查看"])
    
    with tab1:
        st.subheader("第一步：上传输入文件")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info("📋 基金净值数据")
            st.write("格式：date, fund_id, nav (净值) 或 nav_return (收益率)")
            fund_file = st.file_uploader(
                "选择基金数据文件",
                type=["csv"],
                key="fund_uploader"
            )
        
        with col2:
            st.info("📊 中债期限指数")
            st.write("格式：date, 0-1Y, 1-3Y, 3-5Y, 5-7Y, 7-10Y, 10-25Y, 30Y")
            cbond_file = st.file_uploader(
                "选择中债指数文件",
                type=["csv"],
                key="cbond_uploader"
            )
        
        # Store files in session state (before any widgets use these keys)
        if fund_file is not None:
            st.session_state['fund_data'] = fund_file.getvalue()
            st.markdown('<div class="success-box">✅ 基金数据文件已上传</div>', 
                       unsafe_allow_html=True)
        
        if cbond_file is not None:
            st.session_state['cbond_data'] = cbond_file.getvalue()
            st.markdown('<div class="success-box">✅ 中债指数文件已上传</div>', 
                       unsafe_allow_html=True)
        
        if 'fund_data' in st.session_state and 'cbond_data' in st.session_state:
            st.markdown('<div class="success-box">✅ 所有文件已上传，可以进行下一步</div>', 
                       unsafe_allow_html=True)
    
    with tab2:
        st.subheader("第二步：调整参数设置")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info("🔧 滚动窗口设置")
            window_size = st.slider(
                "滚动窗口大小（交易日）",
                min_value=20,
                max_value=250,
                value=st.session_state.window_size,
                step=5
            )
            st.session_state.window_size = window_size
            
            st.info("🧮 PCA参数")
            n_components = st.slider(
                "保留的主成分数量",
                min_value=2,
                max_value=7,
                value=st.session_state.n_components,
                step=1
            )
            st.session_state.n_components = n_components
        
        with col2:
            st.info("📊 债券仓位限制")
            min_leverage = st.slider(
                "最低债券仓位（%）",
                min_value=50,
                max_value=100,
                value=int(st.session_state.min_leverage * 100),
                step=5
            ) / 100
            st.session_state.min_leverage = min_leverage
            
            max_leverage = st.slider(
                "最高债券仓位（%）",
                min_value=100,
                max_value=200,
                value=int(st.session_state.max_leverage * 100),
                step=5
            ) / 100
            st.session_state.max_leverage = max_leverage
        
        # Lambda control for L2 regularization
        with st.expander("🔒 正则化 (L2) 设置", expanded=True):
            lambda_reg = st.number_input(
                "L2 正则强度 (lambda)",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.lambda_reg),
                step=0.0001,
                format="%.6f"
            )
            st.session_state.lambda_reg = float(lambda_reg)
        
        # Soft-sum penalty and temporal smoothing settings
        with st.expander("🔧 权重约束与平滑设置", expanded=True):
            st.write("用于避免权重被压到下界的软约束和时间平滑项")
            target_leverage = st.number_input(
                "目标总仓位 (target_leverage)",
                min_value=0.0,
                max_value=2.0,
                value=float(st.session_state.target_leverage),
                step=0.01,
                format="%.2f"
            )
            st.session_state.target_leverage = float(target_leverage)

            alpha = st.number_input(
                "软约束强度 alpha (penalty on (sum(w)-target)^2)",
                min_value=0.0,
                max_value=10.0,
                value=float(st.session_state.alpha),
                step=0.0001,
                format="%.6f"
            )
            st.session_state.alpha = float(alpha)

            beta = st.number_input(
                "时间平滑强度 beta (penalty on ||w - prev_w||^2)",
                min_value=0.0,
                max_value=10.0,
                value=float(st.session_state.beta),
                step=0.0001,
                format="%.6f"
            )
            st.session_state.beta = float(beta)
        
        # Duration mapping customization
        with st.expander("⏱️ 自定义期限久期映射（可选）", expanded=False):
            st.write("修改各期限的代表久期值（年）")
            
            terms = ["0-1Y", "1-3Y", "3-5Y", "5-7Y", "7-10Y", "10-25Y", "30Y"]
            cols = st.columns(4)
            durations = {}
            
            for i, term in enumerate(terms):
                with cols[i % 4]:
                    durations[term] = st.number_input(
                        f"{term}",
                        value=float(st.session_state.duration_mapping.get(term, 1.0)),
                        min_value=0.1,
                        max_value=50.0,
                        step=0.5,
                        key=f"dur_{term}"
                    )
            
            st.session_state.duration_mapping = durations
        
        st.markdown("---")
        st.write("**当前参数设置：**")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("滚动窗口", f"{window_size}天")
        with col2:
            st.metric("PCA因子", f"{n_components}个")
        with col3:
            st.metric("最低仓位", f"{min_leverage*100:.0f}%")
        with col4:
            st.metric("最高仓位", f"{max_leverage*100:.0f}%")
        
        col5, col6, col7 = st.columns(3)
        with col5:
            st.metric("目标总仓位", f"{st.session_state.target_leverage:.2f}")
        with col6:
            st.metric("alpha", f"{st.session_state.alpha:.6f}")
        with col7:
            st.metric("beta", f"{st.session_state.beta:.6f}")
    
    with tab3:
        st.subheader("第三步：运行分析")
        
        if 'fund_data' not in st.session_state or 'cbond_data' not in st.session_state:
            st.markdown('<div class="error-box">❌ 请先在"数据上传"选项卡中上传两个文件</div>', 
                       unsafe_allow_html=True)
            return
        
        if st.button("▶️ 点击开始分析", use_container_width=True, type="primary"):
            try:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Step 1: Load data
                status_text.text("⏳ Step 1/6: 正在加载和验证数据...")
                progress_bar.progress(10)
                
                data_loader = DataLoader()
                fund_df = pd.read_csv(BytesIO(st.session_state['fund_data']))
                cbond_df = pd.read_csv(BytesIO(st.session_state['cbond_data']))
                
                fund_df = data_loader.load_fund_data(fund_df)
                cbond_df = data_loader.load_cbond_data(cbond_df)
                
                st.markdown('<div class="success-box">✅ 数据加载完成</div>', 
                           unsafe_allow_html=True)
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("基金数量", fund_df['fund_id'].nunique())
                with col2:
                    st.metric("交易日数", fund_df['date'].nunique())
                with col3:
                    st.metric("缺失值", fund_df['nav_return'].isna().sum())
                with col4:
                    st.metric("总数据行", len(fund_df))
                
                # Step 2: PCA
                status_text.text("⏳ Step 2/6: 正在执行PCA分析...")
                progress_bar.progress(30)
                
                pca_model = PCAModel(n_components=st.session_state.n_components)
                cbond_pca, pca_info = pca_model.fit_transform(cbond_df)
                # include scaler in pca_info for optimizer
                pca_info['scaler'] = pca_model.scaler
                
                st.markdown('<div class="success-box">✅ PCA分析完成</div>', 
                           unsafe_allow_html=True)
                
                pca_display = pd.DataFrame({
                    '主成分': [f'PC{i+1}' for i in range(len(pca_info['variance_ratio']))],
                    '方差比例': [f"{v*100:.2f}%" for v in pca_info['variance_ratio']],
                    '累计比例': [f"{c*100:.2f}%" for c in pca_info['cumsum_ratio']]
                })
                st.dataframe(pca_display, use_container_width=True)
                
                # Step 3: Optimization
                status_text.text("⏳ Step 3/6: 正在优化期限权重...")
                progress_bar.progress(50)
                
                optimizer = WeightOptimizer(
                    window_size=st.session_state.window_size,
                    min_leverage=st.session_state.min_leverage,
                    max_leverage=st.session_state.max_leverage,
                    lambda_reg=st.session_state.lambda_reg,
                    target_leverage=st.session_state.target_leverage,
                    alpha=st.session_state.alpha,
                    beta=st.session_state.beta
                )
                
                position_df = optimizer.optimize_all_funds(fund_df, cbond_pca, pca_info, cbond_df=cbond_df)
                # map R2 for compatibility
                if 'R2_reconstruction' in position_df.columns:
                    position_df['R2'] = position_df['R2_reconstruction'].fillna(position_df['R2_factor'])
                else:
                    position_df['R2'] = position_df['R2_factor']
                
                st.markdown('<div class="success-box">✅ 权重优化完成</div>', 
                           unsafe_allow_html=True)
                
                # Step 4: Duration
                status_text.text("⏳ Step 4/6: 正在计算基金久期...")
                progress_bar.progress(65)
                
                duration_calc = DurationCalculator(
                    duration_mapping=st.session_state.duration_mapping
                )
                duration_df = duration_calc.calculate_all_durations(position_df)
                
                st.markdown('<div class="success-box">✅ 久期计算完成</div>', 
                           unsafe_allow_html=True)
                
                # Step 5: Validation
                status_text.text("⏳ Step 5/6: 正在检验模型质量...")
                progress_bar.progress(80)
                
                validator = ModelValidator()
                quality_df = validator.calculate_quality_metrics(position_df)
                warnings_df = validator.detect_anomalies(position_df, duration_df)
                
                st.markdown('<div class="success-box">✅ 模型检验完成</div>', 
                           unsafe_allow_html=True)
                
                # Step 6: Save
                status_text.text("⏳ Step 6/6: 正在保存输出文件...")
                progress_bar.progress(95)
                
                setup_output_directory()
                save_results({
                    'duration': duration_df,
                    'position': position_df,
                    'quality': quality_df,
                    'warnings': warnings_df,
                    'pca_info': pca_info,
                    'factors': cbond_pca
                })
                
                st.session_state.results = {
                    'duration': duration_df,
                    'position': position_df,
                    'quality': quality_df,
                    'warnings': warnings_df,
                    'pca_info': pca_info,
                    'factors': cbond_pca,
                    'fund_df': fund_df,
                    'cbond_df': cbond_df
                }
                st.session_state.analysis_done = True
                
                progress_bar.progress(100)
                status_text.text("✅ 分析完成！")
                st.markdown('<div class="success-box">✅ 所有输出文件已保存到 output/ 目录</div>', 
                           unsafe_allow_html=True)
                
            except Exception as e:
                st.markdown(f'<div class="error-box">❌ 错误：{str(e)}</div>', 
                           unsafe_allow_html=True)
                st.error(f"详细信息：{str(e)}")
                import traceback
                with st.expander("查看完整错误堆栈"):
                    st.code(traceback.format_exc())
    
    with tab4:
        st.subheader("第四步：结果查看")
        
        if not st.session_state.analysis_done or st.session_state.results is None:
            st.markdown('<div class="warning-box">⚠️ 请先完成分析</div>', 
                       unsafe_allow_html=True)
            return
        
        results = st.session_state.results
        
        result_tab1, result_tab2, result_tab3, result_tab4 = st.tabs(
            ["📋 基金列表", "📈 单基金分析", "⚠️ 异常警告", "📊 模型质量"]
        )
        
        with result_tab1:
            st.subheader("基金期限配置与久期统计")
            
            quality_df = results['quality']
            duration_df = results['duration']
            
            latest_duration = duration_df.sort_values('date').groupby('fund_id').tail(1)
            
            display_df = quality_df.merge(
                latest_duration[['fund_id', 'bond_duration', 'nav_duration', 'total_position']],
                on='fund_id',
                how='left'
            )
            
            display_df = display_df[[
                'fund_id', 'average_R2', 'minimum_R2',
                'bond_duration', 'nav_duration', 'total_position'
            ]].copy()
            
            display_df.columns = ['基金代码', '平均R²', '最小R²', 
                                 '债券久期', '净值久期', '总仓位']
            
            st.dataframe(display_df, use_container_width=True)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("平均R²", f"{quality_df['average_R2'].mean():.4f}")
            with col2:
                st.metric("基金总数", len(quality_df))
            with col3:
                low_r2 = (quality_df['average_R2'] < 0.5).sum()
                st.metric("低R²基金", low_r2)
            with col4:
                high_lev = (quality_df['max_leverage'] > 1.3).sum()
                st.metric("高杠杆基金", high_lev)
        
        with result_tab2:
            st.subheader("单基金详细分析")
            
            funds = sorted(results['duration']['fund_id'].unique())
            selected_fund = st.selectbox("选择基金", funds)
            
            fund_duration = results['duration'][results['duration']['fund_id'] == selected_fund].sort_values('date')
            fund_position = results['position'][results['position']['fund_id'] == selected_fund].sort_values('date')
            
            import plotly.graph_objects as go
            import plotly.express as px
            
            # Duration chart
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fund_duration['date'],
                y=fund_duration['bond_duration'],
                name='债券久期',
                mode='lines',
                line=dict(color='blue', width=2)
            ))
            fig.add_trace(go.Scatter(
                x=fund_duration['date'],
                y=fund_duration['nav_duration'],
                name='净值久期',
                mode='lines',
                line=dict(color='red', width=2)
            ))
            fig.update_layout(title=f"基金{selected_fund}久期走势", height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Term structure
            term_columns = ['0-1Y', '1-3Y', '3-5Y', '5-7Y', '7-10Y', '10-25Y', '30Y']
            fig2 = go.Figure()
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
            
            for i, term in enumerate(term_columns):
                if term in fund_position.columns:
                    fig2.add_trace(go.Scatter(
                        x=fund_position['date'],
                        y=fund_position[term],
                        name=term,
                        mode='lines',
                        stackgroup='one'
                    ))
            
            fig2.update_layout(title=f"基金{selected_fund}期限配置", height=400)
            st.plotly_chart(fig2, use_container_width=True)
            
            # Metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("平均债券久期", f"{fund_duration['bond_duration'].mean():.2f}年")
            with col2:
                st.metric("最新总仓位", f"{fund_duration.iloc[-1]['total_position']:.2%}")
            with col3:
                st.metric("平均R²", f"{fund_duration['R2'].mean():.4f}")
            with col4:
                st.metric("最小R²", f"{fund_duration['R2'].min():.4f}")
        
        with result_tab3:
            st.subheader("异常警告列表")
            
            warnings_df = results['warnings']
            
            if len(warnings_df) == 0:
                st.info("✅ 未发现异常")
            else:
                for warn_type in warnings_df['warning_type'].unique():
                    warn_data = warnings_df[warnings_df['warning_type'] == warn_type]
                    st.write(f"**{warn_type}** ({len(warn_data)}条）")
                    st.dataframe(warn_data[['date', 'fund_id', 'warning_detail']], use_container_width=True)
        
        with result_tab4:
            st.subheader("模型质量分析")
            
            quality_df = results['quality']
            
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("平均R²", f"{quality_df['average_R2'].mean():.4f}")
            with col2:
                st.metric("中位数R²", f"{quality_df['average_R2'].median():.4f}")
            with col3:
                st.metric("最大R²", f"{quality_df['average_R2'].max():.4f}")
            with col4:
                st.metric("最小R²", f"{quality_df['average_R2'].min():.4f}")
            with col5:
                st.metric("标准差", f"{quality_df['average_R2'].std():.4f}")
            
            import plotly.express as px
            fig = px.histogram(quality_df, x='average_R2', nbins=30, title='R²分布')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        st.write("**下载结果文件：**")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            csv = results['duration'].to_csv(index=False)
            st.download_button("📥 久期数据", csv, "fund_duration_daily.csv", "text/csv")
        with col2:
            csv = results['position'].to_csv(index=False)
            st.download_button("📥 期限配置", csv, "fund_position_daily.csv", "text/csv")
        with col3:
            csv = results['quality'].to_csv(index=False)
            st.download_button("📥 质量指标", csv, "model_quality.csv", "text/csv")
        with col4:
            csv = results['warnings'].to_csv(index=False)
            st.download_button("📥 警告列表", csv, "warning_list.csv", "text/csv")

if __name__ == "__main__":
    main()

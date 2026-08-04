import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import os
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
    """Initialize Streamlit session state variables"""
    if 'analysis_done' not in st.session_state:
        st.session_state.analysis_done = False
    if 'results' not in st.session_state:
        st.session_state.results = None
    if 'selected_fund' not in st.session_state:
        st.session_state.selected_fund = None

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
            fund_file = st.file_uploader(
                "选择基金净值文件（CSV）",
                type=["csv"],
                key="fund_file",
                help="文件格式：date, fund_id, nav_return"
            )
        
        with col2:
            st.info("📊 中债期限指数")
            cbond_file = st.file_uploader(
                "选择中债期限指数文件（CSV）",
                type=["csv"],
                key="cbond_file",
                help="文件格式：date, 0-1Y, 1-3Y, 3-5Y, 5-7Y, 7-10Y, 10-25Y, 30Y"
            )
        
        # Store uploaded files in session state
        if fund_file and cbond_file:
            st.session_state.fund_file = fund_file
            st.session_state.cbond_file = cbond_file
            st.markdown('<div class="success-box">✅ 两个文件已成功上传</div>', 
                       unsafe_allow_html=True)
    
    with tab2:
        st.subheader("第二步：调整参数设置")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info("🔧 滚动窗口")
            window_size = st.slider(
                "滚动窗口大小（交易日）",
                min_value=20,
                max_value=250,
                value=60,
                step=5,
                help="用于期限权重估计的历史数据长度"
            )
            st.session_state.window_size = window_size
            
            st.info("🧮 PCA参数")
            n_components = st.slider(
                "PCA因子数量",
                min_value=2,
                max_value=7,
                value=4,
                step=1,
                help="保留的主成分数量"
            )
            st.session_state.n_components = n_components
        
        with col2:
            st.info("📊 债券仓位限制")
            min_leverage = st.slider(
                "最低债券仓位（%）",
                min_value=50,
                max_value=100,
                value=80,
                step=5,
                help="允许的最小杠杆比例"
            ) / 100
            st.session_state.min_leverage = min_leverage
            
            max_leverage = st.slider(
                "最高债券仓位（%）",
                min_value=100,
                max_value=200,
                value=140,
                step=5,
                help="允许的最大杠杆比例"
            ) / 100
            st.session_state.max_leverage = max_leverage
        
        # Duration mapping customization
        with st.expander("⏱️ 自定义期限久期映射（可选）", expanded=False):
            st.write("修改各期限的代表久期值（年）")
            
            col1, col2, col3, col4 = st.columns(4)
            durations = {}
            
            terms = ["0-1Y", "1-3Y", "3-5Y", "5-7Y", "7-10Y", "10-25Y", "30Y"]
            default_durations = [0.5, 2, 4, 6, 8.5, 15, 25]
            
            for i, term in enumerate(terms):
                if i < 4:
                    col = [col1, col2, col3, col4][i]
                else:
                    col = st.columns(4)[i-4]
                
                with col:
                    durations[term] = st.number_input(
                        f"{term}期限",
                        value=float(default_durations[i]),
                        min_value=0.1,
                        max_value=50.0,
                        step=0.5
                    )
            
            st.session_state.duration_mapping = durations
        
        # If duration mapping not set, use defaults
        if 'duration_mapping' not in st.session_state:
            st.session_state.duration_mapping = {
                "0-1Y": 0.5, "1-3Y": 2, "3-5Y": 4, "5-7Y": 6,
                "7-10Y": 8.5, "10-25Y": 15, "30Y": 25
            }
        
        st.markdown("---")
        st.write("**参数总结：**")
        st.write(f"- 滚动窗口：{window_size}交易日")
        st.write(f"- PCA因子：{n_components}个")
        st.write(f"- 债券仓位：{min_leverage*100:.0f}% - {max_leverage*100:.0f}%")
    
    with tab3:
        st.subheader("第三步：运行分析")
        
        if not hasattr(st.session_state, 'fund_file') or not hasattr(st.session_state, 'cbond_file'):
            st.markdown('<div class="error-box">❌ 请先在"数据上传"选项卡中上传两个文件</div>', 
                       unsafe_allow_html=True)
            return
        
        if st.button("▶️ 运行完整分析", key="run_analysis", use_container_width=True):
            try:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Step 1: Load and validate data
                status_text.text("⏳ 正在加载和验证数据...")
                progress_bar.progress(10)
                
                data_loader = DataLoader()
                fund_df = pd.read_csv(st.session_state.fund_file)
                cbond_df = pd.read_csv(st.session_state.cbond_file)
                
                fund_df = data_loader.load_fund_data(fund_df)
                cbond_df = data_loader.load_cbond_data(cbond_df)
                
                st.markdown('<div class="success-box">✅ 数据加载完成</div>', 
                           unsafe_allow_html=True)
                
                # Show data summary
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("基金数量", fund_df['fund_id'].nunique())
                with col2:
                    st.metric("交易日数量", fund_df['date'].nunique())
                with col3:
                    st.metric("缺失值", fund_df['nav_return'].isna().sum())
                with col4:
                    st.metric("数据行数", len(fund_df))
                
                # Step 2: PCA analysis
                status_text.text("⏳ 正在执行PCA分析...")
                progress_bar.progress(30)
                
                pca_model = PCAModel(n_components=st.session_state.n_components)
                cbond_pca, pca_info = pca_model.fit_transform(cbond_df)
                
                st.markdown('<div class="success-box">✅ PCA分析完成</div>', 
                           unsafe_allow_html=True)
                
                # Show PCA summary
                st.write("**PCA方差解释比例：**")
                variance_df = pd.DataFrame({
                    '主成分': [f'PC{i+1}' for i in range(len(pca_info['variance_ratio']))],
                    '方差比例': [f"{v*100:.2f}%" for v in pca_info['variance_ratio']],
                    '累计比例': [f"{c*100:.2f}%" for c in pca_info['cumsum_ratio']]
                })
                st.dataframe(variance_df, use_container_width=True)
                
                # Step 3: Weight optimization
                status_text.text("⏳ 正在优化期限权重...")
                progress_bar.progress(60)
                
                optimizer = WeightOptimizer(
                    window_size=st.session_state.window_size,
                    min_leverage=st.session_state.min_leverage,
                    max_leverage=st.session_state.max_leverage
                )
                
                position_df = optimizer.optimize_all_funds(
                    fund_df, 
                    cbond_df
                )
                
                st.markdown('<div class="success-box">✅ 权重优化完成</div>', 
                           unsafe_allow_html=True)
                
                # Step 4: Duration calculation
                status_text.text("⏳ 正在计算基金久期...")
                progress_bar.progress(80)
                
                duration_calc = DurationCalculator(
                    duration_mapping=st.session_state.duration_mapping
                )
                duration_df = duration_calc.calculate_all_durations(position_df)
                
                st.markdown('<div class="success-box">✅ 久期计算完成</div>', 
                           unsafe_allow_html=True)
                
                # Step 5: Model validation
                status_text.text("⏳ 正在检验模型质量...")
                progress_bar.progress(90)
                
                validator = ModelValidator()
                quality_df = validator.calculate_quality_metrics(position_df)
                warnings_df = validator.detect_anomalies(position_df, duration_df)
                
                st.markdown('<div class="success-box">✅ 模型检验完成</div>', 
                           unsafe_allow_html=True)
                
                # Step 6: Save results
                status_text.text("⏳ 正在保存输出文件...")
                progress_bar.progress(95)
                
                setup_output_directory()
                save_results({
                    'duration': duration_df,
                    'position': position_df,
                    'quality': quality_df,
                    'warnings': warnings_df,
                    'pca_info': pca_info
                })
                
                # Store results in session state
                st.session_state.results = {
                    'duration': duration_df,
                    'position': position_df,
                    'quality': quality_df,
                    'warnings': warnings_df,
                    'pca_info': pca_info,
                    'fund_df': fund_df,
                    'cbond_df': cbond_df
                }
                st.session_state.analysis_done = True
                
                progress_bar.progress(100)
                status_text.text("✅ 分析完成！")
                
                st.markdown('<div class="success-box">✅ 所有输出文件已保存到output/目录</div>', 
                           unsafe_allow_html=True)
                
            except Exception as e:
                st.markdown(f'<div class="error-box">❌ 分析失败：{str(e)}</div>', 
                           unsafe_allow_html=True)
                st.error(f"详细错误信息：{str(e)}")
    
    with tab4:
        st.subheader("第四步：结果查看")
        
        if not st.session_state.analysis_done or st.session_state.results is None:
            st.markdown('<div class="warning-box">⚠️ 请先在"运行分析"选项卡中完成分析</div>', 
                       unsafe_allow_html=True)
            return
        
        results = st.session_state.results
        
        # Results overview tabs
        result_tab1, result_tab2, result_tab3, result_tab4 = st.tabs(
            ["📋 基金列表", "📈 单基金分析", "⚠️ 异常警告", "📊 模型质量"]
        )
        
        with result_tab1:
            st.subheader("基金期限配置与久期统计")
            
            quality_df = results['quality']
            duration_df = results['duration']
            
            # Get latest data for each fund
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
            
            # Format numeric columns
            for col in ['平均R²', '最小R²', '债券久期', '净值久期', '总仓位']:
                display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
            
            st.dataframe(display_df, use_container_width=True)
            
            # Summary statistics
            st.write("**统计汇总：**")
            col1, col2, col3, col4 = st.columns(4)
            
            avg_r2 = quality_df['average_R2'].mean()
            with col1:
                st.metric("平均R²", f"{avg_r2:.4f}")
            
            with col2:
                st.metric("基金总数", len(quality_df))
            
            with col3:
                low_r2_count = (quality_df['average_R2'] < 0.5).sum()
                st.metric("低R²基金数", low_r2_count)
            
            with col4:
                high_leverage = (quality_df['max_leverage'] > 1.3).sum()
                st.metric("高杠杆基金数", high_leverage)
        
        with result_tab2:
            st.subheader("单基金详细分析")
            
            duration_df = results['duration']
            position_df = results['position']
            
            # Fund selector
            funds = sorted(duration_df['fund_id'].unique())
            selected_fund = st.selectbox("选择基金", funds, key="fund_selector")
            
            fund_duration = duration_df[duration_df['fund_id'] == selected_fund].sort_values('date')
            fund_position = position_df[position_df['fund_id'] == selected_fund].sort_values('date')
            
            # Duration trend chart
            st.write("**久期走势图**")
            
            import plotly.graph_objects as go
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fund_duration['date'],
                y=fund_duration['bond_duration'],
                name='债券组合久期',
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
            
            fig.update_layout(
                title=f"基金 {selected_fund} 久期走势",
                xaxis_title="日期",
                yaxis_title="久期（年）",
                hovermode='x unified',
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Term structure stacked area chart
            st.write("**期限配置变化（堆叠图）**")
            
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
                        stackgroup='one',
                        fillcolor=colors[i % len(colors)]
                    ))
            
            fig2.update_layout(
                title=f"基金 {selected_fund} 期限配置变化",
                xaxis_title="日期",
                yaxis_title="权重",
                hovermode='x unified',
                height=400
            )
            st.plotly_chart(fig2, use_container_width=True)
            
            # Key metrics
            st.write("**关键指标**")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("平均债券久期", f"{fund_duration['bond_duration'].mean():.2f}年")
            with col2:
                st.metric("最新总仓位", f"{fund_duration.iloc[-1]['total_position']:.2%}")
            with col3:
                st.metric("平均R²", f"{fund_duration['R2'].mean():.4f}")
            with col4:
                st.metric("最小R²", f"{fund_duration['R2'].min():.4f}")
            
            # Detailed data table
            with st.expander("查看详细数据", expanded=False):
                display_cols = ['date', 'bond_duration', 'nav_duration', 'total_position', 'R2']
                st.dataframe(
                    fund_duration[display_cols],
                    use_container_width=True
                )
        
        with result_tab3:
            st.subheader("异常警告列表")
            
            warnings_df = results['warnings']
            
            if len(warnings_df) == 0:
                st.info("✅ 未发现异常情况")
            else:
                # Group warnings by type
                warning_types = warnings_df['warning_type'].unique()
                
                for warn_type in warning_types:
                    warn_data = warnings_df[warnings_df['warning_type'] == warn_type]
                    
                    st.write(f"**{warn_type}** ({len(warn_data)}条）")
                    st.dataframe(
                        warn_data[['date', 'fund_id', 'warning_detail']],
                        use_container_width=True
                    )
        
        with result_tab4:
            st.subheader("模型质量分析")
            
            quality_df = results['quality']
            
            # R² distribution
            st.write("**R²分布统计**")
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
            
            # R² histogram
            import plotly.express as px
            
            fig = px.histogram(
                quality_df,
                x='average_R2',
                nbins=30,
                title='基金平均R²分布',
                labels={'average_R2': 'R²值'},
                color_discrete_sequence=['#1f77b4']
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Quality metrics table
            st.write("**质量指标详表**")
            st.dataframe(quality_df, use_container_width=True)
        
        # Download button
        st.markdown("---")
        st.write("**下载结果文件**")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            csv = results['duration'].to_csv(index=False)
            st.download_button(
                "📥 久期数据",
                csv,
                "fund_duration_daily.csv",
                "text/csv"
            )
        
        with col2:
            csv = results['position'].to_csv(index=False)
            st.download_button(
                "📥 期限配置",
                csv,
                "fund_position_daily.csv",
                "text/csv"
            )
        
        with col3:
            csv = results['quality'].to_csv(index=False)
            st.download_button(
                "📥 质量指标",
                csv,
                "model_quality.csv",
                "text/csv"
            )
        
        with col4:
            csv = results['warnings'].to_csv(index=False)
            st.download_button(
                "📥 警告列表",
                csv,
                "warning_list.csv",
                "text/csv"
            )
        
        with col5:
            st.info("✅ 所有文件已保存到 output/ 目录")

if __name__ == "__main__":
    main()

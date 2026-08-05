# bond_duration_model

> 利率债基金日度久期估算系统（中文说明）

简介
----
本仓库实现了一个用于估算利率债基金（日度）久期的工具链：
- 使用中债期限指数与基金净值/收益率数据；
- 在滚动窗口内通过最小二乘法优化各期限权重；
- 根据期限-久期映射计算债券组合久期与净值久期；
- 提供模型质量检验（R²等）与异常检测（高杠杆、极端权重等）；
- 提供 Streamlit 前端界面，便于交互式运行与结果可视化。

快速开始
--------
1. 克隆仓库并进入目录：

   git clone https://github.com/vansto-ai/bond_duration_model.git
   cd bond_duration_model

2. 安装依赖（建议使用虚拟环境）：

   pip install -r requirements.txt

3. 运行 Streamlit 应用：

   streamlit run app.py

4. 在网页中上传两份 CSV：
   - 基金数据：包含列 date, fund_id, nav 或 nav_return
   - 中债数据：包含列 date, 0-1Y, 1-3Y, 3-5Y, 5-7Y, 7-10Y, 10-25Y, 30Y

文件说明
-------
- app.py：Streamlit 前端，负责界面交互与流程编排（数据加载 -> PCA -> 优化 -> 久期计算 -> 验证 -> 保存）。
- modules/
  - data_loader.py：数据清洗与验证工具。
  - pca_model.py：PCA 主成分分析模块。
  - optimizer.py：基于滑动窗口的期限权重优化器。
  - duration.py：久期计算（债券久期与净值久期）。
  - validation.py：模型质量计算与异常检测。
  - utils.py：输出与文件保存等工具函数。

注意事项
-------
- 自动化注释已添加为帮助初学者理解代码，但业务细节（例如为何选用某些阈值）需要人工审核与补充。 
- 建议在新分支（add-zh-comments）上 review 并在合并到生产分支前进行人工校验。



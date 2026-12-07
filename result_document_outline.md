### 结果整理存档指南

1. 使用英语输出结果，不要自动换行，一段写完再换行开启新一段。

2. 需要包括main分支下png-copy文件夹内所有的png文件，在分析时要说明这些图表的图例和传达出的变化趋势。

3. 根据这些png文件的名字，依次在整个仓库中搜索包含同名图片的分支，并读取分支中的README文件和JSON文件，了解实验数据的细节。

4. 按如下的提纲整理实验结果：
   
   - 一段简要的总括性实验说明（可以参考Agrawal那篇pdf中`7. Computational Study`到`7.1 Robustness of Algorithm 1`之间这段的内容）
   - 合成数据实验的结果
     - 正态数据的合成方式（例如$d=2,10,50$，$N=10$，$k_t=K=5$等）
     - MNL、MDM和MMM在正态数据下的实验结果分析
   - 不同合成数据对算法遗憾的影响
     - 限定$d=2$时三种不同数据的合成方式（Gaussian不用赘述，主要叙述Signed exponential和Uniform）
     - 解读combined_signed.png所蕴含的算法遗憾结果
     - 解读beta_price_trajectories_signed.png所蕴含的价格敏感度$\beta_t$随时间步T的变化和定价误差$|p_t-p_t^*|$随时间步T的变化。
   - 真实数据实验的结果
     - UCI数据的原始csv格式中各个字段的含义，以及我们的研究如何对其进行重构（目的是便于算法输入）
     - 解读uci_regret_two_panel.png所蕴含的算法遗憾结果

5. 将结果保存为tex文档，确保使用UTF-8编码，尽量减少\newcommand的使用（尤其是关于插入图片的命令），保存在main分支的根目录下。



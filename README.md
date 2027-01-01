# BiLSTM-PPO Scheduling (PCSF)

本项目使用 VMD、CNN、注意力机制和双向 LSTM 预测算力负载，并在 Gymnasium 环境中比较边云任务调度策略。

## 安装和运行示例

在仓库根目录使用 Python 3.13。建议在虚拟环境中安装 [requirements.txt](requirements.txt) 中列出的依赖。

```sh
python -m pip install -r requirements.txt
python make_demo_data.py
python -X utf8 VMD-CNN-Attention-Bi-LSTM_train.py --epochs 1
```

[示例脚本](make_demo_data.py) 以固定种子 42 生成 800 个、每隔 60 秒采样一次的合成数据点，便于重复获得相同的示例 CSV。若 `workload_aggregated_60s.csv` 已存在，脚本会退出并保留原文件。训练将模型及归一化器 `scaler.pkl` 写入 `models/`，并将评估指标和图表写入 `results/`。评估指标表为 `evaluation_metrics.csv`，逐轮训练记录为 `training_history.csv`，图表以 PNG 文件写入结果目录。也可用 `--model-dir` 和 `--result-dir` 分别指定模型目录和结果目录。去掉 `--epochs 1` 可使用默认训练轮数。

使用自有数据时，通过 `--data` 指定 CSV。数据需要包含用于排序的 `time_window` 列及数值型 `normalized_workload` 列。默认 VMD 配置需要至少 500 个训练数据点作为缓冲，并需要足够的测试数据点生成预测序列。

## 调度环境

调度环境的观测、动作和回合行为如下。
调度环境使用 13 个离散动作：0–3 将待处理或排队任务分配到对应节点，4–7 请求向对应节点迁移任务，8–11 请求重载到对应节点，12 表示等待。
环境观测是长度为 25 的 `float32` 向量，依次包含节点容量、负载、队列计数、待处理任务属性、负载预测、空闲时间近似值、负载均衡度、完成比例和回合时间进度。
创建调度环境时可通过 `use_predictor=False` 关闭负载预测。启用预测时，可用 `predictor_model_path` 和 `predictor_scaler_path` 指定模型与归一化器路径；默认路径加载失败时环境会关闭预测模块。
调用 `reset(seed=..., options=...)` 可设置回合随机种子，并通过 `options["history_data"]` 提供预测器预热负载历史。
调度环境的 `max_steps` 默认取 `Config.MAX_TIME_HORIZON`，且必须至少为 1。达到步数上限时，`step` 将回合标记为 terminated。
每步结束后，若没有待处理任务且活跃任务数低于上限，环境会以 0.6 的概率生成一个新任务。等待动作将待处理任务放入有界等待队列，队列容量由 `Config.MAX_QUEUE_LENGTH` 决定。
迁移动作最多选择迁移次数少于 2 的活跃任务。卸载优先从负载较高的非目标节点选择剩余工作量最大的任务；重载只考虑节点 1、2、3 上进度超过 70% 的任务。

## 对比实验

预测和调度对比均通过 [baseline_comparison_v3.py](baseline_comparison_v3.py) 运行。

负载预测器的实现见 [predictor.py](predictor.py)。

调度环境和策略实现分别见 [scheduling_env_v3.py](scheduling_env_v3.py) 和 [scheduler_agent_v3.py](scheduler_agent_v3.py)。

```sh
python -X utf8 baseline_comparison_v3.py --experiment prediction
python -X utf8 baseline_comparison_v3.py --experiment scheduling
```

预测对比默认读取 `models/best_model.h5`，请先准备训练生成的检查点，可用 `--model` 指定其他检查点，用 `--data` 指定预测对比的输入 CSV。逐时间窗预测保存在 `results/prediction_baselines/prediction_timeseries.csv`，某个模型未覆盖的时间窗在该模型列中留空。各模型的 RMSE、MAE 和 MAPE 保存在同目录的 `prediction_metrics.csv`，对比图表以 SVG 文件写入该目录。

调度对比会在缺少对应策略时训练策略，已有检查点会被复用。可用 `--experiment group1` 或 `--experiment group2` 单独运行一组。`group1` 比较随机、贪婪、仅本地、仅边缘和带预测的 PPO。`group2` 比较带预测的 PPO、不带预测的 PPO 和不带预测的 DQN。`--episodes` 控制每个策略的评估回合数，默认值为 5。调度汇总默认保存在 `results/scheduling_results_v3/`，每组生成 `group1_results` 或 `group2_results` 对应的 CSV 和 JSON 文件。`--timesteps` 控制没有可用检查点时的调度训练步数预算，默认值为 20000。可用 `--policy-dir` 指定调度策略检查点的读写目录，默认是 `models/`。可用 `--evaluation-seed` 设置调度评估的任务到达随机种子。调度实验支持 `--no-progress` 关闭训练进度条，适用于日志输出场景。可用 `--result-dir` 指定对比实验的结果目录。用 `--help` 查看数据、模型路径及实验参数。

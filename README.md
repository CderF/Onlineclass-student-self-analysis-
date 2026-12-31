# 智能课堂学生自主分析系统 (Online Class Student Self-Analysis System)

🚀 **基于 PyQt5 + qfluentwidgets + YOLO26 + MediaPipe FaceMesh 的跨平台桌面级学生课堂专注度与注意力实时监控及统计分析系统**。

本项目从学术前沿教学与人机交互逻辑出发，将几何表情特征算子与多模态时序深度融合。通过轻量级的摄像头画面采集，在保障用户隐私的前提下，实时监测学生的专注度、疲劳度与课堂行为。

---

## 🌟 核心技术亮点与架构设计

### 1. 双通道多模态特征融合检测
系统摒弃了传统的单模型检测方案，采用 **MediaPipe 几何点位计算** 与 **YOLO26-micro 卷积特征分类** 双通道协同工作的架构：
*   **MediaPipe 通道**：实时提取面部 478 个三维面部网格关键点（Face Mesh），获取高精度的眼睛睁合度（EAR）与张嘴度（MAR）；同时，通过最具代表性的 6 个特征点与 OpenCV 的 PnP 算法映射三维头部姿态。
*   **表情通道**：用 FaceMesh 的虹膜与嘴部关键点把人脸 **对齐到固定模板**，送入轻量级表情分类器（约 53 万参数），实时得到困惑、分心、愉悦、中性 4 类的概率分布。

### 2. 精细化三维头部姿态估计 (PnP Solver)
利用 OpenCV 的 `solvePnP` 迭代算法，将 2D 像素坐标与 3D 面部通用几何模型进行映射。
*   **欧拉角解算**：实时获取头部 Pitch（俯仰角）、Yaw（偏航角）和 Roll（翻滚角）。
*   **物理直觉规范化**：针对欧拉角计算中常见的万向节死锁与角度跳变问题，算法强制限制旋转区间在人类生理极限（$-90^\circ$ 至 $+90^\circ$）内。

### 3. 自适应基准校准系统 (Adaptive Median Calibration)
由于摄像头摆放位置、学生坐姿和桌椅高度因人而异，硬编码的角度阈值往往导致极高的误报率。
*   系统启动后进入 **3秒自适应校准期**，在校准期内累计学生的 Pitch 和 Yaw 角度值。
*   校准结束时，利用 **中位数（Median）物理滤波** 锁定每个学生专属的"正视屏幕基准线"，彻底消除单帧极值或眨眼离群值对基准线的影响。后续监测均以此基准线为参考系进行相对姿态判定。

### 4. 前向特征拦截与时序平滑评分引擎
*   **前向特征拦截 (Pre-inference Masking)**：当 MediaPipe 几何算子检测到学生处于打哈欠（$\text{MAR} > 0.65$）或长闭眼（连续闭眼 $> 2$秒）时，系统启动拦截机制，主动置换 YOLO 输出的表情标签为 `Yawning` 或 `ClosedEyes`，优先级覆盖原始分类结果。
*   **双重时间滑动窗平滑**：
    *   **微观平滑（3秒）**：对表情概率矢量进行均值平滑，消除逐帧抖动。
    *   **宏观追踪（60秒）**：使用 60 秒时序队列缓存决断状态，保障评分指标的连续与稳定。
*   **多维疲劳综合指数 (Fatigue Index)**：根据现代教学文献模型，综合 PERCLOS（眼睑闭合时间比例）、眨眼频率、打哈欠频率及点头频率动态加权计算疲劳度，当疲劳度超过阈值时自动触发视觉与听觉警报。

### 5. 智能行为退化与惯性冗余逻辑
针对学生特有的课堂行为（如"低头记笔记"与"低头玩手机/走神"的区分，以及"短暂遮挡"与"离席"的区分），系统设计了复杂的退化矩阵：
*   **低头判定矩阵**：连续低头（$\Delta\text{Pitch} < -15.0^\circ$）超过 15 秒时：
    *   若低头前学生专注度分数 $\ge 60$ 分，系统判定其处于 **TAKING NOTES (记笔记)** 专注状态，不予扣分；
    *   若低头前分数 $< 60$ 分，系统判定为 **DISTRACTED (分心)** 状态，并以超时时间的二次方曲线（$\Delta t^2 \times 0.2$）进行非线性扣分惩罚，并触发异步多模态警报。
*   **面部丢失（离席/遮挡）退化**：面部信息丢失时：
    *   **惯性缓冲保护**：若丢失前最后 1 秒学生基本处于低头状态，视为"低头后脸被挡住"，提供 **5秒的惯性冗余**。在 5 秒内依然记为记笔记状态，不扣分，数据平滑填充；之后丢失前分数 $\ge 60$ 分的继续记为记笔记，否则按异常扣分；
    *   **短时离席曲线**：若丢失前没有低头，系统在 120 秒内套用 **三次方收敛衰减曲线**，呈现"先缓后急"的扣分效应，直观反映离席时间越长惩罚越严重的物理规律；
    *   **长时离席判定**：超过 120 秒，无论丢失前是否低头，状态彻底退化为 **ABSENT**，分数归零，并发出高频离席警报。

---

## 🛠 系统工作流与架构图

### 1. 多模态数据融合与状态评估流
```mermaid
flowchart TD
    A[摄像头视频帧] --> B[MediaPipe FaceMesh]
    B -->|478 关键点| C[几何算子计算]
    C -->|计算 EAR / MAR| D[闭眼/打哈欠判定]
    C -->|PnP 姿态解算| E[头部 Pitch/Yaw/Roll]
    B -->|虹膜与嘴部关键点| F[人脸对齐到模板]
    F --> G[YOLO26-micro 表情识别]
    G -->|4 类概率| H{前向特征拦截机制}
    D -->|闭眼/哈欠信号| H
    H -->|平滑/置换修正| I[3秒微观滑动窗平滑]
    I --> J[多模态状态融合决策]
    E -->|自适应基准差值| J
    J -->|认知状态判定| K[60秒宏观时序队列]
    K --> L[专注度评分引擎 & 状态退化矩阵]
    L -->|实时分数 & 预警信号| M[PyQt 主界面更新]
```

### 2. 多线程安全交互机制
```mermaid
sequenceDiagram
    participant UI as PyQt 主线程 (MonitorInterface)
    participant Thread as 后台计算线程 (CameraThread)
    participant HW as 摄像头硬件

    UI->>Thread: 1. 实例化 & 启动线程 start()
    activate Thread
    Thread->>HW: 2. 打开视频流 cv2.VideoCapture(0)
    activate HW
    Thread->>UI: 3. 发送状态校准信号 (CALIBRATING)
    Note over Thread: 4. 前 3 秒数据采集，计算中位数基准线
    loop 每帧循环处理
        HW-->>Thread: 读取 BGR 图像帧
        Note over Thread: 5. 运行 MediaPipe + 表情模型推理
        Note over Thread: 6. 专注度评分引擎 & 退化判定
        Thread->>UI: 发送 change_pixmap_signal (RGB QPixmap)
        Thread->>UI: 发送 update_score_signal (Score 0-100)
        Thread->>UI: 发送 update_status_signal (状态文本)
        opt 触发开小差/疲劳/离席预警
            Thread->>UI: 发送 alert_signal (异步警告)
            Note over UI: 弹出非阻塞式 InfoBar 通知 & 播放提示音
        end
    end
    UI->>Thread: 7. 触发关闭/停止指令 stop()
    Thread->>HW: 8. 安全释放摄像头 release()
    deactivate HW
    Thread->>UI: 9. 线程彻底退出信号
    deactivate Thread
```

---

## 📂 项目目录结构说明

```plaintext
self-analysis-system/
├── main.py                 # 应用唯一入口，配置高DPI缩放、主窗体框架与侧边导航
├── requirements.txt        # 核心第三方依赖库列表
├── AGENTS.md               # 面向 AI 协作代理的设计规范与代码风格约束文件
├── README.md               # 本项目系统设计、数学机制与部署说明文档
├── weights/
│   └── micro_noattn_final@128.onnx  # 4 类表情模型 (本地物理存储，不提交 Git)
└── app/
    ├── __init__.py         # 模块包初始化
    ├── camera_thread.py    # QThread 后台计算线程，主导摄像头 IO 与双通道 ML 推理循环
    ├── yolo_inference.py   # 人脸对齐与 4 类表情模型推理（OpenCV 运行 ONNX）
    ├── mediapipe_inference.py # 封装 FaceMesh 计算，包含 PnP 姿态估计、人脸对齐与显示用的人脸框
    ├── attention_rules.py  # 注意力规则与决策评分引擎 (含前向拦截、退化矩阵与非线性扣分)
    └── view/
        ├── __init__.py     # 视图模块初始化
        ├── monitor_interface.py # 实时监控界面，基于 Fluent 组件，集成非阻塞异步 InfoBar
        ├── report_interface.py  # 分析报告页：QWebEngineView 加载本地页面，QWebChannel 读取课程记录
        └── web/            # 报告页的 HTML / CSS / JS 与本地 ECharts（离线，不走 CDN）
```

---

## 🚀 快速开始

### 1. 环境准备 (Mac M1/M2/Intel & Windows)
推荐使用虚拟环境进行管理，以下以 Conda 为例：

```bash
# 1. 创建并激活 Python 3.10 虚拟环境
conda create -n sas-demo python=3.10 -y
conda activate sas-demo

# 2. 安装基础依赖与 GUI 库
pip install PyQt5 qfluentwidgets opencv-python numpy

# 3. 安装深度学习与推理依赖
pip install torch torchvision ultralytics

# 4. 安装 MediaPipe 几何检测器
pip install mediapipe
```

### 2. 权重部署
把 4 类表情模型的 ONNX 文件放到项目根目录的 `weights/` 下，文件名不变：
```bash
mkdir -p weights
cp "Model_Final_result/final_onnx/micro_noattn_final@128.onnx" weights/
```
*注：`.gitignore` 已忽略 `weights/*.onnx` 与 `weights/*.pt`，请避免将模型推送到远程仓库。*

### 3. 运行系统
```bash
python main.py
```
*启动前请确保系统已赋予终端/IDE 摄像头访问权限。若在无摄像头的环境下进行调试，可进入 `app/camera_thread.py` 将 `cv2.VideoCapture(0)` 修改为视频文件路径。*

*同一时间只能运行一个程序（#13）：已在运行时再次启动，会把已打开的窗口调到最前面，新启动的进程随即退出。*

---

## 📊 状态判定机制与数学公式

### 1. 认知状态
表情模型直接输出 4 个认知状态的概率 $P = [p_{\text{Confusion}}, p_{\text{Distraction}}, p_{\text{Happiness}}, p_{\text{Neutral}}]$（困惑、分心、愉悦、中性，在 OL-SFED 上迁移学习得到）。取最近 3 秒概率的平均值，最大的一类作为当前的认知状态：

$$\text{State} = \arg\max_{k} \; \overline{p_k}^{\,(3\,\text{s})}$$

打哈欠（$\text{MAR} > 0.65$）或连续闭眼超过 2 秒的帧，按 $p_{\text{Neutral}} = 1$ 计入平均。

**人脸对齐**：模型只在按固定模板对齐过的人脸上训练过。程序用 FaceMesh 的两眼虹膜中心（468、473）与嘴部中心（61、291、13、14 的平均）做相似变换，对齐到 100×100 的模板，再放大到 128×128、转 RGB、除以 255 后送入模型（`app/yolo_inference.py`）。训练数据是逐张检测、补黑边后取的关键点，程序用跟踪模式、不补边；在未参与训练的 12 人、3,703 张 OL-SFED 原始画面上，两种方式的 macro F1 为 0.9465 与 0.9469，没有差别（2026-12-28，fold2 模型，只用于比较前处理，不代表最终模型的精度）。

### 2. 疲劳度（Fatigue Index）计算
根据教育生理学模型，综合 8 秒滑动窗口内的生物特征：

$$\text{Fatigue} = 0.35 \cdot \text{PERCLOS} + 0.25 \cdot \text{BlinkFreq} + 0.2 \cdot \text{YawnFreq} + 0.2 \cdot \text{NodFreq}$$

结果截断至 $[0, 1]$。当疲劳度超过 $0.38$ 阈值，且距上一次任意警报已超过 60 秒时，触发疲劳警报（认知状态本身不被改写）。

看不到脸时无法计算疲劳度：5 秒内沿用旧值，之后记为空，也不触发疲劳警报；脸回来后重新累计 7.5 秒才有新值。期间参与度分数仍按丢失前的疲劳度计算。

### 3. 基础专注度得分 (Macro Score)
参考 El Maazouzi 等人的评价函数，剔除文本模态后将疲劳项与表情项的权重重新归一化（$\alpha = \frac{0.45}{0.45+0.35} = 0.5625$，$\beta = \frac{0.35}{0.45+0.35} = 0.4375$）：

$$\text{Score}_{\text{macro}} = 0.5625 \cdot \text{Score}_{\text{fatigue}} + 0.4375 \cdot \text{Score}_{\text{emotion}}$$

其中疲劳项与表情项分别为：

$$\text{Score}_{\text{fatigue}} = (1 - \text{Fatigue}) \times 100$$

$$\text{Score}_{\text{emotion}} = \frac{1.0 \cdot N_{\text{Happiness}} + 0.7 \cdot N_{\text{Confusion}} + 0.5 \cdot N_{\text{Neutral}} + 0.1 \cdot N_{\text{Distraction}}}{N_{\text{total}}} \times 100$$

分值沿用 Shen 2022（理解 1、疑惑 0.7、中性 0.5、厌恶 0.1），「愉悦 = 理解」「分心 = 厌恶」是本系统的假设。$N_{\text{Happiness}}, N_{\text{Neutral}}, \ldots, N_{\text{total}}$ 分别表示各认知状态在 60 秒宏观窗口内的帧数计数和总帧数；最终得分取整并截断至 $[0, 100]$。

### 4. 离席三次方衰减公式
当面部完全丢失，且丢失前没有低头（AWAY 状态）时，得分按时间 $t$ 采用三次方曲线进行非线性平滑衰减：

$$\text{Score}(t) = \text{Score}_{\text{before\_absent}} \cdot \left[1 - \left(\frac{t}{120}\right)^3\right], \quad (0 \le t \le 120)$$

当 $t > 120$ 秒时，$\text{Score}(t) = 0$，状态完全退化为 `ABSENT`，触发长时离席警报。

**面部丢失的判定参数**：集中在 `app/attention_rules.py` 的 `FaceLossConfig`，以下为初始值（经验值），实验后调整。比较不同参数时用 `AttentionAnalyzer(FaceLossConfig(...))` 传入，不必改默认值。

| 参数 | 初始值 | 含义 | 其他取值 |
|---|---|---|---|
| `head_down_lookback` | 1.0 秒 | 判断丢失前是否低头时，往回看的时间 | `0`：只看最后一帧 |
| `head_down_ratio` | 0.8 | 这段时间内低头（$\Delta\text{Pitch} < -15^\circ$）的帧占比达到该值，视为低头后脸被挡住，否则视为离席 | `0`：期间低过一次头就算 |
| `hidden_max_seconds` | 120 秒 | 低头后脸被挡住超过该时间，改判为 `ABSENT` | `None`：不设上限 |
| `fatigue_hold` | 5.0 秒 | 看不到脸后疲劳度沿用旧值的时间，之后记为空 | `None`：一直沿用 |

脸回来不足 `head_down_lookback` 秒又消失时（如检测闪现一帧），沿用上一次消失时的判断。

已知局限：低头很快、不到约 0.8 秒脸就消失时，占比达不到 0.8，会被判为离席。

### 5. 问题时段判定（课后报告）
课后对一节课的每秒数据判定三类问题时段（`app/problem_segments.py`，阈值集中在 `ProblemConfig`，以下为初始值，实验后调整）。窗口以每秒为中心，在暂停处截断，不跨暂停：

| 类别 | 判定（逐秒） |
|---|---|
| 理解不足の可能性 | 60 秒窗口内有认知状态的秒数 $\ge 30$，且 $N_{\text{Confusion}} / N_{\text{有认知状态}} \ge 0.4$ |
| 疲労 | 该秒有疲劳指数，且 30 秒窗口内疲劳指数（只计有值的秒）的平均值 $\ge 0.38$（与疲劳警报阈值相同） |
| 注意散漫・離席 | 空间状态为 `distracted` / `hidden_abnormal` / `away` / `absent` 的事件区间（帧级） |

同类时段间隔 $\le 10$ 秒且中间没有暂停则合并；合并后短于 30 秒（注意散漫・離席为 10 秒）的丢弃。

---

## 📤 CSV 导出（实验分析用）

分析报告「記録の管理」页可导出单节课（每行的「CSV」）或全部课程（「すべて CSV で書き出す」）。所选位置下新建文件夹 `self_analysis_export_<日期_时刻>`（单节加 `_session<ID>`），内含五个 CSV（`app/export_csv.py`）：

| 文件 | 一行 | 列 |
|---|---|---|
| `sessions.csv` | 一节课 | `session_id`、`course_name`、`status`、`started_at`、`ended_at`、`listening_seconds`（听课秒数）、`avg_score`、`baseline_pitch`、`baseline_yaw` |
| `samples.csv` | 听课时间轴上的 1 秒 | `session_id`、`course_name`、`t`、`wall_time`、`score`、`fatigue_index`、`cognitive_state`、`spatial_state`、`face_ratio`、`delta_pitch`、`delta_yaw`、`frame_count` |
| `events.csv` | 空间状态区间或警报 | `session_id`、`course_name`、`kind`、`type`、`t_start`、`t_end`、`wall_start` |
| `pauses.csv` | 一次暂停 | `session_id`、`course_name`、`t`、`paused_at`、`resumed_at` |
| `problems.csv` | 一个问题时段（与报告页判定相同） | `session_id`、`course_name`、`category`、`start`、`end`、`duration`、`wall_start`、`wall_end` |

- 长格式，各表按 `session_id` 关联；`t` / `start` / `end` 为听课时间轴上的秒（不含暂停），各列含义同数据库（`docs/adr/0002-session-storage-schema.md`）。
- 墙上时间为 Unix 秒，并附同名 `*_iso` 列（本机时区的 ISO 8601，带时差），用于与外部问卷对齐。`problems.csv` 的墙上时间由所在秒的 `wall_time` 加秒内偏移换算，误差在一帧以内。
- 只含数值与标签，不含任何图像。记录中的课不导出。
- `fatigue_index` 为空表示看不到脸（超过 5 秒）或刚回来还没算出，求平均时应跳过，不要当作 0。
- 编码为 UTF-8 带 BOM、CRLF 换行（Excel 直接打开）。pandas 读取：`pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")`；不加 `float_precision` 时约有一成浮点数末位与写出的值不同。

---

## 📝 开发者规范 (Developer Guidelines)

为保障系统的稳定性与界面流畅度，在修改或扩展本项目时，请严格遵守以下开发规范：
1.  **UI 线程安全性（Critical Constraint）**：
    *   **严禁**在主线程（UI 线程）中进行耗时的 CV 图像处理或 YOLO 推理操作，否则会导致界面卡死。
    *   **严禁**从后台线程直接修改、读写 PyQt UI 控件。所有的跨线程通信、图像传递、弹窗预警，必须通过 `pyqtSignal` 在主线程对应的槽函数中安全执行。
2.  **图像颜色空间转换**：
    *   OpenCV 在读取和处理图像时使用 **BGR** 颜色空间，而 PyQt 显示图像（QImage, QPixmap）前，必须通过 `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` 转换为 **RGB** 空间。
3.  **无阻塞式交互**：
    *   避免在实时摄像头线程运行期间使用 `QMessageBox` 等阻塞式弹窗。项目已完美集成 `qfluentwidgets` 的 `InfoBar` 异步浮动警报机制，可实现平滑的气泡通知而不中断计算循环。
4.  **高 DPI 屏适配**：
    *   系统在 `main.py` 入口处配置了 `Qt.AA_EnableHighDpiScaling` 及 `Qt.HighDpiScaleFactorRoundingPolicy.PassThrough`，支持 4K 等高分屏的高清缩放。设计新 UI 时应优先采用相对布局（QLayout）而非绝对像素坐标。

---

## 🗺 未来规划与待办 (Roadmap)

- [x] **可视化报表深度编写**：报告页采用 Qt + ECharts（`docs/adr/0001-qt-echarts-report.md`），单节课曲线、问题时段高亮、多节课汇总、文字反馈与记录管理已完成（#5–#11，见 `docs/self-analysis-requirements.md`「实现情况」）。
- [ ] **高精度低头识别细化**：利用三维姿态角中的 Pitch 变动结合人脸面部网格纵向收缩比，构建更鲁棒的低头动作辨识分类器。
- [ ] **情绪理解时序特征化**：将基于单帧的浅层特征分类器升级为时序行为识别，分析学生在 5~10 秒内的情绪转变轨迹，迈向长时序细粒度情感计算。
- [ ] **更小模型的量化与微调**：对自建 RAF-DB 数据集训练出的表情模型进行 TensorRT / ONNX / CoreML 量化压缩，使轻量级 CPU 设备也能流畅保持 30FPS+ 的满帧率。

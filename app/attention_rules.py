import time
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class AnalysisResult:
    """单帧分析结果。界面与记录模块都从这里取数据，不要解析 status_text。"""
    score: int  # 参与度分数 0-100
    status_text: str  # 仅用于界面显示（日语），颜色由 spatial_state 决定，不要解析文字
    alert: Optional[Tuple[str, str, str]]  # (类型, 标题, 内容)，无警报时为 None
    has_face: bool
    cognitive_state: Optional[str]  # COGNITIVE_STATES 之一；本帧无表情结果时为 None
    fatigue_index: Optional[float]  # 疲劳指数 0-1；看不到脸超过 FaceLossConfig.fatigue_hold 秒后，到重新算出之前为 None
    spatial_state: str  # normal / head_down / taking_notes / distracted / hidden_notes / hidden_abnormal / away / absent
    delta_pitch: Optional[float]
    delta_yaw: Optional[float]


# 认知状态 = 表情模型的 4 个类别，顺序与模型输出一致（写入数据库，改名需要迁移数据）
COGNITIVE_STATES = ("Confusion", "Distraction", "Happiness", "Neutral")

# 认知状态在界面上的日语显示名（数据中仍保存英文代码）
COGNITIVE_STATE_LABELS_JA = {
    "Confusion": "困惑", "Distraction": "注意散漫（表情）", "Happiness": "喜び", "Neutral": "中立",
}

# 各认知状态在参与度分数表情项中的分值（沿用 Shen 2022：理解 1、疑惑 0.7、中性 0.5、厌恶 0.1）
COGNITIVE_STATE_SCORES = {"Happiness": 1.0, "Confusion": 0.7, "Neutral": 0.5, "Distraction": 0.1}


@dataclass(frozen=True)
class FaceLossConfig:
    """
    看不到脸时的规则参数（#30、#36）。初始值是经验值，调整时只改这里和 README.md「面部丢失的判定参数」。
    比较不同参数时传入 AttentionAnalyzer(config)，不必改默认值。
    """
    # 丢失前最后 head_down_lookback 秒内，低头帧占比 ≥ head_down_ratio 时，视为「低头后脸被挡住」，否则视为离席
    # lookback = 0：只看最后一帧；ratio = 0：期间低过一次头就算
    head_down_lookback: float = 1.0
    head_down_ratio: float = 0.8
    # 低头后脸被挡住超过这个秒数，改判为不在（absent）；None：不设上限
    hidden_max_seconds: Optional[float] = 120.0
    # 看不到脸后，疲劳指数沿用旧值的秒数，超过后输出 None；None：一直沿用旧值
    fatigue_hold: Optional[float] = 5.0


DEFAULT_FACE_LOSS_CONFIG = FaceLossConfig()


class AttentionAnalyzer:
    def __init__(self, face_loss: FaceLossConfig = DEFAULT_FACE_LOSS_CONFIG):
        self.face_loss = face_loss
        # 定义变量：空间姿态与物理规则参数
        self.pitch_history = deque()  # 最近 head_down_lookback 秒有脸帧的俯仰角: (now, delta_pitch)
        self.lost_while_head_down = False  # 本次脸丢失前是否在低头，丢失的瞬间判定一次
        self.face_returned_time = None  # 上一次丢失后脸回来的时刻；还没有丢失过时为 None
        self.PITCH_DOWN_THRESH = -15.0  #低头判定角
        self.HEAD_DOWN_MAX_SECONDS = 15.0  # 超过 15 秒触发弹窗
        self.FACE_NOT_DETECTED_MAX_SECONDS = 120.0 # 超过120秒触发弹窗
        self.head_down_start_time = None  # 用来记录开始低头的那一瞬间的时间戳
        self.score_before_head_down = 100
        self.face_not_detected_time = None #用来记录离开作为的那一瞬间的时间戳
        self.score_before_absent = 100
        self.last_alert_time = 0
        self.eyes_closed_start_time = None  # 用于记录连续闭眼的起始时间
        self.perclos_val = 0.0
        self.fatigue_known = True  # False：长时间看不到脸后，疲劳指数还没有重新算出

        # 多模态融合时间戳滑动窗口（Yolo、MediaPipe疲劳检测）
        self.micro_buffer = deque()  # 3 秒微观表情概率: (now, all_probs_clean)
        self.perclos_buffer = deque()  # 8 秒疲劳特征缓冲: (now, ear, mar, delta_pitch)
        self.macro_buffer = deque()  # 60 秒宏观离散标签: (now, state_label)

    # 虽然利用MediaPipe进行了眨眼 张嘴的检测但是正确率仍不可忽视 需要通过实验来验证
    # 两个不同的人 分别戴眼镜和不戴眼镜 共四种情况 进行眨眼 闭眼 张嘴模拟说话 张嘴模拟打哈欠
    def _calculate_perclos(self) -> float:
        """计算眼睛闭合程度超过80% (EAR < 0.2) 的帧所占的百分比"""
        valid_frames = [item for item in self.perclos_buffer if item[1] is not None]
        if not valid_frames:
            return 0.0
        closed_frames = sum(1 for item in valid_frames if item[1] < 0.2)
        return closed_frames / len(valid_frames)

    def _calculate_blink_freq(self) -> float:
        """计算眨眼频率 (EAR < 0.2 持续 200 毫秒视为一次眨眼，频率为特定动作帧数占所有帧的百分比) （实验判断）"""
        if not self.perclos_buffer:
            return 0.0

        runs = []
        current_run = []
        for item in self.perclos_buffer:
            t, ear, mar, dp = item
            if ear is not None and ear < 0.2:
                if current_run:
                    if t - current_run[-1][0] > 0.25:  # 250ms gap max within a run
                        runs.append(current_run)
                        current_run = []
                current_run.append((t, ear))
            else:
                if current_run:
                    runs.append(current_run)
                    current_run = []
        if current_run:
            runs.append(current_run)

        blink_frames_count = 0
        for run in runs:
            duration = run[-1][0] - run[0][0]
            if duration >= 0.2:  # >= 200 ms
                blink_frames_count += len(run)

        return blink_frames_count / len(self.perclos_buffer)

    def _calculate_yawn_freq(self) -> float:
        """计算打哈欠频率 (MAR > 0.65 持续 2 秒视为打了一次哈欠，频率为特定动作帧数占所有帧的百分比)"""
        if not self.perclos_buffer:
            return 0.0

        runs = []
        current_run = []
        for item in self.perclos_buffer:
            t, ear, mar, dp = item
            if mar is not None and mar > 0.65:
                if current_run:
                    if t - current_run[-1][0] > 0.25:  # 250ms gap max within a run
                        runs.append(current_run)
                        current_run = []
                current_run.append((t, mar))
            else:
                if current_run:
                    runs.append(current_run)
                    current_run = []
        if current_run:
            runs.append(current_run)

        yawn_frames_count = 0
        for run in runs:
            duration = run[-1][0] - run[0][0]
            if duration >= 2.0:  # >= 2.0 seconds
                yawn_frames_count += len(run)

        return yawn_frames_count / len(self.perclos_buffer)

    def _calculate_nodding_freq(self) -> float:
        """计算困倦性点头频率 (每次低头 [delta_pitch < -15] 的间隔不超过 1.5 秒视为困倦性点头)"""
        if not self.perclos_buffer:
            return 0.0

        runs = []
        current_run = []
        for item in self.perclos_buffer:
            t, ear, mar, dp = item
            if dp is not None and dp < self.PITCH_DOWN_THRESH:
                if current_run:
                    if t - current_run[-1][0] > 0.25:  # 250ms gap max within the same head down
                        runs.append(current_run)
                        current_run = []
                current_run.append((t, dp))
            else:
                if current_run:
                    runs.append(current_run)
                    current_run = []
        if current_run:
            runs.append(current_run)

        num_runs = len(runs)
        if num_runs == 0:
            return 0.0

        is_nodding_run = [False] * num_runs
        for i in range(num_runs):
            if i > 0:
                gap_prev = runs[i][0][0] - runs[i-1][-1][0]
                if gap_prev <= 1.5:
                    is_nodding_run[i] = True
                    is_nodding_run[i-1] = True
            if i < num_runs - 1:
                gap_next = runs[i+1][0][0] - runs[i][-1][0]
                if gap_next <= 1.5:
                    is_nodding_run[i] = True
                    is_nodding_run[i+1] = True

        nodding_frames_count = 0
        for i in range(num_runs):
            if is_nodding_run[i]:
                nodding_frames_count += len(runs[i])

        return nodding_frames_count / len(self.perclos_buffer)

    def _was_head_down(self, now: float) -> bool:
        """脸丢失的瞬间调用：丢失前是否在低头"""
        # 脸只闪现了一下（不足 head_down_lookback 秒）：几帧不足以重新判断，沿用上一次丢失时的结论
        if self.face_returned_time is not None and now - self.face_returned_time < self.face_loss.head_down_lookback:
            return self.lost_while_head_down
        if not self.pitch_history:
            return False
        down = sum(1 for _, pitch in self.pitch_history if pitch < self.PITCH_DOWN_THRESH)
        return down > 0 and down / len(self.pitch_history) >= self.face_loss.head_down_ratio

    def _update_fatigue_validity(self, has_face: bool, now: float) -> None:
        """
        看不到脸超过 fatigue_hold 秒后，疲劳指数不再有效（短暂漏检不算，否则困倦时永远累计不满窗口）。
        perclos_val 在脸回来时才清零：「低头后脸被挡住」期间的分数仍按丢失前的疲劳计算。
        """
        hold = self.face_loss.fatigue_hold
        if hold is None or self.face_not_detected_time is None or now - self.face_not_detected_time <= hold:
            return
        self.fatigue_known = False
        if has_face:
            self.perclos_buffer.clear()
            self.perclos_val = 0.0

    def process_frame(self, all_probs, ear, mar, delta_pitch, delta_yaw) -> AnalysisResult:
        """
        接收 YOLO 分类概率、MediaPipe 特征以及 3D 头部相对姿态进行综合判断
        """
        alert_data = None
        status_text = "初期化中…"
        score = 100
        now = time.time()
        has_face = (ear is not None and mar is not None)
        self._update_fatigue_validity(has_face, now)

        current_cognitive_state = None  # 本帧没有表情结果时保持 None，不当作 Neutral 记录
        spatial_state = "normal"

        # 表情标签前向拦截（可删除） + 疲劳惩罚
        if has_face and all_probs is not None:
            if len(all_probs) != len(COGNITIVE_STATES):
                raise ValueError(f"表情概率应为 {len(COGNITIVE_STATES)} 类，实际为 {len(all_probs)} 类")

            # 前向特征拦截：防止因为打哈欠或是闭眼了导致yolo误判表情，同时将误判的表情标签概率分配给Neutral
            is_yawn = (mar > 0.65)
            is_blink_frame = (ear < 0.2)
            # 连续闭眼 2 秒计时器
            if is_blink_frame:
                if self.eyes_closed_start_time is None:
                    self.eyes_closed_start_time = now  # 刚闭上的瞬间，记录时间
                closed_duration = now - self.eyes_closed_start_time
            else:
                self.eyes_closed_start_time = None  # 一旦睁眼，计时器立刻清零
                closed_duration = 0.0
            # 只有闭眼2秒以上才会被认为在闭眼
            is_blink = (closed_duration > 2.0)

            probs_clean = np.copy(all_probs)

            # 如果正在打哈欠或闭眼，整帧按 Neutral 处理，防止表情模型误判
            if is_yawn or is_blink:
                probs_clean = np.zeros(len(COGNITIVE_STATES))
                probs_clean[COGNITIVE_STATES.index("Neutral")] = 1.0

            # 存入带时间戳的数据包裹
            self.micro_buffer.append((now, probs_clean))
            self.perclos_buffer.append((now, ear, mar, delta_pitch))

            # 核心：剔除超过指定时间的老数据
            while self.micro_buffer and (now - self.micro_buffer[0][0]) > 3.0:
                self.micro_buffer.popleft()
            while self.perclos_buffer and (now - self.perclos_buffer[0][0]) > 8.0:
                self.perclos_buffer.popleft()

            # 3 秒窗口内的平均概率，取最大值作为当前的认知状态
            avg_probs = np.mean([item[1] for item in self.micro_buffer], axis=0)
            current_cognitive_state = COGNITIVE_STATES[int(np.argmax(avg_probs))]

            # 计算疲劳度 (Fatigue Index)
            """
                最终实现：疲劳指数=0.35*perclos+0.25*眨眼频率+0.2*打哈欠频率+0.2*困倦性点头频率
            """

            if len(self.perclos_buffer) > 0 and (now - self.perclos_buffer[0][0]) >= 7.5:   #冷启动保护，先累计满7.5秒再计算
                perclos = self._calculate_perclos()
                blink_freq = self._calculate_blink_freq()
                yawn_freq = self._calculate_yawn_freq()
                nodding_freq = self._calculate_nodding_freq()

                # 疲劳指数 = 0.35 * perclos + 0.25 * 眨眼频率 + 0.2 * 打哈欠频率 + 0.2 * 困倦性点头频率
                raw_fatigue = 0.35 * perclos + 0.25 * blink_freq + 0.2 * yawn_freq + 0.2 * nodding_freq
                self.perclos_val = min(1.0, max(0.0, raw_fatigue))
                self.fatigue_known = True

            # 将这个最终决断的状态存入60秒的宏观窗口
            self.macro_buffer.append((now, current_cognitive_state))

        # 阶段二：60秒滑块窗口计算Score
        """
            核心参与度分数计算公式暂定为：
                Score_Engagement = 0.56 * (1 - Score_Fatigue) + 0.44 * Score_emotion
                
                参考文献；Multimodal Detection of Emotional and Cognitive States in E-Learning Through Deep Fusion of Visual and Textual Data with NLP

        """
        # 核心：剔除超过 60.0 秒的老数据 为什么是60秒
        while self.macro_buffer and (now - self.macro_buffer[0][0]) > 60.0:
            self.macro_buffer.popleft()

        if len(self.macro_buffer) > 0:
            # 提取纯标签列表进行统计
            macro_list = [item[1] for item in self.macro_buffer]
            total_frames = len(macro_list)

            # 新策略
            perclos_score = (1.0 - self.perclos_val) * 100.0
            emotion_score = sum(v * macro_list.count(s) for s, v in COGNITIVE_STATE_SCORES.items()) / total_frames * 100.0
            raw_score = 0.5625 * perclos_score + 0.4375 * emotion_score

            # 保证分数范围在0-100之间
            score = max(0, min(100, int(raw_score)))

            if current_cognitive_state is not None:
                status_text = f"認知状態：{COGNITIVE_STATE_LABELS_JA[current_cognitive_state]}"

            # 警报逻辑：基于 self.perclos_val 直接触发疲劳警报（后续需更改）
            if self.fatigue_known and self.perclos_val > 0.38:
                if now - self.last_alert_time > 60.0:
                    alert_data = ('fatigue', '疲労アラート', '疲れが見られます。少し体を動かすか、水を飲んで休憩しましょう。')
                    self.last_alert_time = now

        # 阶段三：空间物理规则最高优先级覆写　（有必要考虑是否有必要添加此功能）

        # 低头判定逻辑　
        if has_face and delta_pitch is not None:
            self.pitch_history.append((now, delta_pitch))
            while now - self.pitch_history[0][0] > self.face_loss.head_down_lookback:
                self.pitch_history.popleft()
            if delta_pitch < self.PITCH_DOWN_THRESH:
                # 刚刚低头的瞬间：按下秒表，并赶紧给当前分数拍个照存档！
                if self.head_down_start_time is None:
                    self.head_down_start_time = now
                    self.score_before_head_down = score

                # 算出此刻已经连续低头了多少秒
                down_duration = now - self.head_down_start_time

                # 业务逻辑：长时低头前根据之前的专注度分数来判断本次行为的可能性
                # 补充：目前为简单逻辑的测试阶段，后续可以尝试加入概率计算公式（长期离席判别同理）
                spatial_state = "head_down"
                if down_duration > self.HEAD_DOWN_MAX_SECONDS:
                    # 查阅 15 秒前的历史成绩
                    if self.score_before_head_down >= 60:
                        status_text = "集中：ノート記録中"
                        spatial_state = "taking_notes"
                    else:
                        status_text = "注意散漫"
                        spatial_state = "distracted"
                        # 我们用一个时间差的二次方（或乘以系数）作为惩罚！
                        overtime = down_duration - self.HEAD_DOWN_MAX_SECONDS
                        penalty = int((overtime ** 2) * 0.2)
                        score = max(0, score - penalty)  # 强制覆盖宏观分数，且不低于0

                        # 每 30 秒响一次
                        if now - self.last_alert_time > 30.0:
                            alert_data = ('head_down', '学習アラート', '長時間集中が途切れています。休憩する場合は先に一時停止してください。')
                            self.last_alert_time = now
            else:
                # 一旦抬头，秒表清零
                self.head_down_start_time = None
        else:
            self.head_down_start_time = None

        # 离开座位与极度低头盲区判定逻辑
        if not has_face:

            # 刚消失的瞬间：按下秒表，给当前分数 低头状态拍照
            if self.face_not_detected_time is None:
                self.face_not_detected_time = now
                self.score_before_absent = score
                self.lost_while_head_down = self._was_head_down(now)

            absent_duration = now - self.face_not_detected_time
            max_seconds = self.face_loss.hidden_max_seconds if self.lost_while_head_down \
                else self.FACE_NOT_DETECTED_MAX_SECONDS

            if max_seconds is not None and absent_duration > max_seconds:
                status_text = "不在"
                spatial_state = "absent"
                score = 0
                if now - self.last_alert_time > 30.0:
                    alert_data = ('absence', 'アラート', '離席が続いています。席に戻ってください。')
                    self.last_alert_time = now

            #在丢失面部时，前回顾之前有没有处于低头状态，如果有那么给5秒的惯性冗余
            elif self.lost_while_head_down:
                if absent_duration <= 5.0:
                    status_text = "集中：ノート記録中（下向き）"
                    spatial_state = "hidden_notes"
                    score = self.score_before_absent
                # 数据插补 虽然看不到表情，但强行给宏观大脑塞入 Neutral 标签
                    self.macro_buffer.append((now, "Neutral"))
                else:
                    # 超过5秒之后 判断之前的分数 执行长时低头的判断逻辑
                    # 以丢失瞬间的分数为准：无脸时宏观窗口不再更新，60 秒后清空会让当前分数回落为默认 100
                    if self.score_before_absent >= 60:
                        status_text = "集中：ノート記録中（下向き）"
                        spatial_state = "hidden_notes"
                        self.macro_buffer.append((now, "Neutral"))
                    else:
                        status_text = "異常：顔が長時間検出されません"
                        spatial_state = "hidden_abnormal"
                        # 我们用一个时间差的二次方（或乘以系数）作为惩罚！
                        overtime = absent_duration - 5.0
                        penalty = int((overtime ** 2) * 0.2)
                        score = max(0, self.score_before_absent - penalty)  # 强制覆盖宏观分数，且不低于0

                        # 每 30 秒响一次
                        if now - self.last_alert_time > 30.0:
                            alert_data = ('hidden', 'アラート', '顔が長時間検出されません。姿勢を整えるか、席に戻ってください。')
                            self.last_alert_time = now

            # 业务逻辑：两分钟内非线性平滑降分
            else:
                status_text = "離席中"
                spatial_state = "away"
                # 1. 计算时间流逝的基础比例 (0.0 到 1.0)
                base_ratio = absent_duration / self.FACE_NOT_DETECTED_MAX_SECONDS
                # 2. 套用三次幂曲线，制造“先缓后急”
                decay_ratio = base_ratio ** 3
                # 3. 计算并执行惩罚
                current_penalty = self.score_before_absent * decay_ratio
                score = max(0, int(self.score_before_absent - current_penalty))
        else:
            # 脸一回来，秒表清零
            if self.face_not_detected_time is not None:
                self.face_returned_time = now
            self.face_not_detected_time = None
        return AnalysisResult(
            score=score,
            status_text=status_text,
            alert=alert_data,
            has_face=has_face,
            cognitive_state=current_cognitive_state,
            fatigue_index=self.perclos_val if self.fatigue_known else None,
            spatial_state=spatial_state,
            delta_pitch=delta_pitch,
            delta_yaw=delta_yaw,
        )
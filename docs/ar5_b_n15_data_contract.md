# B 场景 RGB、状态与动作契约

本契约只适用于 `operator_pick_omni_camera_b` 的有界相机 episode。A 与原成功场景保留为回退，不作为新增 N1.5 数据来源。输入是 `logs/ar5_camera_episodes/ar5_rgb_.../` 内的三路 MJPEG AVI、`frames.jsonl`、`metadata.json`、`summary.json`。`teleop_ar5.py` 新产生的真人 episode 明确记录 `input_source=xrobotoolkit_sdk_live`、B 场景绝对路径、场景/配置哈希；旧 episode 缺该标记时，来源标为 `unverified_input_source`，不能自动算作真人示教。合成检查 episode 的 `synthetic_input=true` 原样保留在转换来源中。

## 单帧与时间

`CameraCapture.offer` 在一个 100 Hz 控制周期完成 5 个 500 Hz 物理步之后取同一份 `qpos/qvel/ctrl` 快照。独立的渲染器从该快照依次渲染 `cam_left_wrist`、`cam_right_wrist`、`cam_high`，以同一个 `frame` 和 `sim_time_s` 写三路视频及一行 JSONL。相机 nominal 20 Hz；采集队列或周期漏帧不允许静默填充。`host_time_ns` 是 Unix 纳秒，`monotonic_ns` 仅是本机单调时钟；`sim_time_s` 是 MuJoCo 物理时间。源帧必须按 50±10 ms 仿真时间连续，累计偏差不超过 20 ms，才能转换为 CFR 20 Hz 视频。每个 episode 上限 300 秒，转换器再限制最多 6100 行，不读取无关历史日志。

## N1.5 数值列

转换器从 `metadata.json` 的关节名称与 `qpos_address` 映射取值，不能假定 `qpos` 的前 14 个槽连续、也不能把水瓶自由关节当成机器人关节。所有数值为有限 `float64`、单位弧度。

| 列 | 维数 | 顺序及意义 |
| --- | ---: | --- |
| `observation.state` | 18 | 左臂7、右臂7、左夹爪窄/宽指实际铰链2、右夹爪窄/宽指实际铰链2；均为物理实际 `qpos` |
| `action` | 16 | 左臂7、右臂7、左/右夹爪各1个位置执行器的最终 `ctrl`；不是实测关节角、手柄位姿或执行器力矩 |
| `observation.images.cam_left_wrist` | 640×480×3 | 左腕 RGB |
| `observation.images.cam_right_wrist` | 640×480×3 | 右腕 RGB |
| `observation.images.cam_high` | 640×480×3 | 固定 RGB |
| `annotation.human.action.task_description` | 1 | `task_index` 映射的任务文字，记录文字不表示任务一定成功 |

**动作时序：**100 Hz 周期先读取 SDK、更新 IK/伺服、写 `ctrl`，再执行 5 个 2 ms 物理步；`CameraCapture.offer` 随后取状态。旧源帧 `i` 的 `ctrl` 已作用于该帧状态；旧转换器取 `i+1` 的 `ctrl`，这是约 50 ms 后的末次目标，并非帧 `i` 后的首次指令。新记录器在每个控制周期保留有界 `control_trace_since_previous_frame`，转换器把帧 `i` 与下一帧 trace 中首个 100 Hz 周期的 `ctrl` 配对，并校验周期号和仿真起止时间连续。动作只在其记录的约 10 ms 控制周期生效；随后约四次更新保留在源 JSONL，20 Hz 单标签本身不表达这些中间指令。不得把一个标签解释为保持 50 ms。旧 20 Hz 样例无法重建中间指令，只能显式使用 `--allow-legacy-timing` 导出做格式和 loader 检查；其 `first_future_cycle_pairing_verified=false`，不可作为已对齐的训练示教。

| 时间 | 观测与动作 |
| --- | --- |
| 周期 `k` 结束 | 三路 RGB 与 `state[i]` 同属实际 `qpos[k]`；`ctrl[k]` 已推动前 10 ms。 |
| 周期 `k+1` | 下一条实际执行器目标 `ctrl[k+1]` 推动接下来约 10 ms；新 episode 的 `action[i]` 取这一条。 |
| 周期 `k+2…k+5` | 仍可能有四条不同指令；保存在下一帧的 trace，但不假装与单个 20 Hz action 等价。 |
| 周期 `k+5` 结束 | 下一张 RGB 与 `state[i+1]`；旧样例只能读到此时的 `ctrl[k+5]`。 |

最后一条源观测没有后续动作，故 20 帧变为 19 条 Parquet 记录；MP4 保留第 20 帧，但其时间戳不被索引。Parquet `timestamp=i/20` 与 CFR MP4 对齐，原始仿真/主机时间、观测周期号及动作周期起止时间保存在附加列。16 步动作时域在 20 Hz 下为 0.8 s；19 条短样例只有前四个起点有完整 16 步窗口，其余由锁定 loader 对 absolute 动作重复尾值，不能当成真实未来动作。

瓶子位姿、接触、原始 SDK 样本、TCP、校准快照仍在源 JSONL 中，当前 N1.5 机器人状态/动作向量不包含它们。水瓶自由体可用于日后审查，不应作为机械臂关节。没有 RGB 内参标定、深度或真实硬件相机同步声明。

## 转换与读取

`scripts/misc/export_ar5_b_lerobot.py --check-only` 用标准库流式核验 episode，不写数据。`--output <新目录>` 需要独立环境中的 PyArrow 与 GStreamer，串行转三路 H.264 MP4，输出 LeRobot v2 的元数据、Parquet、视频和 `provenance.json`。发布前先写 `.partial`，拒绝覆盖。`scripts/misc/ar5_b_data_config.py` 声明锁定 N1.5 的三路视觉、18/16 维与 16 步动作时域；`scripts/misc/check_ar5_b_n15_loader.py` 用真实 `LeRobotSingleDataset` 解码样本和无 worker 的两样本 batch，不加载模型。

**推理接口限制：**这 16 维是已含机械臂重力补偿、夹爪接触控制及预测制动影响的最终位置执行器 `ctrl`。当前遥操控制器没有 N1.5 动作注入入口。未来不能把它当作 `goal_q` 或扳机目标再送进 `_servo`／`_gripper_servo`，否则会重复补偿；也不能直接绕过现有碰撞和限位保护写入 MuJoCo。接入推理前须实现受限的最终执行器指令路径，或另录并训练 14 个接受的关节目标加 2 个操作者夹爪目标。此项不属于本轮的 loader 读取验收。

2026-11-06 的现有样例 `logs/ar5_camera_examples/camera_b_20261106_152006/ar5_rgb_20261106T072006_545004Z_169501_00` 为**合成释放手柄、静态场景**，只录了 20 Hz 的旧格式，没有 100 Hz trace，也无可识别的动作变化。即使导出/loader 通过，也只证明格式读取，不证明动作时序或真人示教质量。

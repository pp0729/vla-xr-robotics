# XRoboToolkit-Teleop-Sample-Python

Pico teleoperation demo written in python for both mujoco simulation and robot hardware.

## Overview

This project provides a framework for controlling robots in robot hardware and MuJoCo simulation through XR (VR/AR) input devices. It allows users to manipulate robot arms using natural hand movements captured through XR controllers.

## Installation
1. Download and install [XRoboToolkit PC Service](https://github.com/XR-Robotics/XRoboToolkit-PC-Service). Run the installed program before running the following demo.

2.  **Clone the repository:**
    ```bash
    git clone https://github.com/XR-Robotics/XRoboToolkit-Teleop-Sample-Python.git
    cd XRoboToolkit-Teleop-Sample-Python
    ```

3.  **Installation**
    **Note:** The setup scripts are currently only tested on Ubuntu 22.04.
    It is recommended to setup a Conda environment and install the project using the included script.
    ```bash
    bash setup_conda.sh --conda <optional_env_name>
    conda activate <env_name>
    bash setup_conda.sh --install
    ```

    If installing on system python:
    ```bash
    bash setup.sh
    ```

## Usage
Use the following instructions to run example scripts. For a more detailed description, please refer to [`teleop_details.md`](teleop_details.md).

### AR5 V2.0 双臂 MuJoCo 遥操（保留的纯机械臂模式）

`--arm-only` 模式使用本机 `xrobo-mujoco` 和厂家 V2.0 `AR5-5_08L-W4C4A6-ZY2`、`AR5-5_08R-W4C4A6-ZY2` 的左右独立模型，仅驱动 MuJoCo，不发送真机指令、不需要 ROS。首次启动生成忽略 Git 跟踪的 `third_party/rokae_ar5_v2/derived/dual_shoulder/` 与 `derived/operator_scene_shoulder/`；旧双臂模型、厂家 raw 文件和 UR5e 示例均保留。世界 +X 向前、+Y 向左、+Z 向上，双底座肩式同向安装；桌面、底座和目标点均是**临时仿真布局**，未经真实支架标定。此模式以厂家法兰为末端参考点，无夹爪或 TCP。默认含 OmniPicker 的模式见下文。

本机工程目录 `${HOME}/projects/XRoboToolkit-Teleop-Sample-Python`，解释器 `${HOME}/miniconda3/envs/xrobo-mujoco/bin/python`。连接 PICO 4 Ultra、运行 XRoboToolkit PC Service 并确认左右手柄 pose 和 grip 后，纯臂模式启动命令：

```bash
cd ${HOME}/projects/XRoboToolkit-Teleop-Sample-Python && ${HOME}/miniconda3/envs/xrobo-mujoco/bin/python -B scripts/simulation/teleop_ar5.py --arm-only --diagnostic
```

左/右 grip 分别接管左/右臂。接管时保存手柄和实际法兰位姿；SDK pose 为 `[x,y,z,qx,qy,qz,qw]`，米和 `xyzw`，转换后用官方固定 `R_HEADSET_TO_WORLD` 映射，头部转动不会改变操作方向。手柄平移 1 m 对应法兰 0.5 m，世界系相对转腕 1:1 左乘初始法兰姿态。仅在 SDK 共用时间戳更新时处理一次新手柄位姿；平移、转腕各自限幅和回收越界偏移。若在边界上重新握持，因该方向没有可行的向外行程，相应分量显式切到增量离合，反向立刻生效，直到松手；记录会标明此状态。工作范围固定于初始法兰世界位置的 0.16 m 半径、0.7 rad 姿态范围，前缘另限世界 X≤0.46 m。前缘依据临时桌面 link4 净空试验设置：法兰 X≈0.437 m 时约 41 mm，X≈0.472 m 时约 10 mm；这是临时仿真工作站限制，不是厂家工作范围。松手重握不会移动这个范围。`ctrl` 为弧度，顺序左 J1–J7、右 J1–J7。工作命令速度 0.8 rad/s、加速度 2 rad/s²，在线提前制动；仿真位置/速度伺服增益 1400/75，仅针对本机保持与跟踪测试，厂家限位和执行器力矩上限不变。控制 100 Hz、物理 500 Hz、渲染约 30 Hz。

窗口图例：**青色**为原始手柄映射请求，**品红**为接受的 IK 目标，**黄色**为最终 `ctrl` 经正运动学得到的法兰，**白色**为物理实际法兰；每组坐标轴红 X、绿 Y、蓝 Z。侧边偏移骨架仅供比较接受的 IK、`ctrl` 和实际姿态，不进入控制或碰撞计算。窗口低频显示左右 grip、共用 SDK 时间戳更新、`following`/`limited`/`regrip_required`/`fault` 等状态和限制原因、三段法兰误差、最近关节限位余量、关节跟踪误差和控制耗时。诊断输出异常不会退出控制。普通边界可持续握持反向退出；追踪断流或跳变要求松开重握。实际接触或数值故障按 `R` 完整复位物理、`ctrl`、IK 与握持参考，随后松开并重握。关闭窗口或 `Ctrl+C` 退出。

默认 JSONL 记录保存在忽略 Git 跟踪的 `logs/ar5_operator/`，启动时 `AR5_RECORD` 打印具体路径；包含单调时钟、SDK 共用时间戳和读取窗口、左右 pose/grip、原始请求、接受目标、接受的 `goal_q`、位置/姿态限制分量和具体原因、IK、最终 `ctrl`、实际关节和法兰。SDK getter 顺序读取，不保证原子快照；共用时间戳不能证明每手独立更新。它仅供故障回放，不是训练数据。合成闭环检查可运行同一解释器的 `scripts/simulation/check_ar5_operator.py --report logs/ar5_operator/acceptance_shoulder.json` 和 `scripts/simulation/check_ar5_target_manager.py --report logs/ar5_operator/target_manager_acceptance.json`，伺服测试为 `scripts/simulation/check_ar5_servo.py --report logs/ar5_operator/servo_shoulder.json`；前两者覆盖 10 cm 各轴、5/10 mm、±30°、双臂组合、大角度转腕伴随平移、慢去快回、多次往返、边界和桌面退出、实际桌面区域网格、断流/重握/复位与 MuJoCo 物理积分，阈值在脚本顶部声明。`--mode preview` 可只看静态场景，不连接 PC Service。历史 JSONL 可用 `--mode replay --replay-input <path> --replay-report <path>` 离线重放，`check_ar5_replay_metrics.py` 可逐帧计算目标/限制对照。合成检查和历史输入回放均不等于本布局的现场 PICO 验收。

碰撞检查使用独立 `MjData`，检测实际姿态、目标中点、最终 `ctrl`、50/100 ms 速度外推及指定危险对。当前已接近净空边界时，候选 IK 与最终执行均比较实际姿态、当前 `ctrl` 和新目标的同一对几何净空；只允许相对现有控制指令改善的动作退出，防止实际姿态滞后时逐周期把 `ctrl` 向桌面推进。无关手臂可独立运动；实际接触和新危险对仍被拦截。离散采样不能保证所有连续路径无碰撞。厂家仍需确认真实双底座安装、J4/J6/J7 限位、法兰至 TCP、碰撞几何及真实控制器参数。旧 `teleop_dual_ar5_mujoco.py` 保留作旧实现证据；新入口不调用旧故障状态机，官方 UR5e 入口保持原样。

### Running the MuJoCo Simulation Demo

To run the teleoperation demo with a UR5e robot in MuJoCo simulation:

```bash
python scripts/simulation/teleop_dual_ur5e_mujoco.py
```
This script initializes the [`MujocoTeleopController`](xrobotoolkit_teleop/simulation/mujoco_teleop_controller.py) with the UR5e model and starts the teleoperation loop.

### Running the Placo Visualization Demo

To run the teleoperation demo with a UR5e robot in Placo visualization:

```bash
python scripts/simulation/teleop_x7s_placo.py
```
This script initializes the [`PlacoTeleopController`](xrobotoolkit_teleop/simulation/placo_teleop_controller.py) with the X7S robot and starts the teleoperation loop.

### Running Dexterous Hand Teleop Simulation
- Shadow hand simulation in Mujoco
    ```bash
    python scripts/simulation/teleop_shadow_hand_mujoco.py
    ```

- Inspire hand in Placo Visualization
    ```bash
    scripts/simulation/teleop_inspire_hand_placo.py
    ```

### Running the Hardware Demo (Dual UR5 Arms and Dynamixel-based Head)

To run the teleoperation demo with the physical dual UR arms and Dynamixel-based head:

1.  **Normal Operation:**
    ```bash
    python scripts/hardware/teleop_dual_ur5e_hardware.py
    ```
    This script initializes the [`DynamixelHeadController`](xrobotoolkit_teleop/hardware/dynamixel.py) and [`DualArmURController`](xrobotoolkit_teleop/hardware/ur.py) and starts the teleoperation loops for both head tracking and arm control.

2.  **Resetting Arm Positions:**
    If you need to reset the UR arms to their initial/home positions and initialize the robotiq grippers, you can run the script with the `--reset` flag:
    ```bash
    python scripts/hardware/teleop_dual_ur5e_hardware.py --reset
    ```
    This will execute the reset procedure defined in the [`DualArmURController`](xrobotoolkit_teleop/hardware/ur.py) and then exit.

3.  **Visualizing IK results:**
    To visualize the inverse kinematics solution with placo during teleoperation, run the script with the `--visualize_placo` flag.
    ```bash
    python scripts/hardware/teleop_dual_ur5e_hardware.py --visualize_placo
    ```

### Running ARX R5 Hardware Demo

To run the teleoperation demo with dual ARX R5 robotic arms:

```bash
python scripts/hardware/teleop_dual_arx_r5_hardware.py
```

This script initializes the [`ARXR5TeleopController`](xrobotoolkit_teleop/hardware/arx_r5_teleop_controller.py) for dual arm control with built-in grippers.

### Running Galaxea R1 Lite Humanoid Demo

To run the teleoperation demo with the Galaxea R1 Lite humanoid robot:

```bash
python scripts/hardware/teleop_r1lite_hardware.py
```

This script initializes the [`GalaxeaR1LiteTeleopController`](xrobotoolkit_teleop/hardware/galaxea_r1_lite_teleop_controller.py) for mobile manipulator control, the controller communicates with the robot hardware via ROS.

## Data Collection

### Collecting Teleoperation Data

The framework automatically logs teleoperation sessions when running hardware demos. Data collection includes:

- **Robot joint states** and end effector poses
- **Camera streams** from multiple viewpoints
- **User input data** from XR controllers
- **Timestamp synchronization** across all data streams

#### Starting Data Collection

1. **Run any hardware teleoperation script:**
   ```bash
   python scripts/hardware/teleop_dual_arx_r5_hardware.py
   ```

2. **Press B button** on the VR controller to start/stop logging
   - First press: Start data logging
   - Second press: Stop logging and save data to disk

3. **Emergency stop:** Press right joystick click to discard current session

#### Data Storage

Collected data is saved as `.pkl` files in the `logs/` directory with timestamps:
```
logs/
├── <robot_name>/
│   └── teleop_log_YYYYMMDD_HHMMSS_<session_id>.pkl
└── <another_robot>/
    ├── teleop_log_YYYYMMDD_HHMMSS_<session_id>.pkl
    └── teleop_log_YYYYMMDD_HHMMSS_<session_id>.pkl
```

### Validating Collected Data

Use the provided analysis script to verify data integrity and examine collected datasets:

```bash
python scripts/misc/test_data_log_analysis.py logs/<robot_name>/teleop_log_YYYYMMDD_HHMMSS_1.pkl
```

This script will:
- Display available data fields and their types
- Verify robot states and camera images are properly saved
- Show sample entries and data statistics
- Count total logged entries

### Converting to LeRobot Dataset

For training imitation learning models, convert collected data to [LeRobot](https://github.com/huggingface/lerobot) format using this example conversion script:

**Example:** [ARX Dual Arm Data Converter](https://github.com/zhigenzhao/openpi/blob/dev/finetuning/examples/arx_r5/arx_dual/convert_dual_arm_data_to_lerobot.py)

This conversion enables:
- Standardized dataset format for machine learning
- Integration with LeRobot training pipelines  
- Support for various imitation learning algorithms
- Easy data sharing and reproducibility

## Teleoperation Guide

### Tracking Modes

The teleoperation system supports multiple tracking modes for controlling robot end effectors:

#### 1. Controller Tracking (Default)
- **Description**: Uses VR/AR controller poses to control robot end effectors
- **Use Case**: Primary method for precise manipulation tasks
- **Configuration**: Set `pose_source` to `"left_controller"` or `"right_controller"`
- **Tracking**: Full 6DOF pose (position + orientation) or 3DOF position-only

#### 2. Hand Tracking
- **Description**: Uses hand pose estimation from XR cameras
- **Use Case**: Natural hand gesture control

#### 3. Head Tracking
- **Description**: Uses headset pose for controlling specific robot components
- **Use Case**: Head/neck control for humanoid robots or camera orientation

#### 4. Motion Tracker Tracking
- **Description**: Uses additional motion tracking devices for controlling auxiliary robot links
- **Use Case**: Multi-point control (e.g., elbow position while controlling end effector)
- **Configuration**: Add `motion_tracker` config with device serial and target link
- **Note**: Not recommended for 6DOF arms like UR5e; better suited for redundant arms

### Controller Button Functions

When using VR controllers for teleoperation, the following button mappings apply:

#### **Grip Buttons**
- **Left Grip** (`left_grip`): Activates left arm teleoperation
- **Right Grip** (`right_grip`): Activates right arm teleoperation
- **Function**: Hold to enable arm control, release to deactivate

#### **Trigger Buttons**
- **Left Trigger** (`left_trigger`): Controls left gripper/hand
- **Right Trigger** (`right_trigger`): Controls right gripper/hand
- **Function**: Analog control (0.0 = fully open, 1.0 = fully closed)

#### **System Buttons**
- **A Button**: Reserved for system functions
- **B Button**: Toggle data logging on/off
  - Press once: Start logging
  - Press again: Stop logging and save data

#### **Joysticks/Touchpads**
- **Left Joystick**: Linear velocity commands for mobile robots
- **Right Joystick**: Angular velocity commands for mobile robots
- **Right Axis Click**: stop data logging (discards current data)


## Dependencies
XR Robotics dependencies:
- [`xrobotookit_sdk`](https://github.com/XR-Robotics/XRoboToolkit-PC-Service-Pybind): Python binding for XRoboToolkit PC Service SDK, MIT License

Robotics Simulation and Solver
- [`mujoco`](https://github.com/google-deepmind/mujoco): robotics simulation, Apache 2.0 License
- [`placo`](https://github.com/rhoban/placo): inverse kinematics, MIT License

Hardware Control
- [`dynamixel_sdk`](https://github.com/ROBOTIS-GIT/DynamixelSDK.git): Dynamixel control functions, Apache-2.0 License
- [`ur_rtde`](https://gitlab.com/sdurobotics/ur_rtde): interface for controlling and receiving data from a UR robot, MIT License
- [`ARX R5 SDK`](https://github.com/zhigenzhao/R5/tree/dev/python_pkg): Interface for controlling ARX R5 robotic arms

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 双 AR5 + 简化 OmniPicker 水瓶抓放（临时仿真工位）

在工程根目录启动同一个 `teleop_ar5.py --diagnostic` 入口。包装脚本先检查内存与已有 Python 进程，再给整个遥操进程设置独立 cgroup 和最长 30 分钟运行时间。PICO 4 Ultra 与 PC Service 正常连接后，**首次使用先校准操作方向**：窗口显示 `NOT DIRECTION-VALIDATED` 时两臂保持，按 `C`，用右手柄依次独立向前、向右、向上移动 4–20 cm；每项按住右握持键开始、在终点松开结束，左握持键保持松开。程序只用前向动作估计固定水平校正，用右向和上向动作独立验证；距离不足、方向矛盾、明显转头或输入停滞会提示重采，校准动作不会驱动机械臂。校准记录和生效映射保存在忽略 Git 跟踪的 `logs/ar5_operator/`，之后转头或重新握持不改变映射。再次按 `C` 可在双手均松握且无故障时重校准。

方向通过后，左/右握持键分别接管对应机械臂。松开握持键保持已接受的手臂与夹爪指令；重新握持时手臂以**当前实测 TCP**和手柄姿态建立新参考。夹爪先等待扳机位置匹配当前保持目标，窗口显示 `WAIT MATCH: press/release trigger to …`。匹配后，扳机 `0` 为全张开、`1` 为闭合；自由行程指令按 `2 rad/s` 限速，双侧指腹接触瓶身后转为有限力矩控制。**自动辅助抓取已取消**，扳机不会自动移动手臂。用左手柄将张开的夹爪沿瓶身侧面接近，使两个可见指腹位于瓶身两侧；保持 TCP 靠近 `pick_tcp` 标记并缓慢扣紧扳机。确认窗口显示双侧瓶身接触后，缓慢抬升 5–10 cm、保持 5 秒，再移到盘子上方、下降至瓶子受盘支撑、松扳机至 `0` 并撤出。右臂抓取只在瓶子单独放在右侧的离线条件下验证过。输入断流需松开握持键再接管；危险实际接触或数值故障需按 `R` 完整复位，再松开两侧握持键重新接管。按 `D` 在正常可视模型与碰撞体、接触点和法向诊断视图之间切换。

手动遥操继续以握持键接管机械臂、扳机控制夹爪。瓶盖／瓶颈接触、TCP 已上升而瓶子仍受桌面支撑，以及瓶子接触夹爪基座，均不再单独锁臂、暂停 IK 或要求松扳机／复位；这些接触的 MuJoCo 物理、力和记录保持。机械臂碰桌、自碰撞、关节限位、输入断流与数值异常的原有保护仍生效。

```bash
cd ${HOME}/projects/XRoboToolkit-Teleop-Sample-Python
bash scripts/simulation/run_ar5_teleop_bounded.sh
```

上面是保留的 1× 默认命令。明确使用 2× 仿真候选时，在同一工程根目录运行：

```bash
bash scripts/simulation/run_ar5_teleop_bounded.sh --config configs/ar5_pick_force2x.json --scene third_party/rokae_ar5_v2/derived/operator_pick_omni_force2x/scene.xml --active-mapping logs/ar5_operator/active_mapping_force2x.json
```

2× 候选保持目标 1.44 N·m、左右执行器限幅 ±1.50 N·m；原 1× 文件不变。候选模型与配置通过哈希绑定，使用相同的校准水平角；这些力矩是仿真参数，不是厂家性能。

默认保存 SDK 顺序读取的 pose、grip、trigger、共享时间戳、当前映射及校准 ID、手臂原始/约束请求、接受的 IK 目标、独立制动锚点、最终 `ctrl`、实际关节/TCP、瓶子相对 TCP 位姿、接触点/法向/力及故障种类到 `logs/ar5_operator/ar5_pico_*.jsonl`。校准期间 `sample` 保留原始 SDK 输入，另存实际送入控制器的中性 `control_sample`，回放使用后者。读取窗口并非原子快照，共用时间戳不能证明每只手柄分别更新。记录只用于本地调试和离线输入回放，并非训练数据。运行 `--mode preview` 只看静态场景，`--arm-only` 使用保留的此前纯 AR5 场景。

新记录仍保留 `grasp_assist` 字段用于识别历史格式；当前默认不进入辅助阶段。原始手柄输入、目标、执行和实际状态继续记录，便于现场失败后离线检查。

工位坐标为世界 `+X` 前、`+Y` 左、`+Z` 上。左右底座分别位于 `Y=±0.15 m`、`Z=0.05 m`；桌面顶面 `Z=0.38 m`。候选左侧瓶子中心初始在 `(0.55, 0.25, 0.46) m`，右侧盘子中心在 `(0.40, -0.02, 0.38) m`。两臂初始 J4 为 `π/2 rad`，其余关节为零；夹爪相对厂家法兰的临时安装旋转为零，夹爪本地 `+Z` 伸出轴初始指向世界 `+X`。抓取 TCP 在夹爪底座本地 `(0,0,0.125) m`；URDF、MJCF 和 IK 使用同一安装与 TCP。这是**临时仿真布局和未标定 TCP**，不能代替真实支架、真机可达性或夹爪安装标定。独立 `configs/ar5_mapping.json` 绑定当前模型的底座和 TCP，固定 SDK 换轴为 `X=-Z_sdk, Y=-X_sdk, Z=Y_sdk`，水平校正仅由显式方向校准产生；默认握持相对平移增益 `0.5 m/m`、转腕增益 `1 rad/rad`，旋转用角轴缩放后左乘接管 TCP 朝向。SDK 控制器物理轴/单位未由二进制接口独立证明，方向校准是现场必要步骤。

夹爪原始 Xacro/STL 保留在用户提供的 `robot_description` 目录，派生模型在忽略 Git 跟踪的 `third_party/rokae_ar5_v2/derived/operator_pick_omni/`，生成器为 `scripts/misc/build_ar5_pick_scene.py`。夹爪 STL 为米制，无 AR5 的 `0.001` 网格缩放。原始底座 STL 超过 MuJoCo 的单网格面数限制，派生可视模型将**全部三角面分成两个网格资产**；碰撞底座依据原始 STL 的分层截面生成四段显式盒体，原始 STL 不改；瓶子与夹爪底座接触仍由 MuJoCo 计算，但不再单凭该接触锁臂。依据[智元 X2 OmniPicker 官方 URDF](https://github.com/AgibotTech/agibot_x2_urdf/blob/575cc6b988f976c23550e0db85aa1e5475d3652d/X2_URDF-v1.4.0/X2-Ultra_omnipicker.urdf)，两侧主要指体反向联动，中间关节固定；原可转动 `loop_Link` 在当前派生模型中固定于基座，其约 `47.7 g/夹爪` 质量作为基座固定质量保留，visual/collision 均隐藏；这不还原真实连杆运动。可见绿色指腹与有效盒形接触面同位置，窗口报告指腹表面之间的净开口。这仍是**每只夹爪一个命令自由度的简化抓取模型**，不能代表原机构的欠驱动自适应行为。厂家源文件中的 `effort=0`、`velocity=0` 未作驱动依据；默认 1× 仿真夹爪采用 `0.75 N·m` 力矩上限、`2 rad/s` 目标速度、`kp=20`、`kv=0.4`；默认 1× 双侧瓶身接触后使用临时 `0.72 N·m` 有限力矩目标，2× 候选分别为 `1.44/1.50 N·m` 目标／限幅，均为待实测替换的临时值。AR5 原始惯性、硬限位和力矩上限未修改。

密封标称 500 mL 瓶子当前简化为 `0.53 kg` 刚体，主体半径 `36 mm`、主体高 `140 mm`，加颈和瓶盖后总高约 `180 mm`；惯性取等效整圆柱近似。瓶身滑动摩擦系数取 `0.8`，橡胶样指腹临时取 `0.9`，MuJoCo 椭圆锥接触与 `impratio=10` 用于改善有限摩擦抓持；这些不是厂家测量值。盘子是凹形的盘底与 16 段盘沿组合碰撞体。模型依靠 MuJoCo 接触与摩擦抓持，不焊接或直接改瓶子位姿。指腹—瓶身、瓶—桌/盘属任务预期接触；机械臂碰桌、自碰撞及除指定瓶子—夹爪基座以外的非指腹危险接触仍按原规则显示并处理。执行前以独立 `MjData` 预测机械臂、手指和自由瓶子的有限时间运动；检测到危险时先比较保持夹持、限速臂制动和仅在指腹危险时的受控开指候选。若候选仍有危险，状态明确显示 `CONTACT PENDING`，不称已安全避碰。实际接触后采用持续的有限速关节指令与已有重力补偿维持制动，仍需 `R` 完整复位。80 ms 离散预测不能保证连续无碰撞。手臂位置伺服增益为临时仿真参数，并非厂家控制器参数。

2026-11-05 使用与真人输入同一控制链路的合成手柄样本，验证了取消辅助后的手动对准、实际离桌、5 秒保持、转运和盘内释放。原 `0.72/0.75 N·m` 保持目标／执行器限幅已通过标称路径及左右偏移 5 mm、转腕偏航 5° 的少量扰动，默认 1× 参数保持不变；2× 已另存为可明确启动的候选配置和派生模型。完整结果在忽略 Git 跟踪的 `logs/ar5_operator/regression/manual_*_20261105.json`：

```bash
bash scripts/simulation/run_ar5_test_bounded.sh 240 ${HOME}/miniconda3/envs/xrobo-mujoco/bin/python -B scripts/simulation/check_ar5_pick_v2.py --scene third_party/rokae_ar5_v2/derived/operator_pick_omni/scene.xml --side left --output logs/ar5_operator/regression/manual_next.json
```

以下为保留的分项回归；合成动作不能代替真人 PICO 抓放：

```bash
bash scripts/simulation/run_ar5_test_bounded.sh 60 ${HOME}/miniconda3/envs/xrobo-mujoco/bin/python -B scripts/simulation/check_ar5_gripper_takeover.py --scene third_party/rokae_ar5_v2/derived/operator_pick_omni/scene.xml
bash scripts/simulation/run_ar5_test_bounded.sh 180 ${HOME}/miniconda3/envs/xrobo-mujoco/bin/python -B scripts/simulation/check_ar5_pick_v2.py --scene third_party/rokae_ar5_v2/derived/operator_pick_omni/scene.xml --side both
bash scripts/simulation/run_ar5_test_bounded.sh 100 ${HOME}/miniconda3/envs/xrobo-mujoco/bin/python -B scripts/simulation/check_ar5_upper_grasp_hold.py --report /tmp/ar5_upper_grasp_hold.json
bash scripts/simulation/run_ar5_test_bounded.sh 60 ${HOME}/miniconda3/envs/xrobo-mujoco/bin/python -B scripts/simulation/check_ar5_tcp_fk.py --report /tmp/ar5_tcp_fk.json
bash scripts/simulation/run_ar5_motion_bounded.sh
```

抓放与运动结果写入 `logs/ar5_operator/regression/` 及历史 `logs/ar5_pick_regression/`；瓶盖误夹回归只流式读取 13:55 现场输入的有界前缀，扳机释放和小幅重接管后缀明确为合成输入。默认左瓶右盘由**左臂**完成整套抓放；右臂抓取在另一独立初始条件（瓶子移至右侧）验证，不表示右臂可安全跨越双臂工作区抓默认左侧瓶。正常抓取应由双侧指腹夹住瓶身、抬离桌面 5–10 cm 并保持 5 秒，再缓慢转运至盘内放开。离线输入为合成手柄样本，不是现场 PICO 验收；真实 PICO 手感和抓取仍需一次现场检查。接触密集的双侧离线抓放有部分控制周期超过 10 ms；调度器记录超时并从当前单调时间继续，不批量补跑物理步。

### 当前模型与资源边界

完整 `dual_with_omni.urdf` 保留厂家派生的左右臂、夹爪网格、惯性和关节；Placo 双侧 IK 使用同目录的 `dual_with_omni_ik.urdf`。生成脚本只从 IK 副本删除可视与碰撞网格，运行时校验其余结构与完整 URDF 相同。MuJoCo 仍加载完整场景与碰撞体。这使单项闭环测试可在 3 GiB cgroup 内运行；不要同时启动多个仿真测试或窗口。

当前手臂位置伺服采用临时仿真 `kp=1600`、`kv=75`。仅在手臂接管期间，根据独立 MuJoCo 数据的零速度重力项计算有限的关节指令补偿；IK 目标、厂家关节限位和力矩上限保持不变。配置在 `configs/ar5_pick.json`，模型生成值和哈希在 `scene_metadata.json`。仅提高增益虽改善微动误差，却在物理转运中使瓶子滑落，因此没有采用。

默认 JSONL 记录每段上限 64 MiB、每次运行总上限 512 MiB。分段以 `.part001.jsonl` 等接续；到达总上限时只停止记录，窗口和终端提示，遥操继续。关闭窗口会关闭记录句柄。真实记录包含共享 SDK 时间戳，读取并非原子快照；它只支持输入回放，不能重建旧场景的完整物理状态。回放默认最多 60000 个周期或 600 秒输入时间，报告会写明是否截断。现有大型日志保留，不整体复制。

`run_ar5_test_bounded.sh` 对单项测试设置串行锁、超时和独立 cgroup；`run_ar5_motion_bounded.sh` 在每个合成动作前检查可用内存和 Python 进程，逐项运行独立 scope；`run_ar5_teleop_bounded.sh` 对真人入口做同样的启动前检查。`MemAvailable≥10 GiB` 时用 `MemoryHigh=5G, MemoryMax=6G`，`8–10 GiB` 时用 `3G/4G`，低于 `8 GiB` 暂缓高内存运行；`MemorySwapMax=0`。自动动作仍有单项 45 秒、整轮 34 项上限，真人入口默认最长 30 分钟。测试串行执行，结束后检查本次任务的 Python 进程；不使用虚拟地址空间限制代替 cgroup。有限合成测试通过不等于 PICO 现场验收，也不保证全部连续输入下无碰撞。

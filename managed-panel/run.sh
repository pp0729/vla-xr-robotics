#!/usr/bin/env bash
set -u
cd "$(dirname -- "${BASH_SOURCE[0]}")"
ar5_python="${AR5_PYTHON_BIN:-$HOME/miniconda3/envs/xrobo-mujoco/bin/python}"
ar5_launcher="${AR5_TELEOP_LAUNCHER:-$HOME/.local/bin/ar5-teleop}"
if [[ ! -x "$ar5_python" ]]; then
    printf '找不到现场 Python：%s\n' "$ar5_python" >&2
    exit 1
fi
export AR5_CONSOLE_TOKEN
AR5_CONSOLE_TOKEN="$(cat /proc/sys/kernel/random/uuid)"
ar5_reentry=()
while true; do
    PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 "$ar5_python" -B app.py --launcher "$ar5_launcher" "${ar5_reentry[@]}" "$@"
    ar5_status=$?
    case "$ar5_status" in
        42)
            printf '\n已释放面板连接，启动 PICO 遥操。松握停臂，Ctrl+C 退出后回到面板。\n'
            trap ':' INT
            "$ar5_launcher" --left-hardware --no-translation-speed-cap
            ar5_status=$?
            trap - INT
            ;;
        43)
            printf '\n方向校准只读取 PICO，请在本终端按提示操作。\n'
            trap ':' INT
            "$ar5_python" -B ar5_frame_check.py --project "${AR5_PANEL_PROJECT:-$HOME/projects/XRoboToolkit-Teleop-Sample-Python}"
            ar5_status=$?
            trap - INT
            ;;
        44)
            printf '\n右臂遥操：使用右手柄，松开侧握停臂。Ctrl+C 退出后返回面板。\n'
            trap ':' INT
            "$ar5_launcher" --right-hardware
            ar5_status=$?
            trap - INT
            ;;
        45)
            printf '\n右臂方向校准：使用右手柄，在本终端按提示标点。\n'
            trap ':' INT
            "$ar5_python" -B ar5_frame_check.py --arm right --project "${AR5_PANEL_PROJECT:-$HOME/projects/XRoboToolkit-Teleop-Sample-Python}"
            ar5_status=$?
            trap - INT
            ;;
        48|49)
            printf '\n双臂同时遥操。先保持两侧握把松开，等待双路回读。Ctrl+C 同时退出并返回面板。\n'
            trap ':' INT
            ar5_pair_flags=(--empty-grippers-confirmed)
            if [[ "$ar5_status" == 49 ]]; then
                ar5_pair_flags=(--arm-only)
            fi
            # The registered project owns the paired supervisor. The desktop's
            # legacy single-arm shim may point at an older project or CLI.
            ar5_pair_root="${AR5_PANEL_PROJECT:-$(cat project-location)}"
            ar5_pair_runner="$ar5_pair_root/scripts/simulation/run_ar5_teleop_bounded.sh"
            if [[ -n "$ar5_pair_root" && -r "$ar5_pair_runner" ]]; then
                AR5_PYTHON_BIN="$ar5_python" PYTHONPATH="$ar5_pair_root${PYTHONPATH:+:$PYTHONPATH}" \
                    bash "$ar5_pair_runner" --dual-hardware "${ar5_pair_flags[@]}"
                ar5_status=$?
            else
                printf '注册工程缺少双臂遥操入口 %s\n' "$ar5_pair_runner" >&2
                ar5_status=2
            fi
            trap - INT
            ;;
        46|47)
            ar5_arm_flags=(--left-hardware --no-translation-speed-cap)
            if [[ "$ar5_status" == 47 ]]; then
                ar5_arm_flags=(--right-hardware)
            fi
            printf '\n本次仅遥操机械臂，扳机已停用。松握停臂，Ctrl+C 返回面板。\n'
            trap ':' INT
            "$ar5_launcher" "${ar5_arm_flags[@]}" --arm-only
            ar5_status=$?
            trap - INT
            ;;
        0) exit 0 ;;
        *)
            printf '\n面板进程已退出，状态 %d。此次没有移交给遥操。\n' "$ar5_status" >&2
            if (( ar5_status > 128 )); then
                ar5_signal="$(kill -l "$ar5_status" 2>/dev/null)" || ar5_signal=""
                if [[ -n "$ar5_signal" ]]; then
                    printf '若进程由信号终止，对应 SIG%s。\n' "$ar5_signal" >&2
                fi
            fi
            exit "$ar5_status"
            ;;
    esac
    printf '\n本次操作已结束，状态 %s。正在恢复面板。\n' "$ar5_status"
    ar5_reentry=(--no-browser)
done

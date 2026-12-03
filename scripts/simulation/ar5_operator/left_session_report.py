"""Read a completed or active AR5 arm JSONL session without initializing a device."""
import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path


FIELDS = (
    ("手柄原始（PICO）", "hand_raw_mm"),
    ("映射后手势", "hand_mapped_base_mm"),
    ("手柄处理后请求", "requested_point_base_mm"),
    ("本次已发", "issued_point_base_mm"),
    ("上一条已发", "prior_issued_point_base_mm"),
    ("本次发送前回读推算", "measured_point_base_mm"),
)
EVENTS = {
    "clutch_stop": "本次握持停止", "clutch_rejected": "接管被拒",
    "workspace_boundary": "已限制向边界推进", "cartesian_singularity": "控制器报告奇异",
    "wrist_handoff_parked": "腕口交接停臂", "wrist_handoff_resumed": "腕口交接后恢复",
    "wrist_drop_warning": "夹爪报告可能滑移", "pico_unavailable": "手柄数据失效",
    "pico_pose_guard": "手柄输入检查",
    "rt_release_unconfirmed": "实时控制释放未确认", "servo_exception": "实时会话异常",
}


def vec(values):
    if not (isinstance(values, list) and len(values) == 3
            and all(type(x) in (int, float) and math.isfinite(x) for x in values)):
        return None
    return values


def fmt(values):
    return " ".join(f"{x:+8.2f}" for x in values)


def summarize(path, at=None, arm=None):
    counts = Counter()
    recent = deque(maxlen=10)
    best = None
    best_score = -math.inf
    header, end = {}, None
    start, last_time = None, None
    trace_count = malformed = 0
    latest_gap = max_gap = None
    peak_servo_interval = peak_status_time = 0.
    with path.open("rb") as fp:
        for line in fp:
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                malformed += 1
                continue
            if not isinstance(row, dict):
                malformed += 1
                continue
            event = row.get("event")
            stamp = row.get("t")
            if not isinstance(event, str) or type(stamp) not in (float, int) or not math.isfinite(stamp):
                malformed += 1
                continue
            if start is None:
                start = stamp
            elapsed = stamp - start
            last_time = elapsed
            counts[event] += 1
            if event == "session":
                header = row
            elif event == "end":
                end = row.get("reason", "已记录结束事件")
            if event in EVENTS:
                reason = row.get("reason") or row.get("detail") or row.get("error") or row.get("first_error") or ""
                if event == "servo_exception" and row.get("stage"):
                    reason = f"{row['stage']}  {reason}"
                if event == "pico_pose_guard":
                    reason = {"hold": "保持已发目标", "reanchored": "追踪恢复，已重新取起点"}.get(row.get("action"), "")
                recent.append((elapsed, EVENTS[event], str(reason)))
            if event == "servo_interval_late":
                for a, b, status in (("prior_send_s", "send_s", False), ("status_begin_s", "status_end_s", True)):
                    begin, end_time = row.get(a), row.get(b)
                    if all(type(v) in (int, float) and math.isfinite(v) for v in (begin, end_time)):
                        if status:
                            peak_status_time = max(peak_status_time, end_time - begin)
                        else:
                            peak_servo_interval = max(peak_servo_interval, end_time - begin)
            if event == "wrist_handoff_resumed":
                gap = row.get("elapsed_from_edge_sample_s")
                if type(gap) in (int, float) and math.isfinite(gap):
                    latest_gap = gap
                    max_gap = gap if max_gap is None else max(max_gap, gap)
            if event != "targets":
                continue
            trace = row.get("direction_trace")
            if not isinstance(trace, dict) or not all(vec(trace.get(k)) is not None for _, k in FIELDS):
                continue
            trace_count += 1
            score = -abs(elapsed - at) if at is not None else math.dist(
                trace["measured_point_base_mm"], trace["prior_issued_point_base_mm"])
            if score > best_score:
                best_score = score
                best = (elapsed, row)
    print(f"会话文件  {path}")
    if start is None:
        print("尚无带时间戳的有效事件。")
        return
    print(f"日志时长 {last_time:.2f} s，目标记录 {counts['targets']} 条，带完整方向对照 {trace_count} 条。")
    if header:
        point = header.get("grasp_center_in_flange_mm")
        print("会话记录的法兰局部抓取中心（mm）  " + (fmt(point) if vec(point) is not None else "无已记录偏移"))
        print("方向标定记录  " + str(header.get("direction_calibration_method") or "旧格式或缺失"))
    print("结束记录  " + (str(end) if end is not None else "尚无 end 记录，可能仍在运行或日志不完整"))
    if header.get("teleop_revision") == "smooth-follow-20261130-r1":
        print(f"超过 30 ms 的发送间隔 {counts['servo_interval_late']} 次。"
              f"其中最长 {1000*peak_servo_interval:.1f} ms，慢拍中最长状态查询 {1000*peak_status_time:.1f} ms。"
              if counts["servo_interval_late"] else "未记录超过 30 ms 的发送间隔。")
    if malformed:
        print(f"跳过未写完或格式异常的行 {malformed} 条。")
    if counts["wrist_handoff_parked"] or counts["wrist_handoff_resumed"]:
        print(f"腕口切换记录  停臂 {counts['wrist_handoff_parked']} 次，恢复 {counts['wrist_handoff_resumed']} 次。")
        if max_gap is not None:
            print(f"从扳机变化样本到恢复，最长 {max_gap:.3f} s，最近 {latest_gap:.3f} s。")
    for t, label, reason in recent:
        print(f"  +{t:.3f} s  {label}  {reason}")
    if best is None:
        print("这份记录缺少完整的同一起点六层对照。请按其原始字段范围判断。")
        return
    elapsed, row = best
    choice = "最接近指定时间" if at is not None else "发送前回读与上条已发相距最大"
    print(f"\n{choice}的目标样本  +{elapsed:.3f} s，跟随段 {row.get('burst')}，PICO 时间戳 {row.get('sdk_stamp')}。")
    side = header.get("arm")
    if side not in ("left", "right"):
        directory = path.parent.parent.name
        side = {"ar5_left_hardware": "left", "ar5_right_hardware": "right"}.get(directory, arm or "left")
    base = "右基座" if side == "right" else "左基座"
    wrist_button, hold_button = ("A", "B") if side == "right" else ("X", "Y")
    print(f"以下均从本段接管起点计，单位 mm。手柄原始行用 PICO 轴，以下各行用{base} X Y Z。")
    for caption, key in FIELDS:
        print(f"  {caption:<13} {fmt(row['direction_trace'][key])}")
    pico = row.get("pico") or {}
    print(f"  {wrist_button} 锁腕 {pico.get('lock_wrist')}，{hold_button} 定臂 {pico.get('lock_pose')}，扳机 {pico.get('trigger')}。")
    if row.get("workspace_boundary"):
        print(f"  本样本的边界提示  {row['workspace_boundary']}")
    print("回读早于本次发送；它和上条已发之间可有跟踪滞后。指垫反馈由法兰和偏移推算。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("left", "right"), default="left", help="选择查找最近会话的手臂，默认左臂")
    parser.add_argument("--log", type=Path, help="指定现有 session.jsonl，默认取最近一轮")
    parser.add_argument("--at", type=float, help="从本轮日志开始计秒，取最近的已记录目标")
    args = parser.parse_args()
    if args.at is not None and (not math.isfinite(args.at) or args.at < 0):
        parser.error("--at 需要非负的有限秒数")
    path = args.log
    if path is None:
        home = Path(__file__).resolve().parents[3] / "logs" / f"ar5_{args.arm}_hardware"
        paths = sorted(home.glob("*/session.jsonl"))
        if not paths:
            arm_name = "右臂" if args.arm == "right" else "左臂"
            parser.exit(1, f"尚未找到{arm_name}会话 {home}\n")
        path = paths[-1]
    try:
        summarize(path, args.at, args.arm)
    except OSError as exc:
        parser.exit(1, f"读取会话失败 {exc}\n")


if __name__ == "__main__":
    main()

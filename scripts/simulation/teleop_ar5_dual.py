#!/usr/bin/env python3
"""One bimanual PICO session for the two identified AR5s on this workstation."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="双臂 PICO 真机遥操")
    parser.add_argument("--dual-hardware", action="store_true", required=True)
    parser.add_argument("--arm-only", action="store_true", help="禁用双侧腕口 CAN")
    parser.add_argument("--left-arm-only", action="store_true", help="禁用左腕口 CAN")
    parser.add_argument("--right-arm-only", action="store_true", help="禁用右腕口 CAN")
    parser.add_argument("--empty-grippers-confirmed", action="store_true", help="面板已经取得启用腕口的空爪全开确认")
    root = Path(__file__).resolve().parents[2]
    formal = {"config": "configs/ar5_pick_camera_b.json",
              "scene": "third_party/rokae_ar5_v2/derived/operator_pick_omni_camera_b/scene.xml",
              "mapping-config": "configs/ar5_mapping_camera_b.json",
              "active-mapping": "logs/ar5_operator/active_mapping_camera_b.json"}
    for name in formal:
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    for name, expected in formal.items():
        path = getattr(args, name.replace("-", "_"))
        if path is not None and path.resolve() != (root / expected).resolve():
            parser.error("双臂入口需要本项目正式 B 文件 " + expected)
    from ar5_operator.dual_hardware import run_pair
    arm_only = dict(left=args.arm_only or args.left_arm_only, right=args.arm_only or args.right_arm_only)
    if not all(arm_only.values()) and not args.empty_grippers_confirmed:
        enabled = "、".join(name for side, name in (("left", "左夹爪"), ("right", "右夹爪")) if not arm_only[side])
        try:
            answer = input(f"请确认{enabled}全部为空爪且指间无人。准备好后将发送一次全开并核对回读。输入 OPEN 确认：")
        except (KeyboardInterrupt, EOFError):
            parser.exit(2, "空爪全开未确认，已取消。\n")
        if answer.strip() != "OPEN":
            parser.exit(2, "空爪全开未确认，已取消。\n")
    return run_pair(root, arm_only)


if __name__ == "__main__":
    main()

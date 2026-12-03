"""View one vendor AR5 V2 arm and inspect its kinematics without stepping physics."""
import argparse
from pathlib import Path
from queue import SimpleQueue
import time

import mujoco
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=['left', 'right'], required=True)
    parser.add_argument('--model', type=Path, help='Override the derived model.xml path')
    parser.add_argument('--sweep', action='store_true', help='Move each joint in turn by +/-0.05 rad using mj_forward only')
    parser.add_argument('--joint', type=int, choices=range(1, 8), help='Select one joint (and restrict --sweep to it)')
    parser.add_argument('--headless-check', action='store_true', help='Check +/-0.05 rad for every joint, print flange poses, exit without a window')
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    path = args.model or project/'third_party/rokae_ar5_v2/derived'/args.arm/'model.xml'
    model = mujoco.MjModel.from_xml_path(str(path))
    if model.nq != 7 or model.nv != 7 or model.njnt != 7 or model.nu != 0:
        raise ValueError('Expected a 7-DOF fixed-base arm with no actuators')
    data = mujoco.MjData(model)
    flange_ids = [i for i in range(model.nbody) if model.body(i).name.endswith('_flan_link')]
    if len(flange_ids) != 1:
        raise ValueError('Expected one flange coordinate frame')
    flange = flange_ids[0]

    def forward(qpos):
        data.qpos[:] = qpos
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        if not np.isfinite(data.xpos).all() or data.time != 0:
            raise ValueError('Kinematic check failed')

    def show_pose(label):
        print(f'{label}: flange xyz(m)={np.round(data.xpos[flange], 7)} '
              f'quat(wxyz)={np.round(data.xquat[flange], 7)}', flush=True)

    qpos = np.zeros(model.nq)
    forward(qpos)
    print(f'{args.arm}: {path}\nMuJoCo {mujoco.__version__}; nq=nv=7; nu=0; no mj_step calls', flush=True)
    show_pose('zero pose')
    if args.headless_check:
        for joint in range(7):
            for angle in [-0.05, 0.05]:
                qpos[:] = 0
                qpos[joint] = angle
                forward(qpos)
                show_pose(f'{model.joint(joint).name} {angle:+.2f} rad')
        print('PASS: 14 single-joint poses; simulation time remains 0.', flush=True)
        return

    # Import the GUI only when explicitly opening a window.
    from mujoco import viewer as mj_viewer

    commands = SimpleQueue()
    selected = (args.joint or 1) - 1
    print('Keys: 1..7 select joint; [ / ] step -/+0.02 rad; R reset all. '
          'Keyboard changes stop the automatic sweep. Mouse controls the camera.', flush=True)
    print('SELECTED', model.joint(selected).name, flush=True)
    start = time.monotonic()
    last_sweep_joint = None
    sweep = args.sweep
    with mj_viewer.launch_passive(model, data, key_callback=commands.put) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, 0, 0.43]
            viewer.cam.distance = 1.65
            viewer.cam.azimuth = 130
            viewer.cam.elevation = -18
            viewer.opt.geomgroup[0] = 0  # Hide collision duplicates; retain all model geometry.
            viewer.opt.geomgroup[1] = 1
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
        while viewer.is_running():
            changed = False
            while not commands.empty():
                key = commands.get()
                if ord('1') <= key <= ord('7'):
                    selected = key-ord('1'); sweep = False; changed = True
                elif key in (ord('['), ord(']')):
                    sweep = False
                    delta = -0.02 if key == ord('[') else 0.02
                    lo, hi = model.jnt_range[selected]
                    qpos[selected] = np.clip(qpos[selected]+delta, lo, hi)
                    changed = True
                elif key in (ord('R'), ord('r')):
                    qpos[:] = 0; sweep = False; changed = True
            if sweep:
                elapsed = time.monotonic()-start
                selected = args.joint-1 if args.joint else int(elapsed//4) % 7
                qpos[:] = 0
                qpos[selected] = 0.05*np.sin(2*np.pi*(elapsed % 4)/4)
                if selected != last_sweep_joint:
                    print('SWEEP', model.joint(selected).name, '+/-0.05 rad', flush=True)
                    last_sweep_joint = selected
            with viewer.lock():
                forward(qpos)
            if changed:
                show_pose(f'{model.joint(selected).name} q={qpos[selected]:+.4f} rad')
            viewer.sync()
            time.sleep(1/60)


if __name__ == '__main__':
    main()

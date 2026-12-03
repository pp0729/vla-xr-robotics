"""V2 scene loading, physical stepping and independent candidate collision probes."""
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .frames import matrix


class V2Scene:
    def arm_qpos(self):
        return self.data.qpos.copy()

    def arm_qvel(self):
        return self.data.qvel.copy()

    def arm_ctrl(self):
        return self.data.ctrl.copy()

    def set_arm_ctrl(self,q):
        self.data.ctrl[:]=q

    def set_arm_on_data(self,data,q):
        data.qpos[:]=q

    def __init__(self, root: Path, config: dict, scene_path: Path):
        self.config = config
        self.scene_path = scene_path
        derived = root/'third_party/rokae_ar5_v2/derived'
        self.urdf_path = derived/'dual_shoulder/dual.urdf'
        mapping = json.loads((derived/'dual_shoulder/layout_and_mapping.json').read_text())
        metadata = json.loads((scene_path.parent/'scene_metadata.json').read_text())
        self.metadata = metadata
        if (not metadata['temporary_layout'] or
                metadata['source_archive_sha256'] != config['source_archive_sha256'] or
                metadata['scene_xml_sha256'] != hashlib.sha256(scene_path.read_bytes()).hexdigest() or
                metadata['source_dual_xml_sha256'] != hashlib.sha256((derived/'dual_shoulder/dual.xml').read_bytes()).hexdigest() or
                metadata['source_dual_urdf_sha256'] != hashlib.sha256(self.urdf_path.read_bytes()).hexdigest() or
                metadata['world_axes'] != {'front':'+X','left':'+Y','up':'+Z'} or
                metadata['mounts'] != mapping['arms']):
            raise ValueError('Operator scene does not match the vetted local V2 source')
        if mapping['arms']['left']['robot_name'] != config['left_robot_name'] or mapping['arms']['right']['robot_name'] != config['right_robot_name']:
            raise ValueError('Left/right V2 identity mismatch')
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
        self.initial = np.asarray(config['initial_joint_positions_rad'], dtype=float)
        if not np.allclose(self.initial,metadata['initial_qpos_rad']):
            raise ValueError('Physical initial pose and generated scene disagree')
        if self.initial.shape!=(14,) or self.model.nq!=14 or self.model.nu!=14 or self.model.njnt!=14:
            raise ValueError('Expected fourteen scalar V2 arm joints and actuators')
        self.joint_names = [self.model.joint(i).name for i in range(14)]
        self.velocity_vendor = np.asarray([entry['velocity_rad_s'] for entry in mapping['joint_order']])
        self.bounds = self.model.jnt_range.copy()
        self.effort = self.model.jnt_actfrcrange[:,1].copy()
        if self.joint_names != [entry['name'] for entry in mapping['joint_order']]:
            raise ValueError('V2 joint mapping changed')
        for i,entry in enumerate(mapping['joint_order']):
            if (not np.allclose(self.bounds[i],entry['bounds_rad']) or
                    not np.isclose(self.effort[i],entry['effort_nm']) or
                    self.model.actuator(i).name != self.joint_names[i]+'_position' or
                    not np.allclose(self.model.actuator_ctrlrange[i],self.bounds[i]) or
                    not np.allclose(self.model.actuator_forcerange[i],[-self.effort[i],self.effort[i]]) or
                    not self.model.jnt_limited[i] or not self.model.jnt_actfrclimited[i] or
                    not self.model.actuator_ctrllimited[i] or not self.model.actuator_forcelimited[i]):
                raise ValueError('Vendor joint/torque/actuator limit mismatch: '+self.joint_names[i])
        if self.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_LIMIT):
            raise ValueError('MuJoCo joint limit solver disabled')
        self.margin = float(config['joint_position_margin_rad'])
        self.lower = self.bounds[:,0]+self.margin
        self.upper = self.bounds[:,1]-self.margin
        if np.any(self.initial<self.lower) or np.any(self.initial>self.upper):
            raise ValueError('Initial pose violates the vendor joint margin')
        if float(config['working_joint_velocity_rad_s']) >= float(np.min(self.velocity_vendor)):
            raise ValueError('Simulation joint velocity cap must be below all vendor caps')
        self.control_dt = float(config['control_period_s'])
        self.physics_dt = float(self.model.opt.timestep)
        ratio = self.control_dt/self.physics_dt
        if not math.isclose(ratio,round(ratio),abs_tol=1e-10) or ratio!=5:
            raise ValueError('Control/physics ratio is not 100/500 Hz')
        self.steps = int(round(ratio))
        kp,kv=float(config['sim_servo_kp']),float(config['sim_servo_kv'])
        if not (np.isfinite(kp) and np.isfinite(kv) and kp>0 and kv>0):
            raise ValueError('Invalid temporary servo coefficients')
        self.model.actuator_gainprm[:,0] = kp
        self.model.actuator_biasprm[:,1] = -kp
        self.model.actuator_biasprm[:,2] = -kv
        self.flange_names = {side: config[side+'_robot_name']+'_flan_link' for side in ('left','right')}
        self.risk_pairs = []
        names = [(config['left_robot_name']+'_link7',config['right_robot_name']+'_link5',config['inter_arm_clearance_m']),
                 (config['left_robot_name']+'_link7',config['right_robot_name']+'_link6',config['inter_arm_clearance_m']),
                 (config['left_robot_name']+'_link7',config['right_robot_name']+'_link7',config['inter_arm_clearance_m']),
                 (config['left_robot_name']+'_link6',config['right_robot_name']+'_link5',config['inter_arm_clearance_m'])]
        names += [(config[side+'_robot_name']+'_base',config[side+'_robot_name']+'_link2',config['base_link2_clearance_m'])
                  for side in ('left','right')]
        body_geoms={}
        for gid in range(self.model.ngeom):
            if self.model.geom_contype[gid]:
                body=self.model.body(int(self.model.geom_bodyid[gid])).name
                body_geoms.setdefault(body,[]).append(gid)
        for a,b,clearance in names:
            if len(body_geoms.get(a,[]))!=1 or len(body_geoms.get(b,[]))!=1:
                raise ValueError('Risk pair collision geom missing or duplicated')
            self.risk_pairs.append((body_geoms[a][0],body_geoms[b][0],float(clearance)))
        table=self.model.geom('temporary_table_top').id
        self.table_pairs=[(table,gid,.01) for body,geoms in body_geoms.items()
                          if body.startswith(config['left_robot_name']+'_') or body.startswith(config['right_robot_name']+'_')
                          for gid in geoms]
        self.reset()

    def reset(self):
        self._clearance_cache=None
        mujoco.mj_resetData(self.model,self.data)
        self.data.qpos[:] = self.initial
        self.data.ctrl[:] = self.initial
        mujoco.mj_forward(self.model,self.data)
        if self.data.ncon:
            raise ValueError('Initial V2 scene contacts the temporary table or itself')

    def flange(self, side):
        body=self.data.body(self.flange_names[side])
        return matrix(body.xpos.copy(),body.xquat.copy())

    def flange_at(self,side,q):
        """Independent FK probe; never alter running MuJoCo state."""
        mujoco.mj_resetData(self.model,self.scratch)
        self.scratch.qpos[:]=q
        mujoco.mj_forward(self.model,self.scratch)
        body=self.scratch.body(self.flange_names[side])
        return matrix(body.xpos.copy(),body.xquat.copy())

    def event_sides(self,bodies):
        return [side for side in ('left','right') if any(
            body.startswith(self.config[side+'_robot_name']+'_') for body in bodies)]

    def clearance_distances(self,q):
        mujoco.mj_resetData(self.model,self.scratch)
        self.scratch.qpos[:]=q
        mujoco.mj_forward(self.model,self.scratch)
        return {(a,b):float(mujoco.mj_geomDistance(
            self.model,self.scratch,a,b,1.0,np.zeros(6)))
            for a,b,_ in self.risk_pairs+self.table_pairs}

    def recovery_pairs(self,actual_q,ctrl_q,end_q):
        """Permit retreat, but never let a lagged actual pose ratchet ctrl inward.

        The prior rule compared a proposed target only against actual qpos.
        Near a table, actual qpos lagged a safer ctrl: successive targets
        could each improve on actual while lowering ctrl clearance. Compare
        against both current physical and commanded clearances instead.
        """
        live=(np.array_equal(actual_q,self.data.qpos) and
              np.array_equal(ctrl_q,self.data.ctrl))
        if live:
            key=(float(self.data.time),self.data.qpos.tobytes(),self.data.ctrl.tobytes())
            if self._clearance_cache is None or self._clearance_cache[0]!=key:
                self._clearance_cache=(key,self.clearance_distances(actual_q),
                                       self.clearance_distances(ctrl_q))
            actual,command=self._clearance_cache[1:]
        else:
            actual=self.clearance_distances(actual_q)
            command=self.clearance_distances(ctrl_q)
        proposed=self.clearance_distances(end_q)
        moving={side for side,sl in (('left',slice(0,7)),('right',slice(7,14)))
                if np.max(np.abs(np.asarray(end_q)[sl]-np.asarray(ctrl_q)[sl]))>1e-9}
        result=set()
        for a,b,clearance in self.risk_pairs+self.table_pairs:
            old_actual,old_command,new=actual[a,b],command[a,b],proposed[a,b]
            if min(old_actual,old_command)>=clearance:
                continue
            bodies=[self.model.body(int(self.model.geom_bodyid[g])).name for g in (a,b)]
            if not moving.intersection(self.event_sides(bodies)):
                # An unrelated arm can move while this pair stays unchanged.
                allowed=new>=old_command-1e-8
            else:
                allowed=(new>max(old_actual,old_command)+1e-8 or
                         (old_command>=clearance and new>=old_command-1e-8))
            if allowed:
                result.add((a,b))
        return result

    def contact_details(self, data, source, with_force=False):
        result=[]
        for i in range(data.ncon):
            c=data.contact[i]
            ids=[int(c.geom1),int(c.geom2)]
            force=np.zeros(6)
            if with_force:
                mujoco.mj_contactForce(self.model,data,i,force)
            result.append({'source':source,
                           'geoms':[self.model.geom(g).name or f'geom[{g}]' for g in ids],
                           'bodies':[self.model.body(int(self.model.geom_bodyid[g])).name for g in ids],
                           'distance_m':float(c.dist),
                           'normal_force_N':float(force[0]) if with_force else None})
            result[-1]['sides']=self.event_sides(result[-1]['bodies'])
        return result

    def check_pose(self,q,*,enforce_margin=True,recovery_from=None,recovery_pairs=None):
        q=np.asarray(q,dtype=float)
        if q.shape!=(14,) or not np.isfinite(q).all():
            return [{'source':'numeric','reason':'nonfinite candidate','sides':['left','right']}]
        lower=self.lower if enforce_margin else self.bounds[:,0]
        upper=self.upper if enforce_margin else self.bounds[:,1]
        violations=np.flatnonzero((q<lower-1e-9)|(q>upper+1e-9))
        if len(violations):
            return [{'source':'joint_margin' if enforce_margin else 'vendor_joint_limit',
                     'joint_name':self.joint_names[int(i)],
                     'side':'left' if i<7 else 'right',
                     'sides':['left' if i<7 else 'right'],
                     'position_rad':float(q[i]),'lower_rad':float(lower[i]),
                     'upper_rad':float(upper[i]),
                     'reason':'joint position outside '+('working margin' if enforce_margin else 'vendor limit')}
                    for i in violations]
        if recovery_pairs is None and recovery_from is not None:
            actual_q,ctrl_q=recovery_from
            recovery_pairs=self.recovery_pairs(np.asarray(actual_q),np.asarray(ctrl_q),q)
        recovering=recovery_pairs or set()
        mujoco.mj_resetData(self.model,self.scratch)
        self.scratch.qpos[:] = q
        self.scratch.ctrl[:] = q
        mujoco.mj_forward(self.model,self.scratch)
        contacts=self.contact_details(self.scratch,'candidate_static')
        if contacts:
            return contacts
        clearance_issues=[]
        for a,b,clearance in self.risk_pairs+self.table_pairs:
            nearest=np.zeros(6)
            distance=float(mujoco.mj_geomDistance(self.model,self.scratch,a,b,1.0,nearest))
            if distance<clearance and (a,b) not in recovering:
                clearance_issues.append({'source':'candidate_clearance','bodies':[
                    self.model.body(int(self.model.geom_bodyid[g])).name for g in (a,b)],
                    'geoms':[self.model.geom(g).name or f'geom[{g}]' for g in (a,b)],
                    'distance_m':distance,'required_m':clearance})
                clearance_issues[-1]['sides']=self.event_sides(clearance_issues[-1]['bodies'])
        return clearance_issues

    def check_motion(self, next_ctrl):
        actual=self.data.qpos.copy()
        # Record every close pair, not just the first one returned by
        # check_pose. Servo lag may carry multiple links into clearance at
        # once. A command increasing distance on such a pair must be allowed
        # to escape; physical contacts and newly endangered pairs still stop.
        recovering=self.recovery_pairs(actual,self.data.ctrl,next_ctrl)
        for label,q in (('actual',actual),('midpoint',.5*(actual+next_ctrl)),
                        ('final_ctrl',next_ctrl),
                        ('velocity_50ms',actual+self.data.qvel*.05),
                        ('velocity_100ms',actual+self.data.qvel*.10)):
            problem=self.check_pose(q,enforce_margin=label in ('midpoint','final_ctrl'),
                                    recovery_pairs=recovering)
            if problem:
                for entry in problem:
                    entry['probe']=label
                return problem
        return []

    def step(self):
        event=None
        for _ in range(self.steps):
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                return [{'source':'numeric_actual','reason':'nonfinite physical state'}]
            mujoco.mj_step(self.model,self.data)
            if self.data.ncon and event is None:
                event=self.contact_details(self.data,'actual_physics',with_force=True)
        return event

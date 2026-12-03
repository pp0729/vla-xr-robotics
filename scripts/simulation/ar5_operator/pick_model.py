"""Name-mapped physical dual AR5, simplified OmniPicker and bottle/plate scene.

Only intended finger-pad/bottle and bottle/support contacts are permitted. All
candidate probes use independent MjData and copy the current object state.
"""
import hashlib
import json
import math
import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


SIDES=('left','right')


class PickScene:
    def __init__(self, root: Path, config: dict, scene_path: Path):
        self.config=config
        self.scene_path=scene_path
        self.full_urdf_path=scene_path.parent/'dual_with_omni.urdf'
        self.urdf_path=scene_path.parent/'dual_with_omni_ik.urdf'
        self.metadata=json.loads((scene_path.parent/'scene_metadata.json').read_text())
        config_sha256=hashlib.sha256(json.dumps(
            config,sort_keys=True,separators=(',',':'),ensure_ascii=False
        ).encode('utf-8')).hexdigest()
        if (not self.metadata.get('temporary_layout') or
                not self.metadata.get('simplified_one_dof_gripper') or
                self.metadata.get('config_sha256')!=config_sha256 or
                self.metadata['scene_sha256']!=hashlib.sha256(scene_path.read_bytes()).hexdigest() or
                self.metadata['urdf_sha256']!=hashlib.sha256(self.full_urdf_path.read_bytes()).hexdigest() or
                self.metadata.get('ik_urdf_sha256')!=hashlib.sha256(self.urdf_path.read_bytes()).hexdigest()):
            raise ValueError('Pick scene integrity or temporary-layout metadata mismatch')
        kin_only=copy.deepcopy(ET.parse(self.full_urdf_path).getroot())
        for link in kin_only.findall('link'):
            for child in list(link):
                if child.tag in ('visual','collision'):
                    link.remove(child)
        if ET.tostring(kin_only)!=ET.tostring(ET.parse(self.urdf_path).getroot()):
            raise ValueError('Placo lightweight URDF differs from full URDF beyond geometry')
        for sleeve in self.metadata.get('contact_revision',{}).get('sleeves',{}).values():
            if hashlib.sha256((scene_path.parent/sleeve['mesh_relative']).read_bytes()).hexdigest()!=sleeve['mesh_sha256']:
                raise ValueError('B sleeve mesh integrity mismatch')
        for solid in self.metadata.get('contact_revision',{}).get('solids',{}).values():
            for part in solid['parts']:
                if hashlib.sha256((scene_path.parent/part['mesh_relative']).read_bytes()).hexdigest()!=part['mesh_sha256']:
                    raise ValueError('B finger/base collision mesh integrity mismatch')
        self.model=mujoco.MjModel.from_xml_path(str(scene_path))
        self.data=mujoco.MjData(self.model)
        self.scratch=mujoco.MjData(self.model)
        # A look-ahead must never alter the live integrator state.
        self.actuation_probe=mujoco.MjData(self.model)
        self.gravity_data=mujoco.MjData(self.model)
        self.joint_names=[f'{config[side+"_robot_name"]}_joint_{i}'
                          for side in SIDES for i in range(1,8)]
        self.arm_joint_ids=np.asarray([self.model.joint(n).id for n in self.joint_names],int)
        self.arm_qpos_ids=np.asarray([self.model.jnt_qposadr[j] for j in self.arm_joint_ids],int)
        self.arm_qvel_ids=np.asarray([self.model.jnt_dofadr[j] for j in self.arm_joint_ids],int)
        self.arm_actuator_ids=np.asarray([self.model.actuator(n+'_position').id for n in self.joint_names],int)
        if len(set(self.arm_qpos_ids))!=14 or len(set(self.arm_actuator_ids))!=14:
            raise ValueError('Arm names do not map to fourteen unique qpos/actuators')
        self.bounds=self.model.jnt_range[self.arm_joint_ids].copy()
        self.effort=self.model.jnt_actfrcrange[self.arm_joint_ids,1].copy()
        mapping=json.loads((root/'third_party/rokae_ar5_v2/derived/dual_shoulder/layout_and_mapping.json').read_text())
        entries=mapping['joint_order']
        if [e['name'] for e in entries]!=self.joint_names:
            raise ValueError('Vendor left/right joint identity mismatch')
        self.velocity_vendor=np.asarray([e['velocity_rad_s'] for e in entries])
        for i,e in enumerate(entries):
            a=self.arm_actuator_ids[i]
            if (not np.allclose(self.bounds[i],e['bounds_rad']) or
                    not np.isclose(self.effort[i],e['effort_nm']) or
                    not np.allclose(self.model.actuator_ctrlrange[a],self.bounds[i]) or
                    not np.allclose(self.model.actuator_forcerange[a],[-self.effort[i],self.effort[i]]) or
                    not self.model.jnt_limited[self.arm_joint_ids[i]] or
                    not self.model.actuator_ctrllimited[a] or not self.model.actuator_forcelimited[a]):
                raise ValueError('Vendor arm limit mismatch: '+e['name'])
        if self.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_LIMIT):
            raise ValueError('MuJoCo joint limit solver disabled')
        self.vendor_sim=config.get('simulation_action_policy')=='vendor_limits_only'
        self.margin=0.0 if self.vendor_sim else float(config['joint_position_margin_rad'])
        self.lower=self.bounds[:,0]+self.margin
        self.upper=self.bounds[:,1]-self.margin
        self.initial=np.asarray(config['initial_joint_positions_rad'],float)
        if self.initial.shape!=(14,) or np.any(self.initial<self.lower) or np.any(self.initial>self.upper):
            raise ValueError('Initial arm pose outside working joint limits')
        if not self.vendor_sim and float(config['working_joint_velocity_rad_s'])>=min(self.velocity_vendor):
            raise ValueError('Working speed must stay below the vendor limits')
        self.control_dt=float(config['control_period_s'])
        self.physics_dt=float(self.model.opt.timestep)
        ratio=self.control_dt/self.physics_dt
        if not math.isclose(ratio,5,abs_tol=1e-10):
            raise ValueError('Expected 100 Hz control and 500 Hz physics')
        self.steps=5
        kp,kv=float(config['sim_servo_kp']),float(config['sim_servo_kv'])
        if kp<=0 or kv<=0 or not np.isfinite([kp,kv]).all():
            raise ValueError('Invalid finite position-servo gains')
        self.model.actuator_gainprm[self.arm_actuator_ids,0]=kp
        self.model.actuator_biasprm[self.arm_actuator_ids,1]=-kp
        self.model.actuator_biasprm[self.arm_actuator_ids,2]=-kv
        self.gripper_actuator_ids={s:self.model.actuator(s+'_omni_close').id for s in SIDES}
        self.gripper_qpos_ids={s:int(self.model.joint(s+'_omni_narrow_hinge').qposadr[0]) for s in SIDES}
        self.gripper_qvel_ids={s:int(self.model.joint(s+'_omni_narrow_hinge').dofadr[0]) for s in SIDES}
        self.gripper_wide_qpos_ids={s:int(self.model.joint(s+'_omni_wide_hinge').qposadr[0]) for s in SIDES}
        if self.vendor_sim:
            for aid in self.gripper_actuator_ids.values():
                cap=float(config['gripper_force_limit_nm'])
                if not self.model.actuator_forcelimited[aid] or not np.allclose(self.model.actuator_forcerange[aid],[-cap,cap]):
                    raise ValueError('B historical simulation gripper force cap mismatch')
        self.bottle_qpos_id=int(self.model.joint('bottle_free').qposadr[0])
        self.base_collision_geom_ids={s:[g for g in range(self.model.ngeom)
            if self.model.geom(g).name.startswith(s+'_omni_base_collision')] for s in SIDES}
        self.bottle_collision_geom_ids=[self.model.geom(name).id
                                        for name in ('bottle_body','bottle_neck','bottle_cap')]
        self.flange_names={s:s+'_grasp_tcp' for s in SIDES}
        self.risk_pairs=[]
        def one_geom(body):
            ids=[i for i in range(self.model.ngeom)
                 if self.model.geom_contype[i] and self.model.body(int(self.model.geom_bodyid[i])).name==body]
            if len(ids)!=1:raise ValueError('Missing or duplicate collision geom for '+body)
            return ids[0]
        left,right=config['left_robot_name'],config['right_robot_name']
        for a,b,clear in ([] if self.vendor_sim else [(left+'_link7',right+'_link5',config['inter_arm_clearance_m']),
                          (left+'_link7',right+'_link6',config['inter_arm_clearance_m']),
                          (left+'_link7',right+'_link7',config['inter_arm_clearance_m']),
                          (left+'_link6',right+'_link5',config['inter_arm_clearance_m'])]+[
                          (config[s+'_robot_name']+'_base',config[s+'_robot_name']+'_link2',config['base_link2_clearance_m']) for s in SIDES]):
            self.risk_pairs.append((one_geom(a),one_geom(b),float(clear)))
        table=self.model.geom('temporary_table_top').id
        self.table_pairs=[]
        for gid in range(self.model.ngeom):
            if not self.model.geom_contype[gid]:continue
            body=self.model.body(int(self.model.geom_bodyid[gid])).name
            if any(body.startswith(config[s+'_robot_name']+'_') or body.startswith(s+'_omni_') for s in SIDES):
                self.table_pairs.append((table,gid,.01))
        self.bottle_reset_pose=np.asarray([*self.config['bottle_start_xyz_m'],1,0,0,0],float)
        self.plate_body_id=self.model.body('receiving_plate').id
        if int(self.model.body_parentid[self.plate_body_id])!=0:
            raise ValueError('Adjustable plate must be a fixed world child')
        self.plate_reset_pose=np.r_[self.model.body_pos[self.plate_body_id].copy(),
                                    self.model.body_quat[self.plate_body_id].copy()]
        self.reset()

    def arm_qpos(self):return self.data.qpos[self.arm_qpos_ids].copy()
    def arm_qvel(self):return self.data.qvel[self.arm_qvel_ids].copy()
    def arm_ctrl(self):return self.data.ctrl[self.arm_actuator_ids].copy()

    def arm_gravity_ctrl_offset(self):
        """Position-servo offset for gravity, without touching live physics.

        At zero velocity, MuJoCo's bias minus passive force is the arm torque
        needed to hold the current measured posture. The position actuator
        generates kp*(ctrl-q), so tau/kp offsets the actuator command while
        leaving the IK joint target and vendor force caps intact. Bottle
        contact load is intentionally not inferred from this calculation.
        """
        probe=self.gravity_data
        probe.qpos[:]=self.data.qpos
        probe.qvel[:]=0
        mujoco.mj_forward(self.model,probe)
        ids=self.arm_qvel_ids
        torque=probe.qfrc_bias[ids]-probe.qfrc_passive[ids]
        gains=self.model.actuator_gainprm[self.arm_actuator_ids,0]
        if (not np.isfinite(torque).all() or not np.isfinite(gains).all() or
                np.any(gains<=0)):
            raise FloatingPointError('Nonfinite gravity torque or arm servo gain')
        torque=np.clip(torque,-self.effort,self.effort)
        return torque/gains
    def set_arm_ctrl(self,q):self.data.ctrl[self.arm_actuator_ids]=q
    def set_arm_on_data(self,data,q):data.qpos[self.arm_qpos_ids]=q
    def gripper_ctrl(self,side):return float(self.data.ctrl[self.gripper_actuator_ids[side]])
    def set_gripper_ctrl(self,side,target):self.data.ctrl[self.gripper_actuator_ids[side]]=target
    def gripper_actual(self,side):return float(self.data.qpos[self.gripper_qpos_ids[side]])
    def gripper_velocity(self,side):return float(self.data.qvel[self.gripper_qvel_ids[side]])
    def gripper_actuator_force(self,side):return float(self.data.actuator_force[self.gripper_actuator_ids[side]])
    def gripper_pad_center_distance_m(self,side):
        narrow=self.data.geom(side+('_narrow_finger_pad_0' if self.vendor_sim else '_narrow_finger_pad_1')).xpos
        wide=self.data.geom(side+('_wide_finger_pad_0' if self.vendor_sim else '_wide_finger_pad_1')).xpos
        return float(np.linalg.norm(narrow-wide))
    def gripper_net_opening_m(self,side):
        """Signed closest surface gap between opposed active central pads."""
        narrow=self.model.geom(side+('_narrow_finger_pad_0' if self.vendor_sim else '_narrow_finger_pad_1')).id
        wide=self.model.geom(side+('_wide_finger_pad_0' if self.vendor_sim else '_wide_finger_pad_1')).id
        return float(mujoco.mj_geomDistance(
            self.model,self.data,narrow,wide,1.0,np.zeros(6)))

    def bottle_body_bottom_clearance_m(self):
        """Lowest point of the tilted body cylinder above the table top."""
        gid=self.model.geom('bottle_body').id
        geom=self.data.geom(gid)
        normal_z=float(geom.xmat.reshape(3,3)[2,2])
        radius,half_height=(float(v) for v in self.model.geom_size[gid,:2])
        bottom=(float(geom.xpos[2])-half_height*abs(normal_z)-
                radius*math.sqrt(max(0.,1.-normal_z*normal_z)))
        return bottom-float(self.config['temporary_table_top_z_m'])

    def bottle_base_clearance_m(self,side,data=None):
        """Closest measured surface clearance from bottle to gripper base."""
        state=self.data if data is None else data
        bases=self.base_collision_geom_ids[side]
        bottle=self.bottle_collision_geom_ids
        if not bases:
            raise ValueError('No segmented gripper-base collision geometry for '+side)
        closest=None
        for base in bases:
            for obj in bottle:
                distance=float(mujoco.mj_geomDistance(
                    self.model,state,base,obj,1.0,np.zeros(6)))
                if closest is None or distance<closest['distance_m']:
                    closest={'distance_m':distance,
                             'base_geom':self.model.geom(base).name,
                             'bottle_geom':self.model.geom(obj).name}
        return closest

    def predict_actuation(self,arm_ctrl,gripper_ctrl,*,horizon_s=None):
        """Isolated physical forecast of arms, closing fingers and free bottle.

        This detects interactions missed by an arm-qpos-only sample. The finite
        horizon is advisory, not a guarantee of future collision avoidance.
        """
        if horizon_s is None:
            horizon_s=float(self.config.get('collision_prediction_horizon_s',.08))
        if not (math.isfinite(horizon_s) and 0<horizon_s<=.2):
            raise ValueError('Invalid finite prediction horizon')
        arm_ctrl=np.asarray(arm_ctrl,float)
        if arm_ctrl.shape!=(14,) or not np.isfinite(arm_ctrl).all():
            return [{'source':'numeric_prediction','reason':'nonfinite arm ctrl',
                     'sides':list(SIDES)}]
        if any(s not in gripper_ctrl or not np.isfinite(gripper_ctrl[s]) for s in SIDES):
            return [{'source':'numeric_prediction','reason':'nonfinite gripper ctrl',
                     'sides':list(SIDES)}]
        mujoco.mj_copyData(self.actuation_probe,self.model,self.data)
        self.actuation_probe.ctrl[self.arm_actuator_ids]=arm_ctrl
        for side in SIDES:
            self.actuation_probe.ctrl[self.gripper_actuator_ids[side]]=gripper_ctrl[side]
        steps=max(1,int(math.ceil(horizon_s/self.physics_dt)))
        for i in range(steps):
            mujoco.mj_step(self.model,self.actuation_probe)
            if not (np.isfinite(self.actuation_probe.qpos).all() and
                    np.isfinite(self.actuation_probe.qvel).all()):
                return [{'source':'numeric_prediction','reason':'nonfinite predicted state',
                         'sides':list(SIDES),'time_ahead_s':(i+1)*self.physics_dt}]
            dangerous=[e for e in self.contact_details(
                self.actuation_probe,'predicted_physics',with_force=True)
                if e['category']=='danger']
            if dangerous:
                for e in dangerous:e['time_ahead_s']=(i+1)*self.physics_dt
                return dangerous
        return []

    def reset(self):
        # Only the main owner's stopped-recording reset relocates this fixed
        # support. Its visual and collision pieces retain one rigid transform.
        plate_changed=(not np.array_equal(self.model.body_pos[self.plate_body_id],self.plate_reset_pose[:3]) or
                       not np.array_equal(self.model.body_quat[self.plate_body_id],self.plate_reset_pose[3:]))
        self.model.body_pos[self.plate_body_id]=self.plate_reset_pose[:3]
        self.model.body_quat[self.plate_body_id]=self.plate_reset_pose[3:]
        mujoco.mj_resetData(self.model,self.data)
        if plate_changed:
            # Fixed-body collision BVH/constants must follow the new support.
            mujoco.mj_setConst(self.model,self.data)
        self.set_arm_on_data(self.data,self.initial)
        self.set_arm_ctrl(self.initial)
        opening=float(self.config['gripper_open_joint_rad'])
        for side in SIDES:
            self.data.qpos[self.gripper_qpos_ids[side]]=opening
            self.data.qpos[self.gripper_wide_qpos_ids[side]]=-opening
            self.set_gripper_ctrl(side,opening)
        self.data.qpos[self.bottle_qpos_id:self.bottle_qpos_id+7]=self.bottle_reset_pose
        mujoco.mj_forward(self.model,self.data)
        dangerous=[c for c in self.contact_details(self.data,'initial') if c['category']=='danger']
        if dangerous:raise ValueError('Dangerous initial contact: '+str(dangerous[:2]))

    def plate_pose(self,data=None):
        data=self.data if data is None else data
        return np.r_[data.xpos[self.plate_body_id],data.xquat[self.plate_body_id]].copy()

    def _tcp(self,data,side):
        site=data.site(self.flange_names[side])
        result=np.eye(4)
        result[:3,:3]=site.xmat.reshape(3,3)
        result[:3,3]=site.xpos
        return result
    def flange(self,side):return self._tcp(self.data,side)
    def flange_at(self,side,q):
        self._scratch_with(q)
        return self._tcp(self.scratch,side)
    def _scratch_with(self,q):
        self.scratch.qpos[:]=self.data.qpos
        self.scratch.qvel[:]=self.data.qvel
        self.scratch.ctrl[:]=self.data.ctrl
        self.set_arm_on_data(self.scratch,q)
        mujoco.mj_forward(self.model,self.scratch)
    def event_sides(self,bodies):
        return [s for s in SIDES if any(b.startswith(self.config[s+'_robot_name']+'_') or
                b.startswith(s+'_omni_') for b in bodies)]
    @staticmethod
    def _category(geoms):
        a,b=geoms
        bottle=lambda n:n.startswith('bottle_')
        pad=lambda n:'_finger_pad_' in n or '_finger_solid_3_' in n
        gripper_base=lambda n:n.startswith(('left_omni_base_collision',
                                            'right_omni_base_collision'))
        support=lambda n:n=='temporary_table_top' or n.startswith('plate_')
        if (bottle(a) and pad(b)) or (bottle(b) and pad(a)):
            return 'finger_bottle'
        if ((bottle(a) and b.startswith('plate_edge_')) or
                (bottle(b) and a.startswith('plate_edge_'))):
            # Physical tray-wall contact is recorded separately; it is not
            # evidence of placement on the horizontal floor.
            return 'bottle_plate_edge'
        if (bottle(a) and support(b)) or (bottle(b) and support(a)):
            return 'bottle_support'
        if (bottle(a) and gripper_base(b)) or (bottle(b) and gripper_base(a)):
            # Preserve the MuJoCo contact and its force; only the software
            # motion/fault gate for this specified pair is removed.
            return 'bottle_gripper_base'
        return 'danger'
    def contact_details(self,data,source,with_force=False):
        result=[]
        for i in range(data.ncon):
            c=data.contact[i]
            ids=[int(c.geom1),int(c.geom2)]
            geoms=[self.model.geom(g).name or f'geom[{g}]' for g in ids]
            bodies=[self.model.body(int(self.model.geom_bodyid[g])).name for g in ids]
            force=np.zeros(6)
            if with_force:mujoco.mj_contactForce(self.model,data,i,force)
            frame=np.asarray(c.frame,dtype=float).reshape(3,3)
            entry={'source':source,'geoms':geoms,'bodies':bodies,
                'category':self._category(geoms),'sides':self.event_sides(bodies),
                'distance_m':float(c.dist),'normal_force_N':float(force[0]) if with_force else None,
                'position_world_m':np.asarray(c.pos,dtype=float).tolist(),
                'contact_frame_first_axis_world':frame[0].tolist()}
            if with_force and (entry['category'] in ('finger_bottle','bottle_gripper_base','danger')):
                # MuJoCo returns contact force/torque in the contact frame.
                # The complete vector is diagnostic only; its sign depends on
                # geom order and must not be used as an uncalibrated controller.
                entry['force_contact_frame_6d']=force.tolist()
                entry['tangent_force_norm_N']=float(np.linalg.norm(force[1:3]))
                entry['force_world_N']=(frame.T@force[:3]).tolist()
            result.append(entry)
        return result

    def grasp_contact_state(self,side):
        """Classify measured pad contacts; this never changes physics state.

        Neck/cap contact is not proof of a body grasp. The 13:55 field
        failure touched the cap before lifting; the successful scripted body
        grasps had bilateral body contacts and no upper pad contact.
        """
        body={'narrow':False,'wide':False}
        upper=[]
        supported=False
        table_supported=False
        for contact in getattr(self,'last_contacts',[]):
            geoms=contact.get('geoms',[])
            supported|=contact.get('category') in ('bottle_support','bottle_plate_edge')
            table_supported|=(contact.get('category')=='bottle_support' and
                              'temporary_table_top' in geoms)
            for kind in body:
                pad=any(name.startswith((f'{side}_{kind}_finger_pad_',f'{side}_{kind}_finger_solid_3_')) for name in geoms)
                if pad and 'bottle_body' in geoms:
                    body[kind]=True
                if pad and any(name in geoms for name in ('bottle_neck','bottle_cap')):
                    upper.append({'geoms':geoms,
                                  'normal_force_N':contact.get('normal_force_N'),
                                  'distance_m':contact.get('distance_m')})
        return {'body_contact':body,'body_bilateral':all(body.values()),
                'upper_contacts':upper,'bottle_supported':supported,
                'table_supported':table_supported,
                'body_bottom_clearance_m':self.bottle_body_bottom_clearance_m()}
    def clearance_distances(self,q):
        self._scratch_with(q)
        return {(a,b):float(mujoco.mj_geomDistance(self.model,self.scratch,a,b,1.,np.zeros(6)))
                for a,b,_ in self.risk_pairs+self.table_pairs}
    def recovery_pairs(self,actual_q,ctrl_q,end_q):
        actual=self.clearance_distances(actual_q)
        command=self.clearance_distances(ctrl_q)
        proposed=self.clearance_distances(end_q)
        moving={s for s,sl in [('left',slice(0,7)),('right',slice(7,14))]
                if np.max(np.abs(end_q[sl]-ctrl_q[sl]))>1e-9}
        allowed=set()
        for a,b,clear in self.risk_pairs+self.table_pairs:
            old_actual,old_command,new=actual[a,b],command[a,b],proposed[a,b]
            if min(old_actual,old_command)>=clear:continue
            bodies=[self.model.body(int(self.model.geom_bodyid[g])).name for g in (a,b)]
            if not moving.intersection(self.event_sides(bodies)):
                okay=new>=old_command-1e-8
            else:
                okay=(new>max(old_actual,old_command)+1e-8 or
                      (old_command>=clear and new>=old_command-1e-8))
            if okay:allowed.add((a,b))
        return allowed
    def check_pose(self,q,*,enforce_margin=True,recovery_from=None,recovery_pairs=None):
        q=np.asarray(q,float)
        if q.shape!=(14,) or not np.isfinite(q).all():
            return [{'source':'numeric','reason':'nonfinite arm target','sides':list(SIDES)}]
        lo=self.lower if enforce_margin else self.bounds[:,0]
        hi=self.upper if enforce_margin else self.bounds[:,1]
        violations=np.flatnonzero((q<lo-1e-9)|(q>hi+1e-9))
        if len(violations):
            return [{'source':'joint_margin' if enforce_margin else 'vendor_joint_limit',
                     'joint_name':self.joint_names[int(i)],'sides':[SIDES[int(i)//7]],
                     'position_rad':float(q[i]),'lower_rad':float(lo[i]),'upper_rad':float(hi[i])}
                    for i in violations]
        if recovery_pairs is None and recovery_from is not None:
            recovery_pairs=self.recovery_pairs(*recovery_from,q)
        recovering=recovery_pairs or set()
        self._scratch_with(q)
        issues=[e for e in self.contact_details(self.scratch,'candidate_static') if e['category']=='danger']
        if issues:return issues
        for a,b,clear in self.risk_pairs+self.table_pairs:
            dist=float(mujoco.mj_geomDistance(self.model,self.scratch,a,b,1.,np.zeros(6)))
            if dist<clear and (a,b) not in recovering:
                geoms=[self.model.geom(g).name or f'geom[{g}]' for g in (a,b)]
                bodies=[self.model.body(int(self.model.geom_bodyid[g])).name for g in (a,b)]
                issues.append({'source':'candidate_clearance','geoms':geoms,'bodies':bodies,
                               'sides':self.event_sides(bodies),'distance_m':dist,'required_m':clear})
        return issues
    def check_motion(self,next_ctrl):
        actual=self.arm_qpos()
        current=self.arm_ctrl()
        recovering=self.recovery_pairs(actual,current,next_ctrl)
        for label,q in [('actual',actual),('midpoint',.5*(actual+next_ctrl)),
                        ('final_ctrl',next_ctrl),('velocity_50ms',actual+self.arm_qvel()*.05),
                        ('velocity_100ms',actual+self.arm_qvel()*.1)]:
            # Actual motion can lag a target by a tiny amount past the soft
            # work margin. Applying that margin to the midpoint traps inward
            # recovery. All probes retain the vendor hard bounds, contact and
            # clearance checks; the final commanded target keeps work margin.
            problem=self.check_pose(q,enforce_margin=label=='final_ctrl',
                                    recovery_pairs=recovering)
            if problem:
                for e in problem:e['probe']=label
                return problem
        return []
    def step(self,stop_on_danger=True):
        """Advance one control interval; preserve first dangerous contact.

        A new danger interrupts the interval so the controller can brake at
        once. Once an actual-contact fault is latched, the bounded brake is
        already active and the remaining intervals integrate all five 2 ms
        substeps. This prevents fault mode from silently running at 100 Hz
        control with only 100 Hz physical time progression.
        """
        self.last_contacts=[]
        first_danger=[]
        for _ in range(self.steps):
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                return [{'source':'numeric_actual','reason':'nonfinite physical state','sides':list(SIDES)}]
            mujoco.mj_step(self.model,self.data)
            self.last_contacts=(self.contact_details(self.data,'actual_physics',with_force=True)
                                if self.data.ncon else [])
            if self.last_contacts:
                dangerous=[e for e in self.last_contacts if e['category']=='danger']
                if dangerous and not first_danger:
                    first_danger=dangerous
                    if stop_on_danger:return first_danger
        return first_danger or None

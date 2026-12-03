"""Read-only MuJoCo viewer overlays for the independent AR5 operator path.

All FK probes use private MjData. The y-offset skeleton exists solely in
viewer.user_scn and never enters collision, IK, servo, or physical state.
"""
import math

import mujoco
import numpy as np

from .frames import matrix, pose_error


POSE_COLORS = {
    'raw_request':np.array([0.0,0.9,1.0,1.0],np.float32),
    'accepted_ik':np.array([1.0,0.2,0.8,1.0],np.float32),
    'final_ctrl':np.array([1.0,0.8,0.0,1.0],np.float32),
    'physical':np.array([1.0,1.0,1.0,1.0],np.float32),
}
AXIS_COLORS = [np.array(c,np.float32) for c in
               ([1,0.2,0.2,1],[0.2,1,0.2,1],[0.2,0.4,1,1])]
SIDES=('left','right')
SIDE_OFFSET=np.array([0.0,0.95,0.0])


class OperatorVisuals:
    def __init__(self,scene,*,tcp_crosshair=True):
        self.scene=scene
        self.collision_debug=False
        from .crosshair import LeftCrosshair
        self.crosshair = LeftCrosshair(scene.model) if hasattr(scene, "_tcp") and scene.model.ncam else None
        self.tcp_crosshair = bool(tcp_crosshair)
        self.ik_data=mujoco.MjData(scene.model)
        self.ctrl_data=mujoco.MjData(scene.model)
        self.body_names={side:[scene.config[side+'_robot_name']+'_'+name
                          for name in ('base','link1','link2','link3','link4','link5','link6','link7','flan_link')]
                         for side in SIDES}

    @staticmethod
    def _add(scene,kind,position,color,size=(.008,.008,.008),label=''):
        if scene.ngeom>=scene.maxgeom:
            return None
        geom=scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom,kind,np.asarray(size,float),np.asarray(position,float),
                           np.eye(3).reshape(9),np.asarray(color,np.float32))
        geom.label=label
        scene.ngeom+=1
        return geom

    def _connector(self,scene,start,end,color,width=2.,kind=None):
        geom=self._add(scene,kind or mujoco.mjtGeom.mjGEOM_LINE,start,color)
        if geom is not None:
            mujoco.mjv_connector(geom,kind or mujoco.mjtGeom.mjGEOM_LINE,
                                width,np.asarray(start,float),np.asarray(end,float))

    def _frame(self,scene,pose,color,label,compact=False):
        origin=pose[:3,3]
        if not compact:
            self._add(scene,mujoco.mjtGeom.mjGEOM_SPHERE,origin,color)
        for axis,axis_color in enumerate(AXIS_COLORS):
            self._connector(scene,origin,origin+pose[:3,axis]*.045,
                            axis_color,width=.003,kind=mujoco.mjtGeom.mjGEOM_ARROW)

    def _skeleton(self,scene,data,side,color):
        names=self.body_names[side]
        points=[data.body(name).xpos.copy()+SIDE_OFFSET for name in names]
        for first,second in zip(points[:-1],points[1:]):
            self._connector(scene,first,second,color,width=2.)
        for point in points[1:-1]:
            self._add(scene,mujoco.mjtGeom.mjGEOM_SPHERE,point,color,size=(.004,.004,.004))

    def update(self,viewer,controller):
        """Draw only accepted per-arm q, final ctrl, actual q, and raw request."""
        scene=self.scene
        actual=scene.data
        self.ik_data.qpos[:]=actual.qpos
        self.ctrl_data.qpos[:]=actual.qpos
        scene.set_arm_on_data(self.ik_data,scene.arm_ctrl())
        scene.set_arm_on_data(self.ctrl_data,scene.arm_ctrl())
        ik_arm=scene.arm_ctrl()
        for side in SIDES:
            state=controller.arm[side]
            if state.goal_q is not None and np.isfinite(state.goal_q).all():
                sl=slice(0,7) if side=='left' else slice(7,14)
                ik_arm[sl]=state.goal_q
        scene.set_arm_on_data(self.ik_data,ik_arm)
        mujoco.mj_forward(scene.model,self.ik_data)
        mujoco.mj_forward(scene.model,self.ctrl_data)
        overlay=viewer.user_scn
        overlay.ngeom=0
        metrics={}
        for side in SIDES:
            def pose(data):
                if hasattr(scene,'_tcp'):
                    return scene._tcp(data,side)
                flange=scene.flange_names[side]
                return matrix(data.body(flange).xpos.copy(),data.body(flange).xquat.copy())
            poses={
                'raw_request':controller.arm[side].raw_requested_pose,
                'accepted_ik':pose(self.ik_data),
                'final_ctrl':pose(self.ctrl_data),
                'physical':pose(actual),
            }
            for name,pose in poses.items():
                if pose is not None and np.isfinite(pose).all():
                    # Suppress overlapping diagnostic origin balls at the left
                    # TCP while its small crosshair is visible. Axes stay intact.
                    self._frame(overlay,pose,POSE_COLORS[name],side+' '+name,
                                compact=side=='left' and self.tcp_crosshair)
            for name,data in (('accepted_ik',self.ik_data),('final_ctrl',self.ctrl_data),('physical',actual)):
                self._skeleton(overlay,data,side,POSE_COLORS[name])
            order=('raw_request','accepted_ik','final_ctrl','physical')
            errors={}
            for first,second in zip(order[:-1],order[1:]):
                if poses[first] is not None and np.isfinite(poses[first]).all():
                    dp,dr=pose_error(poses[first],poses[second])
                    errors[first+'_to_'+second]={'position_m':dp,'rotation_rad':dr}
                else:
                    errors[first+'_to_'+second]=None
            sl=slice(0,7) if side=='left' else slice(7,14)
            q=scene.arm_qpos()[sl]
            margins=np.minimum(q-scene.bounds[sl,0],scene.bounds[sl,1]-q)
            index=int(np.argmin(margins))
            metrics[side]={'errors':errors,'nearest_limit_joint':scene.joint_names[sl][index],
                           'nearest_limit_margin_rad':float(margins[index]),
                           'max_joint_tracking_error_rad':float(np.max(np.abs(scene.arm_ctrl()[sl]-q)))}
        if self.collision_debug:
            # Overlay only the contacts from the live physics state. The
            # marker positions and normals never enter IK or collision tests.
            for index in range(actual.ncon):
                contact=actual.contact[index]
                position=np.asarray(contact.pos,float).copy()
                normal=np.asarray(contact.frame,float).reshape(3,3)[0]
                names=[scene.model.geom(int(gid)).name or f'geom[{int(gid)}]'
                       for gid in (contact.geom1,contact.geom2)]
                category=scene._category(names) if hasattr(scene,'_category') else 'contact'
                color=(np.array([1.,.2,.2,1.],np.float32) if category in ('danger','bottle_gripper_base') else
                       np.array([.1,1.,.35,1.],np.float32) if category=='finger_bottle' else
                       np.array([1.,.8,.2,1.],np.float32))
                self._add(overlay,mujoco.mjtGeom.mjGEOM_SPHERE,position,color,
                          size=(.005,.005,.005),label='/'.join(names))
                self._connector(overlay,position,position+normal*.04,color,
                                width=.003,kind=mujoco.mjtGeom.mjGEOM_ARROW)
        if self.tcp_crosshair and self.crosshair is not None:
            self.crosshair.draw_viewer(overlay,actual)
        metrics["tcp_crosshair"] = bool(self.tcp_crosshair and self.crosshair is not None)
        return metrics


def viewer_texts(controller,info,metrics,grips,control_ms):
    """Four compact window boxes; no simulation state is written."""
    boxes=[]
    legend=('AR5 temporary shoulder station: +X front, +Y left, +Z up\n'
            'Cyan raw hand request | Magenta accepted IK | Yellow ctrl FK | White physical\n'
            'Frame axes: X red / Y green / Z blue. Side skeletons: IK / ctrl / actual.\n'
            'R: full reset; D: collision/contacts view; release both grips before regrasping.')
    legend += '\nX: left TCP crosshair '+('ON' if metrics.get('tcp_crosshair') else 'OFF')+' (yellow); pad midpoint cyan ring; viewer only.'
    boxes.append((None,mujoco.mjtGridPos.mjGRID_TOPLEFT,legend,''))
    status=[]
    errors=[]
    limits=[]
    if info.get('recording_active') is False:
        status.append('RECORDING STOPPED: '+str(info.get('recording_stop_reason') or 'I/O error')+
                      '; control continues')
    elif info.get('recording_active'):
        status.append('RECORDING '+f'{info.get("recording_bytes",0)/1048576:.1f} MiB / 512 MiB')
    if info.get('contact_pending'):
        event=info['contact_pending'].get('event') or {}
        status.append('CONTACT PENDING: '+('/'.join(event.get('geoms',[])) or event.get('reason','unknown')))
    if info.get('actuation_brake_candidate'):
        verdict=('forecast clear' if info.get('actuation_brake_candidate_safe') else
                 'FORECAST STILL DANGEROUS')
        status.append('BRAKE '+str(info['actuation_brake_candidate'])+': '+verdict)
    if controller.fault_snapshot:
        event=controller.fault_snapshot
        contacts=event.get('contacts') or []
        if contacts:
            first=contacts[0]
            pair='/'.join(first.get('geoms',[])) or '/'.join(first.get('bodies',[]))
            status.append('FAULT '+str(event.get('kind','actual_contact'))+': '+pair+'; R reset')
        else:
            status.append('FAULT '+str(event.get('kind','unknown'))+': '+str(event.get('reason','R reset')))
    for side in SIDES:
        state=controller.arm[side]
        status.append(f'{side.upper()} grip={grips.get(side)} stamp={info.get("sdk_timestamp_status")} '
                      f'updated={info.get("new_sdk_sample")} mode={state.mode}\n'
                      f'  limit={state.limit_reason or "none"} request={state.request_ik_info.get("status", "none")} '
                      f'accepted={state.ik_info.get("status", "none")}')
        if controller.has_gripper:
            try:
                assist=((info.get('grasp_assist') or {}).get(side) or {}
                        if controller.config.get('grasp_assist_enabled', False) else {})
                phase=assist.get('phase','missing')
                if phase=='idle' and assist.get('reason') and not str(
                        assist['reason']).startswith('grip released'):
                    status[-1]+='\n  ASSIST: '+str(assist['reason'])
                elif phase not in ('idle','missing'):
                    labels={'align':'ALIGNING TO BOTTLE BODY',
                            'close':'CLOSING ON BODY',
                            'test_lift':'TEST LIFT / VERIFY SUPPORT',
                            'transfer':'MANUAL TRANSFER TO PLATE',
                            'retry':'RETRY: release trigger and reposition'}
                    note=assist.get('reason') or assist.get('event')
                    status[-1]+=('\n  ASSIST '+labels.get(phase,phase.upper())+
                                 (': '+str(note) if note else ''))
                takeover=controller.gripper_takeover_info(side)
                if takeover['state']=='waiting_match':
                    takeover_text=(f'WAIT MATCH: {takeover["match_direction"]} trigger to '
                                   f'{takeover["match_trigger"]:.2f}')
                elif takeover['state']=='active':
                    takeover_text=(f'TRIGGER CONTACT LIMITED: release to <= '
                                   f'{takeover["hazard_release_trigger"]:.2f} to resume'
                                   if takeover.get('hazard_limited') else 'TRIGGER ACTIVE')
                else:
                    takeover_text=str(takeover['state']).upper()
                try:
                    opening=controller.scene.gripper_net_opening_m(side)
                    opening_text=f'{opening*1000:.1f}mm'
                except Exception:
                    opening_text='n/a'
                status[-1]+=(f'\n  {takeover_text}; input={takeover["input_trigger"]} '
                              f'goal={controller.gripper_goal[side]:+.2f}rad '
                              f'ctrl={controller.scene.gripper_ctrl(side):+.2f}rad '
                              f'actual={controller.scene.gripper_actual(side):+.2f}rad '
                              f'net gap={opening_text}')
                grasp=controller.scene.grasp_contact_state(side)
                if grasp['upper_contacts']:
                    pair='/'.join(grasp['upper_contacts'][0]['geoms'])
                    status[-1]+='\n  UPPER GRASP CONTACT '+pair
                elif grasp['body_bilateral']:
                    status[-1]+='\n  BODY GRASP: both finger pads contact bottle body'
            except Exception as exc:
                status[-1]+='\n  gripper diagnostic unavailable: '+type(exc).__name__
        row=metrics.get(side,{})
        parts=[]
        for name,label in [('raw_request_to_accepted_ik','raw->IK'),
                           ('accepted_ik_to_final_ctrl','IK->ctrl'),
                           ('final_ctrl_to_physical','ctrl->actual')]:
            value=row.get('errors',{}).get(name)
            parts.append(label+' '+(f'{value["position_m"]*1000:.1f}mm/{math.degrees(value["rotation_rad"]):.1f}deg'
                                     if value else 'n/a'))
        errors.append(side.upper()+' '+ ' | '.join(parts))
        limits.append(f'{side.upper()} q-track={row.get("max_joint_tracking_error_rad",float("nan")):.4f}rad '
                      f'nearest={row.get("nearest_limit_joint","n/a")} '
                      f'margin={row.get("nearest_limit_margin_rad",float("nan")):.3f}rad')
    boxes.append((None,mujoco.mjtGridPos.mjGRID_TOPRIGHT,'\n'.join(status),''))
    boxes.append((None,mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,'\n'.join(errors),''))
    boxes.append((None,mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT,
                  '\n'.join(limits)+f'\ncontrol={control_ms:.2f}ms physics={info.get("physics_time_s",0):.2f}s',''))
    return boxes

"""B bottle/plate reset placement; probes never change live data or model."""
from __future__ import annotations
from copy import deepcopy
import math
import mujoco
import numpy as np


class BottlePlacement:
    """Keep the established bottle API while managing both initial positions."""
    def __init__(self, scene):
        self.scene = scene
        self.nominal_pose = scene.bottle_reset_pose.copy()
        self.nominal_plate_pose = scene.plate_reset_pose.copy()
        self.offset_cm = (0.0, 0.0)
        self.plate_offset_cm = (0.0, 0.0)
        self.probe = mujoco.MjData(scene.model)
        self.initial_qpos = scene.data.qpos.copy()
        self.table_id = scene.model.geom('temporary_table_top').id
        self.bottle_ids = list(scene.bottle_collision_geom_ids)
        self.plate_ids = [gid for gid in range(scene.model.ngeom)
                          if scene.model.geom_bodyid[gid] == scene.plate_body_id]
        self.plate_collision_ids = [gid for gid in self.plate_ids
            if scene.model.geom_contype[gid] or scene.model.geom_conaffinity[gid]]
        self.obstacle_ids = [gid for gid in range(scene.model.ngeom)
            if gid not in self.bottle_ids + self.plate_ids and gid != self.table_id and
            (scene.model.geom_contype[gid] or scene.model.geom_conaffinity[gid])]

    @staticmethod
    def parse_offset(x_cm, y_cm):
        try:
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (x_cm, y_cm)):
                raise ValueError()
            values = float(x_cm), float(y_cm)
            if not all(math.isfinite(v) for v in values):
                raise ValueError()
        except (ValueError, OverflowError):
            raise ValueError('X、Y 必须是有限数值，单位厘米') from None
        return values

    def _vertices(self, gid):
        model, data = self.scene.model, self.probe
        kind, size = model.geom_type[gid], model.geom_size[gid]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[gid])
            start = int(model.mesh_vertadr[mesh])
            vertices = model.mesh_vert[start:start + int(model.mesh_vertnum[mesh])]
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            angles = np.arange(64) * (2*np.pi/64)
            ring = np.c_[size[0]*np.cos(angles), size[0]*np.sin(angles)]
            vertices = np.r_[np.c_[ring, np.full(64, -size[1])], np.c_[ring, np.full(64, size[1])]]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            vertices = np.asarray([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)]) * size
        else:
            raise ValueError('无法核验摆位碰撞体：' + model.geom(gid).name)
        return vertices @ data.geom_xmat[gid].reshape(3,3).T + data.geom_xpos[gid]

    @staticmethod
    def _hull(points):
        values = sorted(set(map(tuple, points)))
        def cross(o,a,b): return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
        halves = []
        for ordered in (values, values[::-1]):
            part = []
            for point in ordered:
                while len(part) >= 2 and cross(part[-2], part[-1], point) <= 0:
                    part.pop()
                part.append(point)
            halves.append(part[:-1])
        return np.asarray(halves[0]+halves[1])

    def validate(self, x_cm, y_cm, plate_x_cm=None, plate_y_cm=None):
        offset = self.parse_offset(x_cm, y_cm)
        plate_offset = (self.plate_offset_cm if plate_x_cm is None and plate_y_cm is None
                        else self.parse_offset(plate_x_cm, plate_y_cm))
        pose, plate_pose = self.nominal_pose.copy(), self.nominal_plate_pose.copy()
        pose[:2] += np.asarray(offset)/100
        plate_pose[:2] += np.asarray(plate_offset)/100
        model, data = self.scene.model, self.probe
        table = self.table_id
        table_rotation = self.scene.data.geom_xmat[table].reshape(3,3)
        if (model.geom_type[table] != mujoco.mjtGeom.mjGEOM_BOX or
                not np.allclose(table_rotation[:,2], [0,0,1], atol=1e-7)):
            raise ValueError('当前桌面不是可核验的水平 box')
        table_center = self.scene.data.geom_xpos[table]
        for name, candidate in (('瓶子',pose),('盘子',plate_pose)):
            center = table_rotation.T @ (candidate[:3]-table_center)
            if not np.isfinite(candidate).all() or np.any(np.abs(center[:2]) > model.geom_size[table,:2]):
                raise ValueError(name+'候选位置超出实际桌面边缘')
        mujoco.mj_resetData(model,data)
        data.qpos[:] = self.initial_qpos
        data.qpos[self.scene.bottle_qpos_id:self.scene.bottle_qpos_id+7] = pose
        mujoco.mj_forward(model,data)
        # Translate only the probe's world geometry, never model.body_pos.
        shift = plate_pose[:3]-data.xpos[self.scene.plate_body_id]
        data.geom_xpos[self.plate_ids] += shift
        data.xpos[self.scene.plate_body_id] += shift
        projected = {}
        for name, ids in (('瓶子',self.bottle_ids),('盘子',self.plate_ids)):
            points = np.concatenate([self._vertices(gid) for gid in ids])
            local = (points-table_center) @ table_rotation
            if np.any(np.max(np.abs(local[:,:2]),axis=0) > model.geom_size[table,:2]-1e-6):
                raise ValueError(name+'的实际外形/碰撞体投影超出桌面边缘')
            projected[name] = local[:,:2]
        # Keep initial tabletop footprints separate, including the bowl interior.
        hull = self._hull(projected['盘子'])
        center = ((data.geom_xpos[self.bottle_ids[0]]-table_center) @ table_rotation)[:2]
        radius = float(model.geom_size[self.bottle_ids[0],0])
        inside, distance = True, float('inf')
        for a,b in zip(hull,np.roll(hull,-1,axis=0)):
            edge = b-a
            inside &= edge[0]*(center-a)[1]-edge[1]*(center-a)[0] >= -1e-10
            t = np.clip(np.dot(center-a,edge)/np.dot(edge,edge),0,1)
            distance = min(distance,float(np.linalg.norm(center-(a+t*edge))))
        if inside or distance < radius+.001:
            raise ValueError('瓶子与盘子的桌面投影重叠或净空不足 1 mm')
        for ids in (self.bottle_ids,self.plate_collision_ids):
            for obj in ids:
                for obstacle in self.obstacle_ids:
                    distance = mujoco.mj_geomDistance(model,data,obj,obstacle,.001,None)
                    if distance < .001:
                        raise ValueError('候选位置与场景障碍净空不足 1 mm：'
                            f'{model.geom(obj).name} / {model.geom(obstacle).name}'
                            f'（{distance*1000:.3f} mm）')
        return {'offset_cm':offset,'pose':pose,'plate_offset_cm':plate_offset,'plate_pose':plate_pose}

    def current_candidate(self):
        return {'offset_cm':self.offset_cm,'pose':self.scene.bottle_reset_pose.copy(),
                'plate_offset_cm':self.plate_offset_cm,'plate_pose':self.scene.plate_reset_pose.copy()}

    def commit(self,candidate):
        self.offset_cm = candidate['offset_cm']
        self.plate_offset_cm = candidate['plate_offset_cm']
        self.scene.bottle_reset_pose = candidate['pose'].copy()
        self.scene.plate_reset_pose = candidate['plate_pose'].copy()

    def snapshot(self,plate=False):
        offset = self.plate_offset_cm if plate else self.offset_cm
        nominal = self.nominal_plate_pose if plate else self.nominal_pose
        applied = self.scene.plate_reset_pose if plate else self.scene.bottle_reset_pose
        return deepcopy({'schema':1,'offset_cm':{'x':offset[0],'y':offset[1]},
            'offset_reference':'scene nominal reset position; fixed robot world axes',
            'axis_directions':{'x':'机器人世界 +X 前方','y':'机器人世界 +Y 左方'},
            'pose_order':'x_m,y_m,z_m,qw,qx,qy,qz',
            'nominal_reset_pose_xyz_wxyz':nominal.tolist(),
            'applied_reset_pose_xyz_wxyz':applied.tolist(),
            'validation':'actual table footprint, bottle/plate separation and >=1mm obstacle clearance'})

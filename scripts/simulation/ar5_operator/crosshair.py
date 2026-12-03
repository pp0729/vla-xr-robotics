"""Read-only actual left TCP markers; no model, physics or camera capture edits."""
from io import BytesIO
import hashlib
import math

import mujoco
import numpy as np
from PIL import Image, ImageDraw

TCP_SITE = 'left_grasp_tcp'
CAMERA = 'cam_left_wrist'
HALF_SIZE_M = .010


class LeftCrosshair:
    def __init__(self, model):
        self.model = model
        self.site_id = model.site(TCP_SITE).id
        self.camera_id = model.camera(CAMERA).id
        self.pads = []
        for kind in ('narrow', 'wide'):
            gid = model.geom(f'left_{kind}_finger_pad_0').id
            mid = int(model.geom_dataid[gid])
            start, count = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            self.pads.append((gid, model.mesh_vert[start:start+count].astype(float).copy()))

    def points(self, data):
        """Geometric pad midpoint, NOT a new TCP or calibrated grasp frame."""
        tcp = data.site_xpos[self.site_id].copy()
        rotation = data.site_xmat[self.site_id].reshape(3, 3).copy()
        centers = []
        bounds = []
        for gid, vertices in self.pads:
            world = vertices @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
            local = (world - tcp) @ rotation
            low, high = local.min(0), local.max(0)
            bounds.append([low.tolist(), high.tolist()])
            centers.append((low + high) * .5)
        offset = np.mean(centers, axis=0)
        return {'tcp_world_m': tcp, 'rotation': rotation,
                'pad_midpoint_world_m': tcp + rotation @ offset,
                'pad_midpoint_in_tcp_m': offset, 'pad_bounds_in_tcp_m': bounds}

    def draw_viewer(self, scene, data):
        points = self.points(data)
        origin, rotation = points['tcp_world_m'], points['rotation']
        for axis in (0, 1):
            if scene.ngeom >= scene.maxgeom:
                break
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), origin,
                               np.eye(3).ravel(), np.array([1., 1., 0., 1.], np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 2.,
                                origin-HALF_SIZE_M*rotation[:, axis],
                                origin+HALF_SIZE_M*rotation[:, axis])
            geom.emission = 1.
            scene.ngeom += 1
        # A thin hollow cyan ring remains visible around the existing 5 mm
        # green site sphere; its center is the geometric pad reference.
        center = points['pad_midpoint_world_m']
        for i in range(24):
            if scene.ngeom >= scene.maxgeom:break
            angles = [2*math.pi*i/24, 2*math.pi*(i+1)/24]
            ends = [center + .008*(math.cos(a)*rotation[:,0] + math.sin(a)*rotation[:,1]) for a in angles]
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), center,
                np.eye(3).ravel(), np.array([0.,1.,1.,1.],np.float32))
            mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_LINE,1.,ends[0],ends[1])
            geom.emission=1.
            scene.ngeom+=1
        if scene.ngeom < scene.maxgeom:
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([.001, .001, .001]), points['pad_midpoint_world_m'],
                np.eye(3).ravel(), np.array([0., 1., 1., 1.], np.float32))
            scene.ngeom += 1
        return points

    def pixel(self, data, width, height):
        """MuJoCo camera looks along -Z, +X right, +Y up; pixels y down."""
        cid = self.camera_id
        p = (data.site_xpos[self.site_id]-data.cam_xpos[cid]) @ data.cam_xmat[cid].reshape(3, 3)
        depth = -float(p[2])
        if depth <= 0:
            return None
        f = .5*height / math.tan(math.radians(float(self.model.cam_fovy[cid]))*.5)
        uv = np.array([.5*(width-1)+f*p[0]/depth, .5*(height-1)-f*p[1]/depth])
        return uv if np.isfinite(uv).all() else None

    def inference_images(self, data, images, *, enabled):
        """Copy only left input; raw recording JPEGs and other cameras untouched."""
        output = dict(images)
        info = {'enabled': bool(enabled), 'camera': CAMERA, 'tcp_site': TCP_SITE,
                'image_only': True, 'pixel': None, 'drawn': False,
                'tcp_world_m': data.site_xpos[self.site_id].tolist()}
        if enabled:
            image = Image.open(BytesIO(images[CAMERA])).convert('RGB')
            uv = self.pixel(data, *image.size)
            info['pixel'] = None if uv is None else uv.tolist()
            if uv is not None and 0 <= uv[0] < image.width and 0 <= uv[1] < image.height:
                x, y = map(lambda v: int(round(v)), uv)
                draw = ImageDraw.Draw(image)
                for color, width in (((0, 0, 0), 3), ((255, 255, 0), 1)):
                    draw.line((x-6, y, x+6, y), fill=color, width=width)
                    draw.line((x, y-6, x, y+6), fill=color, width=width)
                info['drawn'] = True
                buffer = BytesIO()
                # Existing bounded image decoder accepts PNG too. Lossless
                # transport prevents a second JPEG pass from changing pixels
                # outside the crosshair. Raw recorder JPEGs stay untouched.
                image.save(buffer, format='PNG', compress_level=1)
                output[CAMERA] = buffer.getvalue()
        info['left_input_encoding'] = 'PNG lossless overlay' if info['drawn'] else 'original JPEG'
        info['input_jpeg_sha256'] = {name: hashlib.sha256(value).hexdigest()
                                     for name, value in output.items()}
        return output, info

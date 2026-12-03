"""B-only metric sleeve/continuous bottle generation. Raw vendor files untouched.

The supplied planar gripping surface is measured independently for narrow and
wide fingers. One rounded convex thin layer per finger avoids seams and box
corners. MuJoCo's existing hull compiler supplies faces; no new dependency.
"""
from pathlib import Path
import copy
import hashlib
import json
import math
import struct
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


# Legacy route flag disables grasp gates; motion shaping has separate explicit config.
POLICY='vendor_limits_only'
OFFICIAL='https://github.com/AgibotTech/agibot_x2_urdf/blob/575cc6b988f976c23550e0db85aa1e5475d3652d/X2_URDF-v1.4.0/X2-Ultra_omnipicker.urdf'


def fmt(v):return ' '.join(format(float(x),'.17g') for x in v)


def profile(config):
    config.update(simulation_action_policy=POLICY,grasp_assist_enabled=False,
        joint_position_margin_rad=0.,working_joint_velocity_rad_s=None,
        working_joint_acceleration_rad_s2=None,workspace_radius_m=None,
        workspace_rotation_rad=None,workspace_forward_x_max_m=None,
        sample_translation_jump_m=None,sample_rotation_jump_rad=None,
        actual_joint_tracking_fault_rad=None,inter_arm_clearance_m=None,
        base_link2_clearance_m=None,gripper_force_limit_nm=None,
        gripper_speed_rad_s=None,gripper_contact_ctrl_speed_rad_s=None,
        gripper_body_hold_torque_nm=None,gripper_upper_hold_torque_nm=None,
        gripper_contact_damping_nm_per_rad_s=None,gripper_release_deadband_rad=None,
        grasp_supported_lift_limit_m=None,grasp_table_clearance_m=None,
        collision_prediction_horizon_s=None,bottle_base_prediction_clearance_m=None,
        bottle_base_prediction_watch_m=None,gripper_open_joint_rad=-1.,
        gripper_closed_joint_rad=0.,
        sleeve_thickness_m=.0015,sleeve_round_radius_m=.0006,sleeve_edge_inset_m=.0005,
        sleeve_root_relief_m=.003)
    # Historical simulation shaping, distinct from removed grasp gates.
    config.update(working_joint_velocity_rad_s=.8,working_joint_acceleration_rad_s2=2.,
        gripper_force_limit_nm=1.5,gripper_speed_rad_s=2.,
        finger_contact_solref=[.006,1.],finger_contact_priority=1,
        finger_contact_source='2026-11-13 same-input diagnostic: 20ms to 6ms critical damping; 2ms timestep unchanged; project simulation contact, not material calibration',
        motion_shaping_source='before_sleeves_20261112T133200Z: 0.8rad/s, 2rad/s2; finite position closure 2rad/s, +/-1.50Nm; simulation only')
    config['bottle']['kind']='sealed nominal 500mL rigid bottle; continuous cylindrical gripping surface'
    return config


def triangles(path):
    count=struct.unpack('<I',Path(path).open('rb').read(84)[80:])[0]
    dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')])
    return np.fromfile(path,dtype=dtype,count=count,offset=84)['v'].astype(float)


def hull2(points):
    points=sorted(set(map(tuple,np.round(points,6))))
    def cross(a,b,c):return np.cross(np.asarray(b)-a,np.asarray(c)-a).item()
    halves=[]
    for ordered in (points,points[::-1]):
        part=[]
        for p in ordered:
            while len(part)>=2 and cross(part[-2],part[-1],p)<=1e-12:part.pop()
            part.append(p)
        halves.append(part[:-1])
    return np.asarray(halves[0]+halves[1])


def inset(poly,distance):
    result=poly.copy()
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        e=b-a;n=np.array([-e[1],e[0]])/np.linalg.norm(e);boundary=np.dot(n,a)+distance
        next_poly=[]
        for p,q in zip(result,np.roll(result,-1,axis=0)):
            dp,dq=np.dot(n,p)-boundary,np.dot(n,q)-boundary
            if dp>=-1e-12:next_poly.append(p)
            if (dp<0)!=(dq<0):next_poly.append(p+(q-p)*dp/(dp-dq))
        result=np.asarray(next_poly)
        if len(result)<3:raise ValueError('STL face too small for requested inset')
    return result


def write_hull(path,points):
    xml='<mujoco><asset><mesh name="s" maxhullvert="-1" vertex="'+fmt(points.ravel())+'"/></asset><worldbody><geom type="mesh" mesh="s"/></worldbody></mujoco>'
    m=mujoco.MjModel.from_xml_string(xml)
    rotation=np.empty(9);mujoco.mju_quat2Mat(rotation,m.mesh_quat[0]);rotation=rotation.reshape(3,3)
    vertices=np.asarray(m.mesh_vert)@rotation.T+m.mesh_pos[0]
    faces=np.asarray(m.mesh_face,dtype=int)
    if not len(faces):raise ValueError('MuJoCo did not generate convex hull faces')
    with Path(path).open('wb') as f:
        f.write(b'B sleeve: measured vendor plane, 1.5mm layer, 0.6mm rounded convex hull'.ljust(80,b' '));f.write(struct.pack('<I',len(faces)))
        for face in faces:
            t=vertices[face];n=np.cross(t[1]-t[0],t[2]-t[0]);n/=max(np.linalg.norm(n),1e-30)
            f.write(struct.pack('<12fH',*n,*t.ravel(),0))
    return {'vertices':len(vertices),'faces':len(faces),'bbox_min_m':vertices.min(0).tolist(),'bbox_max_m':vertices.max(0).tolist()}


def sleeve(source,kind,target,config):
    tr=triangles(source/'meshes'/(kind+'3_Link.STL'))
    normals=np.cross(tr[:,1]-tr[:,0],tr[:,2]-tr[:,0]);area=np.linalg.norm(normals,axis=1)/2
    normals/=np.maximum(2*area[:,None],1e-30);centers=tr.mean(1)
    sign=-1 if kind=='narrow' else 1
    candidates=(normals[:,1]*sign>.9999)&(area>1e-14)
    # Group parallel faces by plane offset, rather than mixing support planes.
    normal=np.sum(normals[candidates]*area[candidates,None],axis=0);normal[2]=0;normal/=np.linalg.norm(normal)
    offsets=centers@normal;bins=np.round(offsets/.00002).astype(int)
    groups={int(i):float(area[candidates&(bins==i)].sum()) for i in np.unique(bins[candidates])}
    group=max(groups,key=groups.get);selected=candidates&(bins==group)
    normal=np.sum(normals[selected]*area[selected,None],axis=0);normal[2]=0;normal/=np.linalg.norm(normal)
    d=float(np.average(centers[selected]@normal,weights=area[selected]));origin=normal*d
    tangent=np.array([1.,-normal[0]/normal[1],0]);tangent/=np.linalg.norm(tangent);z=np.array([0.,0.,1.])
    points=tr[selected].reshape(-1,3);uv=np.c_[(points-origin)@tangent,points[:,2]];outline=hull2(uv)
    thickness=float(config['sleeve_thickness_m']);radius=float(config['sleeve_round_radius_m']);edge=float(config['sleeve_edge_inset_m'])
    if not 0<2*radius<thickness:raise ValueError('rounding must fit inside the layer')
    # The measured face has an attachment-root notch, not a supported convex
    # footprint. Leave the first 3 mm uncovered instead of bridging that notch.
    cutoff=float(outline[:,0].min()+config['sleeve_root_relief_m'])
    covered=[]
    for a,b in zip(outline,np.roll(outline,-1,axis=0)):
        da,db=a[0]-cutoff,b[0]-cutoff
        if da>=0:covered.append(a)
        if (da<0)!=(db<0):covered.append(a+(b-a)*da/(da-db))
    covered=np.asarray(covered)
    core=inset(covered,edge+radius)
    directions=[]
    for phi in np.linspace(0,math.pi,13):
        for theta in np.linspace(0,2*math.pi,24,endpoint=False):
            directions.append([math.sin(phi)*math.cos(theta),math.sin(phi)*math.sin(theta),math.cos(phi)])
    directions=np.asarray(directions);cloud=[]
    for u,v in core:
        for w in (radius,thickness-radius):
            center=origin+u*tangent+v*z+w*normal
            cloud.extend(center+radius*(directions[:,0,None]*tangent+directions[:,1,None]*z+directions[:,2,None]*normal))
    mesh=target/'meshes'/('.build_b_sleeve_'+kind+'.STL');result=write_hull(mesh,np.asarray(cloud))
    digest=hashlib.sha256(mesh.read_bytes()).hexdigest()
    final=target/'meshes'/('b_sleeve_'+kind+'_'+digest[:12]+'.STL')
    if final.exists() and hashlib.sha256(final.read_bytes()).hexdigest()!=digest:
        raise ValueError('immutable sleeve asset hash mismatch')
    mesh.replace(final);mesh=final
    result['mesh_sha256']=digest
    result.update(kind=kind,source_mesh=str(source/'meshes'/(kind+'3_Link.STL')),
        source_sha256=hashlib.sha256((source/'meshes'/(kind+'3_Link.STL')).read_bytes()).hexdigest(),
        surface_origin_m=origin.tolist(),outward_normal_local=normal.tolist(),long_axis_local=tangent.tolist(),
        source_face_outline_uv_m=outline.tolist(),covered_outline_uv_m=covered.tolist(),
        root_relief_m=float(config['sleeve_root_relief_m']),inset_core_uv_m=core.tolist(),
        thickness_m=thickness,round_radius_m=radius,edge_inset_m=edge,
        gripping_face_extent_uv_m=np.ptp(outline,axis=0).tolist(),
        basis='independent measured planar outward STL face; 1.5mm is a project thin-layer choice, not manufacturer material thickness',
        mesh_relative=str(mesh.relative_to(target)),collision='one closed convex mesh; same mesh for visual and collision; no seams')
    return result


def clipped_triangle_points(tr,axis,lo,hi,z_range=None):
    """Intersect source triangles with a closed slab; shared ends are exact.

    Convex pieces preserve the supplied external curved edges. They fill tiny
    screw bores, not a large XY bounding box; no outward inflation is applied.
    """
    use=tr[(tr[:,:,axis].max(1)>=lo)&(tr[:,:,axis].min(1)<=hi)]
    points=[]
    for face in use:
        poly=list(face)
        bounds=[(axis,lo,1),(axis,hi,-1)]
        if z_range is not None:bounds += [(2,z_range[0],1),(2,z_range[1],-1)]
        for coordinate,bound,sign in bounds:
            result=[]
            for p,q in zip(poly,poly[1:]+poly[:1]):
                dp,dq=sign*(p[coordinate]-bound),sign*(q[coordinate]-bound)
                if dp>=-1e-12:result.append(p)
                if (dp<0)!=(dq<0):result.append(p+(q-p)*dp/(dp-dq))
            poly=result
            if not poly:break
        points.extend(poly)
    return np.unique(np.round(points,9),axis=0)


def solid_parts(xml,target,source,config):
    """Visible finger substrates and the formerly overbounded base top.

    No mass, inertia, material or exclusions are added. Collision-only solids
    back the existing thin sleeves; the vendor STL remains their visual twin.
    """
    asset=xml.find('asset');result={}
    for m in list(asset):
        if m.get('name','').startswith('b_solid_'):asset.remove(m)
    for key in ['narrow1','narrow2','narrow3','wide1','wide2','wide3','base_top']:
        path=source/'meshes'/('base_link.STL' if key=='base_top' else key+'_Link.STL')
        tr=triangles(path);axis=2 if key=='base_top' else 0
        if key=='base_top':
            edges=np.linspace(.07,float(tr[:,:,2].max()),6)
        elif key.endswith('3'):
            edges=np.r_[tr[:,:,0].min(),.010,.023,.032,.041,tr[:,:,0].max()]
        else:
            edges=np.linspace(float(tr[:,:,0].min()),float(tr[:,:,0].max()),4)
        parts=[]
        slabs=[]
        for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
            # The root/middle have recessed faces across their width. Split
            # those into three Z sections instead of filling that recess.
            zs=([float(tr[:,:,2].min()),-.004,.004,float(tr[:,:,2].max())]
                if key.endswith('3') and i<3 else None)
            for zr in (list(zip(zs[:-1],zs[1:])) if zs else [None]):
                slabs.append((lo,hi,zr))
        for i,(lo,hi,zr) in enumerate(slabs):
            points=clipped_triangle_points(tr,axis,lo,hi,zr)
            name=f'b_solid_{key}_{i}'
            temp=target/'meshes'/('.build_'+name+'.STL')
            info=write_hull(temp,points)
            digest=hashlib.sha256(temp.read_bytes()).hexdigest()
            dest=target/'meshes'/(name+'_'+digest[:12]+'.STL');temp.replace(dest)
            info.update(mesh_relative=str(dest.relative_to(target)),mesh_sha256=digest,
                slab_axis=axis,slab_m=[float(lo),float(hi)],z_slab_m=zr,mesh_name=name)
            ET.SubElement(asset,'mesh',name=name,file=info['mesh_relative'],maxhullvert='-1')
            parts.append(info)
        result[key]={'source_mesh':str(path),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                     'parts':parts,'method':'source triangle slab clips followed by local convex hull; zero padding; small bore cavities filled'}
    for side in ('left','right'):
        for kind in ('narrow','wide'):
            for index in (1,2,3):
                key=kind+str(index)
                body=next(b for b in xml.iter('body') if b.get('name')==f'{side}_omni_hand_{key}_Link')
                for g in list(body.findall('geom')):
                    if '_finger_solid_' in g.get('name',''):body.remove(g)
                for i,part in enumerate(result[key]['parts']):
                    ET.SubElement(body,'geom',name=f'{side}_{kind}_finger_solid_{index}_{i}',
                        type='mesh',mesh=part['mesh_name'],contype='1',conaffinity='1',group='0',
                        rgba='.76 .77 .79 1',friction=fmt(config['contact_pad_friction']),condim='6')
        base=next(b for b in xml.iter('body') if b.get('name')==side+'_omni_base_link')
        for g in list(base.findall('geom')):
            if g.get('name','').startswith(side+'_omni_base_collision_band_3'):base.remove(g)
        for i,part in enumerate(result['base_top']['parts']):
            ET.SubElement(base,'geom',name=f'{side}_omni_base_collision_band_3_part{i}',type='mesh',
                mesh=part['mesh_name'],contype='1',conaffinity='1',group='0',rgba='.7 .72 .74 1')
    return result


def apply(xml,target,source,config):
    profile(config);asset=xml.find('asset');details={}
    solids=solid_parts(xml,target,source,config)
    for kind in ('narrow','wide'):
        info=sleeve(source,kind,target,config);details[kind]=info
        name='b_sleeve_'+kind
        for old in list(asset.findall('mesh')):
            if old.get('name')==name:asset.remove(old)
        ET.SubElement(asset,'mesh',name=name,file=info['mesh_relative'],maxhullvert='-1')
    for side in ('left','right'):
        for kind in ('narrow','wide'):
            body=next(b for b in xml.iter('body') if b.get('name')==f'{side}_omni_hand_{kind}3_Link')
            for g in list(body.findall('geom')):
                if '_finger_pad_' in g.get('name',''):body.remove(g)
            # Mesh vertices are already in this link's exact local coordinates.
            for visual in (False,True):
                ET.SubElement(body,'geom',name=f'{side}_{kind}_finger_pad_'+('visual_' if visual else '')+'0',
                    type='mesh',mesh='b_sleeve_'+kind,group='1' if visual else '0',
                    contype='0' if visual else '1',conaffinity='0' if visual else '1',
                    friction=fmt(config['contact_pad_friction']),condim='6',rgba='.2 .78 .3 1')
        act=next(a for a in xml.find('actuator') if a.get('name')==side+'_omni_close')
        cap=float(config['gripper_force_limit_nm'])
        act.set('forcerange',fmt([-cap,cap]));act.set('forcelimited','true')
        # Official fixed-reference primary-joint range, not the raw CAD +/-3.14 placeholders.
        act.set('ctrlrange','-1 0');act.set('ctrllimited','true')
    # Override only effective finger contact response, never friction/global
    # solver/table parameters. Priority avoids averaging 6ms back toward20ms.
    for geom in xml.iter('geom'):
        name=geom.get('name','')
        if ('_finger_pad_' in name or '_finger_solid_3_' in name) and geom.get('contype')=='1':
            geom.set('solref',fmt(config['finger_contact_solref']))
            geom.set('priority',str(config['finger_contact_priority']))
    for unused in list(asset):
        if unused.get('name','').startswith('rc_bottle'):
            asset.remove(unused)
    bottle=next(b for b in xml.iter('body') if b.get('name')=='sealed_500ml_bottle')
    inertial_before=ET.tostring(bottle.find('inertial'),encoding='unicode')
    for g in list(bottle.findall('geom')):
        if g.get('contype')=='0' and g.get('conaffinity')=='0':bottle.remove(g)
    for name,color in [('bottle_body','.72 .79 .83 1'),('bottle_neck','.72 .79 .83 1'),('bottle_cap','.08 .2 .65 1')]:
        physical=next(g for g in bottle.findall('geom') if g.get('name')==name)
        vis=copy.deepcopy(physical);vis.set('name',name+'_smooth_visual');vis.set('group','1');vis.set('contype','0');vis.set('conaffinity','0');vis.set('rgba',color);bottle.append(vis)
    if inertial_before!=ET.tostring(bottle.find('inertial'),encoding='unicode'):raise ValueError('bottle inertia changed')
    for filename in ('dual_with_omni.urdf','dual_with_omni_ik.urdf'):
        path=target/filename;tree=ET.parse(path);robot=tree.getroot()
        for side in ('left','right'):
            for kind in ('narrow','wide'):
                for index in (1,2,3):
                    solid_link=next(e for e in robot.findall('link') if e.get('name')==f'{side}_omni_hand_{kind}{index}_Link')
                    for old in list(solid_link.findall('collision')):solid_link.remove(old)
                    if filename=='dual_with_omni.urdf':
                        for part in solids[kind+str(index)]['parts']:
                            el=ET.SubElement(solid_link,'collision',name=part['mesh_name'])
                            ET.SubElement(el,'origin',xyz='0 0 0',rpy='0 0 0')
                            ET.SubElement(ET.SubElement(el,'geometry'),'mesh',filename=part['mesh_relative'])
                link=next(e for e in robot.findall('link') if e.get('name')==f'{side}_omni_hand_{kind}3_Link')
                for old in list(link.findall('collision')):
                    if not old.get('name','').startswith('b_solid_'):link.remove(old)
                for old in list(link.findall('visual')):
                    if old.get('name','').startswith('b_sleeve'):link.remove(old)
                if filename=='dual_with_omni.urdf':
                    for tag in ('visual','collision'):
                        el=ET.SubElement(link,tag,name='b_sleeve_'+kind)
                        ET.SubElement(el,'origin',xyz='0 0 0',rpy='0 0 0');ET.SubElement(ET.SubElement(el,'geometry'),'mesh',filename=details[kind]['mesh_relative'])
                joint=next(j for j in robot.findall('joint') if j.get('name')==f'{side}_omni_hand_{kind}1_joint')
                joint.find('limit').set('effort','0');joint.find('limit').set('velocity','0')
        tree.write(path,encoding='utf-8',xml_declaration=True)
    return {'solids':solids,'sleeves':details,'official_gripper_reference':OFFICIAL,
        'bottle_grasp_surface':'continuous cylinder, diameter 0.072m, body length 0.14m; no mid-body ring collision existed',
        'bottle_inertial_xml_unchanged':inertial_before,'simulation_action_policy':POLICY,
        'material_parameters_unchanged':config['contact_pad_friction']}

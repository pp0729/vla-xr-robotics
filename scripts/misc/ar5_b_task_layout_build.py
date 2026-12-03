"""B default placement ratios measured from its actual tabletop box."""
import math

# B-only absolute recipe, not an incremental shift on every regeneration.
B_TABLE_CENTER_X_M = 0.58

def _xyz(value):return [float(x) for x in value.split()]
def _fmt(value):return ' '.join(format(float(x),'.17g') for x in value)

def apply_task_layout(xml_root,config,metadata=None):
    table=next(g for g in xml_root.findall('worldbody/geom') if g.get('name')=='temporary_table_top')
    if table.get('type')!='box' or any(k in table.attrib for k in ('quat','euler','axisangle','xyaxes','zaxis')):
        raise ValueError('B placement recipe requires the existing world-aligned tabletop box')
    center=_xyz(table.get('pos'));half=_xyz(table.get('size'))
    target_x=float(config.get('temporary_table_center_x_m',B_TABLE_CENTER_X_M))
    if not math.isfinite(target_x):
        raise ValueError('B table center X must be finite')
    delta_x=target_x-center[0]
    table_names={'temporary_table_top',
        'temporary_table_leg_b_r','temporary_table_leg_b_l',
        'temporary_table_leg_f_r','temporary_table_leg_f_l'}
    moved=[]
    for geom in xml_root.findall('worldbody/geom'):
        name=geom.get('name','')
        if name.removesuffix('_visual') in table_names:
            xyz=_xyz(geom.get('pos'));xyz[0]+=delta_x
            geom.set('pos',_fmt(xyz));moved.append(name)
    if not table_names.issubset(moved):
        raise ValueError('B table collision pieces missing')
    center=_xyz(table.get('pos'))
    config['temporary_table_center_x_m']=target_x
    roots={b.get('name'):b for b in xml_root.findall('worldbody/body')}
    bases={s:_xyz(roots[config[s+'_robot_name']+'_base'].get('pos')) for s in ('left','right')}
    midpoint=[(bases['left'][i]+bases['right'][i])/2 for i in range(3)]
    if midpoint[0]>=center[0]-half[0] or bases['left'][1]<=bases['right'][1]:
        raise ValueError('Near-edge/+Y-left convention no longer matches this table')
    x=center[0]-half[0]+.75*(2*half[0])
    old_bottle=list(config['bottle_start_xyz_m']);old_plate=list(config['plate_center_xyz_m'])
    new_bottle=[x,center[1]+.25*(2*half[1]),old_bottle[2]]
    new_plate=[x,center[1],old_plate[2]]
    for name,new in (('sealed_500ml_bottle',new_bottle),('receiving_plate',new_plate)):
        body=roots[name];old=_xyz(body.get('pos'))
        if abs(old[2]-new[2])>1e-10:raise ValueError('Unexpected body/config height mismatch')
        body.set('pos',_fmt(new))
    delta={ 'pick':[new_bottle[i]-old_bottle[i] for i in range(3)],
            'plate':[new_plate[i]-old_plate[i] for i in range(3)]}
    for site in xml_root.findall('worldbody/site'):
        name=site.get('name','');kind='pick' if name in ('pick_approach','pick_tcp','pick_lift') else 'plate' if name in ('plate_approach','plate_place_tcp') else None
        if kind:site.set('pos',_fmt([a+b for a,b in zip(_xyz(site.get('pos')),delta[kind])]))
    config['bottle_start_xyz_m']=new_bottle;config['plate_center_xyz_m']=new_plate
    layout={'notice':'Temporary B tabletop proportions, not calibrated hardware placement',
       'table_center_world_m':center,'table_size_xyz_m':[2*x for x in half],
       'table_center_x_recipe_m':target_x,'table_component_names':moved,
       'near_x_m':center[0]-half[0],'far_x_m':center[0]+half[0],
       'depth_fraction_from_robot_edge':.75,'bottle_left_offset_fraction_of_width':.25,
       'bottle_start_xyz_m':new_bottle,'plate_center_xyz_m':new_plate}
    if metadata is not None:
        metadata['bottle_start_xyz_m']=new_bottle
        metadata['plate_center_xyz_m']=new_plate
        metadata['default_object_layout']={'bottle_start_xyz_m':new_bottle,'plate_center_xyz_m':new_plate,
            'alignment':'75% table depth; plate centered; bottle +25% table width'}
        metadata['default_table_layout']=layout
        if 'base_height_alignment' in metadata:
            # Keep the vertical alignment/history; refresh the table's current XY.
            metadata['base_height_alignment']['table_center_world_xyz_m']=list(center)
        for values in metadata.get('markers',{}).values():
            for marker in values:
                name=marker['name'];kind='pick' if name.endswith(('pick_approach','pick_tcp','pick_lift')) else 'plate' if name.endswith(('plate_approach','plate_place_tcp')) else None
                if kind:marker['xyz_m']=[a+b for a,b in zip(marker['xyz_m'],delta[kind])]
    return layout

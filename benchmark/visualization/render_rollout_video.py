#!/usr/bin/env python3
"""Replay one stored final RL rollout with MuJoCo CPU/software rendering.

This does not execute a policy, run mj_step, or use retarget poses as RL poses.
Only root_pos/root_quat/joint_pos from *_rollout.npz drive the displayed robot.
The matching *_motion.npz supplies scene scale and a model/order FK cross-check.
No torch, mjlab, or Warp imports are performed. OSMesa and software libx264 only.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,math,os,shutil,struct,subprocess,sys,time,xml.etree.ElementTree as ET
from pathlib import Path

ROBOTS={'ZhiXinger':('Pro','robots/z2_pro/z2_pro_mjlab.xml'),
 'ZhiXingerLite':('Lite','robots/z2_lite/z2_lite_mjlab.xml'),
 'T800':('T800','robots/t800/t800_mjlab.xml'),'G1':('G1',None)}
ABBR={'ThreeStepPoleRun':'3PR','FiveStepPoleRun':'5PR','CrouchedTraverse':'CT',
 'GapJumpVault-Small':'GJV-S','GapJumpVault-Large':'GJV-L','BeamTraverse-Small':'BT-S',
 'BeamTraverse-Large':'BT-L','WindowPassThrough':'WPT','WallClimbOver-Small':'WCO-S'}
PROTOCOL={'BeamTraverse-Small':'vmax2.8','BeamTraverse-Large':'ramp25+vmax2.8',
 'WindowPassThrough':'clearance6cm','WallClimbOver-Small':'scale0.8'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def load_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write_json(p,d):
    p=Path(p);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');os.replace(tmp,p)
def model_path(root,robot,explicit):
    if explicit:return Path(explicit).resolve()
    if ROBOTS[robot][1]:return (root/ROBOTS[robot][1]).resolve()
    # Locate installed mjlab assets without importing its CUDA-facing modules.
    spec=importlib.util.find_spec('mjlab')
    if spec and spec.origin:
        folder=Path(spec.origin).parent/'asset_zoo/robots/unitree_g1'
        candidates=[folder/'g1.xml',folder/'xmls/g1.xml',folder/'assets/g1.xml']
        for path in candidates:
            if path.is_file():return path.resolve()
    fallback=root.parent/'the earlier stake and bridge courses/Supplement/g1_new_1102/g1_mjlab_1.6.0/g1_mjlab_full.xml'
    if fallback.is_file():return fallback.resolve()
    raise FileNotFoundError('Pass --model with mjlab 1.6.0 G1_XML or its verified standalone export.')
def load_records(args,np):
    task=args.task;robot=args.robot;clip=args.rollout.name.removesuffix('_rollout.npz')
    assert args.rollout.name==clip+'_rollout.npz' and clip.startswith(task+'_')
    assert args.motion.name==clip+'_motion.npz','Rollout and scale/reference motion must be the same clip'
    summary=load_json(args.summary);rows=[r for r in summary['clips'] if r['clip']==clip]
    assert summary['task']==task and summary['robot']==robot and len(rows)==1
    assert len(summary['clips'])==summary['n'] and len({r['clip'] for r in summary['clips']})==summary['n']
    assert all(isinstance(r['success'],bool) for r in summary['clips'])
    successes=sum(r['success'] for r in summary['clips'])
    row=rows[0]
    with np.load(args.rollout,allow_pickle=False) as z:
        required={'root_pos','root_quat','joint_pos','ref_step','fps','success','fail_step'}
        assert required.issubset(z.files), 'Missing true RL pose fields: policy re-evaluation may be needed'
        record={k:np.array(z[k]) for k in required}
    with np.load(args.motion,allow_pickle=False) as z:
        required={'scale','joint_pos','body_pos_w','body_quat_w','fps'}
        assert required.issubset(z.files),'Missing scale or model validation data'
        motion={k:np.array(z[k]) for k in required}
    n=len(record['root_pos']);joint=record['joint_pos']
    assert n>0 and record['root_pos'].shape==(n,3) and record['root_quat'].shape==(n,4)
    assert joint.ndim==2 and len(joint)==n and record['ref_step'].shape==(n,)
    for k in ('root_pos','root_quat','joint_pos'):assert np.isfinite(record[k]).all(),k
    fps=float(record['fps'].reshape(-1)[0]);scale=float(motion['scale'].reshape(-1)[0])
    assert fps>0 and math.isfinite(fps) and scale>0 and math.isfinite(scale)
    success=bool(record['success'].item());fail_step=int(record['fail_step'].item())
    assert success==row['success'] and fail_step==row['fail_step'],'NPZ/summary result mismatch'
    if not success and fail_step==0:raise ValueError('fail_step=0 has no valid pre-reset pose; choose another clip')
    assert abs(np.linalg.norm(record['root_quat'],axis=1)-1).max()<0.002,'Bad root quaternions'
    # Some successful exports include one or two subsequent automatic-reset frames.
    drops=np.flatnonzero(np.diff(record['ref_step'])<0)
    end=int(drops[0]+1) if len(drops) else n
    if not success and fail_step>0:end=min(end,fail_step)
    assert end>0
    for k in ('root_pos','root_quat','joint_pos','ref_step'):record[k]=record[k][:end]
    info=dict(task=task,robot=robot,display_robot=ROBOTS[robot][0],clip=clip,source='recorded final RL rollout',
      success=success,fail_step=fail_step,summary_clip=row,summary_success_rate=summary['success_rate'],
      summary_success_count=successes,summary_total_clips=summary['n'],summary_success_rate_exact=successes/summary['n'],
      checkpoint=summary['checkpoint'],stored_fps=fps,stored_frames=n,replayed_source_frames=end,
      auto_reset_tail_frames_removed=n-end,scene_scale=scale,
      time_origin='First saved pose is after the first environment step, not initial t=0.',
      protocol=args.protocol or PROTOCOL.get(task,'original'),
      rollout_path=str(args.rollout),rollout_sha256=sha(args.rollout),motion_path=str(args.motion),motion_sha256=sha(args.motion),
      summary_path=str(args.summary),summary_sha256=sha(args.summary))
    return record,motion,info
def joint_layout(model,mj):
    free=[i for i in range(model.njnt) if model.jnt_type[i]==mj.mjtJoint.mjJNT_FREE]
    assert len(free)==1,'Expected exactly one robot free joint'
    other=[i for i in range(model.njnt) if i not in free]
    assert all(model.jnt_type[j] in (mj.mjtJoint.mjJNT_HINGE,mj.mjtJoint.mjJNT_SLIDE) for j in other)
    qadr=int(model.jnt_qposadr[free[0]])
    assert qadr==0 and model.nq==7+len(other),'Unexpected floating-base layout'
    addresses=[int(model.jnt_qposadr[j]) for j in other]
    assert addresses==list(range(7,model.nq)),'Unexpected joint order/layout'
    return free[0],addresses,[mj.mj_id2name(model,mj.mjtObj.mjOBJ_JOINT,j) for j in other]
def validate_model(model,motion,mj,np):
    _,addresses,names=joint_layout(model,mj)
    q=motion['joint_pos'];bp=motion['body_pos_w'];bq=motion['body_quat_w']
    assert q.ndim==2 and q.shape[1]==len(addresses)
    assert bp.shape==(len(q),model.nbody-1,3) and bq.shape==(len(q),model.nbody-1,4), 'Model/reference body layout mismatch'
    data=mj.MjData(model);errors=[]
    for i in sorted({0,len(q)//2,len(q)-1}):
        data.qpos[:3]=bp[i,0];data.qpos[3:7]=bq[i,0];data.qpos[addresses]=q[i]
        mj.mj_kinematics(model,data)
        pe=float(np.max(np.abs(data.xpos[1:]-bp[i])))
        qe=float(np.max(1-np.abs(np.sum(data.xquat[1:]*bq[i],axis=1))))
        assert pe<0.0005 and qe<0.0001, f'Model/joint-order FK mismatch at reference frame {i}: position={pe}, quaternion={qe}'
        errors.append(dict(frame=i,max_body_position_error_m=pe,max_quaternion_dot_error=qe))
    return dict(joint_names=names,nq=model.nq,nv=model.nv,nbody=model.nbody,fk_samples=errors)
def origin_transform(node,np):
    out=np.eye(4)
    if node is None:return out
    out[:3,3]=np.fromstring(node.get('xyz','0 0 0'),sep=' ')
    r,p,y=np.fromstring(node.get('rpy','0 0 0'),sep=' ')
    cr,sr,cp,sp,cy,sy=math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
    rx=np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    ry=np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    rz=np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    out[:3,:3]=rz@ry@rx
    return out
def render_mesh_asset(asset):
    """Lossless binary-STL to OBJ only when MuJoCo's STL face cap is exceeded."""
    if asset.suffix.lower()!='stl' and asset.suffix.lower()!='.stl':return asset,None
    with asset.open('rb') as f:header=f.read(84)
    count=struct.unpack_from('<I',header,80)[0] if len(header)==84 else 0
    if count<=200000 or asset.stat().st_size!=84+count*50:return asset,None
    digest=sha(asset);folder=Path(__file__).resolve().parent/'visual_mesh_cache';folder.mkdir(exist_ok=True)
    output=folder/(digest+'.obj');report=output.with_suffix('.json')
    if output.exists() and report.exists():
        info=load_json(report);assert sha(output)==info['output_sha256'];return output,info
    vertices=[];indices={};faces=[]
    with asset.open('rb') as f:
        f.seek(84)
        for _ in range(count):
            triangle=f.read(50);assert len(triangle)==50;face=[]
            for k in range(3):
                raw=triangle[12+k*12:24+k*12]
                if raw not in indices:
                    xyz=struct.unpack('<3f',raw);assert all(math.isfinite(x) for x in xyz)
                    indices[raw]=len(vertices)+1;vertices.append(xyz)
                face.append(indices[raw])
            faces.append(face)
    temp=output.with_suffix('.obj.tmp')
    with temp.open('w',encoding='ascii',newline='\n') as stream:
        stream.write('# Display-only source STL conversion; all triangles and float32 vertices preserved.\n')
        for v in vertices:stream.write('v '+' '.join(format(x,'.9g') for x in v)+'\n')
        for face in faces:stream.write('f '+' '.join(map(str,face))+'\n')
    os.replace(temp,output)
    info=dict(source_sha256=digest,output_sha256=sha(output),source_triangles=count,output_triangles=len(faces),
      unique_vertices=len(vertices),method='Binary STL to indexed OBJ; no decimation, same triangle winding and float32 vertex coordinates')
    write_json(report,info);return output,info
def attach_urdf_visuals(spec,base,urdf,mj,np):
    """Add display-only source visuals to verified existing body frames.

    No new bodies/joints or dynamic inertials are introduced. Every attachment
    has contype=conaffinity=0, mass=density=0. Original physical geoms are retained.
    """
    tree=ET.parse(urdf).getroot();links={x.attrib['name']:x for x in tree.findall('link')}
    parents={j.find('child').get('link'):(j.find('parent').get('link'),origin_transform(j.find('origin'),np)) for j in tree.findall('joint')}
    world={}
    def frame(name,stack=()):
        if name in world:return world[name]
        assert name not in stack,'URDF kinematic cycle'
        if name not in parents:value=np.eye(4)
        else:
            parent,local=parents[name];value=frame(parent,(*stack,name))@local
        world[name]=value;return value
    data=mj.MjData(base);data.qpos[:]=0;data.qpos[3]=1;mj.mj_kinematics(base,data)
    body_names={mj.mj_id2name(base,mj.mjtObj.mjOBJ_BODY,i):i for i in range(1,base.nbody)}
    visuals=[(name,v) for name,link in links.items() for v in link.findall('visual')]
    verified={};missing=[];added=[];covered=set();global_materials={m.get('name'):m for m in tree.findall('material')}
    for name,_ in visuals:
        assert name in body_names,f'URDF visual link has no existing MJCF body: {name}'
        expected=frame(name);i=body_names[name]
        position=float(np.max(np.abs(data.xpos[i]-expected[:3,3])))
        rotation=float(np.max(np.abs(data.xmat[i].reshape(3,3)-expected[:3,:3])))
        assert position<0.0002 and rotation<0.0002,f'URDF/MJCF body frame mismatch for {name}: {position}, {rotation}'
        verified[name]=dict(position_error_m=position,rotation_matrix_error=rotation)
    for idx,(name,v) in enumerate(visuals):
        shape=v.find('geometry');assert shape is not None and len(shape)==1
        element=list(shape)[0];kind=element.tag;asset=None;conversion=None
        if kind=='mesh':
            filename=element.attrib['filename'];assert not filename.startswith(('package://','http:','https:')),'Unresolved mesh URI'
            asset=(urdf.parent/filename).resolve()
            if not asset.is_file():
                missing.append(dict(body=name,path=str(asset),reason='Missing source visual asset; existing physical display retained'));continue
        body=spec.body(name);geom=body.add_geom();geom.name=f'replay_visual_{idx}_{name}'
        geom.contype=0;geom.conaffinity=0;geom.mass=0;geom.density=0;geom.group=2
        tr=origin_transform(v.find('origin'),np);geom.pos=tr[:3,3].tolist()
        quat=np.zeros(4);mj.mju_mat2Quat(quat,tr[:3,:3].reshape(9));geom.quat=quat
        color=v.find('material/color')
        if color is None and v.find('material') is not None:
            material=global_materials.get(v.find('material').get('name'))
            if material is not None:color=material.find('color')
        geom.rgba=np.fromstring(color.get('rgba'),sep=' ').tolist() if color is not None else [0.65,0.68,0.72,1]
        if kind=='mesh':
            rendered_asset,conversion=render_mesh_asset(asset)
            mesh=spec.add_mesh();mesh.name=f'replay_visual_asset_{idx}';mesh.file=str(rendered_asset)
            mesh.scale=np.fromstring(element.get('scale','1 1 1'),sep=' ').tolist()
            geom.type=mj.mjtGeom.mjGEOM_MESH;geom.meshname=mesh.name
        elif kind=='box':
            geom.type=mj.mjtGeom.mjGEOM_BOX;geom.size=(np.fromstring(element.get('size'),sep=' ')/2).tolist()
        elif kind=='sphere':geom.type=mj.mjtGeom.mjGEOM_SPHERE;geom.size=[float(element.get('radius')),0,0]
        elif kind=='cylinder':geom.type=mj.mjtGeom.mjGEOM_CYLINDER;geom.size=[float(element.get('radius')),float(element.get('length'))/2,0]
        else:raise ValueError('Unsupported visual shape '+kind)
        covered.add(name);added.append(dict(body=name,geom=geom.name,shape=kind,mesh=str(asset) if asset else None,
          mesh_sha256=sha(asset) if asset else None,render_conversion=conversion))
    # Validate compilation did not change the original physical model. Resolve
    # original geoms by name since newly inserted display geoms shift geom IDs.
    augmented=spec.compile()
    assert (base.nq,base.nv,base.nbody,base.njnt)==(augmented.nq,augmented.nv,augmented.nbody,augmented.njnt)
    for field in ['body_mass','body_inertia','body_ipos','body_iquat','body_pos','body_quat',
                  'jnt_type','jnt_qposadr','jnt_dofadr','jnt_axis','jnt_pos','jnt_range','dof_armature']:
        assert np.allclose(getattr(base,field),getattr(augmented,field),rtol=0,atol=1e-10),'Visual changed physical '+field
    for old in range(base.ngeom):
        name=mj.mj_id2name(base,mj.mjtObj.mjOBJ_GEOM,old)
        assert name is not None,'Original physical geom must be named for audit'
        new=mj.mj_name2id(augmented,mj.mjtObj.mjOBJ_GEOM,name);assert new>=0
        for field in ['geom_type','geom_contype','geom_conaffinity','geom_bodyid','geom_pos','geom_quat','geom_size','geom_friction']:
            assert np.allclose(getattr(base,field)[old],getattr(augmented,field)[new],rtol=0,atol=1e-10),'Visual changed '+name+' '+field
    hidden=[]
    for name in covered:
        body=spec.body(name)
        for geom in body.geoms:
            if not geom.name.startswith('replay_visual_'):
                geom.group=3;hidden.append(geom.name) # Display group only, collision flags unchanged.
    return dict(mode='URDF visual-only overlay',urdf=str(urdf),urdf_sha256=sha(urdf),
      added_visual_geoms=added,missing_visual_assets=missing,verified_body_frames=verified,
      hidden_collision_display_geoms=hidden,physical_model_unchanged=True,
      note='Only rendering assets/groups added; no change to bodies, joints, mass, inertia, contacts, recorded qpos or source files.')
def build_scene(xml,geometry,scale,width,height,mj,np,urdf=None):
    # Same obstacle conversion as benchmark/p3_multiclip.obstacle_spec_fn, with
    # per-clip ObstaclePlacer scaling applied once. No benchmark module import.
    spec=mj.MjSpec.from_file(str(xml));g=load_json(geometry)
    visual=attach_urdf_visuals(spec,spec.compile(),urdf,mj,np) if urdf else dict(mode='native benchmark MJCF display')
    body=spec.worldbody.add_body();body.name='replay_obstacles'
    count=0
    for p in g['primitives']:
        if p.get('zone'):continue
        geom=body.add_geom();geom.name='replay_obst_'+p['name'];geom.contype=1;geom.conaffinity=1
        geom.rgba=[0.55,0.45,0.35,1.0]
        if p['type']=='box':
            geom.type=mj.mjtGeom.mjGEOM_BOX;geom.size=(scale*np.asarray(p['h'])).tolist();geom.pos=(scale*np.asarray(p['c'])).tolist()
            quat=np.zeros(4);mj.mju_euler2Quat(quat,np.deg2rad([p.get('roll',0),-p.get('pitch',0),p.get('yaw',0)]),'xyz');geom.quat=quat
        else:
            assert p['type'] in ('cap','capsule'),p['type']
            geom.type=mj.mjtGeom.mjGEOM_CAPSULE;geom.fromto=(scale*np.asarray(p['a']+p['b'])).tolist();geom.size=[scale*p['r'],0,0]
        count+=1
    floor=spec.worldbody.add_geom();floor.name='replay_floor';floor.type=mj.mjtGeom.mjGEOM_PLANE
    floor.size=[20,20,0.1];floor.pos=[0,0,0];floor.rgba=[0.90,0.92,0.94,1]
    light=spec.worldbody.add_light();light.name='replay_key_light';light.pos=[0,-2,6];light.dir=[0,0,-1]
    light.diffuse=[0.85,0.85,0.85];light.ambient=[0.35,0.35,0.35]
    model=spec.compile();model.vis.global_.offwidth=width;model.vis.global_.offheight=height
    model.vis.quality.shadowsize=1024;model.vis.quality.offsamples=0
    model.vis.headlight.ambient[:]=[0.35,0.35,0.35];model.vis.headlight.diffuse[:]=[0.65,0.65,0.65]
    return model,count,visual
def ffmpeg_exe(explicit):
    if explicit:return explicit
    found=shutil.which('ffmpeg')
    if found:return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as e:raise RuntimeError('Install ffmpeg or imageio_ffmpeg, or supply --ffmpeg') from e
def font_file(explicit):
    if explicit:return str(explicit)
    for p in ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/mnt/c/Windows/Fonts/arial.ttf','C:/Windows/Fonts/arial.ttf']:
        if Path(p).is_file():return p
    return None
def overlay(rgb,info,source_index,args,np):
    from PIL import Image,ImageDraw,ImageFont
    image=Image.fromarray(rgb);draw=ImageDraw.Draw(image,'RGBA');font=font_file(args.font)
    f1=ImageFont.truetype(font,24) if font else ImageFont.load_default()
    f2=ImageFont.truetype(font,18) if font else ImageFont.load_default()
    draw.rectangle((0,0,args.width,83),fill=(15,20,28,220))
    result='SUCCESS' if info['success'] else 'TERMINATED'
    prefix='PREVIEW | ' if args.max_frames else ''
    draw.text((20,10),prefix+f"{ABBR[info['task']]} | {info['display_robot']} | {result} | {info['clip']}",font=f1,fill=(245,248,252,255))
    group=f"Group {info['summary_success_count']}/{info['summary_total_clips']} ({100*info['summary_success_rate_exact']:.1f}%)"
    draw.text((20,47),f"{group} | Policy replay | t={(source_index+1)/info['stored_fps']:.2f}s | {info['protocol']} | {args.fps:g} fps",font=f2,fill=(210,222,235,255))
    return np.asarray(image)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--task',choices=list(ABBR),required=True)
    p.add_argument('--robot',choices=list(ROBOTS),required=True);p.add_argument('--rollout',type=Path,required=True)
    p.add_argument('--motion',type=Path,required=True);p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--model',type=Path);p.add_argument('--geometry',type=Path)
    p.add_argument('--protocol');p.add_argument('--width',type=int,default=1280);p.add_argument('--height',type=int,default=720)
    p.add_argument('--visuals',nargs='?',const='urdf',choices=['urdf','collision'],default='urdf',help='Verified source visual meshes for Pro/Lite/T800; G1 keeps native mjlab visuals')
    p.add_argument('--fps',type=float,choices=[30.0,50.0],default=30.0);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--camera',choices=['follow','course'],default='follow');p.add_argument('--distance',type=float,default=4.2)
    p.add_argument('--azimuth',type=float,default=115);p.add_argument('--elevation',type=float,default=-18)
    p.add_argument('--ffmpeg');p.add_argument('--font',type=Path);p.add_argument('--no-overlay',action='store_true')
    p.add_argument('--validate-only',action='store_true');p.add_argument('--max-frames',type=int)
    p.add_argument('--save-preview',action='store_true',help='Also write first/middle/last PNGs for visual QA')
    args=p.parse_args()
    assert 1<=args.threads<=2 and args.width>0 and args.height>0 and args.width%2==args.height%2==0
    assert args.output.suffix.lower()=='.mp4' and not args.output.exists(),'Refusing to overwrite an existing video'
    for key in ('root','rollout','motion','summary','output'):setattr(args,key,getattr(args,key).resolve())
    os.environ.update(MUJOCO_GL='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='llvmpipe',
      LP_NUM_THREADS=str(args.threads),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    import numpy as np
    import mujoco as mj
    record,motion,info=load_records(args,np)
    xml=model_path(args.root,args.robot,args.model);assert xml.is_file(),xml
    base=mj.MjModel.from_xml_path(str(xml));layout=validate_model(base,motion,mj,np)
    assert record['joint_pos'].shape[1]==base.nq-7,'RL joint count differs from verified model'
    geometry=args.geometry or args.root/'obstacles'/args.task/('geometry_ramp25.json' if args.task=='BeamTraverse-Large' else 'geometry.json')
    geometry=geometry.resolve();assert geometry.is_file()
    if args.task=='BeamTraverse-Large':
        ramp=[x for x in load_json(geometry)['primitives'] if x['name']=='ramp']
        assert len(ramp)==1 and abs(ramp[0]['pitch']-25)<1e-6 and abs(ramp[0]['h'][1]*2-0.60)<1e-6,'BT-L final protocol requires 25-degree, 0.60m human-scale ramp'
    urdf=xml.with_name(xml.name.replace('_mjlab.xml','_float.urdf')) if args.robot!='G1' and args.visuals=='urdf' else None
    if urdf:assert urdf.is_file(),'Missing robot visual URDF: '+str(urdf)
    model,count,visual=build_scene(xml,geometry,info['scene_scale'],args.width,args.height,mj,np,urdf)
    _,addresses,names=joint_layout(model,mj);assert names==layout['joint_names']
    info.update(model_path=str(xml),model_sha256=sha(xml),model_validation=layout,geometry_path=str(geometry),geometry_sha256=sha(geometry),
      rendered_obstacle_primitives=count,visual_display=visual,render_backend='OSMesa llvmpipe CPU',render_mujoco_version=mj.__version__,
      video_fps=args.fps,width=args.width,height=args.height,
      pose_resampling='Nearest recorded frame at real-time sample timestamps; no generated dynamics or time scaling.',
      protocol_notes='WPT 6cm is reference clearance, not changed window geometry. WCO x0.8 is already inside motion scale; no second multiplication.')
    if args.validate_only:print(json.dumps(info,indent=2));return 0
    args.output.parent.mkdir(parents=True,exist_ok=True)
    data=mj.MjData(model);camera=mj.MjvCamera();camera.type=mj.mjtCamera.mjCAMERA_FREE
    camera.azimuth=args.azimuth;camera.elevation=args.elevation;camera.distance=args.distance
    root_positions=record['root_pos'];center=np.median(root_positions,axis=0);center[2]+=0.3
    if args.camera=='course':
        center=(root_positions.min(0)+root_positions.max(0))/2;center[2]+=0.3
        span=np.linalg.norm(np.ptp(root_positions,axis=0))+1.8
        camera.distance=max(args.distance,float(span)*1.25)
    duration=len(root_positions)/info['stored_fps'];nframes=int(math.ceil(duration*args.fps-1e-9))
    if args.max_frames:
        assert args.max_frames>0;nframes=min(nframes,args.max_frames)
    source_indices=np.clip(np.floor(np.arange(nframes)*info['stored_fps']/args.fps+0.5).astype(int),0,len(root_positions)-1)
    info.update(video_frames=nframes,video_duration_seconds=nframes/args.fps,source_duration_seconds=duration,
                partial_preview=bool(args.max_frames),source_frame_indices=source_indices.tolist(),camera=dict(mode=args.camera,distance=camera.distance,azimuth=args.azimuth,elevation=args.elevation))
    tmp=args.output.with_name(args.output.stem+'.partial.mp4');stderr=args.output.with_suffix('.ffmpeg.log')
    command=[ffmpeg_exe(args.ffmpeg),'-hide_banner','-loglevel','warning','-nostdin','-y',
      '-f','rawvideo','-pix_fmt','rgb24','-s',f'{args.width}x{args.height}','-r',str(args.fps),'-i','pipe:0','-an',
      '-c:v','libx264','-preset','veryfast','-crf','20','-threads',str(args.threads),'-pix_fmt','yuv420p','-movflags','+faststart','-f','mp4',str(tmp)]
    started=time.monotonic();renderer=None;proc=None
    try:
        renderer=mj.Renderer(model,height=args.height,width=args.width)
        option=mj.MjvOption();option.geomgroup[:]=[1,1,1,0,0,0]
        with stderr.open('wb') as err:
            proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=err)
            for out_index,index in enumerate(source_indices):
                data.qpos[:3]=record['root_pos'][index];data.qpos[3:7]=record['root_quat'][index]
                data.qpos[3:7]/=np.linalg.norm(data.qpos[3:7]);data.qpos[addresses]=record['joint_pos'][index]
                mj.mj_forward(model,data)
                camera.lookat[:]=root_positions[index]+np.array([0,0,0.3]) if args.camera=='follow' else center
                renderer.update_scene(data,camera=camera,scene_option=option);rgb=renderer.render()
                if not args.no_overlay:rgb=overlay(rgb,info,int(index),args,np)
                if args.save_preview and out_index in (0,nframes//2,nframes-1):
                    from PIL import Image
                    tag='first' if out_index==0 else 'last' if out_index==nframes-1 else 'middle'
                    Image.fromarray(rgb).save(args.output.with_suffix('.'+tag+'.png'))
                proc.stdin.write(np.ascontiguousarray(rgb,dtype=np.uint8).tobytes())
                if out_index%100==0:print(json.dumps(dict(frame=out_index,total=nframes,clip=info['clip'])),flush=True)
            proc.stdin.close();code=proc.wait(timeout=120)
            if code:raise RuntimeError(f'ffmpeg exited {code}; see {stderr}')
        assert tmp.is_file() and tmp.stat().st_size>1000
        os.replace(tmp,args.output);info.update(output=str(args.output),output_sha256=sha(args.output),render_seconds=time.monotonic()-started)
        write_json(args.output.with_suffix('.json'),info)
        print(json.dumps(dict(output=str(args.output),frames=nframes,seconds=info['render_seconds'],success=info['success'])));return 0
    finally:
        if renderer is not None:renderer.close()
        if proc is not None and proc.poll() is None:
            if proc.stdin and not proc.stdin.closed:proc.stdin.close()
            proc.terminate();proc.wait(timeout=15)
if __name__=='__main__':sys.exit(main())

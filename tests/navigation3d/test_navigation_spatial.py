"""CPU regression tests for multilevel geometry, physical-data integrity and export.

The tiny RGB-D records below are synthetic fixtures, never demonstration data.
Real Isaac acceptance runs are documented separately in docs/navigation_3d.md.
"""
import copy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
from PIL import Image

from legoscene.navigation.locomotion.build_corridor import prism
from legoscene.navigation.locomotion.corridor import geometry_digest
from legoscene.navigation.spatial.dataset import export_dataset, split_assignment, validate_dataset
from legoscene.navigation.spatial.geometry import build_graph, certify_seed, overlap_portal, shortest_cell_path
from legoscene.navigation.spatial.io import file_hash, read, seal, write, write_lines
from legoscene.navigation.spatial.physics import validate_recording
from legoscene.navigation.spatial.pipeline import OBS_SCHEMA, build, instructions, load_tasks, sample


@pytest.fixture
def physical_source(tmp_path):
    scene=tmp_path/'scene.usda';scene.write_text('#usda 1.0\n')
    route={'instruction':'Walk forward.','root_clearance_m':.4,'start_yaw':0.,'waypoints':[[.5,0.,0.],[1.,0.,0.]]}
    route_path=tmp_path/'route.json';write(route_path,route)
    layers=[(str(scene),file_hash(scene))]
    corridor={'schema_version':1,'position_frame':'world_root_xyz_metres','task':'flat',
              'representation':'ordered_overlapping_convex_polyhedra','scene':str(scene),
              'scene_composition_sha256':hashlib.sha256(json.dumps(layers).encode()).hexdigest(),
              'scene_layers_sha256':layers,
              'route_waypoints_sha256':hashlib.sha256(json.dumps(route['waypoints'],sort_keys=True).encode()).hexdigest(),
              'body_proxy_half_extent_m':[.32,.32,.1],'additional_clearance_m':.03,
              'cells':[prism('F0','fixture',(0,2,-1,1),(0,0),0)]}
    corridor['static_geometry_check']={'passed':True,'collision_count':0,'corridor_geometry_sha256':geometry_digest(corridor)}
    corridor_path=tmp_path/'corridor.json';write(corridor_path,corridor)
    config={'schema_version':'legoscene.navigation_config.3d.v1','scene_usd':str(scene),
            'scene_id':'fixture_scene','levels':[{'floor_index':1,'ground_elevation_m':0}],
            'locomotion':{},'routes':[{'id':'flat','task':'flat','start_floor':1,'goal_floor':1,
                                     'route':str(route_path),'corridor':str(corridor_path)}]}
    config_path=tmp_path/'config.json';write(config_path,config)
    build(config_path,tmp_path/'navigation');sample(tmp_path/'navigation',tmp_path/'tasks')
    _,report,tasks=load_tasks(tmp_path/'tasks');task=tasks[0]
    base=tmp_path/'observations';episode=base/'episodes'/'flat_0000'
    (episode/'rgb').mkdir(parents=True);(episode/'depth').mkdir()
    meta={'status':'success','recording_kind':'physics_rollout','num_steps':2,'route':route,
          'scene':str(scene),'control_dt':.02,'camera_resolution':[4,3],'safety_corridor':task['corridor']}
    write(episode/'episode.json',meta);write(episode/'corridor.json',task['corridor'])
    rows=[]
    for i,x in enumerate([.5,1.]):
        name=f'{i:06d}'
        Image.new('RGB',(4,3),(10+i,20,30)).save(episode/'rgb'/(name+'.png'))
        np.save(episode/'depth'/(name+'.npy'),np.ones((3,4),dtype=np.float32),allow_pickle=False)
        rows.append({'index':i,'time_s':i*.02,'root_state':[x,0,.4,1,0,0,0,0,0,0,0,0,0],
                     'joint_pos':[0.]*12,'joint_vel':[0.]*12,'joint_action':[0.]*12 if not i else None,
                     'command':[.5,0,0] if not i else [0,0,0],'action_kind':'forward' if not i else 'stop',
                     'corridor':{'cell_id':'F0','cell_index':0,'inside':True,'status':'ok','filtered':False},
                     'rgb':f'rgb/{name}.png','depth':f'depth/{name}.npy',
                     'camera_pose':{'position_m':[x+.1,0,.9],'orientation_wxyz':[1,0,0,0]},
                     'camera_intrinsics':[[2.,0,2.],[0,2.,1.5],[0,0,1.]]})
    write_lines(episode/'steps.jsonl',rows)
    _,_,frames,annotations=validate_recording(episode,task)
    write_lines(episode/'frames.jsonl',frames);write_lines(episode/'state_annotations.jsonl',annotations)
    paths=[episode/name for name in ['episode.json','steps.jsonl','frames.jsonl','state_annotations.jsonl','corridor.json']]
    obs=seal({'schema_version':OBS_SCHEMA,'status':'complete','tasks_identity':report['identity'],
              'input_sha256':{},'episodes':[{'episode_id':'flat_0000','status':'success',
              'directory':'episodes/flat_0000','output_sha256':{str(p.relative_to(base)):file_hash(p) for p in paths}}]})
    write(base/'metadata.json',obs)
    instructions(tmp_path/'tasks',base,tmp_path/'instructions')
    return {'root':tmp_path,'episode':episode,'task':task,'sources':[[tmp_path/'tasks',base,tmp_path/'instructions']]}


def test_same_xy_different_floors_have_no_edge():
    cells=[prism('low','low',(0,2,0,2),(0,0),0),prism('high','high',(0,2,0,2),(0,0),3.2)]
    graph=build_graph(cells)
    assert graph['edges']==[]
    with pytest.raises(ValueError,match='No 3-D'):
        shortest_cell_path(graph,'low','high')


def test_contact_only_is_not_a_valid_overlap():
    a=prism('a','a',(0,1,0,1),(0,0),0)
    b=prism('b','b',(1,2,0,1),(0,0),0)
    assert overlap_portal(a,b) is None
    b=prism('b','b',(.8,2,0,1),(0,0),0)
    assert overlap_portal(a,b)['inscribed_radius_m']>.005


def test_replay_is_rejected_as_physical_data(physical_source):
    p=physical_source['episode']/'episode.json';meta=read(p)
    meta['recording_kind']='state_replay';write(p,meta)
    with pytest.raises(ValueError,match='new physics rollout'):
        validate_recording(p.parent,physical_source['task'])


def test_depth_corruption_is_rejected(physical_source):
    p=physical_source['episode']/'depth/000000.npy'
    np.save(p,np.full((3,4),np.nan,dtype=np.float32),allow_pickle=False)
    with pytest.raises(ValueError,match='depth'):
        validate_recording(physical_source['episode'],physical_source['task'])


def test_stale_camera_pose_is_rejected(physical_source):
    p=physical_source['episode']/'steps.jsonl'
    rows=[json.loads(line) for line in p.read_text().splitlines()]
    rows[1]['camera_pose']=rows[0]['camera_pose'];p.unlink();write_lines(p,rows)
    with pytest.raises(ValueError,match='not synchronized'):
        validate_recording(p.parent,physical_source['task'])


def test_rigid_mount_calibration_preserves_synchronization_check(physical_source):
    p=physical_source['episode']/'steps.jsonl'
    rows=[json.loads(line) for line in p.read_text().splitlines()]
    mount=[.1, 0., .491]
    for row in rows:
        row['camera_pose']['position_m']=(np.array(row['root_state'][:3])+mount).tolist()
    meta=read(p.parent/'episode.json')
    meta.update(camera_mount_position_base_m=[.1,0.,.5],
                camera_mount_calibration=dict(root_pose=rows[0]['root_state'][:7],
                    camera_position_m=rows[0]['camera_pose']['position_m'],mount_position_root_m=mount))
    write(p.parent/'episode.json',meta)
    p.unlink();write_lines(p,rows)
    validate_recording(p.parent,physical_source['task'])
    rows[-1]['camera_pose']['position_m']=rows[0]['camera_pose']['position_m']
    p.unlink();write_lines(p,rows)
    with pytest.raises(ValueError,match='not synchronized'):
        validate_recording(p.parent,physical_source['task'])


def test_outside_corridor_is_rejected(physical_source):
    p=physical_source['episode']/'steps.jsonl'
    rows=[json.loads(line) for line in p.read_text().splitlines()]
    rows[0]['root_state'][2]=3.6;p.unlink();write_lines(p,rows)
    with pytest.raises(ValueError,match='outside the corridor'):
        validate_recording(p.parent,physical_source['task'])


def test_export_survives_loss_of_original_sources(physical_source,tmp_path):
    output=tmp_path/'dataset';export_dataset(physical_source['sources'],output)
    moved=tmp_path/'relocated';shutil.move(output,moved)
    shutil.rmtree(tmp_path/'observations');shutil.rmtree(tmp_path/'tasks');shutil.rmtree(tmp_path/'navigation')
    (tmp_path/'scene.usda').unlink()
    result=validate_dataset(moved)
    assert result['status']=='valid' and result['episode_count']==1 and result['frame_count']==2


def test_packaged_image_tampering_is_detected(physical_source,tmp_path):
    output=tmp_path/'dataset';export_dataset(physical_source['sources'],output)
    rgb=next(output.glob('episodes/*/rgb/*.png'));rgb.write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='Input changed'):
        validate_dataset(output)


def test_scene_split_leakage_is_rejected():
    with pytest.raises(ValueError,match='multiple splits'):
        split_assignment({'one'},{'train':['one'],'val':['one'],'test':[]})


def test_source_stage_tampering_is_detected(physical_source,tmp_path):
    p=tmp_path/'tasks/episodes.jsonl';p.write_text(p.read_text()+'\n')
    with pytest.raises(ValueError,match='Tasks changed'):
        export_dataset(physical_source['sources'],tmp_path/'dataset')


def test_new_usd_seed_is_checked_against_actual_colliders(tmp_path):
    pytest.importorskip('pxr.Usd')
    from pxr import Usd,UsdGeom,UsdPhysics
    scene=tmp_path/'new_scene.usda';stage=Usd.Stage.CreateNew(str(scene))
    world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1)
    floor=UsdGeom.Cube.Define(stage,'/World/Floor');floor.CreateSizeAttr(1.)
    floor.AddTranslateOp().Set((1.,.5,-.05));floor.AddScaleOp().Set((4.,4.,.1))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim());stage.GetRootLayer().Save()
    route={'root_clearance_m':.4,'waypoints':[[.5,.5,0.],[1.5,.5,0.]]}
    cells=[prism('F0','flat',(0,2,0,1),(0,0),0)]
    result=certify_seed(scene,route,cells,task='flat')
    assert result['static_geometry_check']['passed'] is True
    wall=UsdGeom.Cube.Define(stage,'/World/Wall');wall.CreateSizeAttr(.2)
    wall.AddTranslateOp().Set((1.,.5,.4));UsdPhysics.CollisionAPI.Apply(wall.GetPrim())
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError,match='intersects scene colliders'):
        certify_seed(scene,route,cells,task='flat')


def test_preparation_preserves_source_and_adds_noncolliding_raycast_mesh(tmp_path):
    pytest.importorskip('pxr.Usd')
    from pxr import Usd,UsdGeom,UsdPhysics
    from scripts.prepare_navigation_physics import prepare
    scene=tmp_path/'source.usda';stage=Usd.Stage.CreateNew(str(scene))
    world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1)
    box=UsdGeom.Cube.Define(stage,'/World/Box');box.AddTranslateOp().Set((2.,3.,4.))
    UsdPhysics.CollisionAPI.Apply(box.GetPrim());stage.GetRootLayer().Save()
    before=file_hash(scene);result=prepare(scene,tmp_path/'prepared')
    assert file_hash(scene)==before
    wrapper=Usd.Stage.Open(str(result));mesh=wrapper.GetPrimAtPath('/World/RaycastMesh')
    assert mesh and not mesh.HasAPI(UsdPhysics.CollisionAPI)
    points=np.array(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
    np.testing.assert_allclose(points.mean(0),[2,3,4])

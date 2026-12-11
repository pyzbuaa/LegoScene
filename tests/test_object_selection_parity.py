"""Object selection, refinement and resume regression tests."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from legoscene.scene.objects import selection, refinement, retrieval


DATABASE = {
    'table': {'category': 'table', 'description': 'oak table', 'onFloor': True, 'onWall': False, 'onCeiling': False,
              'assetMetadata': {'boundingBox': {'x': 1., 'y': .8, 'z': 1.}}},
    'chair': {'category': 'chair', 'description': 'office chair', 'onFloor': True, 'onWall': False, 'onCeiling': False,
              'assetMetadata': {'boundingBox': {'x': .5, 'y': 1., 'z': .5}}},
    'board': {'category': 'whiteboard', 'description': 'wall whiteboard', 'onFloor': False, 'onWall': True, 'onCeiling': False,
              'assetMetadata': {'boundingBox': {'x': 1., 'y': 1., 'z': .1}}},
}


def need(name='table', quantity=1, location='floor', **extras):
    return {'description': name, 'location': location, 'size': [100, 80, 100], 'quantity': quantity,
            'variance_type': 'same', 'placement_type': 'single', 'paired_with': None,
            'objects_on_top': [{'object_name': 'book', 'quantity': 1, 'variance_type': 'same'}], **extras}


def scene():
    return {'query': 'office', 'wall_height': 3.,
            'rooms': [{'id': 'conference_room', 'roomType': 'meeting room',
                       'floorPolygon': [{'x': x, 'y': 0, 'z': z} for x, z in ((0,0),(4,0),(4,4),(0,4))],
                       'vertices': [[0., 0.], [4., 0.], [4., 4.], [0., 4.]]}],
            'doors': [], 'windows': [], 'open_walls': {'openWallBoxes': [], 'segments': []}}


class FrozenRetriever:
    def __init__(self, results=None):
        self.database = copy.deepcopy(DATABASE)
        self.results = results if results is not None else [('table', 40.), ('chair', 35.), ('board', 33.)]
        self.calls = []

    def retrieve(self, queries, threshold=28):
        self.calls.append((queries, threshold))
        return copy.deepcopy(self.results)

    compute_size_difference = retrieval.ObjectRetriever.compute_size_difference

    def _load_encoder(self):
        pass


class Replay:
    def __init__(self, replies):
        self.replies = copy.deepcopy(replies)
        self.requests = []

    def __call__(self, prompt):
        self.requests.append(prompt)
        assert self.replies, 'Unexpected extra LLM request'
        value = self.replies.pop(0)
        return value if isinstance(value, str) else json.dumps(value)


def test_selection_graph_matches_original_two_node_order(tmp_path):
    from legoscene.scene.objects.pipeline import build_selection_graph
    selector = selection.ObjectSelector(FrozenRetriever(), Replay([]))
    refiner = refinement.ObjectRefiner(DATABASE, Replay([]))
    graph = build_selection_graph(selector, refiner, 1, tmp_path)
    assert list(graph.nodes) == ['select_objects_1','refine_objects_1']
    assert ('select_objects_1','refine_objects_1') in graph.edges


def test_graph_runs_selection_for_all_rooms_before_refinement(tmp_path):
    from legoscene.pipeline.state import PipelineState, make_config
    from legoscene.scene.objects.pipeline import build_selection_graph
    calls=[]
    class Selector:
        def select_objects(self,data,requirements):
            for room in data['rooms']:calls.append(('select',room['id']))
            return {},{}
    class Refiner:
        def refine_objects(self,data,*args):
            for room in data['rooms']:calls.append(('refine',room['id']))
            return data
    data=scene();data['rooms'].append({**data['rooms'][0],'id':'second_room'})
    state=PipelineState(make_config('office'),scene=data)
    graph=build_selection_graph(Selector(),Refiner(),1,tmp_path)
    graph.compile().invoke({'pipeline':state})
    assert calls==[('select','conference_room'),('select','second_room'),('refine','conference_room'),('refine','second_room')]


def test_saved_structure_continues_objects_without_seating_gate(tmp_path,monkeypatch):
    from legoscene.scene.objects import pipeline
    from legoscene.pipeline.state import PipelineState,Resources,make_config
    from legoscene.assets.config import SceneConfig
    native=scene()
    native['walls']=[{'id':name,'segment':[[0.,0.],[0.,4.]]} for name in ('inside','outside')]
    native['doors']=[{'id':'entrance','assetId':None,'room0':'conference_room','room1':'exterior',
                     'wall0':'inside','wall1':'outside','connectionSegment':[[0.,0.],[0.,4.]],
                     'assetPosition':{},'holePolygon':[]}]
    native['windows']=[{'assetId':None,'roomId':'conference_room','holePolygon':[]}]
    folder=tmp_path/'floor_1';folder.mkdir()
    (folder/'structure.json').write_text(json.dumps(native))
    # Original selection gets no chair candidate and keeps a partial/empty room.
    replies=Replay([{'chair':need('chair',8)},{'chair':need('chair',8)},'bad fallback'])
    retriever=FrozenRetriever([])
    monkeypatch.setattr(pipeline,'ObjectRetriever',lambda catalog:retriever)
    state=PipelineState(make_config('office'),{'run_dir':str(tmp_path),'scenes':[{'floor_index':1}]},
        Resources(llm=SimpleNamespace(chat=lambda messages:replies(messages[0]['content'])),
                  assets=SimpleNamespace(),scene_config=SceneConfig()))
    pipeline.select_scene_objects(state)
    assert state.portable['objects_results']['1']['status']=='ok'
    assert state.portable['scenes'][0]['selected_objects']==[]
    result=json.loads((folder/'scene_selected.json').read_text())
    assert result['selected_objects']=={'conference_room':{'floor':[],'wall':[]}}
    assert result['object_selection_plan']=={'conference_room':{}}
    assert not list(tmp_path.rglob('required_function_recovery'))
    assert not list(tmp_path.rglob('object_selection_result.json'))
    upgraded=json.loads((folder/'structure.json').read_text())
    assert upgraded['doors'][0]['doorSegment']==[[0.,1.5],[0.,2.5]]
    assert {key:value for key,value in upgraded.items() if key!='doors'}=={
        key:value for key,value in native.items() if key!='doors'}
    assert (tmp_path/'temp/floor_1/objects/scene_05_select_objects.json').exists()
    assert (tmp_path/'temp/floor_1/objects/scene_05b_refine_objects.json').exists()


def test_combined_stage_persists_structure_before_original_selection(tmp_path,monkeypatch):
    from legoscene.scene import pipeline
    from legoscene.scene.objects import pipeline as objects
    from legoscene.pipeline.state import PipelineState,Resources,make_config
    from legoscene.assets.config import SceneConfig
    plan={'boundary':{'polygon':[[0,0],[4,0],[4,4],[0,4]]},
          'nodes':[{'id':'conference_room','type':'main','polygon':[[0,0],[4,0],[4,4],[0,4]]}],'edges':[]}
    root=tmp_path/'floor_1';root.mkdir()
    (root/'floorplan.json').write_text(json.dumps(plan))
    (tmp_path/'building_program.json').write_text(json.dumps({'floor_height_m':3.,'floors':[{'index':1}]}))
    replies=Replay(['','',{'chair':need('chair',8)},{'chair':need('chair',8)},'bad fallback'])
    monkeypatch.setattr(objects,'ObjectRetriever',lambda catalog:FrozenRetriever([]))
    state=PipelineState(make_config('conference room'),
        {'run_dir':str(tmp_path),'program_json':str(tmp_path/'building_program.json'),
         'requirement':'conference room','floorplan_jsons':{1:str(root/'floorplan.json')}},
        Resources(llm=SimpleNamespace(chat=lambda messages:replies(messages[0]['content'])),
                  assets=SimpleNamespace(),scene_config=SceneConfig()))
    pipeline.prepare_and_select_objects(state)
    assert not replies.replies
    assert state.portable['objects_results']['1']['status']=='ok'
    native=json.loads((root/'scene_selected.json').read_text())
    structure=json.loads((root/'structure.json').read_text())
    assert 'selected_objects' not in structure
    assert native['initial_selection_plan']['conference_room']['chair']['quantity']==8
    assert native['object_selection_plan']['conference_room']=={}
    assert len(native['rooms'])==len(structure['rooms'])==1
    assert state.portable['scenes'][0]['selected_objects']==[]


def saved_structure_run(tmp_path):
    from legoscene.pipeline.state import PipelineState,Resources,make_config
    from legoscene.assets.config import SceneConfig
    from legoscene.scene.pipeline import prepare_structures
    polygon=[[0,0],[4,0],[4,4],[0,4]]
    plan={'boundary':{'polygon':polygon},'nodes':[{'id':'conference_room','type':'main','polygon':polygon}],'edges':[]}
    folder=tmp_path/'floor_1';folder.mkdir()
    (folder/'floorplan.json').write_text(json.dumps(plan))
    (tmp_path/'building_program.json').write_text(json.dumps({'floor_height_m':3.,'floors':[{'index':1}]}))
    llm=Replay(['',''])
    state=PipelineState(make_config('original office'),
        {'run_dir':str(tmp_path),'requirement':'original office','program_json':str(tmp_path/'building_program.json'),
         'floorplan_jsons':{1:str(folder/'floorplan.json')}},
        Resources(llm=SimpleNamespace(chat=lambda messages:llm(messages[0]['content'])),scene_config=SceneConfig()))
    prepare_structures(state)
    config_file=tmp_path/'config.json';config_file.write_text('{}')
    state.config.scene_config_path=str(config_file)
    return state


def test_resume_objects_reuses_completed_structure_without_door_requests(tmp_path,monkeypatch):
    from legoscene.scene import pipeline
    from legoscene.scene.objects import pipeline as objects
    state=saved_structure_run(tmp_path)
    before=(tmp_path/'floor_1/structure.json').read_bytes()
    replies=Replay([{'chair':need('chair',8)},{'chair':need('chair',8)},'bad fallback'])
    monkeypatch.setattr(pipeline,'OpenAIWrapper',lambda path:SimpleNamespace(chat=lambda messages:replies(messages[0]['content'])))
    monkeypatch.setattr(pipeline,'load_asset_catalog',lambda path:SimpleNamespace())
    monkeypatch.setattr(objects,'ObjectRetriever',lambda catalog:FrozenRetriever([]))
    def forbidden(state):pytest.fail('Completed architecture must not be regenerated')
    monkeypatch.setattr(pipeline,'SCENE_STAGES', [('structure',forbidden),('objects',pipeline.select_scene_objects)])
    resumed=pipeline.resume_scene(state.config,tmp_path,until='objects')
    assert resumed.portable['objects_results']['1']['status']=='ok'
    assert not replies.replies and len(replies.requests)==3
    assert (tmp_path/'floor_1/structure.json').read_bytes()==before
    assert 'original office' in replies.requests[0]


def test_resume_layout_reuses_refined_native_asset_tuples(tmp_path,monkeypatch):
    from legoscene.scene import pipeline
    state=saved_structure_run(tmp_path)
    native=json.loads((tmp_path/'floor_1/structure.json').read_text())
    native.update(object_selection_plan={'conference_room':{}},
                  selected_objects={'conference_room':{'floor':[],'wall':[]}})
    (tmp_path/'floor_1/scene_selected.json').write_text(json.dumps(native))
    (tmp_path/'objects_summary.json').write_text(json.dumps({'1':{'status':'ok'}}))
    def forbidden(*args):pytest.fail('Completed selection must not rerun nodes')
    requests=[]
    def floor_llm(messages):
        requests.append(messages[0]['content'])
        return ''
    monkeypatch.setattr(pipeline,'OpenAIWrapper',lambda path:SimpleNamespace(chat=floor_llm))
    monkeypatch.setattr(pipeline,'load_asset_catalog',lambda path:SimpleNamespace(records={}))
    monkeypatch.setattr(pipeline,'SCENE_STAGES', [('structure',forbidden),('objects',forbidden),('layout',pipeline.layout_scene_objects)])
    resumed=pipeline.resume_scene(state.config,tmp_path,until='layout')
    assert resumed.portable['scenes'][0]['selected_objects']==[]
    assert resumed.portable['floor_results']['1']['status']=='ok'
    assert len(requests)==1 and 'assigning constraints' in requests[0]
    assert json.loads((tmp_path/'floor_1/scene_selected.json').read_text())==native


def test_catalog_adapter_ignores_unmeasured_unindexed_records():
    valid=SimpleNamespace(category='table',description='table',dimensions_m=(1.,2.,.8),
                          placement_metadata=SimpleNamespace(mount='FLOOR'))
    index=SimpleNamespace(arrays={'asset_ids':np.array(['table']),
        'image_features':np.array([[[2.,0.]]],dtype=np.float32),
        'text_features':np.array([[1.,0.]],dtype=np.float32)},threshold=28)
    catalog=SimpleNamespace(retriever=index,records={'table':valid,'unindexed_cold':SimpleNamespace(dimensions_m=None)})
    actual=retrieval.ObjectRetriever(catalog)
    assert actual.asset_ids==['table']
    assert actual.database['table']['assetMetadata']['boundingBox']=={'x':1.,'y':.8,'z':2.}
    assert torch.equal(actual.clip_features,torch.tensor([[[1.,0.]]]))


def test_usd_conversion_does_not_rewrite_native_selection_or_force_a_replacement():
    from legoscene.scene.objects.pipeline import apply_selection
    native={'object_selection_plan':{'conference_room':{'table':need()}},
            'selected_objects':{'conference_room':{'floor':[('table-0','missing')],'wall':[]}}}
    before=copy.deepcopy(native)
    class Catalog:
        def get(self,uid):raise KeyError(uid)
    local=apply_selection({'floor_index':1},native,Catalog())
    assert native==before
    assert local['selected_objects']==[]
    assert local['selection_conversion_omissions'][0]['asset_id']=='missing'

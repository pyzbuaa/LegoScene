"""Execute original MANSION selection/refinement against identical fixtures."""

import ast
import copy
import importlib
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from legoscene.scene.objects import selection, refinement, retrieval, preflight, prompts

REFERENCE = Path(os.getenv('MANSION_REFERENCE_ROOT', str(Path(__file__).resolve().parents[2] / 'MANSION')))


def reference_class(file, module, name):
    path = REFERENCE / 'generation' / file
    if not path.is_file():
        pytest.skip('MANSION reference checkout is unavailable')
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    scope = dict(vars(module))
    code = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(path), 'exec'), scope)
    return scope[name]


@pytest.mark.parametrize('file,module,name', [
    ('object_selector.py', selection, 'ObjectSelector'),
    ('object_refiner.py', refinement, 'ObjectRefiner'),
])
def test_algorithms_are_verbatim_except_resource_constructor(file, module, name):
    actual = next(n for n in ast.parse(Path(module.__file__).read_text()).body if isinstance(n, ast.ClassDef) and n.name == name)
    path = REFERENCE / 'generation' / file
    if not path.exists():
        pytest.skip('MANSION reference checkout is unavailable')
    expected = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == name)
    left = {n.name: n for n in actual.body if isinstance(n, ast.FunctionDef)}
    right = {n.name: n for n in expected.body if isinstance(n, ast.FunctionDef)}
    assert left.keys() == right.keys()
    for method in left:
        if method == '__init__' and name == 'ObjectSelector':
            continue
        assert ast.dump(left[method]) == ast.dump(right[method]), method


def test_prompts_are_verbatim():
    path = REFERENCE / 'generation/prompts.py'
    if not path.exists():
        pytest.skip('MANSION reference checkout is unavailable')
    original = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in vars(prompts)}
    for key, value in original.items():
        assert getattr(prompts, key) == value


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


def selector_pair(replies, results=None):
    actual_retriever, original_retriever = FrozenRetriever(results), FrozenRetriever(results)
    actual_llm, original_llm = Replay(replies), Replay(replies)
    actual = selection.ObjectSelector(actual_retriever, actual_llm)
    cls = reference_class('object_selector.py', selection, 'ObjectSelector')
    original = cls.__new__(cls)
    original.__dict__ = copy.copy(actual.__dict__)
    original.object_retriever = original_retriever
    original.database = original_retriever.database
    original.llm = original_llm
    return actual, original


@pytest.mark.parametrize('plan,results', [
    ({'table': need()}, None),
    ({'table': need(quantity=8)}, None),
    ({'chair': need('chair', 2, placement_type='paired', paired_with='table'), 'table': need()}, None),
    ({'board': need('board', 2, 'wall')}, None),
    ({'table': need(variance_type='varied', quantity=4)}, None),
    ({'table': need()}, []),
    ({'table': need(size=[10000, 10000, 10000])}, None),
    ({'table': need()}, [('board', 50.)]),
])
def test_selection_and_capacity_replanning_execute_reference(tmp_path, plan, results):
    actual, original = selector_pair([plan, plan], results)
    left_scene, right_scene = scene(), scene()
    left_scene['debug_artifacts_dir'] = right_scene['debug_artifacts_dir'] = str(tmp_path)
    random.seed(73); torch.manual_seed(73)
    left = actual.select_objects(left_scene)
    random.seed(73); torch.manual_seed(73)
    right = original.select_objects(right_scene)
    assert left == right
    assert left_scene == right_scene
    assert actual.llm.requests == original.llm.requests
    assert actual.object_retriever.calls == original.object_retriever.calls
    if plan == {'table': need()} and results is None:
        assert len(actual.llm.requests) == 2
        assert left[0]['conference_room']['table']['objects_on_top']


def test_plan_parse_failure_skips_room_without_json_repair_loop():
    actual, original = selector_pair(['bad JSON'])
    assert actual.select_objects(scene()) == original.select_objects(scene())
    assert len(actual.llm.requests) == 1


@pytest.mark.parametrize('reply,results', [
    ({'table': {'chosen_option_index': 0}}, None),
    ('bad JSON', None),
    ({'unknown': {'chosen_option_index': 0}}, []),
    ({'table': {'chosen_option_index': 999}}, []),
    ({}, None),
])
def test_refinement_and_failure_fallback_execute_reference(tmp_path, reply, results):
    # A score below 30 exercises the original threshold-20 backup retrieval.
    initial = {'conference_room': {'floor': [('table-0', 'table', 25. if results is None else 40.)], 'wall': []}}
    plan = {'conference_room': {'table': need()}}
    left_llm, right_llm = Replay([reply, 'bad fallback']), Replay([reply, 'bad fallback'])
    left_ret, right_ret = FrozenRetriever(results), FrozenRetriever(results)
    left = refinement.ObjectRefiner(left_ret.database, left_llm, left_ret)
    cls = reference_class('object_refiner.py', refinement, 'ObjectRefiner')
    right = cls(right_ret.database, right_llm, right_ret)
    data = scene(); data['debug_artifacts_dir'] = str(tmp_path)
    actual = left.refine_objects(copy.deepcopy(data), copy.deepcopy(plan), copy.deepcopy(initial))
    expected = right.refine_objects(copy.deepcopy(data), copy.deepcopy(plan), copy.deepcopy(initial))
    assert actual == expected
    assert left_llm.requests == right_llm.requests
    assert left_ret.calls == right_ret.calls
    if reply == 'bad JSON':
        assert actual['selected_objects'] == initial
        assert len(left_llm.requests) == 1


@pytest.mark.parametrize('solution', [
    {'solution_type': 'alternative_search_terms', 'alternative_search_terms': ['oak desk']},
    {'solution_type': 'replacement_item', 'replacement_item': {'object_name': 'desk', 'description': 'desk', 'size': [100, 80, 100]}},
])
def test_high_rejection_recovery_executes_reference(tmp_path, solution):
    replies = [{'discarded': {}}, {'table': solution}, {'table': {'chosen_option_index': 0}}]
    left_ret, right_ret = FrozenRetriever(), FrozenRetriever()
    left_llm, right_llm = Replay(replies), Replay(replies)
    left = refinement.ObjectRefiner(left_ret.database, left_llm, left_ret)
    cls = reference_class('object_refiner.py', refinement, 'ObjectRefiner')
    right = cls(right_ret.database, right_llm, right_ret)
    data = scene(); data['debug_artifacts_dir'] = str(tmp_path)
    plan = {'conference_room': {'table': need()}}
    initial = {'conference_room': {'floor': [('table-0', 'table', 40.)], 'wall': []}}
    actual = left.refine_objects(copy.deepcopy(data), copy.deepcopy(plan), copy.deepcopy(initial))
    expected = right.refine_objects(copy.deepcopy(data), copy.deepcopy(plan), copy.deepcopy(initial))
    assert actual == expected
    assert left_llm.requests == right_llm.requests and len(left_llm.requests) == 3
    assert left_ret.calls == right_ret.calls
    assert actual['selected_objects']['conference_room']['floor']


def test_retrieval_and_size_ranking_execute_reference():
    cls = reference_class('objaverse_retriever.py', retrieval, 'ObjathorRetriever')
    original = cls.__new__(cls)
    actual = retrieval.ObjectRetriever.__new__(retrieval.ObjectRetriever)
    for item in (original, actual):
        item.asset_ids = ['table', 'chair', 'board']
        item.database = copy.deepcopy(DATABASE)
        item.clip_features = torch.nn.functional.normalize(torch.tensor([[[1.,0.],[0.,1.]], [[.7,.7],[.2,.8]], [[-1.,0.],[0.,1.]]]),dim=-1)
        item.sbert_features = torch.tensor([[1.,0.],[.7,.3],[0.,1.]])
        item.clip_model = SimpleNamespace(encode_text=lambda tokens: tokens)
        item.clip_tokenizer = lambda queries: torch.tensor([[1.,0.] for q in queries])
        item.sbert_model = SimpleNamespace(encode=lambda queries, **kwargs: torch.tensor([[1.,0.] for q in queries]))
        item.use_text = True
        item._ready = True
    for threshold in (20,31,70,100):
        left = actual.retrieve(['desk','chair'], threshold)
        right = original.retrieve(['desk','chair'], threshold)
        assert left == right
        if left:
            assert actual.compute_size_difference([70,80,100],left) == original.compute_size_difference([70,80,100],right)


def test_selection_graph_matches_original_two_node_order(tmp_path):
    from legoscene.scene.objects.pipeline import build_selection_graph
    selector = selection.ObjectSelector(FrozenRetriever(), Replay([]))
    refiner = refinement.ObjectRefiner(DATABASE, Replay([]))
    graph = build_selection_graph(selector, refiner, 1, tmp_path)
    assert list(graph.nodes) == ['select_objects_1','refine_objects_1']
    assert ('select_objects_1','refine_objects_1') in graph.edges


@pytest.mark.parametrize('quantity,paired', [(41,False),(60,True),(0,False),(-1,False)])
def test_refiner_quantity_semantics_execute_reference(tmp_path, quantity, paired):
    plan = {'conference_room': {'table': need(quantity=quantity)}}
    if paired:
        plan['conference_room']['table'].update(placement_type='paired',paired_with='chair')
        plan['conference_room']['chair'] = need('chair',3)
    reply = {key:{'chosen_option_index':0} for key in plan['conference_room']}
    initial = {'conference_room': {'floor': [(f'{key}-0','table',40.) for key in reply], 'wall': []}}
    left_ret, right_ret = FrozenRetriever(), FrozenRetriever()
    left = refinement.ObjectRefiner(DATABASE, Replay([reply,'bad fallback']), left_ret)
    cls = reference_class('object_refiner.py',refinement,'ObjectRefiner')
    right = cls(DATABASE,Replay([reply,'bad fallback']),right_ret)
    data=scene(); data['debug_artifacts_dir']=str(tmp_path)
    assert left.refine_objects(copy.deepcopy(data),copy.deepcopy(plan),copy.deepcopy(initial)) == right.refine_objects(
        copy.deepcopy(data),copy.deepcopy(plan),copy.deepcopy(initial))


def test_empty_low_score_backup_preserves_reference_failure():
    actual=retrieval.ObjectRetriever.__new__(retrieval.ObjectRetriever)
    actual.database=DATABASE
    cls=reference_class('objaverse_retriever.py',retrieval,'ObjathorRetriever')
    original=cls.__new__(cls); original.database=DATABASE
    for item in (actual,original):
        with pytest.raises(RuntimeError):
            item.compute_size_difference([100,80,100],[])


@pytest.mark.parametrize('change', ['defaults','children','unrestricted','missing'])
def test_plan_normalization_matches_reference(change):
    plan={'table':need()}
    if change=='defaults':
        plan['table'].update(location='unknown',quantity='two',variance_type=None)
        del plan['table']['objects_on_top']
    elif change=='children':
        plan['table']['objects_on_top']=[None,{'quantity':2},{'object_name':'book','quantity':'two','variance_type':'random'}]
    elif change=='unrestricted':
        plan['table'].update(quantity=41,placement_type='paired',paired_with='missing',size=[0,-1,2])
    else:
        del plan['table']['description']
    cls=reference_class('object_selector.py',selection,'ObjectSelector')
    actual,expected=copy.deepcopy(plan),copy.deepcopy(plan)
    assert selection.ObjectSelector.check_dict(None,actual) == cls.check_dict(None,expected)
    assert actual==expected


@pytest.mark.parametrize('vertices,size', [
    ([(0,0),(400,0),(400,400),(0,400)],(110,110)),
    ([(0,0),(400,0),(400,100),(100,100),(100,400),(0,400)],(60,110)),
    ([(0,0),(400,0),(400,400),(0,400)],(800,800)),
])
def test_fit_preflight_matches_original_grid_collision_and_edge(vertices,size):
    from shapely.geometry import Polygon
    # Stand in for the reference's optional R-tree package only. All reference
    # geometric predicates and source method bodies still execute unchanged.
    class LinearIndex:
        def __init__(self): self.rows=[]
        def insert(self,i,bounds): self.rows.append((i,bounds))
        def intersection(self,bounds):
            return [i for i,b in self.rows if not (b[2]<bounds[0] or bounds[2]<b[0] or b[3]<bounds[1] or bounds[3]<b[1])]
    path=REFERENCE/'generation/floor_objects.py'
    if not path.exists():pytest.skip('MANSION reference checkout is unavailable')
    tree=ast.parse(path.read_text())
    original=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DFS_Solver_Floor')
    names={'create_grids','remove_points','get_all_solutions','filter_collision','place_edge'}
    original.bases=[]
    original.body=[n for n in original.body if isinstance(n,ast.FunctionDef) and n.name in names]
    scope=dict(vars(importlib.import_module('legoscene.scene.placement.floor_objects')))
    scope['index']=SimpleNamespace(Index=LinearIndex)
    exec(compile(ast.Module(body=[original],type_ignores=[]),str(path),'exec'),scope)
    ref=scope['DFS_Solver_Floor']();ref.grid_size=20;ref.constraint_bouns=.2
    actual=preflight.DFS_Solver_Floor(20)
    poly=Polygon(vertices)
    obstacles={'door':((20,150),0,[(0,100),(40,100),(40,200),(0,200)],1)}
    random.seed(53);left=actual.create_grids(poly)
    random.seed(53);right=ref.create_grids(poly)
    assert left==right
    left=actual.remove_points(left,obstacles);right=ref.remove_points(right,obstacles)
    assert left==right
    left=actual.get_all_solutions(poly,left,size);right=ref.get_all_solutions(poly,right,size)
    assert left==right
    left=actual.filter_collision(obstacles,left);right=ref.filter_collision(obstacles,right)
    assert left==right
    assert actual.place_edge(poly,left,size)==ref.place_edge(poly,right,size)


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


def test_combined_floor_graph_matches_reference_through_refinement(tmp_path):
    from langgraph.graph import StateGraph
    from legoscene.pipeline.state import GraphState
    from legoscene.scene.architecture.pipeline import build_structure_graph
    from legoscene.scene.objects.pipeline import build_selection_graph
    path=REFERENCE/'scripts/run_portable_full_pipeline.py'
    if not path.exists():pytest.skip('MANSION reference checkout is unavailable')
    fn=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_build_placement_graph')
    scope={'StateGraph':StateGraph,'GraphState':GraphState,'PipelineConfig':object,'Dict':dict,'Any':object,
           '_wrap_node':lambda name:lambda state:state,
           '_wrap_prepare_floor_from_existing':lambda *args:lambda state:state,
           '_wrap_finalize_existing_floor':lambda *args:lambda state:state}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),scope)
    original=scope['_build_placement_graph'](object(),1,{})
    suffix=build_selection_graph(None,None,1,tmp_path)
    actual=build_structure_graph(1,{},tmp_path,suffix)
    assert list(actual.nodes)==list(original.nodes)[:12]
    expected={edge for edge in original.edges if edge[0] in {*actual.nodes,'__start__'} and edge[1] in actual.nodes}
    assert actual.edges-{('refine_objects_1','__end__')}==expected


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

import copy
from types import SimpleNamespace

import pytest

from legoscene.assets.objaverse import ObjaverseThorCatalog
from legoscene.scene.objects.metadata import catalog_database, exclude_toilets, is_toilet


@pytest.mark.parametrize("label", ["toilet", "TOILET-suite", "toilet_suite-0", "toiletsuite",
                                  "toilet bowl", "urinal", "commode", "WC"])
def test_toilet_names_are_excluded(label):
    assert is_toilet(label)


@pytest.mark.parametrize("label", ["sink", "bathroom_sink", "vanity_counter", "mirror",
                                  "toiletries cabinet", "storage_cabinet", "trash_bin"])
def test_other_restroom_fixtures_are_kept(label):
    assert not is_toilet(label)


@pytest.mark.parametrize("source", ["objaverse", "measured"])
def test_layout_and_retrieval_database_excludes_toilets(source):
    annotations = {"toilet-suite": {"category": "fixture"},
                   "opaque-id": {"category": "toilet"},
                   "sink": {"category": "sink"}}
    if source == "objaverse":
        catalog = ObjaverseThorCatalog.__new__(ObjaverseThorCatalog)
        catalog.annotations = annotations
    else:
        catalog = SimpleNamespace(records={
            uid: SimpleNamespace(category=item["category"], description="fixture", dimensions_m=(1., 1., 1.),
                                 placement_metadata=SimpleNamespace(mount="FLOOR"))
            for uid, item in annotations.items()
        })
    assert set(catalog_database(catalog)) == {"sink"}
    if source == "objaverse":
        assert set(catalog.annotations) == set(annotations)


def selection_scene():
    return {
        "object_selection_plan": {"restroom": {
            "toilet_suite": {"placement_type": "matrix"},
            "fixture": {},
            "sink": {"objects_on_top": [{"object_name": "soap dispenser"},
                                        {"object_name": "toilet brush"}]},
            "trash_bin": {"placement_type": "paired", "paired_with": "toilet_suite"},
        }},
        "selected_objects": {"restroom": {
            "floor": [("toilet_suite-0", "toilet-suite", 40), ("fixture-0", "opaque-id", 30),
                      ("sink-0", "sink", 35), ("trash_bin-0", "bin", 35)],
            "wall": [],
        }},
    }


def test_cached_selection_removes_toilet_assets_plans_and_children():
    scene = exclude_toilets(selection_scene(), {"opaque-id": {"category": "toilet"}})
    plan = scene["object_selection_plan"]["restroom"]
    assert set(plan) == {"sink", "trash_bin"}
    assert plan["sink"]["objects_on_top"] == [{"object_name": "soap dispenser"}]
    assert plan["trash_bin"] == {"placement_type": "single", "paired_with": None}
    assert [item[0] for item in scene["selected_objects"]["restroom"]["floor"]] == ["sink-0", "trash_bin-0"]


@pytest.mark.parametrize("source", ["annotations", "records"])
def test_selection_adapter_skips_toilets_before_asset_conversion(source):
    pytest.importorskip("torch")
    from legoscene.scene.objects.pipeline import apply_selection

    native = selection_scene()
    before = copy.deepcopy(native)
    calls = []
    record = SimpleNamespace(dimensions_m=(1., .5, .8),
                             placement_metadata=SimpleNamespace(functional_front_axis="+Y"))

    def prepare_asset(uid):
        calls.append(uid)
        assert uid not in {"toilet-suite", "opaque-id"}
        return record

    metadata = {"opaque-id": {"category": "toilet"}} if source == "annotations" else {
        "opaque-id": SimpleNamespace(category="toilet")}
    catalog = SimpleNamespace(prepare_asset=prepare_asset, **{source: metadata})
    result = apply_selection({"floor_index": 1}, native, catalog)
    assert calls == ["sink", "bin"]
    assert [item["object_name"] for item in result["selected_objects"]] == ["sink-0", "trash_bin-0"]
    assert set(result["object_selection_plan"]["restroom"]) == {"sink", "trash_bin"}
    assert result["selection_conversion_omissions"] == []
    assert native == before


def test_selection_and_refinement_both_exclude_toilets(tmp_path):
    pytest.importorskip("torch")
    from legoscene.pipeline.state import PipelineState, make_config
    from legoscene.scene.objects.pipeline import build_selection_graph

    class Selector:
        database = {"opaque-id": {"category": "toilet"}}

        def select_objects(self, scene, requirements):
            native = selection_scene()
            return native["object_selection_plan"], native["selected_objects"]

    class Refiner:
        database = Selector.database

        def refine_objects(self, scene, *args):
            assert set(scene["object_selection_plan"]["restroom"]) == {"sink", "trash_bin"}
            # A fallback response must not reintroduce a toilet under another name.
            scene["object_selection_plan"]["restroom"]["fixture"] = {}
            scene["selected_objects"]["restroom"]["floor"].append(("fixture-0", "opaque-id", 40))
            return scene

    state = PipelineState(make_config("office"), scene={"doors": [], "windows": []})
    graph = build_selection_graph(Selector(), Refiner(), 1, tmp_path)
    result = graph.compile().invoke({"pipeline": state})["pipeline"].scene
    assert set(result["object_selection_plan"]["restroom"]) == {"sink", "trash_bin"}
    assert [item[1] for item in result["selected_objects"]["restroom"]["floor"]] == ["sink", "bin"]


def test_selection_and_fallback_prompts_exclude_toilets():
    from legoscene.scene.objects import prompts

    assert "Do not select toilets" in prompts.object_selection_prompt_new_1
    assert '"toilet_suite":' not in prompts.object_selection_prompt_new_1
    assert "Do not suggest toilets" in prompts.object_refine_fallback_prompt
    assert '"toilet":' not in prompts.object_refine_fallback_prompt

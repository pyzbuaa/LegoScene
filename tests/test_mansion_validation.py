def test_stair_access_is_one_shared_landing_end_across_floors():
    from legoscene.scene.vertical import align_core_access
    scenes = []
    for floor in (1, 2):
        scenes.append({"rooms": [{"id": "stair", "type": "stair", "vertices": [[0, 0], [5, 0], [5, 3], [0, 3]]}],
                       "core_access": {"stair": {"allowed_wall_ids": ["left", "right"]}},
                       "walls": [{"id": "left", "segment": [[0, 0], [0, 3]], "length_m": 3, "rooms": ["hub", "stair"]},
                                 {"id": "right", "segment": [[5, 0], [5, 3]], "length_m": 3, "rooms": ["office", "stair"]}],
                       "required_connections": [["hub", "stair"], ["office", "stair"]]})
    align_core_access(scenes)
    for scene in scenes:
        assert len(scene["core_access"]["stair"]["allowed_wall_ids"]) == 1
        assert len(scene["required_connections"]) == 1
    assert scenes[0]["core_access"]["stair"]["landing_coordinate"] == scenes[1]["core_access"]["stair"]["landing_coordinate"]

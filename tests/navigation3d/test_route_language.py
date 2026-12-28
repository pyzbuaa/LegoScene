import math
import unittest

from legoscene.navigation.spatial.route_language import recorded_instructions


def episode(task="flat", profile="journey"):
    return dict(episode_id="test", task=task, collection_profile=profile,
                start_floor=2 if task == "downstairs" else 1,
                goal_floor=2 if task == "upstairs" else 1,
                route={"waypoints": [[0, 0, 0], [99, 0, 0]]}, navigation_source={})


def recording(*xyz, yaw=0.):
    quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    rows = [dict(root_state=[*point, *quat], action_kind="forward") for point in xyz]
    rows[-1]["action_kind"] = "stop"
    return rows


class TestRouteLanguage(unittest.TestCase):
    def test_actual_route_not_nominal_or_sway(self):
        rows = recording((0, 0, .3), (.2, .02, .31), (.2, -.01, .32), (2, 0, .3))
        result = recorded_instructions(episode(profile="action"), rows, "zh")
        self.assertEqual(result["instruction"], "向前走约2.0米")
        self.assertNotIn("转", result["detailed"]["zh"])
        self.assertIn("2.0 m", result["short"]["en"])

    def test_actual_turns_and_semantic_goal(self):
        item = episode()
        item["navigation_source"]["instruction"] = {"zh": "走到沙发旁。", "en": "Go to the sofa."}
        rows = recording((0, 0, 0), (2, 0, 0), (2, 3, 0), (4, 3, 0))
        result = recorded_instructions(item, rows, "en")
        self.assertEqual(result["instruction"], result["detailed"]["en"])
        self.assertIn("sofa", result["instruction"])
        zh = result["detailed"]["zh"]
        self.assertIn("向左转约90度，向前走约3.0米，向右转约90度", zh)
        self.assertIn("沙发", zh)
        self.assertNotIn("99", zh)

    def test_stair_landings_and_reverse(self):
        points = [(0, 0, 0), (4, 0, 1), (4, 2, 1), (0, 2, 2), (-1, 2, 2)]
        up = recorded_instructions(episode("upstairs"), recording(*points), "zh")
        self.assertEqual(up["short"]["zh"], "上楼")
        self.assertEqual(up["instruction"].count("向上走"), 2)
        self.assertIn("到达2层，向前走约1.0米", up["instruction"])
        down = recorded_instructions(episode("downstairs"), recording(*points[::-1]), "zh")
        self.assertEqual(down["instruction"].count("向下走"), 2)
        self.assertIn("到达1层", down["instruction"])
        with self.assertRaises(ValueError):
            recorded_instructions(episode("upstairs"), recording(*points[::-1]), "zh")

    def test_merge_adjacent_stair_descriptions_but_preserve_the_landing(self):
        rows = recording((0,0,0), (2,0,.25), (4,0,1.), (4,1,1.), (0,1,2.))
        labels = recorded_instructions(episode("upstairs"), rows, "zh")
        self.assertEqual(labels["detailed"]["zh"].count("沿楼梯向上走"), 2)
        self.assertEqual(labels["detailed"]["en"].count("Go up the stairs"), 2)
        self.assertIn("向前走约1.0米", labels["instruction"])
        self.assertIn("向上走约4.2米", labels["instruction"])

    def test_table_identity_and_posture(self):
        item = episode("under_table", "action")
        rows = recording((0, 0, .3), (1, 0, .28), (2, 0, .18), (3, 0, .21), (4, 0, .32))
        for row, phase in zip(rows, ("approach", "lowering", "low", "rising", "exit")):
            row["posture_phase"] = phase
        for category, label in [("CoffeeTable_2", "茶几"), ("o13_coffee_table_0", "茶几"),
                                ("side_table_0_coffee_table_1", "桌子")]:
            item["route"]["overhead_passage"] = {"prim_path": "/World/Objects/" + category}
            result = recorded_instructions(item, rows, "zh")
            self.assertEqual(result["instruction"], f"从{label}下面穿过去")
            self.assertIn("压低身体", result["detailed"]["zh"])
            self.assertNotIn("楼梯", result["detailed"]["zh"])

    def test_preserve_input_and_reject_failed_run(self):
        item = episode()
        item["navigation_source"]["provided_instruction"] = "往前走两米。"
        rows = recording((0, 0, 0), (2, 0, 0))
        result = recorded_instructions(item, rows, "zh")
        self.assertEqual(result["instruction"], "往前走两米。")
        self.assertEqual(result["instruction"], result["provided_instruction"])
        rows[-1]["action_kind"] = "failed"
        with self.assertRaises(ValueError):
            recorded_instructions(item, rows, "zh")

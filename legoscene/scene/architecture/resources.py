"""Asset-free boundary for the migrated MANSION structure nodes."""
import json
from pathlib import Path
from .doors import DoorGenerator
from .windows import WindowGenerator
from .walls import WallGenerator

class Architecture:
    def __init__(self, llm):
        self.floor_generator = self
        self.wall_generator = WallGenerator()
        self.door_generator = DoorGenerator(llm)
        self.window_generator = WindowGenerator(llm)
        self.additional_requirements_door = "N/A"
        self.additional_requirements_window = "N/A"

    def select_materials(self, designs, topk=5):
        return {}

    def get_empty_scene(self):
        return json.loads(Path(__file__).with_name("empty_house.json").read_text())

    def empty_house(self, scene):
        scene["rooms"] = []
        scene["walls"] = []
        scene["doors"] = []
        scene["windows"] = []
        scene["objects"] = []
        scene["proceduralParameters"]["lights"] = []
        return scene


    def _resolve_room_name(self, scene, name):
        if not name:
            return name

        def _normalize(value):
            return str(value).strip().lower() if value else None

        target = _normalize(name)
        if target is None:
            return name

        for room in scene.get("rooms", []):
            candidates = [
                room.get("id"),
                room.get("roomType"),
                room.get("stage2_id"),
                room.get("portable_source_id"),
            ]
            for candidate in candidates:
                if candidate and _normalize(candidate) == target:
                    return room.get("id") or candidate
        return name


    def _merge_open_pairs(self, scene, additional_pairs=None):
        normalized_existing = []
        for pair in scene.get("open_room_pairs") or []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                normalized_existing.append(
                    (
                        self._resolve_room_name(scene, pair[0]),
                        self._resolve_room_name(scene, pair[1]),
                    )
                )

        normalized_additional = []
        for pair in additional_pairs or []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                normalized_additional.append(
                    (
                        self._resolve_room_name(scene, pair[0]),
                        self._resolve_room_name(scene, pair[1]),
                    )
                )

        merged_pairs = {
            tuple(sorted(pair))
            for pair in normalized_existing + normalized_additional
            if pair[0] and pair[1] and pair[0] != pair[1]
        }
        sorted_pairs = sorted(merged_pairs)
        scene["open_room_pairs"] = [list(pair) for pair in sorted_pairs]
        return sorted_pairs


    def _existing_open_pairs(self, scene):
        normalized = []
        for pair in scene.get("open_room_pairs") or []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                normalized.append(
                    (
                        self._resolve_room_name(scene, pair[0]),
                        self._resolve_room_name(scene, pair[1]),
                    )
                )
        merged_pairs = {
            tuple(sorted(pair))
            for pair in normalized
            if pair[0] and pair[1] and pair[0] != pair[1]
        }
        sorted_pairs = sorted(merged_pairs)
        scene["open_room_pairs"] = [list(pair) for pair in sorted_pairs]
        return sorted_pairs


    def generate_doors(self, scene, additional_requirements_door="N/A", used_assets=[]):
        self.door_generator.used_assets = used_assets

        # generate doors
        (
            raw_doorway_plan,
            doors,
            room_pairs,
            open_room_pairs,
        ) = self.door_generator.generate_doors(scene, additional_requirements_door)
        scene["raw_doorway_plan"] = raw_doorway_plan
        scene["doors"] = doors
        scene["room_pairs"] = room_pairs

        lock_open = bool(scene.get("portable_lock_open_walls"))
        if lock_open:
            merged_pairs = self._existing_open_pairs(scene)
        else:
            merged_pairs = self._merge_open_pairs(scene, open_room_pairs)

        # update walls
        if not lock_open:
            updated_walls, open_walls = self.wall_generator.update_walls(
                scene["walls"], merged_pairs
            )
            scene["walls"] = updated_walls
            scene["open_walls"] = open_walls
        else:
            scene.setdefault("open_walls", {"segments": [], "openWallBoxes": []})
        return scene


    def generate_windows(
        self,
        scene,
        additional_requirements_window="I want to install windows to only one wall of each room",
        used_assets=[],
    ):
        self.window_generator.used_assets = used_assets
        raw_window_plan, walls, windows = self.window_generator.generate_windows(
            scene, additional_requirements_window
        )
        scene["raw_window_plan"] = raw_window_plan
        scene["windows"] = windows
        scene["walls"] = walls
        lock_open = bool(scene.get("portable_lock_open_walls"))
        if lock_open:
            merged_pairs = self._existing_open_pairs(scene)
        else:
            merged_pairs = self._merge_open_pairs(scene)
        if merged_pairs and not lock_open:
            updated_walls, open_walls = self.wall_generator.update_walls(
                scene["walls"], merged_pairs
            )
            scene["walls"] = updated_walls
            scene["open_walls"] = open_walls
        else:
            scene.setdefault("open_walls", {"segments": [], "openWallBoxes": []})
        return scene

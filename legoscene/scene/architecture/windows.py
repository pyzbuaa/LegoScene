"""MANSION window planning; asset selection and asset-size holes are deferred."""
from ...progress import debug_print as print
import ast
import copy
import os
import re
from typing import Dict
from . import prompts
from .doors import Fore

class WindowGenerator:
    def __init__(self, llm):
        self.json_template = {
            "assetId": None, "id": None, "room0": None, "room1": None,
            "wall0": None, "wall1": None, "holePolygon": [],
            "assetPosition": {}, "roomId": None,
        }
        self.llm = llm
        self.window_template = prompts.window_prompt

    @staticmethod
    def _room_key(room: dict) -> str:
        for key in ("stage2_id", "id", "roomType"):
            val = room.get(key)
            if val:
                return str(val).strip()
        return "room"


    def generate_windows(self, scene, additional_requirements_window):
        room_map = {self._room_key(room): room for room in scene["rooms"]}
        name_lookup: Dict[str, str] = {}
        for room in scene["rooms"]:
            key = self._room_key(room)
            if room.get("id"):
                name_lookup[room["id"]] = key
            name_lookup[key] = key
        organized_walls, available_wall_str = self.get_wall_for_windows(scene, name_lookup)
        room_list_str = "\n".join(f"- {key}: type={room.get('roomType')} name={room.get('id')}" for key, room in room_map.items())
        window_prompt = self.window_template.format(
            input=scene["query"],
            walls=available_wall_str,
            wall_height=int(scene["wall_height"] * 100),
            additional_requirements=additional_requirements_window,
        )
        window_prompt += "\nRoom keys (use exact tokens when specifying 'room'; use 'exterior' for outside):\n"
        window_prompt += room_list_str + "\n"
        window_prompt += "\n".join(f"- {key}" for key in room_map.keys())

        if "raw_window_plan" not in scene:
            raw_window_plan = self.llm(window_prompt)
        else:
            raw_window_plan = scene["raw_window_plan"]

        print(f"\nUser: {window_prompt}\n")
        print(
            f"{Fore.GREEN}AI: Here is the window plan:\n{raw_window_plan}{Fore.RESET}"
        )

        walls = scene["walls"]
        windows = []
        rows = [row for row in raw_window_plan.split("\n") if "|" in row]
        room_with_windows = []
        for row in rows:
            # parse window plan
            parsed_plan = self.parse_raw_plan(row)
            if parsed_plan is None:
                continue

            # get room id
            room_id = parsed_plan["room_id"]

            # only one wall with windows per room
            if room_id not in room_with_windows:
                room_with_windows.append(room_id)
            else:
                print(f"Warning: room {room_id} already has windows")
                continue

            # get wall id
            try:
                wall_id = organized_walls[room_id][parsed_plan["wall_direction"]][
                    "wall_id"
                ]
            except:
                print("Warning: no available wall for {}".format(row))
                continue

            # No local window database: retain type/size/count/sill and the
            # chosen wall, leaving asset-specific geometry empty.
            current_window = copy.deepcopy(self.json_template)
            current_window.update(
                id=f"window|{wall_id}", room0=room_id, room1=room_id,
                roomId=room_id, wall0=wall_id, wall1=wall_id + "|exterior",
                **{key: parsed_plan[key] for key in (
                    "window_type", "window_size", "quantity", "window_height")},
            )
            windows.append(current_window)

        return raw_window_plan, walls, windows


    def parse_raw_plan(self, plan):
        try:
            pattern = re.compile(r"^(\d+[\.\)]\s*|- )")
            plan = pattern.sub("", plan)
            if plan[-1] == ".":
                plan = plan[:-1]  # remove the last period
            (
                room_id,
                wall_direction,
                window_type,
                window_size,
                quantity,
                window_height,
            ) = plan.split("|")
            return {
                "room_id": room_id.strip(),
                "wall_direction": wall_direction.strip().lower(),
                "window_type": window_type.strip().lower(),
                "window_size": ast.literal_eval(window_size.strip()),
                "quantity": int(quantity.strip()),
                "window_height": float(window_height.strip()),
            }
        except:
            print("Error: could not parse window plan: {}".format(plan))
            return None


    def get_wall_for_windows(self, scene, name_lookup: Dict[str, str]):
        # configurable minimum exterior wall width (meters) for windows
        try:
            min_width = float(os.environ.get("HD_MIN_WINDOW_WALL_WIDTH", "1.0"))
        except Exception:
            min_width = 1.0
        debug = False
        try:
            debug = bool(int(os.environ.get("HD_DEBUG_WINDOWS", "0")))
        except Exception:
            debug = False

        walls_with_door = []
        for door in scene["doors"]:
            walls_with_door.append(door["wall0"])
            walls_with_door.append(door["wall1"])

        available_walls = []
        excluded_narrow = 0
        excluded_door_reserved = 0
        excluded_interior = 0

        for wall in scene["walls"]:
            wid = wall.get("id")
            if "connect_exterior" not in wall:
                excluded_interior += 1
                if debug:
                    print(f"[window-generator:debug] skip {wid}: not exterior candidate")
                continue
            if wid in walls_with_door:
                excluded_door_reserved += 1
                if debug:
                    print(f"[window-generator:debug] skip {wid}: reserved by door")
                continue
            if float(wall.get("width", 0.0)) < min_width:
                excluded_narrow += 1
                if debug:
                    print(f"[window-generator:debug] skip {wid}: width {wall.get('width')} < {min_width}")
                continue
            available_walls.append(wall)

        organized_walls = {}
        for wall in available_walls:
            room_id = name_lookup.get(wall["roomId"], wall["roomId"])
            wall_direction = wall["direction"]

            wall_width = wall["width"]
            if room_id not in organized_walls:
                organized_walls[room_id] = {}

            if wall_direction not in organized_walls[room_id]:
                organized_walls[room_id][wall_direction] = {
                    "wall_id": wall["id"],
                    "wall_width": wall_width,
                }
            else:
                if wall_width > organized_walls[room_id][wall_direction]["wall_width"]:
                    organized_walls[room_id][wall_direction] = {
                        "wall_id": wall["id"],
                        "wall_width": wall_width,
                    }

        available_wall_str = ""
        for room_id in organized_walls:
            current_str = "{}: ".format(room_id)
            for wall_direction in organized_walls[room_id]:
                current_str += "{}, {} cm; ".format(
                    wall_direction,
                    int(organized_walls[room_id][wall_direction]["wall_width"] * 100),
                )
            available_wall_str += current_str + "\n"

        all_walls = len(scene.get("walls", []))
        print(
            f"[window-generator] total_walls={all_walls}, exterior_candidates={len(available_walls)}, rooms_with_options={len(organized_walls)}"
        )
        if debug:
            print(
                f"[window-generator:debug] min_width={min_width}m; excluded: interior={excluded_interior}, reserved_by_door={excluded_door_reserved}, too_narrow={excluded_narrow}"
            )
        if not organized_walls:
            print(
                f"[window-generator] Warning: no exterior walls wider than {int(min_width)}m remain once doors are reserved; skipping window placement."
            )

        return organized_walls, available_wall_str

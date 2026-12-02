"""MANSION planning templates with stair-only procedural core sizing."""

BUILDING_PROGRAM_TEMPLATE = """You are an experienced architect asked to program a complete multi-floor building using the first-floor plan as reference.

Inputs
- First-floor boundary and area (JSON below) and an image reference
- Number of floors: {floors}
- {user_part}
{area_note}

Key rule
- {base_rule}
{height_rule}
{material_blocks}

Core placement preferences
- Place stairs only in corners that are bounded by two exterior walls, and pick the corner whose surrounding leftover space is smallest, so large continuous areas stay intact.
- Make use of tight/awkward leftover pockets that are hard to program otherwise.
- Quantize core boxes to integer coordinates and only propose a position and orientation. Final stair core dimensions are calculated from floor height and stair parameters; do not assume 2x2. Coordinates must be non-negative.

Room programming guidelines
- Keep room types practical and necessary. Avoid adding small auxiliary rooms (like walk-in closets, pantries, mudrooms) unless explicitly requested by the user or clearly justified by building function.
- For residential bedrooms, storage can be handled by wardrobes/closets as furniture; a separate walk_in_closet room is NOT needed unless the user specifically asks for it.
- Prioritize larger, multi-purpose spaces over many small fragmented rooms.

What to do
1) Analyze the outline and area and reason about a practical building function.
2) Decide the vertical connectivity method: none | stair, consistent with the rule.
3) Choose locations for vertical cores; each stair occupies an axis-aligned bbox within the floor polygon, ideally on an exterior edge/corner. Output as x=[x1,x2], y=[y1,y2] with integer coordinates.
{material_step}
5) Room sums must not exceed the gross floor area; keep 12–25% as circulation/core reserve unless justified.
6) Ensure totals are reasonable; indicate whether plans fit within GFA after reserving circulation.
7) If a floor layout should be exactly the same as another floor, use a shorthand: specify only {{"index": k, "copy": j}} meaning “floor k copies floor j”. When using copy, do not include other fields for that floor.

Output strictly JSON only (no Markdown fences) with this exact schema:
{{
  "reasoning": "brief explanation of program and area logic",
  "vertical_connectivity": {{
    "method": "none | stair",
    "cores": [
      {{"type": "stair", "x": [7,9], "y": [2,4]}}
    ],
    "justification": "why this choice fits the rule and requirement"
  }},
  "floors": [
    {{
      "index": 1,
      "requirement": "natural language requirement for floor 1",
      "gross_floor_area": 0.0,
      "rooms": [
{room_schema}
      ],
      "area_summary": {{
        "sum_rooms": 0.0,
        "reserve_ratio": 0.18,
        "fits_within_gfa": true,
        "notes": ""
      }}
    }}
  ]
}}

First-floor JSON:
```json
{layout_json}
```
"""

MATERIAL_PLANNER_TEMPLATE = """You are an interior material strategist.

Goal: Based on the building program below (no materials yet), assign floor_material and wall_material for each room type. Keep the palette small and consistent across the entire building so same room types reuse the same materials across floors. Wet areas (bathroom, restroom, shafts) must use moisture-resistant, non-slip finishes. Stair cores should follow the public/common area material.

Constraints:
- Output no more than 5 distinct floor materials and 5 wall materials; reuse whenever possible.
- Do NOT add or remove rooms, floors, or other fields. You only decide materials.
- If a floor uses {{"copy": k}}, assume it copies materials from that referenced floor; do not expand it.
- Materials should be short descriptive strings (e.g., "matte light oak wood", "smooth warm white paint", "non-slip gray ceramic tile").

Return ONLY JSON with this schema:
{{
  "default_floor_material": "string (fallback for unspecified rooms)",
  "default_wall_material": "string (fallback)",
  "room_materials": {{
    "room_id": {{"floor_material": "...", "wall_material": "..."}}
  }}
}}

Program summary (read-only, do not rewrite):
```json
{summary_json}
```"""




TOPOLOGY_PLANNER_TEMPLATE = """You are an experienced architect designing a single floor's topological connectivity. Each node must include an area estimate (m²). Do NOT invent an id "main"; instead, choose one existing node to act as the traffic hub by setting its type to "main" (e.g., living/atrium/lobby). If a space is clearly dominant in area, promote it as main even if the hints suggest otherwise.

Inputs
Overall program reasoning:
{reasoning}
{user_requirement_text}
Floor context
- Floor index: {idx}
- Gross floor area (reference): {gfa}
- Floor requirement: {requirement}
- Floor polygon JSON (main space after cores removed):
```json
{layout_json}
```

 {vtext}

Material selection guidance
{material_hints_text}
- Material selection principles:
  * Prioritize materials specified in the building_program for each room (see material reference above)
  * If no material is specified in the building_program, choose appropriate materials based on room function and building type
  * Rooms of the same type should maintain consistent materials
  * Stairs should share the same materials as the main space
  * Wet areas such as restrooms and tea rooms must use waterproof, non-slip materials (e.g., non-slip ceramic tile)
  * Every node must include floor_material and wall_material fields using descriptive text (e.g., 'warm oak hardwood, matte', 'soft beige drywall, smooth', 'non-slip ceramic tile', etc.)

Floor hints from program:
{rooms_json}

Your task
- Include vertical connectors present in the layout (stair) as fixed nodes for this floor. Do NOT omit stair on any floor.
- Derive a minimal useful set of rooms/spaces for this floor based on the requirement and rooms list below; capture only abstract connectivity (not geometry). Treat the provided rooms list as hints (first item is the suggested circulation hub), but you should re-evaluate who is the true "main" if one space's area clearly dominates the floor.

Hard requirements
- MANDATORY: If the floor layout shows any stair cores, you MUST include corresponding topo nodes (type="stair") in this floor's topology and label them with open_relation="door". Do not drop stair on upper floors. Keep their footprint consistent with the layout; if uncertain, preserve the computed core bbox provided in the layout.
- Node types allowed: main, Entities, area, stair.
- Semantic hierarchy constraint: Entities can only act as "leaf nodes"; do not attach type="area" functional-zone nodes beneath an Entities node. If further grouping is needed, use an area node at a higher level instead.
- area can have several Entities attached, and may also attach other area nodes as sub-functional-zones when necessary; however, Entities should NOT act as the "parent" of an area.
- Edge kinds allowed: access (for connectors like main↔stair), adjacent (general adjacency). In topological terms, main↔area↔Entities can be understood as main being directly adjacent to those Entities.
- Output strictly JSON with nodes (id, type, area, floor_material, wall_material, open_relation) and edges.
- open_relation field: every node must include an open_relation field with value either "open" or "door". For type="area" nodes, open_relation has little impact on final geometry and can simply be set to "door".
  * For the main node, it MUST be set to "open"
  * For stair nodes, it MUST be set to "door"
  * For other rooms (Entities, area), decide based on room function and privacy requirements:
    - "open": open space, no door (e.g., open-plan office, lobby, etc.)
    - "door": enclosed space requiring a door (e.g., bedroom, meeting room, restroom, etc.)
  * Please choose an appropriate open_relation value for each room; the system will only enforce corrections for main and stair — all other rooms follow your output exactly.
- Area constraints:
  * Using an area node as a full partition wrapper means its children fully partition it: sum(child.area) == area.area
  * area is only for equal/clear partitioning of a functional zone. If children are partial or overlapping concepts, do not use area as a full partition wrapper.
  * adjacent indicates carving area from its parent context (typically main). Keep a reasonable main (circulation) reserve.

Planning guidance
- A single node (including main, Entities, area) should generally have no more than 6 direct child connections; when there are many semantically adjacent or functionally similar rooms, prefer grouping them through an intermediate functional-zone node rather than hanging a dozen rooms directly under the same node at once.
- For multiple rooms of similar nature and area arranged side by side (e.g., 3–8 equally-sized meeting rooms, examination rooms, wards), prefer using a single node of type "area" to represent this functional zone, with specific Entities rooms attached beneath it; subsequent geometry cuts will fully partition that area into those entity rooms, and the area node itself will not appear in the final floor plan nor retain any leftover area.
- Guidelines for using area vs. Entities (must follow):
  * When child rooms all need to be directly adjacent to the parent node (side by side, sharing a hall/corridor, same functional zone), use area to wrap those rooms; children of an area mostly need to connect directly to their parent. For example: {{"area": [classroom_1, classroom_2]}}, {{"area": [kitchen, dining_area]}}.
  * When child rooms are a secondary subdivision within the parent, mainly needing adjacency only to the parent without needing to connect back up to higher-level nodes, use Entities chain decomposition rather than area. For example, bedroom→bathroom should be written as bedroom (Entities) with bathroom (also Entities) attached beneath it, rather than placing bedroom + bathroom side by side inside an area.
  * When in doubt, prefer Entities (the more conservative "chain" topology) to avoid overusing area, which creates too many "must be directly adjacent to parent" constraints.

Output schema
{{
  "nodes": [
    {{"id": "lobby", "type": "main", "area": 80.0, "floor_material": "warm oak hardwood, matte", "wall_material": "soft beige drywall, smooth", "open_relation": "open"}},
    {{"id": "office_zone", "type": "area", "area": 30.0, "floor_material": "warm oak hardwood, matte", "wall_material": "soft beige drywall, smooth", "open_relation": "door"}},
    {{"id": "room_1", "type": "Entities", "area": 15.0, "floor_material": "carpet, neutral gray", "wall_material": "painted drywall, white", "open_relation": "door"}},
    {{"id": "room_2", "type": "Entities", "area": 15.0, "floor_material": "non-slip ceramic tile", "wall_material": "waterproof tile, white", "open_relation": "door"}}
  ],
  "edges": [{{"source": "lobby", "target": "office_zone", "kind": "adjacent"}}, {{"source": "office_zone", "target": "room_1", "kind": "adjacent"}}]
}}
"""

SEED_GUIDANCE_TEMPLATE = """You are a floor plan seed planning assistant. Given the floor topology and a preview image containing the full floor outline with stairs, your task is to plan an axis-aligned rectangular bounding box for each target room within the current parent room, expressed as x=[xmin,xmax], y=[ymin,ymax] to indicate each room's approximate position and extent.
Coordinate convention: x increases to the right, y increases upward; the parent room's approximate coordinate range is x∈[{minx:.1f},{maxx:.1f}], y∈[{miny:.1f},{maxy:.1f}]; your output should use values within this coordinate interval.
The output must be a JSON array where each element contains:
  - room_id: string, the room ID (must be chosen from the candidate list only)
  - x: array of length 2 [xmin,xmax], the bounding box in the x direction, requires xmin <= xmax
  - y: array of length 2 [ymin,ymax], the bounding box in the y direction, requires ymin <= ymax
  - area: float, the approximate fraction of the parent room's area this room occupies (0.0–1.0, optional, used as a downstream hint, does not need to be very precise)
  - reason: a brief one-sentence explanation of why you placed this room at this position.

For example:
[
  {{"room_id": "lobby", "x": [0.0, 8.0], "y": [0.0, 6.0], "area": 0.45, "reason": "Main lobby occupies the central area, enclosing the stair core for direct access."}},
  {{"room_id": "office_1", "x": [8.0, 12.0], "y": [0.0, 5.0], "area": 0.2, "reason": "Office placed at the east wing, away from the stair core."}}
]

{special_instruction}

[Target room list]
{target_ids_text}

[Topology and layout context]
- Requirement: {requirement}
- Parent room ID: {parent_id}
- Parent room type: {parent_type}
- Parent room area (estimated): {parent_area:.1f}
- Adjacent room IDs (already placed): {neighbor_ids_text}

Please refer to the floor outline and existing stair positions in the preview image to provide a reasonable bounding box allocation.
Note: bounding boxes should be placed as much as possible within the parent room outline; avoid large-area overlaps.
"""

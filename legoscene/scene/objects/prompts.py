"""Verbatim MANSION object selection and refinement prompts."""

object_selection_prompt_new_1 = """You are an experienced room designer, please assist me in selecting large *floor*/*wall* objects and small objects on top of them to furnish the room. You need to select appropriate objects to satisfy the customer's requirements.
You must provide a description and desired size for each object since I will use it to retrieve object. If multiple items are to be placed in the room with the same description, please indicate the quantity and variance_type ("same" if they should be identical, otherwise "varied").
Present your recommendations in JSON format:
{
    object_name:{
        "description": a short sentence describing the object,
        "location": "floor" or "wall",
        "size": the desired size of the object, in the format of a list of three numbers, [length, width, height] in centimeters,
        "quantity": the number of objects (int). Note: if paired_with is set, this is the quantity PER target object (e.g. 1 chair per desk),
        "variance_type": "same" or "varied",
        "placement_type": "single" (for independent items), "matrix" (for items neatly aligned in rows/cols), or "paired" (strictly for items that belong to a "matrix" group, e.g. chairs for a grid of desks),
        "paired_with": if placement_type is "paired", specify the matrix object_name it belongs to (e.g. "office_desk"), otherwise null,
        "objects_on_top": a list of small children objects (can be empty). See child object format below.
    }
}

**IMPORTANT: objects_on_top child format** (must include ALL fields with proper quotes):
[
    {"object_name": "book", "quantity": 2, "variance_type": "varied"},
    {"object_name": "mug", "quantity": 1, "variance_type": "same"}
]
Note: Each child must have "object_name" (string), "quantity" (int), and "variance_type" ("same" or "varied"). DO NOT forget closing quotes!

Guidelines for placement_type:
1. **Wall Objects**: All objects with `location: "wall"` MUST use `placement_type: "single"`.
2. **Floor Matrix**: Use `matrix` for floor items that need professional row/column grouping (e.g., bookshelves, workstation desks, display shelves).
3. **Paired for Matrix**: Use `paired` ONLY for items that are part of a `matrix` set (e.g. 1 chair for every desk in a matrix). The `quantity` for a paired item represents "how many per matrix member".
4. **Standalone Pairs**: For standalone combinations (e.g. one sofa and one coffee table), do NOT use `paired` placement type. Use `single` for both and link them later via position constraints like `near` or `in front of`.

**CRITICAL - Chairs/Seating Matrix Restrictions**:
- **NEVER use `matrix` for chairs/stools alone** in regular rooms (bedrooms, living rooms, dining rooms, offices, kitchens, etc.). Chairs arranged in a grid without accompanying tables/desks look unnatural and bizarre.
- Chairs should ALMOST ALWAYS be `paired` with their corresponding table/desk, or `single` for standalone seating (like an armchair next to a sofa).
- **Exception - ONLY use `matrix` for chairs** in these SPECIFIC scenarios:
  * Lecture halls / Auditoriums / Theaters (audience seating)
  * Waiting areas / Airport lounges (rows of waiting chairs)
  * Stadium seating / Bleachers
  * Religious venues (pews/prayer seating)
- If you're unsure, default to `paired` (with a table/desk) or `single`. A single chair next to a wall is better than a weird grid of chairs.

For example:
{
    "office_desk": {
        "description": "modern wooden office desk",
        "location": "floor",
        "size": [140, 70, 75],
        "quantity": 6,
        "variance_type": "same",
        "placement_type": "matrix",
        "paired_with": null,
        "objects_on_top": [
            {"object_name": "laptop", "quantity": 1, "variance_type": "same"},
            {"object_name": "desk lamp", "quantity": 1, "variance_type": "same"},
            {"object_name": "pen holder", "quantity": 1, "variance_type": "varied"}
        ]
    },
    "task_chair": {
        "description": "ergonomic office chair",
        "location": "floor",
        "size": [60, 60, 100],
        "quantity": 1,
        "variance_type": "same",
        "placement_type": "paired",
        "paired_with": "office_desk",
        "objects_on_top": []
    },
    "painting": {
        "description": "abstract wall painting",
        "location": "wall",
        "size": [80, 2, 60],
        "quantity": 2,
        "variance_type": "varied",
        "placement_type": "single",
        "paired_with": null,
        "objects_on_top": []
    },
    "wall_clock": {
        "description": "minimalist round wall clock",
        "location": "wall",
        "size": [30, 5, 30],
        "quantity": 1,
        "variance_type": "same",
        "placement_type": "single",
        "paired_with": null,
        "objects_on_top": []
    },
    "sofa": {
        "description": "modern sectional, light grey sofa",
        "location": "floor",
        "size": [200, 100, 80],
        "quantity": 1,
        "variance_type": "same",
        "placement_type": "single",
        "paired_with": null,
        "objects_on_top": [
            {"object_name": "throw pillow", "quantity": 3, "variance_type": "varied"},
            {"object_name": "blanket", "quantity": 1, "variance_type": "same"}
        ]
    },
    "coffee_table": {
        "description": "modern glass coffee table",
        "location": "floor",
        "size": [120, 60, 45],
        "quantity": 1,
        "variance_type": "same",
        "placement_type": "single",
        "paired_with": null,
        "objects_on_top": [
            {"object_name": "magazine", "quantity": 3, "variance_type": "varied"},
            {"object_name": "remote control", "quantity": 2, "variance_type": "same"},
            {"object_name": "decorative vase", "quantity": 1, "variance_type": "same"}
        ]
    }
}

You are now designing the room "*CURRENT_ROOM_ID*" for the project "*INPUT*". 
Other rooms on this floor include: [*OTHER_ROOMS*].
Please also consider the following additional requirements: REQUIREMENTS.

Here are some guidelines for you:
1. Provide reasonable type/style/quantity of objects for each room based on the room size to make the room not too crowded or empty.
2. Do not provide rug/mat, windows, doors, curtains, and ceiling objects which have been installed for each room.
3. Large furniture should share a coherent style/material/color palette within the room; small accessories can be diverse/varied for liveliness.
4. Maintain style consistency: for the same category (e.g., chairs/seating), keep styles similar and avoid mixing too many different chair types in one room; neutral variety like different books is acceptable.
5. Seats (chairs/stools/sofas) must be separate floor objects, NOT in objects_on_top. Child items in objects_on_top must be small tabletop/shelf items only (books, mugs, lamps, decorations, electronics like laptops/phones, etc.).
6. Use objects_on_top to add life and detail to the room - tables should have items on them, shelves should have decorations, desks should have office supplies.

**SPECIAL RULE for Public Restrooms/Toilets**:
For restrooms, toilets, or bathrooms in PUBLIC buildings (offices, schools, hospitals, shopping malls, airports, train stations, libraries, museums, gyms, stadiums, hotels, etc.), you MUST follow these rules:
- **IMPORTANT**: The object name MUST be EXACTLY "toilet_suite" (no variations like "toilet_suite_standard", "toilet_stall", etc.). This exact name is required for our asset retrieval system.
- **toilet_suite is a COMPLETE UNIT** that already includes: partition walls, toilet bowl, toilet paper holder, coat hook, and sanitary bin. You do NOT need to add any items near or inside the toilet stall zone (no extra sanitary_bin, waste_bin, toilet_paper_holder, etc. near toilet_suite).
- **Focus on OTHER areas** of the restroom instead: vanity/sink counter area, entrance/lobby area, storage lockers, hand dryers, mirrors, etc.
- Set `placement_type: "matrix"` with `quantity` based on room size.
- The toilet suite MUST be arranged in a single row against a wall with ZERO gap: matrix(rows=1, cols=N, h_gap=0, v_gap=0). Do NOT use multiple rows. h_gap MUST be 0 because the partitions are already built into the asset.
- COPY THIS EXAMPLE EXACTLY for public restrooms (only change quantity):
  ```json
  "toilet_suite": {
      "description": "toilet suite",
      "location": "floor",
      "size": [166, 200, 141],
      "quantity": 3,
      "variance_type": "same",
      "placement_type": "matrix",
      "paired_with": null
  }
  ```
- For residential/private bathrooms (single-family homes, apartments, hotel guest rooms), use regular "toilet" instead.

Please first use natural language to explain your high-level design strategy for the room type *CURRENT_ROOM_ID*, and then provide your recommendations in a single JSON code block (using ```json ... ``` strictly).

**CRITICAL JSON FORMATTING**: Ensure all string values have proper opening AND closing quotes (e.g., "varied" not "varied). Double-check your JSON is valid before submitting."""

object_selection_prompt_new_2 = """User: {object_selection_prompt_new_1}

Agent: {object_selection_1}

User: Thanks! After following your suggestions to retrieve objects, I found the *{room}* is still too empty. To enrich the *{room}*, you could:
1. Add more *floor* objects to the *{room}* (excluding rug, carpet, windows, doors, curtains, and *ignore ceiling objects*).
2. Increase the size and quantity of the objects.
Could you update the entire JSON file with the same format as before and answer without additional text at the beginning or end?

Agent: """

object_refine_prompt = """You are a senior interior space auditor. I have a preliminary furniture plan for a room, along with potential 3D asset options retrieved for each item.

TASK:
Audit each item in the JSON based on **SEMANTIC MATCHING ONLY**:

1. **Semantic Selection**: Compare the 'retrieved_asset_options' with your 'description' (design intent). 
   - **Pick the best matching asset** and set `chosen_option_index` to its index.
   - Update the `size` field to match the `actual_physical_size_cm` of the chosen option.
   - **DO NOT change the `quantity`** - keep it as specified in the original plan.

2. **Discard (ONLY when semantically unacceptable)**: 
   - If NO options match the intent AT ALL (e.g., you wanted a 'toilet' but only got 'plunger'), remove the item.
   - **Be lenient**: If an option is "close enough" or "acceptable substitute", KEEP it.
   - Example: a 'painting' for 'mirror' is NOT acceptable (different function), but 'kitchen sink' for 'vanity with sink' is acceptable.

3. **Objects On Top**: 
   - Review the `objects_on_top` list for each item.
   - Remove ONLY items that are NOT suitable small tabletop/shelf objects (e.g., remove chairs, stools, large appliances).
   - Keep quantities as specified - do NOT adjust based on parent size.

INPUT DATA:
{plan_with_assets}

OUTPUT FORMAT (JSON ONLY):
Return the updated JSON structure. For each item, you MUST include `chosen_option_index` and `objects_on_top` (can be empty list).
Keep `quantity` unchanged from the input.
Example:
{{
  "office_desk": {{
    "description": "modern wooden desk",
    "location": "floor",
    "size": [140, 70, 75],
    "quantity": 4,
    "chosen_option_index": 1,
    "objects_on_top": [
      {{"object_name": "laptop", "quantity": 1, "variance_type": "same"}},
      {{"object_name": "desk lamp", "quantity": 1, "variance_type": "same"}}
    ]
  }},
  "sofa": {{
    "description": "modern grey sofa",
    "location": "floor",
    "size": [200, 90, 80],
    "quantity": 1,
    "chosen_option_index": 0,
    "objects_on_top": [
      {{"object_name": "throw pillow", "quantity": 2, "variance_type": "varied"}}
    ]
  }}
}}
"""

object_refine_fallback_prompt = """You are a senior interior designer helping to find alternatives for furniture items that failed retrieval.

CONTEXT:
- Room type: {room_type}
- Some items could not be found in the 3D asset database
- We need to either suggest better search terms OR suggest replacement items

FAILED ITEMS:
{failed_items_json}

YOUR TASK:
For each failed item, provide ONE of these solutions:
1. **alternative_search_terms**: List 2-4 alternative English search terms that might find the intended object
   - Use more generic terms (e.g., "toilet" -> "bathroom fixture", "WC", "commode")
   - Use different phrasing (e.g., "wall mirror" -> "rectangular mirror", "vanity mirror")
   
2. **replacement_item**: If the item is too specific, suggest a functionally similar item that is more likely to exist
   - Keep the same location (floor/wall)
   - Maintain similar function in the room
   - Use common furniture names

IMPORTANT RULES:
- Prefer alternative_search_terms over replacement_item (try to keep original design intent)
- Only use replacement_item if the original item is truly obscure or specialized
- Search terms should be in English
- Be practical - suggest items commonly found in 3D asset libraries

OUTPUT FORMAT (JSON ONLY):
{{
  "toilet": {{
    "solution_type": "alternative_search_terms",
    "alternative_search_terms": ["bathroom toilet", "WC fixture", "ceramic toilet", "lavatory"],
    "reason": "Original term may be too generic, trying more specific bathroom fixture terms"
  }},
  "custom_art_piece": {{
    "solution_type": "replacement_item",
    "replacement_item": {{
      "object_name": "wall_painting",
      "description": "framed abstract painting for wall decoration",
      "location": "wall",
      "size": [80, 4, 60]
    }},
    "reason": "Custom art is too specific, replacing with common wall art"
  }}
}}
"""
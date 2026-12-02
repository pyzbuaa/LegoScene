"""MANSION prompts adapted to single ordinary doors and wide stair access."""

doorway_prompt = """I need assistance in designing the connections between rooms. The connections could be of three types: doorframe (no door installed), doorway (with a door), or open (no wall separating rooms). Doorframes and doorways for ordinary rooms and exterior entrances MUST use single (1m wide). Do not choose double for these connections. Open connections use N/A for size.

SPECIAL REQUIREMENTS FOR VERTICAL CORES:
- Stairs (stair): Connections to stair rooms MUST use "doorframe" (no door installed, only doorframe) and MUST use "double" size (2m wide) to preserve wide landing access. Do NOT use "doorway" for stairs.
- Elevators (elevator): Connections to elevator rooms MUST use "doorway" (with a door installed) and MUST use "double" size (2m wide). Elevators require double doors for safety, functionality, and accessibility.

Ensure that the door style complements the design of the room. The output format should be: room 1 | room 2 | connection type | size | door style. For example:
exterior | living room | doorway | single | dark brown metal door
living room | kitchen | open | N/A | N/A
living room | bedroom | doorway | single | wooden door with white frames
living room | stair_1 | doorframe | double | N/A


{floor_info}The design under consideration is {input}, which includes these rooms: {rooms}. The length, width and height of each room in meters are:
{room_sizes}
{required_pairs_section}Certain pairs of rooms share a wall: {room_pairs}.{exterior_requirement}
Adhere to these additional requirements: {additional_requirements}.
Provide your response succinctly, without additional text at the beginning or end."""

window_prompt = """Guide me in designing the windows for each room. The window types are: fixed, hung, and slider.
The available sizes (width x height in cm) are:
fixed: (92, 120), (150, 92), (150, 120), (150, 180), (240, 120), (240, 180)
hung: (87, 160), (96, 91), (120, 160), (130, 67), (130, 87), (130, 130)
slider: (91, 92), (120, 61), (120, 91), (120, 120), (150, 92), (150, 120)

Your task is to determine the appropriate type, size, and quantity of windows for each room, bearing in mind the room's design, dimensions, and function.

Please format your suggestions as follows: room | wall direction | window type | size | quantity | window base height (cm from floor). For example:
living room | west | fixed | (130, 130) | 1 | 50

I am now designing {input}. The wall height is {wall_height} cm. The walls available for window installation (direction, width in cm) in each room are:
{walls}
Please note: It is not mandatory to install windows on every available wall. Within the same room, all windows must be the same type and size.
Also, adhere to these additional requirements: {additional_requirements}.

Provide a concise response, omitting any additional text at the beginning or end. """

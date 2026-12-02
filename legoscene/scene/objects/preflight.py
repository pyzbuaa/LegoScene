"""MANSION single-item floor/wall fit checks, before asset selection.

The floor solver's R-tree broad phase uses Shapely STRtree; exact geometry
predicates, grid order, rotations and wall-edge placement are unchanged.
"""
from shapely.geometry import Polygon, Point, box, LineString
from shapely.ops import substring

from ..placement.floor_objects import DFS_Solver_Floor

class DFS_Solver_Wall:
    def __init__(self, grid_size, random_seed=0, max_duration=5, constraint_bouns=100):
        self.grid_size = grid_size
        self.random_seed = random_seed
        self.max_duration = max_duration  # maximum allowed time in seconds
        self.constraint_bouns = constraint_bouns
        self.start_time = None
        self.solutions = []
        self.visualize = False


    def create_grids(self, room_poly):
        # Get the coordinates of the polygon
        poly_coords = list(room_poly.exterior.coords)

        grid_points = []
        # Iterate over each pair of points (edges of the polygon)
        for i in range(len(poly_coords) - 1):
            line = LineString([poly_coords[i], poly_coords[i + 1]])
            line_length = line.length

            # Create points along the edge at intervals of grid size
            for j in range(0, int(line_length), self.grid_size):
                point_on_line = substring(
                    line, j, j
                )  # Get a point at distance j from the start of the line
                if point_on_line:
                    grid_points.append((point_on_line.x, point_on_line.y))

        return grid_points


    def get_all_solutions(self, room_poly, grid_points, object_dim, height):
        obj_length, obj_height, obj_width = object_dim
        obj_half_length = obj_length / 2

        rotation_adjustments = {
            0: ((-obj_half_length, 0), (obj_half_length, obj_width)),
            90: ((0, -obj_half_length), (obj_width, obj_half_length)),
            180: ((-obj_half_length, -obj_width), (obj_half_length, 0)),
            270: ((-obj_width, -obj_half_length), (0, obj_half_length)),
        }

        solutions = []
        for rotation in [0, 90, 180, 270]:
            for point in grid_points:
                center_x, center_y = point
                lower_left_adjustment, upper_right_adjustment = rotation_adjustments[
                    rotation
                ]
                lower_left = (
                    center_x + lower_left_adjustment[0],
                    center_y + lower_left_adjustment[1],
                )
                upper_right = (
                    center_x + upper_right_adjustment[0],
                    center_y + upper_right_adjustment[1],
                )
                obj_box = box(*lower_left, *upper_right)

                if room_poly.covers(obj_box):
                    object_coords = obj_box.exterior.coords[:]
                    coordinates_on_edge = [
                        coord
                        for coord in object_coords
                        if room_poly.boundary.contains(Point(coord))
                    ]
                    coordinates_on_edge = list(set(coordinates_on_edge))
                    if len(coordinates_on_edge) >= 2:
                        vertex_min = (lower_left[0], height, lower_left[1])
                        vertex_max = (
                            upper_right[0],
                            height + obj_height,
                            upper_right[1],
                        )

                        solutions.append(
                            [
                                vertex_min,
                                vertex_max,
                                rotation,
                                tuple(obj_box.exterior.coords[:]),
                                1,
                            ]
                        )

        return solutions


    def filter_collision(self, placed_objects, solutions):
        def intersect_3d(box1, box2):
            # box1 and box2 are dictionaries with 'min' and 'max' keys,
            # which are tuples representing the minimum and maximum corners of the 3D box.
            for i in range(3):
                if box1["max"][i] < box2["min"][i] or box1["min"][i] > box2["max"][i]:
                    return False
            return True

        valid_solutions = []
        boxes = [
            {"min": vertex_min, "max": vertex_max}
            for vertex_min, vertex_max, rotation, box_coords, path_weight in placed_objects.values()
        ]

        for solution in solutions:
            for box in boxes:
                if intersect_3d(box, {"min": solution[0], "max": solution[1]}):
                    break
            else:
                valid_solutions.append(solution)

        return valid_solutions

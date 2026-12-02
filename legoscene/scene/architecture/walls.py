"""MANSION's removal of walls between open rooms."""
import numpy as np

class WallGenerator:

    def update_walls(self, original_walls, open_room_pairs):
        # update walls since there could be open connections
        updated_walls = []
        deleted_wallIds = []
        for wall in original_walls:
            room0_id = wall["roomId"]
            connection = wall["connected_rooms"]
            if len(connection) == 0:
                updated_walls.append(wall)
            else:
                room1_id = connection[0]["roomId"]
                if (room0_id, room1_id) in open_room_pairs or (
                    room1_id,
                    room0_id,
                ) in open_room_pairs:
                    deleted_wallIds.append(wall["id"])
                else:
                    updated_walls.append(wall)

        # create bounding box for open connections
        open_wall_segments = []
        for wallId in deleted_wallIds:
            wall = [wall for wall in original_walls if wall["id"] == wallId][0]
            open_wall_segments.append(wall["segment"])

        open_wall_segments_no_overlap = []
        for segment in open_wall_segments:
            if (
                segment not in open_wall_segments_no_overlap
                and segment[::-1] not in open_wall_segments_no_overlap
            ):
                open_wall_segments_no_overlap.append(segment)

        open_wall_rectangles = []
        for segment in open_wall_segments_no_overlap:
            top_rectangle, bottom_rectangle = self.create_rectangles(segment)
            open_wall_rectangles.append(top_rectangle)
            open_wall_rectangles.append(bottom_rectangle)

        open_walls = {
            "segments": open_wall_segments_no_overlap,
            "openWallBoxes": open_wall_rectangles,
        }

        return updated_walls, open_walls


    def create_rectangles(self, segment):
        # Convert to numpy arrays for easier calculations
        pt1 = np.array(segment[0])
        pt2 = np.array(segment[1])

        # Calculate the vector for the segment
        vec = pt2 - pt1

        # Calculate a perpendicular vector with length 1
        perp_vec = np.array([-vec[1], vec[0]], dtype=np.float32)
        perp_vec /= np.linalg.norm(perp_vec)
        perp_vec *= (
            0.5  # 0.5 is the hyperparameter for the width of the open connection
        )

        # Calculate the four points for each rectangle
        top_rectangle = [
            list(pt1 + perp_vec),
            list(pt2 + perp_vec),
            list(pt2),
            list(pt1),
        ]
        bottom_rectangle = [
            list(pt1),
            list(pt2),
            list(pt2 - perp_vec),
            list(pt1 - perp_vec),
        ]

        return top_rectangle, bottom_rectangle

# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# This code is based on the multi-contact manifold generation from Jitter Physics 2
# Original: https://github.com/notgiven688/jitterphysics2
# Copyright (c) Thorben Linneweber (MIT License)
# The code has been translated from C# to Python and modified for use in Newton.

"""
Multi-contact manifold generation for collision detection.

This module implements contact manifold generation algorithms for computing
multiple contact points between colliding shapes. It includes polygon clipping
and contact point selection algorithms.
"""

import math
from typing import Any

import warp as wp

from newton._src.geometry.support_function import GeoTypeEx, _has_verified_hull
from newton._src.math import orthonormal_basis

from .contact_data import ContactData, contact_separation
from .mpr import create_support_map_function
from .support_function import unpack_mesh_ptr
from .types import GeoType

# Constants
EPS = 0.00001
# Upper bound [m], preserving the cleanup radius used before #4643.
MAX_CLIP_VERTEX_MERGE_DISTANCE = 0.0031622776601683794
# The tilt angle defines how much the search direction gets tilted while searching for
# points on the contact manifold.
TILT_ANGLE_RAD = wp.static(2.0 * math.pi / 180.0)
SIN_TILT_ANGLE = wp.static(math.sin(TILT_ANGLE_RAD))
COS_TILT_ANGLE = wp.static(math.cos(TILT_ANGLE_RAD))

# Precomputed cos/sin for 5 evenly spaced pentagonal angles (0, 72, 144, 216, 288 deg).
PENT_COS_0 = wp.static(1.0)
PENT_SIN_0 = wp.static(0.0)
PENT_COS_1 = wp.static(math.cos(2.0 * math.pi / 5.0))
PENT_SIN_1 = wp.static(math.sin(2.0 * math.pi / 5.0))
PENT_COS_2 = wp.static(math.cos(4.0 * math.pi / 5.0))
PENT_SIN_2 = wp.static(math.sin(4.0 * math.pi / 5.0))
PENT_COS_3 = wp.static(math.cos(6.0 * math.pi / 5.0))
PENT_SIN_3 = wp.static(math.sin(6.0 * math.pi / 5.0))
PENT_COS_4 = wp.static(math.cos(8.0 * math.pi / 5.0))
PENT_SIN_4 = wp.static(math.sin(8.0 * math.pi / 5.0))

COS_DEEPEST_CONTACT_THRESHOLD_ANGLE = wp.static(math.cos(0.1 * math.pi / 180.0))

# Bits of the ``face_clip`` flag: box/plane versus convex mesh, and box versus box.
FACE_CLIP_CONVEX = 1
FACE_CLIP_BOX = 2
# Face clipping applies while the collision normal is within this angle of a reference face normal.
COS_FACE_CLIP_MAX_ANGLE = wp.constant(math.cos(15.0 * math.pi / 180.0))
# Vertices kept on the boundary of the incident face.
FACE_CLIP_PATCH_CAPACITY = wp.constant(16)
# Angle between the in-plane directions that sample an incident face with more vertices than the capacity.
FACE_CLIP_DIRECTION_STEP = wp.constant(2.0 * math.pi / 16.0)
# Face capacity plus one vertex per clip plane (four side planes and the contact gap).
FACE_CLIP_POLYGON_CAPACITY = 21
# Smallest incident-plane normal component along the reference normal for which face depths are flattened.
FACE_CLIP_MIN_PLANE_DEPTH_SLOPE = wp.constant(1.0e-3)
# Hull vertices within this distance [m] of the incident face plane belong to the face.
FACE_CLIP_COPLANAR_DISTANCE = wp.constant(1.0e-5)
# Patch points closer than this [m] are merged.
FACE_CLIP_MERGE_DISTANCE_SQ = wp.constant(1.0e-8)
# Twice the triangle area [m^2] below which a patch point adds no support.
FACE_CLIP_MIN_DOUBLE_AREA = wp.constant(1.0e-10)
# Allowed excess [m] of the patch depth over the MPR/GJK depth before falling back.
FACE_CLIP_DEPTH_TOLERANCE = wp.constant(1.0e-4)

# Sampled support points of one shape (one row per sample) and their contact distances.
_SamplePoints = wp.types.matrix(shape=(5, 3), dtype=wp.float32)
_SampleDistances = wp.types.vector(length=5, dtype=wp.float32)
_SampleIndices = wp.types.vector(length=5, dtype=int)


@wp.func
def should_include_deepest_contact(normal_dot: float) -> bool:
    return normal_dot < COS_DEEPEST_CONTACT_THRESHOLD_ANGLE


@wp.func
def excess_normal_deviation(dir_a: wp.vec3, dir_b: wp.vec3) -> bool:
    """
    Check if the angle between two direction vectors exceeds the tilt angle threshold.

    This is used to detect when contact polygon normals deviate too much from the
    collision normal, indicating that the contact manifold may be unreliable.

    Args:
        dir_a: First direction vector.
        dir_b: Second direction vector.

    Returns:
        True if the angle between the vectors exceeds TILT_ANGLE_RAD (2 degrees).
    """
    dot = wp.abs(wp.dot(dir_a, dir_b))
    return dot < COS_TILT_ANGLE


@wp.func
def signed_area(a: wp.vec2, b: wp.vec2, query_point: wp.vec2) -> float:
    """
    Calculates twice the signed area for the triangle (a, b, query_point).

    The result's sign indicates the triangle's orientation and is a robust way
    to check which side of a line a point is on.

    Args:
        a: The first vertex of the triangle and the start of the line segment.
        b: The second vertex of the triangle and the end of the line segment.
        query_point: The third vertex of the triangle, the point to test against the line a-b.

    Returns:
        The result's sign determines the orientation of the points:
        - Positive (> 0): The points are in a counter-clockwise (CCW) order.
          This means query_point is to the "left" of the directed line from a to b.
        - Negative (< 0): The points are in a clockwise (CW) order.
          This means query_point is to the "right" of the directed line from a to b.
        - Zero (== 0): The points are collinear; query_point lies on the infinite line defined by a and b.
    """
    # It returns twice the signed area of the triangle
    return (b[0] - a[0]) * (query_point[1] - a[1]) - (b[1] - a[1]) * (query_point[0] - a[0])


@wp.func
def ray_plane_intersection(
    ray_origin: wp.vec3, ray_direction: wp.vec3, plane_d: float, plane_normal: wp.vec3
) -> wp.vec3:
    """
    Compute intersection of a ray with a plane.

    The plane is defined by the equation: dot(point, plane_normal) + plane_d = 0
    where plane_d = -dot(point_on_plane, plane_normal).

    Args:
        ray_origin: Starting point of the ray.
        ray_direction: Direction vector of the ray.
        plane_d: Plane distance parameter (negative dot product of any point on plane with normal).
        plane_normal: Normal vector of the plane.

    Returns:
        Intersection point of the ray with the plane.
    """
    denom = wp.dot(ray_direction, plane_normal)
    # Avoid division by zero; if denom is near zero, return origin unchanged
    if wp.abs(denom) < 1.0e-12:
        return ray_origin
    # Plane equation: dot(point, normal) + d = 0
    # Solve for t: dot(ray_origin + t*ray_direction, normal) + d = 0
    # t = -(dot(ray_origin, normal) + d) / dot(ray_direction, normal)
    t = -(wp.dot(ray_origin, plane_normal) + plane_d) / denom
    return ray_origin + ray_direction * t


@wp.struct
class BodyProjector:
    """
    Plane projector for back-projecting contact points onto shape surfaces.

    The plane is defined by the equation: dot(point, normal) + plane_d = 0
    where plane_d = -dot(point_on_plane, normal) for any point on the plane.

    This representation uses a single float instead of storing a full point_on_plane vector,
    saving 8 bytes per projector (2 floats on typical architectures with alignment).
    """

    plane_d: float
    normal: wp.vec3


@wp.struct
class IncrementalPlaneTracker:
    reference_point: wp.vec3
    previous_point: wp.vec3
    normal: wp.vec3
    largest_area_sq: float
    nonplanar: bool


@wp.func
def update_incremental_plane_tracker(
    tracker: IncrementalPlaneTracker,
    current_point: wp.vec3,
    current_point_id: int,
    check_planarity: bool = False,
) -> IncrementalPlaneTracker:
    """
    Update the incremental plane tracker with a new point.
    """
    if current_point_id == 0:
        tracker.reference_point = current_point
        tracker.largest_area_sq = 0.0
        tracker.normal = wp.vec3(0.0)
        tracker.nonplanar = False
    elif current_point_id == 1:
        tracker.previous_point = current_point
    else:
        # Preserve a nonzero segment when the reference vertex is revisited.
        reference = tracker.reference_point
        if current_point[0] == reference[0] and current_point[1] == reference[1] and current_point[2] == reference[2]:
            return tracker
        if check_planarity and tracker.largest_area_sq > 0.0:
            offset = wp.dot(tracker.normal, current_point - tracker.reference_point)
            if offset * offset > EPS * EPS * tracker.largest_area_sq:
                tracker.nonplanar = True
        edge1 = tracker.previous_point - tracker.reference_point
        edge2 = current_point - tracker.reference_point
        cross = wp.cross(edge1, edge2)
        area_sq = wp.dot(cross, cross)
        if area_sq > tracker.largest_area_sq:
            tracker.largest_area_sq = area_sq
            tracker.normal = cross
        tracker.previous_point = current_point
    return tracker


@wp.func
def has_planar_contact_feature(geom: Any) -> bool:
    """Identify shapes whose sampled supporting features must lie on one plane."""
    return (
        geom.shape_type == int(GeoType.BOX)
        or geom.shape_type == int(GeoType.CONVEX_MESH)
        or geom.shape_type == int(GeoType.PLANE)
        or geom.shape_type == int(GeoTypeEx.TRIANGLE)
        or geom.shape_type == int(GeoTypeEx.TRIANGLE_PRISM)
    )


@wp.func
def contact_feature_supports_anchor(tracker: IncrementalPlaneTracker, anchor: wp.vec3) -> bool:
    """Require coplanar support samples and a witness on their fitted plane."""
    offset = wp.dot(tracker.normal, anchor - tracker.reference_point)
    return not tracker.nonplanar and offset * offset <= EPS * EPS * tracker.largest_area_sq


@wp.func
def _recover_support_edge(
    tracker: IncrementalPlaneTracker,
    polygon: wp.array[wp.vec2],
    points: _SamplePoints,
    count: int,
    anchor: wp.vec3,
    normal: wp.vec3,
) -> tuple[IncrementalPlaneTracker, int]:
    """Recover a supporting segment when perturbed samples pick up a steep adjacent face."""
    if tracker.largest_area_sq == 0.0 or not excess_normal_deviation(normal, wp.normalize(tracker.normal)):
        return tracker, count

    # The tilted queries can reach vertices behind the witness plane. Only
    # recover an unambiguous edge, leaving projection and support checks to
    # the same path as a directly sampled segment.
    first = int(-1)
    second = int(-1)
    for i in range(count):
        offset = wp.dot(points[i] - anchor, normal)
        if offset > EPS:
            return tracker, count
        if offset >= -EPS:
            if second >= 0:
                return tracker, count
            if first < 0:
                first = i
            else:
                second = i
    if second < 0:
        return tracker, count

    polygon[0] = polygon[first]
    polygon[1] = polygon[second]
    edge = IncrementalPlaneTracker()
    edge.reference_point = points[first]
    edge.previous_point = points[second]
    return edge, 2


@wp.func
def compute_line_segment_projector_normal(
    segment_dir: wp.vec3,
    reference_normal: wp.vec3,
) -> wp.vec3:
    """
    Compute a normal for a line segment projector that is perpendicular to the segment
    and lies in the plane defined by the segment and the reference normal.

    Args:
        segment_dir: Direction vector of the line segment.
        reference_normal: Normal from the other body to use as reference.

    Returns:
        Normalized normal vector for the line segment projector.
    """
    right = wp.cross(segment_dir, reference_normal)
    normal = wp.cross(right, segment_dir)
    length = wp.length(normal)
    return normal * (1.0 / length) if length > 1.0e-12 else reference_normal


@wp.func
def create_body_projectors(
    plane_tracker_a: IncrementalPlaneTracker,
    anchor_point_a: wp.vec3,
    plane_tracker_b: IncrementalPlaneTracker,
    anchor_point_b: wp.vec3,
    contact_normal: wp.vec3,
) -> tuple[BodyProjector, BodyProjector]:
    projector_a = BodyProjector()
    projector_b = BodyProjector()

    if plane_tracker_a.largest_area_sq == 0.0 and plane_tracker_b.largest_area_sq == 0.0:
        # Both are line segments - compute normals using contact_normal as reference
        dir_a = plane_tracker_a.previous_point - plane_tracker_a.reference_point
        dir_b = plane_tracker_b.previous_point - plane_tracker_b.reference_point

        point_on_plane_a = 0.5 * (plane_tracker_a.reference_point + plane_tracker_a.previous_point)
        projector_a.normal = compute_line_segment_projector_normal(dir_a, contact_normal)
        projector_a.plane_d = -wp.dot(point_on_plane_a, projector_a.normal)

        point_on_plane_b = 0.5 * (plane_tracker_b.reference_point + plane_tracker_b.previous_point)
        projector_b.normal = compute_line_segment_projector_normal(dir_b, contact_normal)
        projector_b.plane_d = -wp.dot(point_on_plane_b, projector_b.normal)

        return projector_a, projector_b

    # The angle checks require unit normals even for small faces. Zero-area features use the segment path.
    if plane_tracker_a.largest_area_sq > 0.0:
        inv_len_n = 1.0 / wp.sqrt(plane_tracker_a.largest_area_sq)
        projector_a.normal = plane_tracker_a.normal * inv_len_n
        projector_a.plane_d = -wp.dot(anchor_point_a, projector_a.normal)
    if plane_tracker_b.largest_area_sq > 0.0:
        inv_len_n = 1.0 / wp.sqrt(plane_tracker_b.largest_area_sq)
        projector_b.normal = plane_tracker_b.normal * inv_len_n
        projector_b.plane_d = -wp.dot(anchor_point_b, projector_b.normal)

    if plane_tracker_a.largest_area_sq == 0.0:
        dir = plane_tracker_a.previous_point - plane_tracker_a.reference_point
        point_on_plane_a = 0.5 * (plane_tracker_a.reference_point + plane_tracker_a.previous_point)
        projector_a.normal = compute_line_segment_projector_normal(dir, projector_b.normal)
        projector_a.plane_d = -wp.dot(point_on_plane_a, projector_a.normal)

    if plane_tracker_b.largest_area_sq == 0.0:
        dir = plane_tracker_b.previous_point - plane_tracker_b.reference_point
        point_on_plane_b = 0.5 * (plane_tracker_b.reference_point + plane_tracker_b.previous_point)
        projector_b.normal = compute_line_segment_projector_normal(dir, projector_a.normal)
        projector_b.plane_d = -wp.dot(point_on_plane_b, projector_b.normal)

    return projector_a, projector_b


@wp.func
def body_projector_project(
    proj: BodyProjector,
    input: wp.vec3,
    contact_normal: wp.vec3,
) -> wp.vec3:
    """
    Project a point back onto the original shape surface using a plane projector.

    This function casts a ray from the input point along the contact normal and
    finds where it intersects the projector's plane.

    Args:
        proj: Body projector defining the projection plane.
        input: Point to project (typically in contact plane space).
        contact_normal: Direction to cast the ray (typically the collision normal).

    Returns:
        Projected point on the shape's surface in world space.
    """
    # Only plane projection is supported
    return ray_plane_intersection(input, contact_normal, proj.plane_d, proj.normal)


@wp.func
def intersection_point(trim_seg_start: wp.vec2, trim_seg_end: wp.vec2, a: wp.vec2, b: wp.vec2) -> wp.vec2:
    """
    Calculate the intersection point between a line segment and a polygon edge.

    It is known that a and b lie on different sides of the trim segment.

    Args:
        trim_seg_start: Start point of the trimming segment.
        trim_seg_end: End point of the trimming segment.
        a: First point of the polygon edge.
        b: Second point of the polygon edge.

    Returns:
        The intersection point as a vec2.
    """
    # Since a and b are on opposite sides, their signed areas have opposite signs
    # We can optimize: abs(signed_a) + abs(signed_b) = abs(signed_a - signed_b)
    signed_a = signed_area(trim_seg_start, trim_seg_end, a)
    signed_b = signed_area(trim_seg_start, trim_seg_end, b)
    interp_ab = wp.abs(signed_a) / wp.abs(signed_a - signed_b)

    # Interpolate between a and b
    return (1.0 - interp_ab) * a + interp_ab * b


@wp.func
def insert_vec2(arr: wp.array[wp.vec2], arr_count: int, index: int, element: wp.vec2):
    """
    Insert an element into an array at the specified index, shifting elements to the right.

    Args:
        arr: Array to insert into.
        arr_count: Current number of elements in the array.
        index: Index at which to insert the element.
        element: Element to insert.
    """
    i = arr_count
    while i > index:
        arr[i] = arr[i - 1]
        i -= 1
    arr[index] = element


@wp.func
def trim_in_place(
    trim_seg_start: wp.vec2,
    trim_seg_end: wp.vec2,
    loop: wp.array[wp.vec2],
    loop_count: int,
) -> int:
    """
    Trim a polygon in place using a line segment (Sutherland-Hodgman clip).

    All points are in 2D contact plane space.

    Args:
        trim_seg_start: Start point of the trimming segment.
        trim_seg_end: End point of the trimming segment.
        loop: Array of loop vertices (2D).
        loop_count: Number of vertices in the loop.

    Returns:
        New number of vertices in the trimmed loop.
    """
    if loop_count < 3:
        return loop_count

    intersection_a = wp.vec2(0.0, 0.0)
    change_a = int(-1)
    intersection_b = wp.vec2(0.0, 0.0)
    change_b = int(-1)

    keep = bool(False)

    # Check first vertex
    prev_outside = bool(signed_area(trim_seg_start, trim_seg_end, loop[0]) <= 0.0)

    for i in range(loop_count):
        next_idx = (i + 1) % loop_count
        outside = signed_area(trim_seg_start, trim_seg_end, loop[next_idx]) <= 0.0

        if outside != prev_outside:
            intersection = intersection_point(trim_seg_start, trim_seg_end, loop[i], loop[next_idx])
            if change_a < 0:
                change_a = i
                keep = not prev_outside
                intersection_a = intersection
            else:
                change_b = i
                intersection_b = intersection

        prev_outside = outside

    if change_a >= 0 and change_b >= 0:
        loop_indexer = int(-1)
        new_loop_count = int(loop_count)

        i = int(0)
        while i < loop_count:
            # If the current vertex is on the side to be kept, copy it.
            if keep:
                loop_indexer += 1
                loop[loop_indexer] = loop[i]

            # If the current edge intersects the trim line, add the intersection point.
            if i == change_a or i == change_b:
                pt = intersection_a if i == change_a else intersection_b

                # Handle special case: insertion needed when loop_indexer == i and not keep.
                if loop_indexer == i and not keep:
                    loop_indexer += 1
                    insert_vec2(loop, new_loop_count, loop_indexer, pt)

                    new_loop_count += 1
                    i += 1
                    change_b += 1
                    loop_count += 1
                else:
                    loop_indexer += 1
                    loop[loop_indexer] = pt

                keep = not keep

            i += 1

        new_loop_count = loop_indexer + 1
    elif prev_outside:
        new_loop_count = 0
    else:
        new_loop_count = loop_count

    return new_loop_count


@wp.func
def line_side_radius(geom: Any, feature_count: int, radius_eff: float) -> float:
    """Radius [m] about the line of a capsule's or cylinder's side feature, else zero.

    Args:
        geom: Shape data of the feature's shape.
        feature_count: Number of vertices of the contact feature.
        radius_eff: Minkowski radius [m] split off a capsule's core, else zero.
    """
    if feature_count == 2:
        if geom.shape_type == int(GeoType.CAPSULE):
            # The collision core may stand in for the capsule; its sides curve with the full radius.
            return wp.max(geom.scale[0], radius_eff)
        if geom.shape_type == int(GeoType.CYLINDER) and geom.scale[2] == 0.0:
            return geom.scale[0]
    return 0.0


@wp.func
def trim_all_in_place(
    trim_poly: wp.array[wp.vec2],
    trim_poly_count: int,
    loop: wp.array[wp.vec2],
    loop_count: int,
    trim_radius: float,
    loop_radius: float,
) -> int:
    """
    Trim a polygon using all edges of another polygon (Sutherland-Hodgman clipping).

    Both polygons (trim_poly and loop) are in 2D contact plane space and they are both convex.

    Args:
        trim_poly: Array of vertices defining the trimming polygon (2D).
        trim_poly_count: Number of vertices in the trimming polygon.
        loop: Array of vertices in the loop to be trimmed (2D).
        loop_count: Number of vertices in the loop.
        trim_radius: Radius [m] with which a line feature of ``trim_poly``
            curves away across its line, such as a cylinder side; zero for
            sharp edges and polygons.
        loop_radius: Same as ``trim_radius``, for ``loop``.

    Returns:
        New number of vertices in the trimmed loop.
    """

    if trim_poly_count <= 1:
        return wp.min(1, loop_count)  # There is no trim polygon

    if trim_poly_count == 2 or loop_count == 2:
        # Clip the actual segment: widening it creates artificial contacts
        # whose spacing grows as the crossing angle decreases.
        start = loop[0]
        end = loop[1]
        other_start = trim_poly[0]
        other_end = trim_poly[1]
        other_radius = trim_radius
        if trim_poly_count == 2 and (loop_count != 2 or trim_radius <= loop_radius):
            # Two lines clip the more curved one, and its contacts keep their
            # witnesses on it. The flatter feature's witnesses then lie on its
            # tangent plane off its line, within EPS of its surface (see below).
            start = trim_poly[0]
            end = trim_poly[1]
            other_start = loop[0]
            other_end = loop[1]
            other_radius = loop_radius
        direction = end - start
        length_sq = wp.length_sq(direction)
        if length_sq <= EPS * EPS:
            return 0
        lo = float(0.0)
        hi = float(1.0)
        if trim_poly_count == 2 and loop_count == 2:
            other_direction = other_end - other_start
            # The pair already has a GJK/MPR contact. Project parallel
            # supporting lines onto a shared tangent to tolerate normal error.
            t0 = wp.dot(other_start - start, direction) / length_sq
            t1 = wp.dot(other_end - start, direction) / length_sq
            lo = wp.max(lo, wp.min(t0, t1))
            hi = wp.min(hi, wp.max(t0, t1))
            other_length_sq = wp.length_sq(other_direction)
            cross = direction[0] * other_direction[1] - direction[1] * other_direction[0]
            if other_length_sq > 0.0 and wp.abs(cross) > 1.0e-6 * wp.sqrt(length_sq * other_length_sq):
                # A skew segment can project past the other barrel's rim.
                # Bound the witnesses along that axis as well.
                along = wp.dot(direction, other_direction)
                if other_radius > 0.0 and along != 0.0:
                    projection = wp.dot(other_start - start, other_direction)
                    lower = projection / along
                    upper = (projection + other_length_sq) / along
                    lo = wp.max(lo, wp.min(lower, upper))
                    hi = wp.min(hi, wp.max(lower, upper))
                # Keep separation within EPS of its closest value so normal
                # error does not drop nearly parallel contacts.
                inv_other_length = 1.0 / wp.sqrt(other_length_sq)
                offset = (
                    other_direction[0] * (start[1] - other_start[1]) - other_direction[1] * (start[0] - other_start[0])
                ) * inv_other_length
                slope = -cross * inv_other_length
                separation_lo = offset + slope * lo
                separation_hi = offset + slope * hi
                closest = float(0.0)
                if separation_lo * separation_hi > 0.0:
                    closest = wp.min(wp.abs(separation_lo), wp.abs(separation_hi))
                # Sharp edges part as fast as their lines. A rounded side
                # only curves away, by offset^2 / (2 radius), so its tangent-
                # plane error grows by at most EPS from the closest point.
                # The true gap between the features grows even more slowly.
                width = closest + EPS
                if other_radius > 0.0:
                    width = wp.sqrt(closest * closest + 2.0 * other_radius * EPS)
                band_lo = (-width - offset) / slope
                band_hi = (width - offset) / slope
                overlap = (hi - lo) * wp.sqrt(length_sq)
                lo = wp.max(lo, wp.min(band_lo, band_hi))
                hi = wp.min(hi, wp.max(band_lo, band_hi))
                # A short band uses the caller's single deepest GJK/MPR witness.
                if (hi - lo) * wp.sqrt(length_sq) < wp.min(0.5 * overlap, MAX_CLIP_VERTEX_MERGE_DISTANCE):
                    return 0
        else:
            polygon = trim_poly
            polygon_count = trim_poly_count
            if trim_poly_count == 2:
                polygon = loop
                polygon_count = loop_count
            for i in range(polygon_count):
                edge_start = polygon[i]
                edge_end = polygon[(i + 1) % polygon_count]
                a = signed_area(edge_start, edge_end, start)
                b = signed_area(edge_start, edge_end, end)
                if a < 0.0 and b < 0.0:
                    return 0
                if a < 0.0:
                    lo = wp.max(lo, a / (a - b))
                elif b < 0.0:
                    hi = wp.min(hi, a / (a - b))
        if hi <= lo:
            return 0
        loop[0] = start + lo * direction
        loop[1] = start + hi * direction
        return 2

    current_loop_count = loop_count

    trim_poly_0 = trim_poly[0]  # This allows to do more memory aliasing
    for i in range(trim_poly_count):
        trim_seg_start = trim_poly[i]
        trim_seg_end = trim_poly_0 if i == trim_poly_count - 1 else trim_poly[i + 1]
        current_loop_count = trim_in_place(trim_seg_start, trim_seg_end, loop, current_loop_count)

    return current_loop_count


@wp.func
def approx_max_quadrilateral_area_with_calipers(hull: wp.array[wp.vec2], hull_count: int) -> wp.vec4i:
    """
    Finds an approximate maximum area quadrilateral inside a convex hull in O(n) time
    using the Rotating Calipers algorithm to find the hull's diameter.

    Args:
        hull: Array of hull vertices (2D).
        hull_count: Number of vertices in the hull.

    Returns:
        vec4i containing (p1, p2, p3, p4) where p1, p2, p3, p4 are the indices
        of the quadrilateral vertices that form the maximum area quadrilateral.
    """
    n = hull_count

    # --- Step 1: Find the hull's diameter using Rotating Calipers in O(n) ---
    p1 = int(0)
    p3 = int(1)
    hp1 = hull[p1]
    hp3 = hull[p3]
    diff = wp.vec2(hp1[0] - hp3[0], hp1[1] - hp3[1])
    max_dist_sq = diff[0] * diff[0] + diff[1] * diff[1]

    # Relative epsilon for tie-breaking: only update if new value is at least (1 + epsilon) times better
    # This is scale-invariant and avoids catastrophic cancellation in floating-point comparisons
    # Important for objects with circular geometry to ensure consistent point selection
    tie_epsilon_rel = 1.0e-3

    # Start with point j opposite point i=0
    j = int(1)
    for i in range(n):
        # For the current point i, find its antipodal point j by advancing j
        # while the area of the triangle formed by the edge (i, i+1) and point j increases.
        # This is equivalent to finding the point j furthest from the edge (i, i+1).
        hull_i = hull[i]
        hull_i_plus_1 = hull[(i + 1) % n]

        while True:
            hull_j = hull[j]
            hull_j_plus_1 = hull[(j + 1) % n]

            area_j_plus_1 = signed_area(hull_i, hull_i_plus_1, hull_j_plus_1)
            area_j = signed_area(hull_i, hull_i_plus_1, hull_j)

            if area_j_plus_1 > area_j:
                j = (j + 1) % n
            else:
                break

        # Now, (i, j) is an antipodal pair. Check its distance (2D)
        hi = hull[i]
        hj = hull[j]
        d1 = wp.vec2(hi[0] - hj[0], hi[1] - hj[1])
        dist_sq_1 = d1[0] * d1[0] + d1[1] * d1[1]
        # Use relative tie-breaking: only update if new distance is meaningfully larger
        if dist_sq_1 > max_dist_sq * (1.0 + tie_epsilon_rel):
            max_dist_sq = dist_sq_1
            p1 = i
            p3 = j

        # The next point, (i+1, j), is also an antipodal pair. Check its distance too (2D)
        hip1 = hull[(i + 1) % n]
        d2 = wp.vec2(hip1[0] - hj[0], hip1[1] - hj[1])
        dist_sq_2 = d2[0] * d2[0] + d2[1] * d2[1]
        # Use relative tie-breaking: only update if new distance is meaningfully larger
        if dist_sq_2 > max_dist_sq * (1.0 + tie_epsilon_rel):
            max_dist_sq = dist_sq_2
            p1 = (i + 1) % n
            p3 = j

    # --- Step 2: Find points p2 and p4 furthest from the diameter (p1, p3) ---
    p2 = int(0)
    p4 = int(0)
    max_area_1 = float(0.0)
    max_area_2 = float(0.0)

    hull_p1 = hull[p1]
    hull_p3 = hull[p3]

    for i in range(n):
        # Use the signed area to determine which side of the line the point is on.
        hull_i = hull[i]
        area = signed_area(hull_p1, hull_p3, hull_i)

        # Use relative tie-breaking: only update if new area is meaningfully larger
        if area > max_area_1 * (1.0 + tie_epsilon_rel):
            max_area_1 = area
            p2 = i
        elif -area > max_area_2 * (1.0 + tie_epsilon_rel):  # Check the other side
            max_area_2 = -area
            p4 = i

    return wp.vec4i(p1, p2, p3, p4)


@wp.func
def polygon_width(loop: wp.array[wp.vec2], loop_count: int) -> float:
    """Estimate a convex polygon's narrowest width [m].

    Area over the larger bounding extent is between half and sqrt(2) times
    the true width. This linear-time estimate conservatively reduces merging
    for triangular features instead of computing exact edge-normal spans.

    Args:
        loop: Convex polygon vertices [m].
        loop_count: Number of vertices in the loop.

    Returns:
        Estimated width [m], or zero for points and segments.
    """
    if loop_count < 3:
        return 0.0
    lower = loop[0]
    upper = loop[0]
    twice_area = float(0.0)
    for i in range(loop_count):
        p = loop[i]
        q = loop[(i + 1) % loop_count]
        lower = wp.min(lower, p)
        upper = wp.max(upper, p)
        twice_area += p[0] * q[1] - q[0] * p[1]
    extent = wp.max(upper[0] - lower[0], upper[1] - lower[1])
    if extent <= 0.0:
        return 0.0
    return 0.5 * wp.abs(twice_area) / extent


@wp.func
def remove_zero_length_edges(loop: wp.array[wp.vec2], loop_count: int, eps: float) -> int:
    """
    Remove zero-length edges from a polygon loop.

    Args:
        loop: Array of loop vertices (2D).
        loop_count: Number of vertices in the loop.
        eps: Distance threshold for considering edges as zero-length [m].

    Returns:
        New number of vertices in the cleaned loop.
    """
    if loop_count < 2:
        return 0

    write_idx = int(0)

    for read_idx in range(1, loop_count):
        diff = loop[read_idx] - loop[write_idx]
        if wp.length_sq(diff) > eps * eps:
            write_idx += 1
            loop[write_idx] = loop[read_idx]

    # Handle loop closure
    if write_idx > 0:
        diff = loop[write_idx] - loop[0]
        if wp.length_sq(diff) < eps * eps:
            new_loop_count = write_idx
        else:
            new_loop_count = write_idx + 1
    else:
        new_loop_count = write_idx + 1

    if new_loop_count < 2:
        new_loop_count = 0

    return new_loop_count


@wp.func
def add_avoid_duplicates_vec2(arr: wp.array[wp.vec2], arr_count: int, vec: wp.vec2, eps: float) -> tuple[int, bool]:
    """
    Add a vector to an array, avoiding duplicates.

    Args:
        arr: Array to add to.
        arr_count: Current number of elements in the array.
        vec: Vector to add.
        eps: Distance threshold for duplicate detection [m].

    Returns:
        Tuple of (new_count, was_added) where was_added is True if point was added
    """
    # Check for duplicates. If the new vertex 'vec' is too close to the first or last existing vertex, ignore it.
    # This is a simple reduction step to avoid redundant points.
    if arr_count > 0:
        if wp.length_sq(arr[0] - vec) < eps * eps:
            return arr_count, False

    if arr_count > 1:
        if wp.length_sq(arr[arr_count - 1] - vec) < eps * eps:
            return arr_count, False

    arr[arr_count] = vec
    return arr_count + 1, True


@wp.func
def face_clip_reference_face(geom: Any, normal: wp.vec3):
    """Return the box or plane face whose outward normal is closest to ``normal``, in the shape's frame.

    Returns ``(valid, face_normal, axis_u, axis_v, face_offset, half_extent_u, half_extent_v)``;
    ``valid`` is false when ``normal`` is farther than the face-clip angle from that face normal.
    """
    axis = int(2)
    face_offset = float(0.0)
    if geom.shape_type == int(GeoType.BOX):
        abs_x = wp.abs(normal[0])
        abs_y = wp.abs(normal[1])
        abs_z = wp.abs(normal[2])
        if abs_x >= abs_y and abs_x >= abs_z:
            axis = 0
        elif abs_y >= abs_z:
            axis = 1
        face_offset = geom.scale[axis]
    axis_u_index = (axis + 1) % 3
    axis_v_index = (axis + 2) % 3
    sign = 1.0 if normal[axis] >= 0.0 else -1.0
    face_normal = wp.vec3(
        sign if axis == 0 else 0.0,
        sign if axis == 1 else 0.0,
        sign if axis == 2 else 0.0,
    )
    axis_u = wp.vec3(
        1.0 if axis_u_index == 0 else 0.0,
        1.0 if axis_u_index == 1 else 0.0,
        1.0 if axis_u_index == 2 else 0.0,
    )
    axis_v = wp.vec3(
        1.0 if axis_v_index == 0 else 0.0,
        1.0 if axis_v_index == 1 else 0.0,
        1.0 if axis_v_index == 2 else 0.0,
    )
    valid = wp.abs(normal[axis]) >= COS_FACE_CLIP_MAX_ANGLE
    return valid, face_normal, axis_u, axis_v, face_offset, geom.scale[axis_u_index], geom.scale[axis_v_index]


@wp.func
def face_clip_incident_face(
    points: wp.array[wp.vec3],
    indices: wp.array[wp.int32],
    scale: wp.vec3,
    axis_u: wp.vec3,
    axis_v: wp.vec3,
    face_normal: wp.vec3,
    offset: wp.vec3,
    face_vertices: wp.array[wp.vec3],
    polygon: wp.array[wp.vec3],
):
    """Write the hull's incident face as a convex (u, v, depth) polygon.

    Returns the vertex count and the incident plane's normal and a point on it, in (u, v, depth) coordinates.

    The incident face is the hull face through the deepest vertex most anti-parallel to the reference
    face, together with its coplanar vertices. Axes are in the hull's frame; ``offset`` holds the hull
    origin's (u, v, depth); ``face_vertices`` is scratch storage.
    """
    vertex_count = points.shape[0]
    deepest_index = int(0)
    deepest_depth = float(0.0)
    for i in range(vertex_count):
        depth = wp.dot(wp.cw_mul(points[i], scale), face_normal)
        if i == 0 or depth < deepest_depth:
            deepest_depth = depth
            deepest_index = i

    best_alignment = float(-1.0)
    plane_normal = face_normal
    plane_point = wp.cw_mul(points[deepest_index], scale)
    for t in range(indices.shape[0] // 3):
        i0 = int(indices[3 * t])
        i1 = int(indices[3 * t + 1])
        i2 = int(indices[3 * t + 2])
        if i0 != deepest_index and i1 != deepest_index and i2 != deepest_index:
            continue
        p0 = wp.cw_mul(points[i0], scale)
        n = wp.cross(wp.cw_mul(points[i1], scale) - p0, wp.cw_mul(points[i2], scale) - p0)
        length = wp.length(n)
        if length <= 0.0:
            continue
        alignment = wp.abs(wp.dot(n, face_normal)) / length
        if alignment > best_alignment:
            best_alignment = alignment
            plane_normal = n / length

    plane_uvd_normal = wp.vec3(
        wp.dot(plane_normal, axis_u), wp.dot(plane_normal, axis_v), wp.dot(plane_normal, face_normal)
    )
    plane_uvd_point = (
        wp.vec3(wp.dot(plane_point, axis_u), wp.dot(plane_point, axis_v), wp.dot(plane_point, face_normal)) + offset
    )

    face_count = int(0)
    start = wp.vec3(0.0)
    for i in range(vertex_count):
        p = wp.cw_mul(points[i], scale)
        if wp.abs(wp.dot(p - plane_point, plane_normal)) > FACE_CLIP_COPLANAR_DISTANCE:
            continue
        c = wp.vec3(wp.dot(p, axis_u), wp.dot(p, axis_v), wp.dot(p, face_normal)) + offset
        if face_count == 0 or c[0] < start[0] or (c[0] == start[0] and c[1] < start[1]):
            start = c
        if face_count < FACE_CLIP_PATCH_CAPACITY:
            face_vertices[face_count] = c
        face_count += 1

    if face_count > FACE_CLIP_PATCH_CAPACITY:
        # Too many face vertices to wrap: keep the extreme vertex along evenly spaced in-plane directions.
        polygon_count = int(0)
        for k in range(FACE_CLIP_PATCH_CAPACITY):
            angle = float(k) * FACE_CLIP_DIRECTION_STEP
            direction_u = wp.cos(angle)
            direction_v = wp.sin(angle)
            best = wp.vec3(0.0)
            best_dot = float(0.0)
            has_best = bool(False)
            for i in range(vertex_count):
                p = wp.cw_mul(points[i], scale)
                if wp.abs(wp.dot(p - plane_point, plane_normal)) > FACE_CLIP_COPLANAR_DISTANCE:
                    continue
                c = wp.vec3(wp.dot(p, axis_u), wp.dot(p, axis_v), wp.dot(p, face_normal)) + offset
                d = c[0] * direction_u + c[1] * direction_v
                if (
                    not has_best
                    or d > best_dot
                    or (d == best_dot and (c[0] < best[0] or (c[0] == best[0] and c[1] < best[1])))
                ):
                    best = c
                    best_dot = d
                    has_best = True
            if polygon_count > 0:
                du = best[0] - polygon[polygon_count - 1][0]
                dv = best[1] - polygon[polygon_count - 1][1]
                if du * du + dv * dv <= FACE_CLIP_MERGE_DISTANCE_SQ:
                    continue
                du = best[0] - polygon[0][0]
                dv = best[1] - polygon[0][1]
                if du * du + dv * dv <= FACE_CLIP_MERGE_DISTANCE_SQ:
                    continue
            polygon[polygon_count] = best
            polygon_count += 1
        return polygon_count, plane_uvd_normal, plane_uvd_point

    # Counter-clockwise Jarvis march; collinear vertices resolve to the farthest.
    current = start
    polygon_count = int(0)
    while polygon_count < FACE_CLIP_PATCH_CAPACITY:
        polygon[polygon_count] = current
        polygon_count += 1
        has_next = bool(False)
        next_point = current
        next_dist_sq = float(0.0)
        for i in range(face_count):
            c = face_vertices[i]
            du = c[0] - current[0]
            dv = c[1] - current[1]
            dist_sq = du * du + dv * dv
            if dist_sq <= FACE_CLIP_MERGE_DISTANCE_SQ:
                continue
            if not has_next:
                has_next = True
                next_point = c
                next_dist_sq = dist_sq
                continue
            cross = (next_point[0] - current[0]) * dv - (next_point[1] - current[1]) * du
            if cross < -FACE_CLIP_MIN_DOUBLE_AREA or (cross <= FACE_CLIP_MIN_DOUBLE_AREA and dist_sq > next_dist_sq):
                next_point = c
                next_dist_sq = dist_sq
        if not has_next:
            break
        du_start = next_point[0] - start[0]
        dv_start = next_point[1] - start[1]
        if du_start * du_start + dv_start * dv_start <= FACE_CLIP_MERGE_DISTANCE_SQ:
            break
        current = next_point
    return polygon_count, plane_uvd_normal, plane_uvd_point


@wp.func
def face_clip_side(
    src: wp.array[wp.vec3],
    src_count: int,
    dst: wp.array[wp.vec3],
    coordinate: int,
    sign: float,
    limit: float,
) -> int:
    """Sutherland-Hodgman clip of a (u, v, depth) polygon to ``sign * p[coordinate] <= limit``.

    Returns -1 without writing when the result would exceed ``dst``'s capacity.
    """
    if src_count <= 0:
        return src_count
    # Each kept vertex and each sign change emits one point; count them before writing.
    required = int(0)
    prev_dist = sign * src[src_count - 1][coordinate] - limit
    for i in range(src_count):
        cur_dist = sign * src[i][coordinate] - limit
        if (cur_dist <= 0.0) != (prev_dist <= 0.0):
            required += 1
        if cur_dist <= 0.0:
            required += 1
        prev_dist = cur_dist
    if required > dst.shape[0]:
        return -1
    dst_count = int(0)
    prev = src[src_count - 1]
    prev_dist = sign * prev[coordinate] - limit
    for i in range(src_count):
        cur = src[i]
        cur_dist = sign * cur[coordinate] - limit
        if (cur_dist <= 0.0) != (prev_dist <= 0.0):
            t = prev_dist / (prev_dist - cur_dist)
            dst[dst_count] = prev + t * (cur - prev)
            dst_count += 1
        if cur_dist <= 0.0:
            dst[dst_count] = cur
            dst_count += 1
        prev = cur
        prev_dist = cur_dist
    return dst_count


@wp.func
def add_contact_feature_point(
    projected: wp.array[wp.vec2],
    points: _SamplePoints,
    count: int,
    point_2d: wp.vec2,
    point_3d: wp.vec3,
    eps: float,
) -> tuple[int, bool]:
    """Append a projection unless its source or projected position is already present.

    The caller stores accepted source points in ``points`` at the returned index minus one.
    """
    # Repeated support vertices can project differently after floating-point rounding.
    for i in range(count):
        previous = points[i]
        if point_3d[0] == previous[0] and point_3d[1] == previous[1] and point_3d[2] == previous[2]:
            return count, False
    return add_avoid_duplicates_vec2(projected, count, point_2d, eps)


@wp.func
def point_in_contact_polygon(
    point: wp.vec2,
    polygon: wp.array[wp.vec2],
    count: int,
) -> bool:
    """Test a projected point against a convex polygon of either winding, within EPS [m]."""
    side = float(0.0)
    inside = count >= 3
    for k in range(count):
        start = polygon[k]
        edge = polygon[(k + 1) % count] - start
        cross = edge[0] * (point[1] - start[1]) - edge[1] * (point[0] - start[0])
        if cross * cross > EPS * EPS * wp.length_sq(edge):
            if side == 0.0:
                side = wp.sign(cross)
            elif cross * side < 0.0:
                inside = False
    return inside


@wp.func
def coarse_has_face_and_off_plane_inside(
    face_tracker: IncrementalPlaneTracker,
    coarse_points: _SamplePoints,
    coarse_projected: wp.array[wp.vec2f],
    coarse_count: int,
    anchor: wp.vec3,
    anchor_projected: wp.vec2,
    other_projected: wp.array[wp.vec2f],
    other_count: int,
) -> bool:
    """Return True if coarse samples (plus the deepest witness) already capture the flat face (>=3 points) plus off-plane geometry inside other.

    When the other shape is flat and the vertex-face fallback (coarse samples + witness anchor)
    already emits a full supporting face and at least one off-plane vertex inside the other
    shape's footprint (e.g. a box hull with a raised corner, or an apex-down shallow pyramid),
    replacing the feature with only the single flat face would drop valid off-plane contacts.
    """
    if other_count < 3:
        return False
    on_plane_inside = int(0)
    off_plane_inside = int(0)
    anchor_in_coarse = bool(False)
    for i in range(coarse_count):
        if wp.length_sq(coarse_points[i] - anchor) <= EPS * EPS:
            anchor_in_coarse = True
        if point_in_contact_polygon(coarse_projected[i], other_projected, other_count):
            offset = wp.dot(face_tracker.normal, coarse_points[i] - face_tracker.reference_point)
            if offset * offset > EPS * EPS * face_tracker.largest_area_sq:
                off_plane_inside += 1
            else:
                on_plane_inside += 1
    if not anchor_in_coarse and point_in_contact_polygon(anchor_projected, other_projected, other_count):
        on_plane_inside += 1
    return on_plane_inside >= 3 and off_plane_inside > 0


@wp.func(inline=False)
def _find_convex_mesh_supporting_plane(
    geom: Any,
    local_dir: wp.vec3,
    local_anchor: wp.vec3,
) -> tuple[bool, wp.vec3, wp.vec3]:
    """Find and certify the flat supporting face plane of a convex mesh through ``local_anchor``."""
    plane_normal = wp.vec3(0.0)
    plane_point = wp.vec3(0.0)
    if geom.shape_type != int(GeoType.CONVEX_MESH):
        return False, plane_normal, plane_point

    mesh = wp.mesh_get(unpack_mesh_ptr(geom.auxiliary))
    vertex_count = mesh.points.shape[0]
    tri_count = mesh.indices.shape[0] // 3
    if vertex_count < 3 or tri_count < 1:
        return False, plane_normal, plane_point

    # Compare sin^2(angle) = |n x dir|^2 for full float32 precision at small angles, with
    # tolerance-aware deterministic tie-breaking so CPU and CUDA select the same facet.
    best_sin_sq = float(1.0)
    best_area_sq = float(0.0)
    found_face = bool(False)

    for t in range(tri_count):
        i0 = int(mesh.indices[3 * t])
        i1 = int(mesh.indices[3 * t + 1])
        i2 = int(mesh.indices[3 * t + 2])
        p0 = wp.cw_mul(mesh.points[i0], geom.scale)
        p1 = wp.cw_mul(mesh.points[i1], geom.scale)
        p2 = wp.cw_mul(mesh.points[i2], geom.scale)
        n = wp.cross(p1 - p0, p2 - p0)
        area_sq = wp.dot(n, n)
        if area_sq <= 1.0e-20:
            continue
        unit_n = n * (1.0 / wp.sqrt(area_sq))
        dot_val = wp.dot(unit_n, local_dir)
        if dot_val < 0.0:
            unit_n = -unit_n
            dot_val = -dot_val
        if dot_val < COS_TILT_ANGLE:
            continue
        if wp.abs(wp.dot(unit_n, local_anchor - p0)) > EPS:
            continue
        sin_sq = wp.length_sq(wp.cross(unit_n, local_dir))
        align_tol = 1.0e-8 + 1.0e-3 * wp.max(sin_sq, best_sin_sq)
        if (
            not found_face
            or sin_sq + align_tol < best_sin_sq
            or (wp.abs(sin_sq - best_sin_sq) <= align_tol and area_sq > best_area_sq * (1.0 + 1.0e-4))
        ):
            found_face = True
            best_sin_sq = sin_sq
            best_area_sq = area_sq
            plane_normal = unit_n
            plane_point = p0

    if not found_face:
        return False, plane_normal, plane_point

    # Certify that the chosen facet plane supports the entire hull.
    for i in range(vertex_count):
        p = wp.cw_mul(mesh.points[i], geom.scale)
        if wp.dot(p - plane_point, plane_normal) > EPS:
            return False, plane_normal, plane_point

    return True, plane_normal, plane_point


@wp.func(inline=False)
def _collect_coplanar_face_indices(
    geom: Any,
    plane_normal: wp.vec3,
    plane_point: wp.vec3,
) -> tuple[int, bool, _SampleIndices, wp.vec3, wp.vec3]:
    """Collect vertex indices from triangles coplanar with ``(plane_normal, plane_point)``."""
    mesh = wp.mesh_get(unpack_mesh_ptr(geom.auxiliary))
    tri_count = mesh.indices.shape[0] // 3
    local_tx, local_ty = orthonormal_basis(plane_normal)
    coplanar_count = int(0)
    more_than_5 = bool(False)
    raw_indices = _SampleIndices(-1, -1, -1, -1, -1)
    best_idx = _SampleIndices(-1, -1, -1, -1, -1)
    best_dot = _SampleDistances(-1.0e30, -1.0e30, -1.0e30, -1.0e30, -1.0e30)

    for t in range(tri_count):
        i0 = int(mesh.indices[3 * t])
        i1 = int(mesh.indices[3 * t + 1])
        i2 = int(mesh.indices[3 * t + 2])
        p0 = wp.cw_mul(mesh.points[i0], geom.scale)
        p1 = wp.cw_mul(mesh.points[i1], geom.scale)
        p2 = wp.cw_mul(mesh.points[i2], geom.scale)
        n = wp.cross(p1 - p0, p2 - p0)
        area_sq = wp.dot(n, n)
        if area_sq <= 1.0e-20:
            continue
        unit_n = n * (1.0 / wp.sqrt(area_sq))
        if wp.dot(unit_n, plane_normal) < 0.0:
            unit_n = -unit_n
        if wp.length_sq(wp.cross(unit_n, plane_normal)) > 1.0e-10:
            continue
        # Nearly parallel facets can share p0 yet diverge beyond the plane tolerance.
        if (
            wp.abs(wp.dot(plane_normal, p0 - plane_point)) > 1.0e-6
            or wp.abs(wp.dot(plane_normal, p1 - plane_point)) > 1.0e-6
            or wp.abs(wp.dot(plane_normal, p2 - plane_point)) > 1.0e-6
        ):
            continue

        for k in range(3):
            idx = i0
            p = p0
            if k == 1:
                idx = i1
                p = p1
            elif k == 2:
                idx = i2
                p = p2

            seen = bool(False)
            for m in range(coplanar_count):
                if raw_indices[m] == idx:
                    seen = True
                    break
            if not seen:
                if coplanar_count < 5:
                    raw_indices[coplanar_count] = idx
                    coplanar_count += 1
                else:
                    more_than_5 = True

            rel = p - plane_point
            lx = wp.dot(local_tx, rel)
            ly = wp.dot(local_ty, rel)
            d0 = lx * PENT_COS_0 + ly * PENT_SIN_0
            if best_idx[0] < 0 or d0 > best_dot[0]:
                best_dot[0] = d0
                best_idx[0] = idx
            d1 = lx * PENT_COS_1 + ly * PENT_SIN_1
            if best_idx[1] < 0 or d1 > best_dot[1]:
                best_dot[1] = d1
                best_idx[1] = idx
            d2 = lx * PENT_COS_2 + ly * PENT_SIN_2
            if best_idx[2] < 0 or d2 > best_dot[2]:
                best_dot[2] = d2
                best_idx[2] = idx
            d3 = lx * PENT_COS_3 + ly * PENT_SIN_3
            if best_idx[3] < 0 or d3 > best_dot[3]:
                best_dot[3] = d3
                best_idx[3] = idx
            d4 = lx * PENT_COS_4 + ly * PENT_SIN_4
            if best_idx[4] < 0 or d4 > best_dot[4]:
                best_dot[4] = d4
                best_idx[4] = idx

    chosen = best_idx if more_than_5 else raw_indices
    return coplanar_count, more_than_5, chosen, local_tx, local_ty


@wp.func(inline=False)
def _project_coplanar_face_to_buffer(
    geom: Any,
    coplanar_count: int,
    more_than_5: bool,
    indices: _SampleIndices,
    local_tx: wp.vec3,
    local_ty: wp.vec3,
    rotation: wp.quat,
    translation: wp.vec3,
    center: wp.vec3,
    tangent_x: wp.vec3,
    tangent_y: wp.vec3,
    target_buffer: wp.array[wp.vec2f],
) -> tuple[int, IncrementalPlaneTracker]:
    """Project collected coplanar face vertex indices into A's 2D tangent frame in CCW order."""
    mesh = wp.mesh_get(unpack_mesh_ptr(geom.auxiliary))
    tracker = IncrementalPlaneTracker()
    points = _SamplePoints()
    count = int(0)

    if not more_than_5:
        start = int(0)
        p_start = wp.quat_rotate(rotation, wp.cw_mul(mesh.points[indices[0]], geom.scale)) + translation - center
        start_x = wp.dot(tangent_x, p_start)
        start_y = wp.dot(tangent_y, p_start)
        for i in range(1, coplanar_count):
            pi = wp.quat_rotate(rotation, wp.cw_mul(mesh.points[indices[i]], geom.scale)) + translation - center
            ix = wp.dot(tangent_x, pi)
            iy = wp.dot(tangent_y, pi)
            if ix < start_x or (ix == start_x and iy < start_y):
                start = i
                start_x = ix
                start_y = iy
        cur = start
        cur_x = start_x
        cur_y = start_y
        for _step in range(5):
            pt_3d = wp.quat_rotate(rotation, wp.cw_mul(mesh.points[indices[cur]], geom.scale)) + translation
            pt_2d = wp.vec2(cur_x, cur_y)
            count, added = add_contact_feature_point(target_buffer, points, count, pt_2d, pt_3d, EPS)
            if added:
                points[count - 1] = pt_3d
                tracker = update_incremental_plane_tracker(tracker, pt_3d, count - 1, True)
            nxt = int(-1)
            nxt_x = float(0.0)
            nxt_y = float(0.0)
            nxt_dist_sq = float(0.0)
            for j in range(coplanar_count):
                pj = wp.quat_rotate(rotation, wp.cw_mul(mesh.points[indices[j]], geom.scale)) + translation - center
                jx = wp.dot(tangent_x, pj)
                jy = wp.dot(tangent_y, pj)
                du = jx - cur_x
                dv = jy - cur_y
                dist_sq = du * du + dv * dv
                if dist_sq <= EPS * EPS:
                    continue
                if nxt < 0:
                    nxt = j
                    nxt_x = jx
                    nxt_y = jy
                    nxt_dist_sq = dist_sq
                    continue
                cross = (nxt_x - cur_x) * dv - (nxt_y - cur_y) * du
                if cross < -FACE_CLIP_MIN_DOUBLE_AREA or (cross <= FACE_CLIP_MIN_DOUBLE_AREA and dist_sq > nxt_dist_sq):
                    nxt = j
                    nxt_x = jx
                    nxt_y = jy
                    nxt_dist_sq = dist_sq
            if nxt < 0 or nxt == start:
                break
            ds_u = nxt_x - start_x
            ds_v = nxt_y - start_y
            if ds_u * ds_u + ds_v * ds_v <= EPS * EPS:
                break
            cur = nxt
            cur_x = nxt_x
            cur_y = nxt_y
    else:
        tx_a = wp.quat_rotate(rotation, local_tx)
        ty_a = wp.quat_rotate(rotation, local_ty)
        det = wp.dot(tangent_x, tx_a) * wp.dot(tangent_y, ty_a) - wp.dot(tangent_y, tx_a) * wp.dot(tangent_x, ty_a)
        for step in range(5):
            e = step if det >= 0.0 else 4 - step
            idx = indices[e]
            p = wp.cw_mul(mesh.points[idx], geom.scale)
            p_a_frame = wp.quat_rotate(rotation, p) + translation
            projected = p_a_frame - center
            pt_2d = wp.vec2(wp.dot(tangent_x, projected), wp.dot(tangent_y, projected))
            count, added = add_contact_feature_point(target_buffer, points, count, pt_2d, p_a_frame, EPS)
            if added:
                points[count - 1] = p_a_frame
                tracker = update_incremental_plane_tracker(tracker, p_a_frame, count - 1, True)

    return count, tracker


@wp.func
def recover_convex_mesh_supporting_face(
    geom: Any,
    local_dir: wp.vec3,
    local_anchor: wp.vec3,
    anchor: wp.vec3,
    rotation: wp.quat,
    translation: wp.vec3,
    center: wp.vec3,
    tangent_x: wp.vec3,
    tangent_y: wp.vec3,
    coarse_points: _SamplePoints,
    target_buffer: wp.array[wp.vec2f],
    coarse_count: int,
    other_flat: bool,
    other_buffer: wp.array[wp.vec2f],
    other_count: int,
) -> tuple[bool, int, IncrementalPlaneTracker]:
    """Recover a convex mesh's flat supporting face from mesh topology and write it into ``target_buffer``."""
    tracker = IncrementalPlaneTracker()
    found, plane_normal, plane_point = _find_convex_mesh_supporting_plane(geom, local_dir, local_anchor)
    if not found:
        return False, coarse_count, tracker

    coplanar_count, more_than_5, indices, local_tx, local_ty = _collect_coplanar_face_indices(
        geom, plane_normal, plane_point
    )
    if coplanar_count < 3:
        return False, coarse_count, tracker

    # Check the preservation guard BEFORE overwriting target_buffer using the certified face plane
    # transformed into A's frame (no extra scratch buffer needed).
    if other_flat:
        plane_tracker_check = IncrementalPlaneTracker()
        plane_tracker_check.normal = wp.quat_rotate(rotation, plane_normal)
        plane_tracker_check.reference_point = wp.quat_rotate(rotation, plane_point) + translation
        plane_tracker_check.largest_area_sq = 1.0
        anchor_2d = wp.vec2(wp.dot(tangent_x, anchor - center), wp.dot(tangent_y, anchor - center))
        if coarse_has_face_and_off_plane_inside(
            plane_tracker_check,
            coarse_points,
            target_buffer,
            coarse_count,
            anchor,
            anchor_2d,
            other_buffer,
            other_count,
        ):
            return False, coarse_count, tracker

    scratch = wp.zeros(shape=(5,), dtype=wp.vec2f)
    count, tracker = _project_coplanar_face_to_buffer(
        geom,
        coplanar_count,
        more_than_5,
        indices,
        local_tx,
        local_ty,
        rotation,
        translation,
        center,
        tangent_x,
        tangent_y,
        scratch,
    )
    if count < 3 or tracker.largest_area_sq <= 0.0 or not contact_feature_supports_anchor(tracker, anchor):
        return False, coarse_count, tracker
    for i in range(count):
        target_buffer[i] = scratch[i]
    return True, count, tracker


def create_build_manifold(
    support_func: Any,
    writer_func: Any,
    post_process_contact: Any,
    _support_funcs: Any = None,
    face_clip: bool = False,
):
    """
    Factory function to create manifold generation functions with a specific support mapping function.

    This factory creates two related functions for multi-contact manifold generation:
    - build_manifold_core: The core implementation that uses preallocated buffers
    - build_manifold: The main entry point that handles buffer allocation and result extraction

    Args:
        support_func: Support mapping function for shapes that takes
                     (geometry, direction, data_provider) and returns a support point
        writer_func: Function to write contact data (signature: (ContactData, writer_data) -> None)
        post_process_contact: Function to post-process contact data
        face_clip: Bit mask of face-clipped manifolds. ``FACE_CLIP_CONVEX`` (or ``True``) builds box/plane
            versus convex-mesh manifolds by clipping the hull's contact patch against the box or plane reference
            face; ``FACE_CLIP_BOX`` builds box versus box manifolds from one box's whole incident face. Pairs the
            faces do not explain fall back to perturbed support mapping.

    Returns:
        build_manifold function that generates up to 5 contact points between two shapes
        using perturbed support mapping and polygon clipping.
    """

    @wp.func
    def contact_plane_is_supporting(geom: Any, direction: wp.vec3, plane_d: float, provider: Any) -> bool:
        """Certify a fitted feature plane against the complete shape."""
        query = geom
        if not _has_verified_hull(query, provider):
            query.shape_index = -1
        point = support_func(query, direction, provider)
        offset = wp.dot(direction, point) + plane_d
        return offset * offset <= EPS * EPS * wp.length_sq(direction)

    @wp.func
    def feature_plane_is_supporting(
        geom: Any,
        projector: BodyProjector,
        normal: wp.vec3,
        on_b: bool,
        relative_orientation_b: wp.quat,
        relative_position_b: wp.vec3,
        provider: Any,
    ) -> bool:
        """Orient an A-local feature plane outward and certify it in the shape's frame."""
        direction = projector.normal
        plane_d = projector.plane_d
        alignment = wp.dot(direction, normal)
        if (on_b and alignment > 0.0) or (not on_b and alignment < 0.0):
            direction = -direction
            plane_d = -plane_d
        if on_b:
            plane_d += wp.dot(direction, relative_position_b)
            direction = wp.quat_rotate_inv(relative_orientation_b, direction)
        return contact_plane_is_supporting(geom, direction, plane_d, provider)

    if _support_funcs is not None:
        _support_map_b = _support_funcs[0]
    else:
        _support_map_b = create_support_map_function(support_func)[0]

    @wp.func
    def support_contact_feature(geom: Any, direction: wp.vec3, normal: wp.vec3, data_provider: Any) -> wp.vec3:
        """Sample a feature without widening an axial shape's supporting line."""
        point = support_func(geom, direction, data_provider)
        is_line_side = geom.shape_type == int(GeoType.CAPSULE) or (
            geom.shape_type == int(GeoType.CYLINDER) and geom.scale[2] == 0.0
        )
        if is_line_side and wp.abs(normal[2]) < SIN_TILT_ANGLE:
            # The perturbed directions reach both ends of the side, also for
            # nearly parallel axes and GJK/MPR normal error. Radial
            # perturbations must not turn a side segment into a polygon.
            radial = wp.normalize(wp.vec3(normal[0], normal[1], 0.0)) * geom.scale[0]
            point[0] = radial[0]
            point[1] = radial[1]
            # A zero axial perturbation must choose an endpoint as well.
            point[2] = geom.scale[1] if direction[2] >= 0.0 else -geom.scale[1]
        return point

    @wp.func
    def edge_spans_witness(
        start: wp.vec2,
        end: wp.vec2,
        deepest_depth: float,
        deepest_center: wp.vec3,
        tangent_x: wp.vec3,
        tangent_y: wp.vec3,
        projector_a: BodyProjector,
        projector_b: BodyProjector,
        normal: wp.vec3,
    ) -> bool:
        """Check whether an interior edge point reproduces the deepest center and depth."""
        edge = end - start
        length_sq = wp.length_sq(edge)
        along = -wp.dot(start, edge)
        cross = start[0] * edge[1] - start[1] * edge[0]
        # The tangent plane is centered at the deepest witness. Measure lateral
        # error relative to the length of the candidate support edge.
        if along <= 0.0 or along >= length_sq or cross * cross > 1.0e-8 * length_sq * length_sq:
            return False
        # Projection onto either supporting plane is affine along the edge.
        tangent_point = start + (along / length_sq) * edge
        point = deepest_center + tangent_point[0] * tangent_x + tangent_point[1] * tangent_y
        point_a = body_projector_project(projector_a, point, normal)
        point_b = body_projector_project(projector_b, point, normal)
        center_error = 0.5 * (point_a + point_b) - deepest_center
        depth_error = wp.dot(point_b - point_a, normal) - deepest_depth
        return wp.length_sq(center_error) <= 1.0e-8 * length_sq and depth_error * depth_error <= 1.0e-10 * length_sq

    @wp.func
    def extract_4_point_contact_manifolds(
        m_a: wp.array[wp.vec2],
        m_a_count: int,
        m_b: wp.array[wp.vec2],
        m_b_count: int,
        normal_local: wp.vec3,
        cross_vector_1: wp.vec3,
        cross_vector_2: wp.vec3,
        center_local: wp.vec3,
        projector_a: BodyProjector,
        projector_b: BodyProjector,
        orientation_a: wp.quat,
        position_a_world: wp.vec3,
        normal_world: wp.vec3,
        writer_data: Any,
        contact_template: Any,
        geom_a: Any,
        geom_b: Any,
        position_a: wp.vec3,
        position_b: wp.vec3,
        quaternion_a: wp.quat,
        quaternion_b: wp.quat,
        deepest_depth: float,
    ) -> tuple[int, bool]:
        """
        Extract up to 4 contact points from two convex contact polygons and write them immediately.

        All intermediate work (clipping, projectors) operates in shape A's local frame.
        Final contact points are transformed to world space before writing.

        Args:
            m_a: Contact polygon vertices for shape A (2D contact plane space, up to 5 points).
            m_a_count: Number of vertices in polygon A.
            m_b: Contact polygon vertices for shape B (2D contact plane space, up to 5 points, space for 10).
            m_b_count: Number of vertices in polygon B.
            normal_local: Collision normal in A-local frame.
            cross_vector_1: First tangent vector in A-local frame.
            cross_vector_2: Second tangent vector in A-local frame.
            center_local: Center point for back-projection in A-local frame.
            projector_a: Body projector for shape A (in A-local frame).
            projector_b: Body projector for shape B (in A-local frame).
            orientation_a: World orientation of shape A (for final transform).
            position_a_world: World position of shape A (for final transform).
            normal_world: Contact normal in world space (for output).
            writer_data: Data structure for contact writer.
            contact_template: Pre-packed ContactData with static fields.
            geom_a: Geometry data for shape A.
            geom_b: Geometry data for shape B.
            position_a: World position of shape A (for post_process_contact).
            position_b: World position of shape B (for post_process_contact).
            quaternion_a: Orientation of shape A (for post_process_contact).
            quaternion_b: Orientation of shape B (for post_process_contact).

        Returns:
            Number of clipped points written (0-4) and whether the deepest witness is still needed.
        """

        normal_dot = wp.abs(wp.dot(projector_a.normal, projector_b.normal))

        # Clipping wide, slightly tilted faces leaves sliver polygons whose
        # extra vertices turn line contacts into poorly supported manifolds
        # and destabilize resting stacks. Limit merging by half the estimated
        # input feature width (with an EPS floor) so thin faces keep both sides.
        # Small overlaps of wide faces can collapse entirely within the cap;
        # these intentionally fall back to the single deepest contact.
        merge_distance = wp.clamp(
            0.5 * wp.min(polygon_width(m_a, m_a_count), polygon_width(m_b, m_b_count)),
            EPS,
            MAX_CLIP_VERTEX_MERGE_DISTANCE,
        )

        redundant = bool(False)
        loop_count = trim_all_in_place(
            m_a,
            m_a_count,
            m_b,
            m_b_count,
            line_side_radius(geom_a, m_a_count, contact_template.radius_eff_a),
            line_side_radius(geom_b, m_b_count, contact_template.radius_eff_b),
        )

        loop_count = remove_zero_length_edges(m_b, loop_count, merge_distance)

        if loop_count > 1:
            result = wp.vec4i()
            if loop_count > 4:
                result = approx_max_quadrilateral_area_with_calipers(m_b, loop_count)
                loop_count = 4
            else:
                result = wp.vec4i(0, 1, 2, 3)

            check_witness = (
                should_include_deepest_contact(normal_dot)
                and (geom_a.shape_type == int(GeoType.BOX) or geom_a.shape_type == int(GeoType.CONVEX_MESH))
                and (geom_b.shape_type == int(GeoType.BOX) or geom_b.shape_type == int(GeoType.CONVEX_MESH))
            )

            # Store which clipped endpoints penetrate without keeping projected points
            # live across the contact writer. Each bit corresponds to a polygon vertex.
            penetrating_mask = int(0)
            for i in range(loop_count):
                ia = int(result[i])

                # Back-project from 2D to 3D in A-local frame
                p_local = m_b[ia].x * cross_vector_1 + m_b[ia].y * cross_vector_2 + center_local

                a = body_projector_project(projector_a, p_local, normal_local)
                b = body_projector_project(projector_b, p_local, normal_local)
                contact_point_local = 0.5 * (a + b)
                signed_distance = wp.dot(b - a, normal_local)

                # Match both surface points at the same tolerance used to sample
                # support vertices. Outside the static gap, distinct points can
                # have different approach velocities and need separate checks.
                if check_witness and not redundant:
                    delta = contact_point_local - center_local
                    offset = 0.5 * (signed_distance - deepest_depth) * normal_local
                    separation = wp.min(signed_distance, deepest_depth) - (
                        contact_template.margin_a + contact_template.margin_b
                    )
                    if (
                        wp.length_sq(delta - offset) <= EPS * EPS
                        and wp.length_sq(delta + offset) <= EPS * EPS
                        and separation <= contact_template.gap_sum
                    ):
                        # Rounding can put the two depths on opposite sides of
                        # the gap. Write the deeper one in the clipped slot.
                        if deepest_depth < signed_distance:
                            contact_point_local = center_local
                            signed_distance = deepest_depth
                        redundant = True

                # Transform from A-local to world space
                contact_point_world = wp.quat_rotate(orientation_a, contact_point_local) + position_a_world

                contact_data = contact_template
                contact_data.contact_point_center = contact_point_world
                contact_data.contact_normal_a_to_b = normal_world
                contact_data.contact_distance = signed_distance
                contact_data.sort_sub_key = (contact_template.sort_sub_key << 3) | i

                contact_data = post_process_contact(
                    contact_data, geom_a, position_a, quaternion_a, geom_b, position_b, quaternion_b
                )
                penetrating_mask |= int(contact_separation(contact_data) <= 0.0) << i
                writer_func(contact_data, writer_data, -1)

            # Two penetrating endpoints are required to support the deepest point.
            if check_witness and not redundant and (penetrating_mask & (penetrating_mask - 1)) != 0:
                for i in range(loop_count):
                    j = (i + 1) % loop_count
                    if (penetrating_mask & (1 << i)) != 0 and (penetrating_mask & (1 << j)) != 0:
                        if edge_spans_witness(
                            m_b[int(result[i])],
                            m_b[int(result[j])],
                            deepest_depth,
                            center_local,
                            cross_vector_1,
                            cross_vector_2,
                            projector_a,
                            projector_b,
                            normal_local,
                        ):
                            redundant = True
                            break
        else:
            normal_dot = 0.0
            loop_count = 0

        return loop_count, should_include_deepest_contact(normal_dot) and not redundant

    @wp.func
    def build_face_clip_manifold(
        geom_a: Any,
        geom_b: Any,
        orientation_a: wp.quat,
        position_a_world: wp.vec3,
        relative_orientation_b: wp.quat,
        relative_position_b: wp.vec3,
        p_a: wp.vec3,
        p_b: wp.vec3,
        normal: wp.vec3,
        writer_data: Any,
        contact_template: ContactData,
    ) -> int:
        """Write up to 4 contacts from the convex mesh B's patch clipped to box or plane A's reference face.

        Writes nothing and returns 0 when the reference face does not explain the MPR/GJK contact.
        """
        valid, face_normal, axis_u, axis_v, face_offset, half_u, half_v = face_clip_reference_face(geom_a, normal)
        if not valid:
            return 0

        depth_max = contact_template.gap_sum + contact_template.margin_a + contact_template.margin_b
        offset = wp.vec3(
            wp.dot(relative_position_b, axis_u),
            wp.dot(relative_position_b, axis_v),
            wp.dot(relative_position_b, face_normal) - face_offset,
        )
        mesh = wp.mesh_get(unpack_mesh_ptr(geom_b.auxiliary))
        polygon = wp.zeros(shape=(FACE_CLIP_POLYGON_CAPACITY,), dtype=wp.vec3f)
        scratch = wp.zeros(shape=(FACE_CLIP_POLYGON_CAPACITY,), dtype=wp.vec3f)
        count, plane_normal, plane_point = face_clip_incident_face(
            mesh.points,
            mesh.indices,
            geom_b.scale,
            wp.quat_rotate_inv(relative_orientation_b, axis_u),
            wp.quat_rotate_inv(relative_orientation_b, axis_v),
            wp.quat_rotate_inv(relative_orientation_b, face_normal),
            offset,
            scratch,
            polygon,
        )
        count = face_clip_side(polygon, count, scratch, 0, 1.0, half_u)
        count = face_clip_side(scratch, count, polygon, 0, -1.0, half_u)
        count = face_clip_side(polygon, count, scratch, 1, 1.0, half_v)
        count = face_clip_side(scratch, count, polygon, 1, -1.0, half_v)
        if count < 0:
            return 0
        clipped_count = face_clip_side(polygon, count, scratch, 2, 1.0, depth_max)
        if clipped_count < 0:
            # Face vertices lie within the coplanarity tolerance, so their depths can cross the gap plane many
            # times; flattening them onto the incident plane makes the depth clip add at most one vertex.
            if wp.abs(plane_normal[2]) <= FACE_CLIP_MIN_PLANE_DEPTH_SLOPE:
                return 0
            for i in range(count):
                p = polygon[i]
                depth = (
                    plane_point[2]
                    - (plane_normal[0] * (p[0] - plane_point[0]) + plane_normal[1] * (p[1] - plane_point[1]))
                    / plane_normal[2]
                )
                polygon[i] = wp.vec3(p[0], p[1], depth)
            clipped_count = face_clip_side(polygon, count, scratch, 2, 1.0, depth_max)
            if clipped_count < 0:
                return 0
        count = clipped_count

        # Reduce to the deepest point, the farthest point, then the largest triangle and quadrilateral.
        chosen = wp.zeros(shape=(4,), dtype=wp.vec3f)
        chosen_count = int(0)
        for i in range(count):
            if chosen_count == 0 or scratch[i][2] < chosen[0][2]:
                chosen[0] = scratch[i]
                chosen_count = 1
        if chosen_count == 0 or chosen[0][2] > wp.dot(p_b - p_a, normal) + FACE_CLIP_DEPTH_TOLERANCE:
            return 0

        p0 = chosen[0]
        best_dist_sq = float(FACE_CLIP_MERGE_DISTANCE_SQ)
        for i in range(count):
            du = scratch[i][0] - p0[0]
            dv = scratch[i][1] - p0[1]
            dist_sq = du * du + dv * dv
            if dist_sq > best_dist_sq:
                best_dist_sq = dist_sq
                chosen[1] = scratch[i]
                chosen_count = 2
        if chosen_count == 2:
            eu = chosen[1][0] - p0[0]
            ev = chosen[1][1] - p0[1]
            best_area = float(FACE_CLIP_MIN_DOUBLE_AREA)
            side = float(0.0)
            for i in range(count):
                area = eu * (scratch[i][1] - p0[1]) - ev * (scratch[i][0] - p0[0])
                if wp.abs(area) > best_area:
                    best_area = wp.abs(area)
                    side = wp.sign(area)
                    chosen[2] = scratch[i]
                    chosen_count = 3
            if chosen_count == 3:
                best_area = float(FACE_CLIP_MIN_DOUBLE_AREA)
                for i in range(count):
                    area = -side * (eu * (scratch[i][1] - p0[1]) - ev * (scratch[i][0] - p0[0]))
                    if area > best_area:
                        best_area = area
                        chosen[3] = scratch[i]
                        chosen_count = 4

        normal_world = wp.quat_rotate(orientation_a, face_normal)
        position_b_ws = wp.quat_rotate(orientation_a, relative_position_b) + position_a_world
        quaternion_b_ws = orientation_a * relative_orientation_b
        for slot in range(chosen_count):
            point = chosen[slot]
            center_local = point[0] * axis_u + point[1] * axis_v + (face_offset + 0.5 * point[2]) * face_normal
            contact_data = contact_template
            contact_data.contact_point_center = wp.quat_rotate(orientation_a, center_local) + position_a_world
            contact_data.contact_normal_a_to_b = normal_world
            contact_data.contact_distance = point[2]
            contact_data.sort_sub_key = (contact_template.sort_sub_key << 3) | slot
            contact_data = post_process_contact(
                contact_data, geom_a, position_a_world, orientation_a, geom_b, position_b_ws, quaternion_b_ws
            )
            writer_func(contact_data, writer_data, -1)
        return chosen_count

    @wp.func
    def build_box_face_clip_manifold(
        geom_a: Any,
        geom_b: Any,
        orientation_a: wp.quat,
        position_a_world: wp.vec3,
        relative_orientation_b: wp.quat,
        relative_position_b: wp.vec3,
        p_a: wp.vec3,
        p_b: wp.vec3,
        normal: wp.vec3,
        writer_data: Any,
        contact_template: ContactData,
    ) -> int:
        """Write up to 4 contacts of two boxes: one box's incident face clipped to the other's reference face.

        The reference face is the face, of either box, most parallel to the contact normal; the incident face is
        the other box's face most anti-parallel to it. Every clipped incident point within the contact gap is a
        candidate, so a tilted box gets the corners of its whole near face, not only the corner GJK/MPR found.
        Works in A's frame. Writes nothing and returns 0 when no face is within the face-clip angle of the normal.
        """
        ha = geom_a.scale
        hb = geom_b.scale
        # A's best face
        ka = int(2)
        if wp.abs(normal[0]) >= wp.abs(normal[1]) and wp.abs(normal[0]) >= wp.abs(normal[2]):
            ka = 0
        elif wp.abs(normal[1]) >= wp.abs(normal[2]):
            ka = 1
        align_a = wp.abs(normal[ka])
        # B's axes in A's frame and its best face
        b0 = wp.quat_rotate(relative_orientation_b, wp.vec3(1.0, 0.0, 0.0))
        b1 = wp.quat_rotate(relative_orientation_b, wp.vec3(0.0, 1.0, 0.0))
        b2 = wp.quat_rotate(relative_orientation_b, wp.vec3(0.0, 0.0, 1.0))
        d0 = wp.dot(normal, b0)
        d1 = wp.dot(normal, b1)
        d2 = wp.dot(normal, b2)
        kb = int(2)
        if wp.abs(d0) >= wp.abs(d1) and wp.abs(d0) >= wp.abs(d2):
            kb = 0
        elif wp.abs(d1) >= wp.abs(d2):
            kb = 1
        align_b = wp.max(wp.abs(d0), wp.max(wp.abs(d1), wp.abs(d2)))
        ref_on_a = align_a >= align_b
        if wp.max(align_a, align_b) < COS_FACE_CLIP_MAX_ANGLE:
            return 0

        # Reference frame: face normal f (outward from the reference box, toward the other box), face centre c,
        # in-plane axes u, v and half extents; incident box centre, axes and half extents.
        f = wp.vec3(0.0)
        c = wp.vec3(0.0)
        u = wp.vec3(0.0)
        v = wp.vec3(0.0)
        hu = float(0.0)
        hv = float(0.0)
        ic = wp.vec3(0.0)
        i0 = wp.vec3(1.0, 0.0, 0.0)
        i1 = wp.vec3(0.0, 1.0, 0.0)
        i2 = wp.vec3(0.0, 0.0, 1.0)
        ih = hb
        if ref_on_a:
            sgn = wp.sign(normal[ka])
            f = wp.vec3(0.0)
            f[ka] = sgn
            ku = (ka + 1) % 3
            kv = (ka + 2) % 3
            u = wp.vec3(0.0)
            u[ku] = 1.0
            v = wp.vec3(0.0)
            v[kv] = 1.0
            hu = ha[ku]
            hv = ha[kv]
            c = f * ha[ka]
            ic = relative_position_b
            i0 = b0
            i1 = b1
            i2 = b2
            ih = hb
        else:
            dk = d2
            bk = b2
            bu = b0
            bv = b1
            hu = hb[0]
            hv = hb[1]
            hk = hb[2]
            if kb == 0:
                dk = d0
                bk = b0
                bu = b1
                bv = b2
                hu = hb[1]
                hv = hb[2]
                hk = hb[0]
            elif kb == 1:
                dk = d1
                bk = b1
                bu = b2
                bv = b0
                hu = hb[2]
                hv = hb[0]
                hk = hb[1]
            # B's face toward A: outward normal opposite to the A-to-B normal
            f = -wp.sign(dk) * bk
            u = bu
            v = bv
            c = relative_position_b + f * hk
            ic = wp.vec3(0.0)
            ih = ha

        # Incident face: the incident box's face most anti-parallel to f.
        e0 = wp.dot(f, i0)
        e1 = wp.dot(f, i1)
        e2 = wp.dot(f, i2)
        n_in = i2
        t1 = i0
        t2 = i1
        hn = ih[2]
        h1 = ih[0]
        h2 = ih[1]
        en = e2
        if wp.abs(e0) >= wp.abs(e1) and wp.abs(e0) >= wp.abs(e2):
            n_in = i0
            t1 = i1
            t2 = i2
            hn = ih[0]
            h1 = ih[1]
            h2 = ih[2]
            en = e0
        elif wp.abs(e1) >= wp.abs(e2):
            n_in = i1
            t1 = i2
            t2 = i0
            hn = ih[1]
            h1 = ih[2]
            h2 = ih[0]
            en = e1
        face_center = ic - wp.sign(en) * n_in * hn
        polygon = wp.zeros(shape=(FACE_CLIP_POLYGON_CAPACITY,), dtype=wp.vec3f)
        scratch = wp.zeros(shape=(FACE_CLIP_POLYGON_CAPACITY,), dtype=wp.vec3f)
        for corner in range(4):
            s1 = 1.0
            s2 = 1.0
            if corner == 1 or corner == 2:
                s1 = -1.0
            if corner >= 2:
                s2 = -1.0
            q = face_center + s1 * h1 * t1 + s2 * h2 * t2 - c
            polygon[corner] = wp.vec3(wp.dot(q, u), wp.dot(q, v), wp.dot(q, f))
        count = int(4)
        count = face_clip_side(polygon, count, scratch, 0, 1.0, hu)
        count = face_clip_side(scratch, count, polygon, 0, -1.0, hu)
        count = face_clip_side(polygon, count, scratch, 1, 1.0, hv)
        count = face_clip_side(scratch, count, polygon, 1, -1.0, hv)
        if count <= 0:
            return 0
        depth_max = contact_template.gap_sum + contact_template.margin_a + contact_template.margin_b
        count = face_clip_side(polygon, count, scratch, 2, 1.0, depth_max)
        if count <= 0:
            return 0

        # Reduce to the deepest point, the farthest point, then the largest triangle and quadrilateral.
        chosen = wp.zeros(shape=(4,), dtype=wp.vec3f)
        chosen_count = int(0)
        for i in range(count):
            if chosen_count == 0 or scratch[i][2] < chosen[0][2]:
                chosen[0] = scratch[i]
                chosen_count = 1
        if chosen[0][2] > wp.dot(p_b - p_a, normal) + FACE_CLIP_DEPTH_TOLERANCE:
            return 0
        p0 = chosen[0]
        best_dist_sq = float(FACE_CLIP_MERGE_DISTANCE_SQ)
        for i in range(count):
            du = scratch[i][0] - p0[0]
            dv = scratch[i][1] - p0[1]
            dist_sq = du * du + dv * dv
            if dist_sq > best_dist_sq:
                best_dist_sq = dist_sq
                chosen[1] = scratch[i]
                chosen_count = 2
        if chosen_count == 2:
            eu = chosen[1][0] - p0[0]
            ev = chosen[1][1] - p0[1]
            best_area = float(FACE_CLIP_MIN_DOUBLE_AREA)
            side = float(0.0)
            for i in range(count):
                area = eu * (scratch[i][1] - p0[1]) - ev * (scratch[i][0] - p0[0])
                if wp.abs(area) > best_area:
                    best_area = wp.abs(area)
                    side = wp.sign(area)
                    chosen[2] = scratch[i]
                    chosen_count = 3
            if chosen_count == 3:
                best_area = float(FACE_CLIP_MIN_DOUBLE_AREA)
                for i in range(count):
                    area = -side * (eu * (scratch[i][1] - p0[1]) - ev * (scratch[i][0] - p0[0]))
                    if area > best_area:
                        best_area = area
                        chosen[3] = scratch[i]
                        chosen_count = 4

        normal_ab = f
        if not ref_on_a:
            normal_ab = -f
        normal_world = wp.quat_rotate(orientation_a, normal_ab)
        position_b_ws = wp.quat_rotate(orientation_a, relative_position_b) + position_a_world
        quaternion_b_ws = orientation_a * relative_orientation_b
        for slot in range(chosen_count):
            point = chosen[slot]
            center_local = c + point[0] * u + point[1] * v + 0.5 * point[2] * f
            contact_data = contact_template
            contact_data.contact_point_center = wp.quat_rotate(orientation_a, center_local) + position_a_world
            contact_data.contact_normal_a_to_b = normal_world
            contact_data.contact_distance = point[2]
            contact_data.sort_sub_key = (contact_template.sort_sub_key << 3) | slot
            contact_data = post_process_contact(
                contact_data, geom_a, position_a_world, orientation_a, geom_b, position_b_ws, quaternion_b_ws
            )
            writer_func(contact_data, writer_data, -1)
        return chosen_count

    @wp.func
    def write_vertex_face_contacts(
        vertex_points: _SamplePoints,
        vertex_polygon: wp.array[wp.vec2],
        vertex_count: int,
        vertex_anchor: wp.vec3,
        vertex_on_a: bool,
        face_projector: BodyProjector,
        face_points: wp.array[wp.vec2],
        face_count: int,
        normal_local: wp.vec3,
        orientation_a: wp.quat,
        position_a_world: wp.vec3,
        normal_world: wp.vec3,
        writer_data: Any,
        contact_template: Any,
        geom_a: Any,
        geom_b: Any,
        position_a: wp.vec3,
        position_b: wp.vec3,
        quaternion_a: wp.quat,
        quaternion_b: wp.quat,
    ) -> int:
        """
        Write contacts between the sampled support points of a non-planar feature and a verified face.

        Each sampled support point lies on its shape's surface. Its projection along the contact
        normal onto the face plane lies on the face when it falls inside the face's sampled
        polygon, so both witnesses stay on their surfaces and each depth is exact. Submit
        at most four samples to the writer, which applies its contact gap policy, skipping
        the deepest witness, which the caller writes.

        Args:
            vertex_points: Sampled support points of the non-planar feature in A-local frame.
            vertex_polygon: Support samples projected into the contact plane.
            vertex_count: Number of valid rows in ``vertex_points``.
            vertex_anchor: Deepest witness on the non-planar shape in A-local frame.
            vertex_on_a: True when the non-planar feature belongs to shape A.
            face_projector: Plane of the verified face in A-local frame.
            face_points: Face samples projected into the contact plane.
            face_count: Number of valid rows in ``face_points``.
            normal_local: Contact normal from A to B in A-local frame.
            orientation_a: Rotation from A-local frame to world frame.
            position_a_world: Origin of A-local frame in world coordinates.
            normal_world: Contact normal from A to B in world frame.
            writer_data: Output buffers and contact admission policy data.
            contact_template: Pair metadata shared by all candidate contacts.
            geom_a: Geometry of shape A.
            geom_b: Geometry of shape B.
            position_a: World position of shape A for contact postprocessing.
            position_b: World position of shape B for contact postprocessing.
            quaternion_a: World orientation of shape A for contact postprocessing.
            quaternion_b: World orientation of shape B for contact postprocessing.

        Returns:
            Number of contact candidates submitted to the writer (0-4).
        """
        distances = _SampleDistances()
        candidates = int(0)
        for i in range(5):
            distances[i] = 1.0e30
            if i < vertex_count:
                vertex = vertex_points[i]
                if wp.length_sq(vertex - vertex_anchor) > EPS * EPS and point_in_contact_polygon(
                    vertex_polygon[i], face_points, face_count
                ):
                    on_face = body_projector_project(face_projector, vertex, normal_local)
                    signed_distance = wp.dot(on_face - vertex, normal_local)
                    if not vertex_on_a:
                        signed_distance = -signed_distance
                    distances[i] = signed_distance
                    candidates += 1
        # Keep the four deepest candidates; the writer applies gap filtering.
        if candidates > 4:
            shallowest = int(0)
            for i in range(1, 5):
                if distances[i] > distances[shallowest]:
                    shallowest = i
            distances[shallowest] = 1.0e30
        written = int(0)
        for i in range(5):
            if distances[i] < 1.0e30:
                vertex = vertex_points[i]
                on_face = body_projector_project(face_projector, vertex, normal_local)
                contact_point_local = 0.5 * (vertex + on_face)
                contact_point_world = wp.quat_rotate(orientation_a, contact_point_local) + position_a_world

                contact_data = contact_template
                contact_data.contact_point_center = contact_point_world
                contact_data.contact_normal_a_to_b = normal_world
                contact_data.contact_distance = distances[i]
                contact_data.sort_sub_key = (contact_template.sort_sub_key << 3) | written

                contact_data = post_process_contact(
                    contact_data, geom_a, position_a, quaternion_a, geom_b, position_b, quaternion_b
                )
                writer_func(contact_data, writer_data, -1)
                written += 1
        return written

    @wp.func
    def build_manifold(
        geom_a: Any,
        geom_b: Any,
        orientation_a: wp.quat,
        position_a_world: wp.vec3,
        relative_orientation_b: wp.quat,
        relative_position_b: wp.vec3,
        p_a: wp.vec3,
        p_b: wp.vec3,
        normal: wp.vec3,
        data_provider: Any,
        writer_data: Any,
        contact_template: ContactData,
    ) -> int:
        """
        Build a contact manifold between two convex shapes and write contacts directly.

        All intermediate work operates in shape A's local frame to avoid redundant
        quaternion transforms. Final contact points are transformed to world space
        before writing.

        Args:
            geom_a: Geometry data for the first shape.
            geom_b: Geometry data for the second shape.
            orientation_a: World orientation of shape A (for final world-space transform).
            position_a_world: World position of shape A (for final world-space transform).
            relative_orientation_b: Orientation of B relative to A.
            relative_position_b: Position of B relative to A (in A-local frame).
            p_a: Anchor contact point on shape A in A-local frame (from GJK/MPR).
            p_b: Anchor contact point on shape B in A-local frame (from GJK/MPR).
            normal: Contact normal in A-local frame pointing from A to B.
            data_provider: Support mapping data provider for shape queries.
            writer_data: Data structure for contact writer.
            contact_template: Pre-packed ContactData with static fields.

        Returns:
            Number of valid contact points written (0-5).
        """
        if wp.static(bool(int(face_clip) & FACE_CLIP_BOX)):
            if geom_a.shape_type == int(GeoType.BOX) and geom_b.shape_type == int(GeoType.BOX):
                box_count = build_box_face_clip_manifold(
                    geom_a,
                    geom_b,
                    orientation_a,
                    position_a_world,
                    relative_orientation_b,
                    relative_position_b,
                    p_a,
                    p_b,
                    normal,
                    writer_data,
                    contact_template,
                )
                if box_count > 0:
                    return box_count
        if wp.static(bool(int(face_clip) & FACE_CLIP_CONVEX)):
            if (
                geom_a.shape_type == int(GeoType.BOX) or geom_a.shape_type == int(GeoType.PLANE)
            ) and geom_b.shape_type == int(GeoType.CONVEX_MESH):
                face_clip_count = build_face_clip_manifold(
                    geom_a,
                    geom_b,
                    orientation_a,
                    position_a_world,
                    relative_orientation_b,
                    relative_position_b,
                    p_a,
                    p_b,
                    normal,
                    writer_data,
                    contact_template,
                )
                if face_clip_count > 0:
                    return face_clip_count

        a_count = int(0)
        b_count = int(0)

        feature_normal_a = normal
        if (
            geom_a.shape_type == int(GeoType.CYLINDER)
            and geom_b.shape_type == int(GeoType.CYLINDER)
            and geom_a.scale[2] == 0.0
            and geom_b.scale[2] == 0.0
        ):
            axis_b = wp.quat_rotate(relative_orientation_b, wp.vec3(0.0, 0.0, 1.0))
            radial_offset = wp.vec3(relative_position_b[0], relative_position_b[1], 0.0)
            if (
                axis_b[0] * axis_b[0] + axis_b[1] * axis_b[1] <= 1.0e-12
                and wp.abs(relative_position_b[2]) < geom_a.scale[1] + geom_b.scale[1]
                and wp.length_sq(radial_offset) > 1.0e-20
            ):
                radial_normal = wp.normalize(radial_offset)
                if wp.dot(normal, radial_normal) >= COS_TILT_ANGLE:
                    # Parallel cylinder sides support exact axial lines. Their
                    # feature type must not depend on GJK/MPR normal error.
                    feature_normal_a = radial_normal

        # Orthonormal basis from the collision normal (in A-local frame).
        tangent_a, tangent_b = orthonormal_basis(normal)

        plane_tracker_a = IncrementalPlaneTracker()
        plane_tracker_b = IncrementalPlaneTracker()
        points_a = _SamplePoints()
        points_b = _SamplePoints()
        planar_a = has_planar_contact_feature(geom_a)
        planar_b = has_planar_contact_feature(geom_b)

        center = 0.5 * (p_a + p_b)

        # Allocate buffers: 5 for A, up to 10 for B (5 + clipping headroom)
        b_buffer = wp.zeros(shape=(10,), dtype=wp.vec2f)
        a_buffer = wp.array(ptr=b_buffer.ptr + wp.uint64(5 * 8), shape=(5,), dtype=wp.vec2f)

        # --- Step 1: Find Contact Polygons using Perturbed Support Mapping ---
        # Shape A: support_func returns points in A-local frame directly, no quat_rotate needed.
        # Shape B: pre-transform basis to B-local, then transform results back to A-local.
        local_normal_b = wp.quat_rotate_inv(relative_orientation_b, -normal)
        local_feature_normal_b = wp.quat_rotate_inv(relative_orientation_b, -feature_normal_a)
        local_ta_b = wp.quat_rotate_inv(relative_orientation_b, -tangent_a)
        local_tb_b = wp.quat_rotate_inv(relative_orientation_b, -tangent_b)

        for e in range(5):
            c = PENT_COS_0
            s = PENT_SIN_0
            if e == 1:
                c = PENT_COS_1
                s = PENT_SIN_1
            elif e == 2:
                c = PENT_COS_2
                s = PENT_SIN_2
            elif e == 3:
                c = PENT_COS_3
                s = PENT_SIN_3
            elif e == 4:
                c = PENT_COS_4
                s = PENT_SIN_4

            cos_tilt = COS_TILT_ANGLE
            c_sin = c * SIN_TILT_ANGLE
            s_sin = s * SIN_TILT_ANGLE

            # Shape A: direction and result both in A-local frame, zero quaternion ops.
            dir_a = normal * cos_tilt + c_sin * tangent_a + s_sin * tangent_b
            pt_a_3d = support_contact_feature(geom_a, dir_a, feature_normal_a, data_provider)
            projected_a = pt_a_3d - center
            pt_a_2d = wp.vec2(wp.dot(tangent_a, projected_a), wp.dot(tangent_b, projected_a))
            a_count, was_added_a = add_contact_feature_point(a_buffer, points_a, a_count, pt_a_2d, pt_a_3d, EPS)
            if was_added_a:
                points_a[a_count - 1] = pt_a_3d
                plane_tracker_a = update_incremental_plane_tracker(plane_tracker_a, pt_a_3d, a_count - 1, planar_a)

            # Shape B: direction in B-local, result transformed to A-local.
            local_dir_b = local_normal_b * cos_tilt + c_sin * local_ta_b + s_sin * local_tb_b
            pt_b_local = support_contact_feature(geom_b, local_dir_b, local_feature_normal_b, data_provider)
            pt_b_3d = wp.quat_rotate(relative_orientation_b, pt_b_local) + relative_position_b
            projected_b = pt_b_3d - center
            pt_b_2d = wp.vec2(wp.dot(tangent_a, projected_b), wp.dot(tangent_b, projected_b))
            b_count, was_added_b = add_contact_feature_point(b_buffer, points_b, b_count, pt_b_2d, pt_b_3d, EPS)
            if was_added_b:
                points_b[b_count - 1] = pt_b_3d
                plane_tracker_b = update_incremental_plane_tracker(plane_tracker_b, pt_b_3d, b_count - 1, planar_b)

        # World-space normal (computed once for all output contacts)
        normal_world = wp.quat_rotate(orientation_a, normal)

        # World-space positions/orientations for post_process_contact
        position_a_ws = position_a_world
        position_b_ws = wp.quat_rotate(orientation_a, relative_position_b) + position_a_world
        quaternion_a_ws = orientation_a
        quaternion_b_ws = orientation_a * relative_orientation_b

        feature_a_flat = not planar_a or contact_feature_supports_anchor(plane_tracker_a, p_a)
        feature_b_flat = not planar_b or contact_feature_supports_anchor(plane_tracker_b, p_b)
        coarse_a_flat = feature_a_flat
        coarse_b_flat = feature_b_flat
        if geom_b.shape_type == int(GeoType.CONVEX_MESH) and not coarse_b_flat:
            local_anchor_b = wp.quat_rotate_inv(relative_orientation_b, p_b - relative_position_b)
            b_view = wp.array(ptr=b_buffer.ptr, shape=(5,), dtype=wp.vec2f)
            recovered_b, new_b_count, new_b_tracker = recover_convex_mesh_supporting_face(
                geom_b,
                local_normal_b,
                local_anchor_b,
                p_b,
                relative_orientation_b,
                relative_position_b,
                center,
                tangent_a,
                tangent_b,
                points_b,
                b_view,
                b_count,
                coarse_a_flat,
                a_buffer,
                a_count,
            )
            if recovered_b:
                b_count = new_b_count
                plane_tracker_b = new_b_tracker
                feature_b_flat = True
        if geom_a.shape_type == int(GeoType.CONVEX_MESH) and not coarse_a_flat:
            b_view = wp.array(ptr=b_buffer.ptr, shape=(5,), dtype=wp.vec2f)
            recovered_a, new_a_count, new_a_tracker = recover_convex_mesh_supporting_face(
                geom_a,
                normal,
                p_a,
                p_a,
                wp.quat_identity(),
                wp.vec3(0.0),
                center,
                tangent_a,
                tangent_b,
                points_a,
                a_buffer,
                a_count,
                coarse_b_flat,
                b_view,
                b_count,
            )
            if recovered_a:
                a_count = new_a_count
                plane_tracker_a = new_a_tracker
                feature_a_flat = True
        if a_count < 2 or b_count < 2 or not feature_a_flat or not feature_b_flat:
            count_out = 0
            include_deepest = True
            # A tessellated feature that is not flat to EPS can still rest on a
            # verified face. Its sampled support points then give exact
            # vertex-face contacts instead of a single deepest contact.
            if planar_a and planar_b and feature_a_flat != feature_b_flat:
                face_on_b = feature_b_flat
                vertex_points = points_a
                vertex_polygon = a_buffer
                vertex_count = a_count
                vertex_anchor = p_a
                face_points = wp.array(ptr=b_buffer.ptr, shape=(5,), dtype=wp.vec2)
                face_count = b_count
                face_tracker = plane_tracker_b
                face_anchor = p_b
                if not face_on_b:
                    vertex_points = points_b
                    vertex_polygon = wp.array(ptr=b_buffer.ptr, shape=(5,), dtype=wp.vec2)
                    vertex_count = b_count
                    vertex_anchor = p_b
                    face_points = a_buffer
                    face_count = a_count
                    face_tracker = plane_tracker_a
                    face_anchor = p_a
                if face_tracker.largest_area_sq > 0.0:
                    face_projector = BodyProjector()
                    face_projector.normal = face_tracker.normal * (1.0 / wp.sqrt(face_tracker.largest_area_sq))
                    face_projector.plane_d = -wp.dot(face_anchor, face_projector.normal)
                    face_supported = not excess_normal_deviation(normal, face_projector.normal)
                    if face_supported:
                        # Certify the face plane against the complete shape, as for manifolds.
                        if face_on_b:
                            face_supported = feature_plane_is_supporting(
                                geom_b,
                                face_projector,
                                normal,
                                True,
                                relative_orientation_b,
                                relative_position_b,
                                data_provider,
                            )
                        else:
                            face_supported = feature_plane_is_supporting(
                                geom_a,
                                face_projector,
                                normal,
                                False,
                                relative_orientation_b,
                                relative_position_b,
                                data_provider,
                            )
                    if face_supported:
                        count_out = write_vertex_face_contacts(
                            vertex_points,
                            vertex_polygon,
                            vertex_count,
                            vertex_anchor,
                            face_on_b,
                            face_projector,
                            face_points,
                            face_count,
                            normal,
                            orientation_a,
                            position_a_world,
                            normal_world,
                            writer_data,
                            contact_template,
                            geom_a,
                            geom_b,
                            position_a_ws,
                            position_b_ws,
                            quaternion_a_ws,
                            quaternion_b_ws,
                        )
        else:
            if geom_a.shape_type == int(GeoType.CONVEX_MESH) and a_count > 2:
                plane_tracker_a, a_count = _recover_support_edge(
                    plane_tracker_a, a_buffer, points_a, a_count, p_a, normal
                )
            if geom_b.shape_type == int(GeoType.CONVEX_MESH) and b_count > 2:
                plane_tracker_b, b_count = _recover_support_edge(
                    plane_tracker_b, b_buffer, points_b, b_count, p_b, -normal
                )
            projector_a, projector_b = create_body_projectors(plane_tracker_a, p_a, plane_tracker_b, p_b, normal)

            aligned_a = not excess_normal_deviation(normal, projector_a.normal)
            valid_a = aligned_a
            aligned_b = not excess_normal_deviation(normal, projector_b.normal)
            valid_b = aligned_b
            # The collision normal certifies parallel planes through witnesses.
            # Line projectors use sampled midpoints, so they also need a bound.
            if (
                valid_a
                and planar_a
                and (plane_tracker_a.largest_area_sq == 0.0 or wp.length_sq(wp.cross(normal, projector_a.normal)) > 0.0)
            ):
                valid_a = feature_plane_is_supporting(
                    geom_a, projector_a, normal, False, relative_orientation_b, relative_position_b, data_provider
                )
            if (
                valid_b
                and planar_b
                and (plane_tracker_b.largest_area_sq == 0.0 or wp.length_sq(wp.cross(normal, projector_b.normal)) > 0.0)
            ):
                valid_b = feature_plane_is_supporting(
                    geom_b, projector_b, normal, True, relative_orientation_b, relative_position_b, data_provider
                )
            # A convex mesh's coarse samples can all land on a shallow bevel whose plane passes
            # through an edge witness yet fails the supporting-plane check.
            # Retry only for an original plane within the sampling tilt. A line has no fitted
            # bevel plane, and a nonplanar sample has already gone through recovery.
            if (
                not valid_a
                and aligned_a
                and coarse_a_flat
                and plane_tracker_a.largest_area_sq > 0.0
                and geom_a.shape_type == int(GeoType.CONVEX_MESH)
            ):
                b_view = wp.array(ptr=b_buffer.ptr, shape=(5,), dtype=wp.vec2f)
                recovered_a, new_a_count, new_a_tracker = recover_convex_mesh_supporting_face(
                    geom_a,
                    normal,
                    p_a,
                    p_a,
                    wp.quat_identity(),
                    wp.vec3(0.0),
                    center,
                    tangent_a,
                    tangent_b,
                    points_a,
                    a_buffer,
                    a_count,
                    valid_b,
                    b_view,
                    b_count,
                )
                if recovered_a:
                    a_count = new_a_count
                    plane_tracker_a = new_a_tracker
                    projector_a, projector_b = create_body_projectors(
                        plane_tracker_a, p_a, plane_tracker_b, p_b, normal
                    )
                    valid_a = not excess_normal_deviation(normal, projector_a.normal)
            if (
                not valid_b
                and aligned_b
                and coarse_b_flat
                and plane_tracker_b.largest_area_sq > 0.0
                and geom_b.shape_type == int(GeoType.CONVEX_MESH)
            ):
                local_anchor_b = wp.quat_rotate_inv(relative_orientation_b, p_b - relative_position_b)
                b_view = wp.array(ptr=b_buffer.ptr, shape=(5,), dtype=wp.vec2f)
                recovered_b, new_b_count, new_b_tracker = recover_convex_mesh_supporting_face(
                    geom_b,
                    local_normal_b,
                    local_anchor_b,
                    p_b,
                    relative_orientation_b,
                    relative_position_b,
                    center,
                    tangent_a,
                    tangent_b,
                    points_b,
                    b_view,
                    b_count,
                    valid_a,
                    a_buffer,
                    a_count,
                )
                if recovered_b:
                    b_count = new_b_count
                    plane_tracker_b = new_b_tracker
                    projector_a, projector_b = create_body_projectors(
                        plane_tracker_a, p_a, plane_tracker_b, p_b, normal
                    )
                    valid_b = not excess_normal_deviation(normal, projector_b.normal)
            valid_planes = valid_a and valid_b
            if not valid_planes:
                count_out = 0
                include_deepest = True
            else:
                num_manifold_points, include_deepest = extract_4_point_contact_manifolds(
                    a_buffer,
                    a_count,
                    b_buffer,
                    b_count,
                    normal,
                    tangent_a,
                    tangent_b,
                    center,
                    projector_a,
                    projector_b,
                    orientation_a,
                    position_a_world,
                    normal_world,
                    writer_data,
                    contact_template,
                    geom_a,
                    geom_b,
                    position_a_ws,
                    position_b_ws,
                    quaternion_a_ws,
                    quaternion_b_ws,
                    wp.dot(p_b - p_a, normal),
                )
                count_out = wp.min(num_manifold_points, 4)

        if include_deepest or count_out == 0:
            deepest_center_local = 0.5 * (p_a + p_b)
            deepest_signed_distance = wp.dot(p_b - p_a, normal)

            deepest_center_world = wp.quat_rotate(orientation_a, deepest_center_local) + position_a_world

            contact_data = contact_template
            contact_data.contact_point_center = deepest_center_world
            contact_data.contact_normal_a_to_b = normal_world
            contact_data.contact_distance = deepest_signed_distance
            contact_data.sort_sub_key = (contact_template.sort_sub_key << 3) | count_out

            contact_data = post_process_contact(
                contact_data, geom_a, position_a_ws, quaternion_a_ws, geom_b, position_b_ws, quaternion_b_ws
            )
            writer_func(contact_data, writer_data, -1)

            count_out += 1

        return count_out

    return build_manifold

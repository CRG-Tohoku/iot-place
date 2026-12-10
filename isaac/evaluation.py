from util import *

# Matrix-based metrics for the offline placement run.  The camera-dict metrics
# below re-render the scene; these work straight off the visibility matrix.
from selection_core import evaluate_selection, per_gauge_table  # noqa: F401

# -----------------------------------------------------------------------------
# Evaluation Metrics
# -----------------------------------------------------------------------------

def create_marker_from_points(points):
    for ind, point in enumerate(points):
        create_marker_at_position(Gf.Vec3d([point[0],point[1],point[2]]), ind)

def compute_total_coverage(
    selected_cameras,
    depth_annot_1,
    semantics_annot_data,
    rep,
    change_cam_rotation_position,
    get_camera_intrinsics,
    compute_visible_surface_area,
):
    """Return coverage metrics for a list of cameras."""
    total_covered_targets = set()
    total_covered_area = 0

    camera_prim_path = "/Replicator/Camera_Xform/Camera"
    fx, fy = get_camera_intrinsics(camera_prim_path, 640, 480)

    # Compute coverage for each camera using the cached intrinsics
    for camera in selected_cameras:
        # Get the camera's visible targets and surface area
        visible_targets = camera['visible_targets']
        camera_primX_path = "/Replicator/Camera_Xform"
        change_cam_rotation_position(camera_primX_path, camera['camera'])
        rep.orchestrator.step()
        
        # Retrieve depth and semantic data to compute surface area
        depth_image = depth_annot_1.get_data()
        semantics_data = semantics_annot_data.get_data()
        segmentation_image = semantics_data["data"]
        visible_surface_area = compute_visible_surface_area(
            segmentation_image,
            depth_image,
            3,
            fx,
            fy,
        )

        # Update total coverage
        total_covered_targets.update(visible_targets)
        total_covered_area += visible_surface_area

    return {
        "total_covered_targets": total_covered_targets,
        "total_covered_area": total_covered_area
    }




def calculate_coverage_rate(selected_cameras, total_targets):
    """Return percentage of gauges covered by ``selected_cameras``."""
    covered = set()
    for cam in selected_cameras:
        covered.update(cam["visible_targets"])
    if not total_targets:
        return 0.0
    return (len(covered) / len(total_targets)) * 100


def calculate_redundancy_index(selected_cameras, target_meshes):
    """Return average number of cameras covering each gauge."""
    if not target_meshes:
        return 0.0
    counts = {t: 0 for t in target_meshes}
    for cam in selected_cameras:
        for t in cam["visible_targets"]:
            if t in counts:
                counts[t] += 1
    return sum(counts.values()) / len(target_meshes)


def calculate_resolution_adequacy(selected_cameras, required_resolution=720):
    """Return mean ratio of camera resolution to ``required_resolution``."""
    if not selected_cameras:
        return 0.0
    ratios = []
    for cam in selected_cameras:
        res = cam.get("camera", {}).get("resolution", required_resolution)
        ratios.append(res / required_resolution)
    return sum(ratios) / len(ratios)


def compute_computational_efficiency(duration, iterations):
    """Return (time per iteration, total time)."""
    if iterations:
        return duration / iterations, duration
    return duration, duration


def calculate_robustness(coverage_rates):
    """Return variance of ``coverage_rates`` as robustness metric."""
    if not coverage_rates or len(coverage_rates) < 2:
        return 0.0
    return float(np.var(coverage_rates))
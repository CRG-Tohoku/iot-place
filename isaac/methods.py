from util import *

# Matrix-based selectors live in ``selection_core`` so they can run without Isaac
# Sim.  They previously took six renderer arguments (depth_annot_1,
# semantics_annot_data, rep, change_cam_rotation_position, get_camera_intrinsics,
# compute_visible_surface_area) that none of them ever read; they now take a
# SelectionContext instead, carrying the variables gauge_exp_4 actually has.
from selection_core import (  # noqa: F401
    SelectionContext,
    SELECTORS,
    evaluate_selection,
    hybrid_metaheuristic,
    latin_hypercube_sampling,
    lh_rpso,
    objective,
    objective_components,
    per_gauge_table,
    repair_distinct_positions,
    select_greedy_composite,
    select_random,
    select_top_coverage,
    solve_set_cover_greedy,
)


def pso_algorithm(
    visibility_results,
    max_cameras_to_place,
    min_camera_distance,
    depth_annot_1,
    semantics_annot_data,
    rep,
    change_cam_rotation_position,
    get_camera_intrinsics,
    compute_visible_surface_area,
    swarm_size=20,
    num_iterations=50,
    w=0.5,
    c1=1.5,
    c2=1.5,
):
    """Particle swarm optimization camera placement."""
    # Initialize particle positions (camera configurations) and velocities
    swarm = [
        {
            "position": random.sample(visibility_results, max_cameras_to_place),
            "velocity": [random.choice(visibility_results) for _ in range(max_cameras_to_place)],
            "best_position": None,
            "best_fitness": -1
        }
        for _ in range(swarm_size)
    ]
    
    # Global best across all particles
    global_best_position = None
    global_best_fitness = -1

    for _ in range(num_iterations):
        for particle in swarm:
            # Evaluate the fitness of each particle's position
            fitness = evaluate_fitness(
                particle["position"],
                depth_annot_1,
                semantics_annot_data,
                rep,
                change_cam_rotation_position,
                get_camera_intrinsics,
                compute_visible_surface_area,
            )

            # Update the particle's personal best if the current position is better
            if fitness > particle["best_fitness"]:
                particle["best_fitness"] = fitness
                particle["best_position"] = particle["position"]

            # Update the global best if this particle's best is better than the global best
            if fitness > global_best_fitness:
                global_best_fitness = fitness
                global_best_position = particle["position"]

        # Update velocity and position of each particle
        for particle in swarm:
            new_position = []

            for i in range(max_cameras_to_place):
                # Choose a random new configuration based on global and personal bests
                if random.random() < w:  # Inertia (retain current position)
                    new_position.append(particle["position"][i])
                elif random.random() < c1:  # Cognitive component (move toward personal best)
                    new_position.append(random.choice(particle["best_position"]))
                else:  # Social component (move toward global best)
                    new_position.append(random.choice(global_best_position))

            # Update the position with the new configurations
            particle["position"] = new_position

    # Return the best configuration found
    selected_cameras = [camera for camera in global_best_position]
    return selected_cameras


import random



def evaluate_fitness(
    configuration,
    depth_annot_1,
    semantics_annot_data,
    rep,
    change_cam_rotation_position,
    get_camera_intrinsics,
    compute_visible_surface_area,
):
    """Return a fitness value for a configuration of cameras."""
    covered_targets = set()
    fitness_score = 0
    max_new_coverage_area = 0

    for result in configuration:
        visible_targets = result['visible_targets']
        new_coverage = len(visible_targets | covered_targets) - len(covered_targets)

        # If there's new coverage, compute the visible surface area
        if new_coverage > 0:
            camera = result['camera']
            camera_primX_path = "/Replicator/Camera_Xform"
            change_cam_rotation_position(camera_primX_path, camera)
            rep.orchestrator.step()
            
            # Retrieve depth and semantic data to compute surface area
            depth_image = depth_annot_1.get_data()
            semantics_data = semantics_annot_data.get_data()
            camera_prim_path = "/Replicator/Camera_Xform/Camera"
            segmentation_image = semantics_data["data"]
            fx, fy = get_camera_intrinsics(
                camera_prim_path,
                segmentation_image.shape[1],
                segmentation_image.shape[0],
            )
            visible_surface_area = compute_visible_surface_area(
                segmentation_image,
                depth_image,
                3,
                fx,
                fy,
            )
            
            # Add the surface area contribution to the fitness score
            fitness_score += new_coverage + visible_surface_area
            covered_targets.update(visible_targets)
            
            # Track the highest coverage area for comparison
            max_new_coverage_area = max(max_new_coverage_area, visible_surface_area)

    return fitness_score

def mutate(configuration, visibility_results):
    """Randomly replace one camera in a configuration."""
    index = random.randint(0, len(configuration) - 1)
    configuration[index] = random.choice(visibility_results)
    return configuration

# Genetic Algorithm parameters
def genetic_alg(
    visibility_results,
    max_cameras_to_place,
    min_camera_distance,
    depth_annot_1,
    semantics_annot_data,
    rep,
    change_cam_rotation_position,
    get_camera_intrinsics,
    compute_visible_surface_area,
    population_size=20,
    num_generations=50,
    mutation_rate=0.1,
):
    """Genetic algorithm for camera placement."""
    # Initialize a population of camera configurations
    population = [random.sample(visibility_results, max_cameras_to_place) for _ in range(population_size)]

    for generation in range(num_generations):
        # Evaluate fitness of each configuration
        fitness_scores = [
            (
                evaluate_fitness(
                    config,
                    depth_annot_1,
                    semantics_annot_data,
                    rep,
                    change_cam_rotation_position,
                    get_camera_intrinsics,
                    compute_visible_surface_area,
                ),
                config,
            )
            for config in population
        ]
        fitness_scores.sort(reverse=True, key=lambda x: x[0])

        # Select top half of configurations to act as parents
        parents = [config for _, config in fitness_scores[:population_size // 2]]

        # Create new population through crossover and mutation
        new_population = []

        for _ in range(population_size):
            # Select two random parents
            parent1, parent2 = random.sample(parents, 2)

            # Crossover: create a new configuration with cameras from both parents
            split = random.randint(1, max_cameras_to_place - 1)
            child = parent1[:split] + parent2[split:]

            # Mutation
            if random.random() < mutation_rate:
                child = mutate(child, visibility_results)

            new_population.append(child)

        population = new_population

    # Select the best configuration from the final generation
    best_configuration = max(
        population,
        key=lambda config: evaluate_fitness(
            config,
            depth_annot_1,
            semantics_annot_data,
            rep,
            change_cam_rotation_position,
            get_camera_intrinsics,
            compute_visible_surface_area,
        ),
    )
    selected_cameras = [camera for camera in best_configuration]
    return selected_cameras


def greedy_alg(visibility_results, max_cameras_to_place, min_camera_distance, depth_annot_1, semantics_annot_data, rep, change_cam_rotation_position, get_camera_intrinsics, compute_visible_surface_area):
    """Greedy selection based on incremental coverage."""
    covered_targets = set()
    selected_cameras = []
    while len(selected_cameras) < max_cameras_to_place:
        best_camera = None
        max_new_coverage = 0
        max_new_coverage_area = 0 

        for result in visibility_results:
            camera = result['camera']
            visible_targets = result['visible_targets']
            # print(visible_targets)
            
            # Skip cameras that don't provide new coverage
            new_coverage = len(visible_targets | covered_targets) - len(covered_targets)
            if new_coverage == 0:
                continue

            # Check if camera is too close to any already placed camera
            # too_close = False
            # for placed_camera in selected_cameras:
            #     dist = distance_between_points(camera['position'], placed_camera['camera']['position'])
            #     if dist < min_camera_distance:
            #         too_close = True
            #         break
            # if too_close:
            #     continue

            # Select the camera with the maximum new coverage
            if new_coverage > max_new_coverage:
                camera_primX_path = "/Replicator/Camera_Xform"
                change_cam_rotation_position(camera_primX_path, camera)
                rep.orchestrator.step()
                depth_image = depth_annot_1.get_data()
                semantics_data = semantics_annot_data.get_data()
                camera_prim_path = "/Replicator/Camera_Xform/Camera"
                # print(camera)
                # print(depth_image)
                segmentation_image = semantics_data["data"]
                fx, fy = get_camera_intrinsics(
                    camera_prim_path,
                    segmentation_image.shape[1],
                    segmentation_image.shape[0],
                )
                visible_surface_area = compute_visible_surface_area(
                    segmentation_image,
                    depth_image,
                    3,
                    fx,
                    fy,
                )
                # print(visible_surface_area)
                if visible_surface_area > 0:
                    max_new_coverage_area = visible_surface_area
                    max_new_coverage = new_coverage
                    best_camera = result
            elif new_coverage == max_new_coverage:
                # # Get the camera
                # print("Got to cam", new_coverage)
                camera_primX_path = "/Replicator/Camera_Xform"
                change_cam_rotation_position(camera_primX_path, camera)
                rep.orchestrator.step()
                depth_image = depth_annot_1.get_data()
                semantics_data = semantics_annot_data.get_data()
                camera_prim_path = "/Replicator/Camera_Xform/Camera"
                # print(camera)
                # print(depth_image)
                segmentation_image = semantics_data["data"]
                fx, fy = get_camera_intrinsics(
                    camera_prim_path,
                    segmentation_image.shape[1],
                    segmentation_image.shape[0],
                )
                visible_surface_area = compute_visible_surface_area(
                    segmentation_image,
                    depth_image,
                    3,
                    fx,
                    fy,
                )
                # print(visible_surface_area)
                if visible_surface_area > max_new_coverage_area:
                    max_new_coverage_area = visible_surface_area
                    best_camera = result

        if best_camera is None:
            break  # No more suitable cameras

        # Add the best camera to the selected list
        selected_cameras.append(best_camera)
        covered_targets.update(best_camera['visible_targets'])

        # Remove cameras that cannot provide additional coverage
        visibility_results = [res for res in visibility_results if res['camera'] != best_camera['camera']]
    return selected_cameras


def random_alg(visibility_results, max_cameras_to_place, *_):
    """Select cameras randomly.

    Parameters are kept for API compatibility but only ``visibility_results``
    and ``max_cameras_to_place`` are used.
    """
    count = min(max_cameras_to_place, len(visibility_results))
    return random.sample(visibility_results, count)


def top_coverage_alg(visibility_results, max_cameras_to_place, min_camera_distance,
                    depth_annot_1,
                    semantics_annot_data,
                    rep,
                    change_cam_rotation_position,
                    get_camera_intrinsics,
                    compute_visible_surface_area,*_):
    """Select cameras greedily based on coverage size only."""
    sorted_results = sorted(
        visibility_results,
        key=lambda r: len(r["visible_targets"]),
        reverse=True,
    )
    selected = []
    covered = set()
    for result in sorted_results:
        if len(selected) >= max_cameras_to_place:
            break
        new_targets = result["visible_targets"] - covered
        if not new_targets:
            continue
        selected.append(result)
        covered.update(new_targets)
    return selected
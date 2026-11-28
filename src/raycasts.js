import * as THREE from 'three';

// right, left, up, down
const DIRECTIONS = [new THREE.Vector2(1, 0), new THREE.Vector2(-1, 0), new THREE.Vector2(0, 1), new THREE.Vector2(0, -1)];
const MAX_DISTANCE = 20;


// distance from the center of the sphere to the nearest wall, floor, or other sphere in each direction
export function get_raycasts(sphere, spheres, engine)
{
    let distances = [
        engine.max_x - sphere.position.x,
        sphere.position.x - engine.min_x,
        MAX_DISTANCE, // there is no ceiling
        sphere.position.y - engine.min_y,
    ];

    for (let d = 0; d < DIRECTIONS.length; d++)
    {
        for (const other of spheres)
            if (other !== sphere)
                distances[d] = Math.min(distances[d], distance_to_sphere(sphere.position, DIRECTIONS[d], other));

        distances[d] = THREE.MathUtils.clamp(distances[d], 0, MAX_DISTANCE);
    }

    return distances;
}


function distance_to_sphere(origin, direction, sphere)
{
    let to_center = sphere.position.clone().sub(origin);
    let along_ray = to_center.dot(direction);
    let off_ray_squared = to_center.lengthSq() - along_ray * along_ray;
    let radius_squared = sphere.radius * sphere.radius;

    if (to_center.lengthSq() < radius_squared)
        return 0; // the ray starts inside it

    if (along_ray < 0 || off_ray_squared > radius_squared)
        return Infinity; // it's behind the ray or the ray misses it

    return along_ray - Math.sqrt(radius_squared - off_ray_squared);
}

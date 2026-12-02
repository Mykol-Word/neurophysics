import { get_raycasts } from './raycasts.js';

// should match training/ball_model.py
export const MAX_NEIGHBORS = 6;
export const NEIGHBOR_GAP = 1.0; // balls closer than this can hit each other within a step
export const RAY_REACH = 3;      // nothing further than this can be reached in one step
export const BALL_SIZE = 11;
export const NEIGHBOR_SIZE = 12;
export const NUM_INPUTS = BALL_SIZE + MAX_NEIGHBORS * NEIGHBOR_SIZE;

const EMPTY_NEIGHBOR = new Array(NEIGHBOR_SIZE).fill(0);


// ball: vx, vy, radius, mass, bounciness, ray right, ray left, ray up, ray down, gravity, friction
// then each neighbor: relative x, y, vx, vy, gap, own radius, mass, bounciness, its radius, mass, bounciness, 1
// empty neighbor slots are all 0, the last 1 tells the model the neighbor is real
// no x or y, the floor is flat so only the distances from the rays and neighbors matter, not where the ball is
export function get_model_inputs(sphere, spheres, engine)
{
    let inputs = [sphere.velocity.x, sphere.velocity.y, sphere.radius, sphere.mass, sphere.bounciness];

    // a far wall looks the same as no wall, so the model can't react to walls it can't touch yet
    let rays = get_raycasts(sphere, spheres, engine).map(ray => Math.min(ray, RAY_REACH));
    inputs.push(...rays, engine.gravity, engine.friction);

    let neighbors = get_neighbors(sphere, spheres);
    for (let n = 0; n < MAX_NEIGHBORS; n++)
        inputs.push(...(n < neighbors.length ? neighbor_inputs(sphere, neighbors[n]) : EMPTY_NEIGHBOR));

    return inputs;
}


// the closest balls within NEIGHBOR_GAP, closest first
export function get_neighbors(sphere, spheres)
{
    let neighbors = [];
    for (const other of spheres)
        if (other !== sphere && gap_between(sphere, other) < NEIGHBOR_GAP)
            neighbors.push(other);

    neighbors.sort((a, b) => gap_between(sphere, a) - gap_between(sphere, b));

    return neighbors.slice(0, MAX_NEIGHBORS);
}


// space between the surfaces of two balls, negative if they overlap
export function gap_between(sphere_A, sphere_B)
{
    return sphere_A.position.distanceTo(sphere_B.position) - sphere_A.radius - sphere_B.radius;
}


function neighbor_inputs(sphere, other)
{
    return [
        other.position.x - sphere.position.x,
        other.position.y - sphere.position.y,
        other.velocity.x - sphere.velocity.x,
        other.velocity.y - sphere.velocity.y,
        gap_between(sphere, other),
        sphere.radius, sphere.mass, sphere.bounciness,
        other.radius, other.mass, other.bounciness,
        1,
    ];
}

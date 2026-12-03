import { get_raycasts } from './raycasts.js';

// should match training/ball_model.py
export const MAX_NEIGHBORS = 6;
export const NEIGHBOR_GAP = 1.0; // balls closer than this can hit each other within a step
export const RAY_REACH = 3;      // nothing further than this can be reached in one step
export const BALL_SIZE = 11;
export const NEIGHBOR_SIZE = 12;
export const NUM_INPUTS = BALL_SIZE + MAX_NEIGHBORS * NEIGHBOR_SIZE;

const EMPTY_NEIGHBOR = new Array(NEIGHBOR_SIZE).fill(0);


// ball: vx, vy, radius, mass, bounciness, ray right, left, up, down, gravity, friction
// neighbor: relative x, y, vx, vy, gap, own radius, mass, bounciness, its radius, mass, bounciness, is real
export function get_model_inputs(sphere, spheres, engine)
{
    let rays = get_raycasts(sphere, spheres, engine).map(ray => Math.min(ray, RAY_REACH));
    let inputs = [sphere.velocity.x, sphere.velocity.y, sphere.radius, sphere.mass, sphere.bounciness,
                  ...rays, engine.gravity, engine.friction];

    let neighbors = get_neighbors(sphere, spheres);
    for (let n = 0; n < MAX_NEIGHBORS; n++)
        inputs.push(...(n < neighbors.length ? neighbor_inputs(sphere, neighbors[n]) : EMPTY_NEIGHBOR));

    return inputs;
}


// the closest balls within NEIGHBOR_GAP, closest first
export function get_neighbors(sphere, spheres)
{
    return spheres
        .filter(other => other !== sphere)
        .map(other => ({ other, gap: gap_between(sphere, other) }))
        .filter(({ gap }) => gap < NEIGHBOR_GAP)
        .sort((a, b) => a.gap - b.gap)
        .slice(0, MAX_NEIGHBORS)
        .map(({ other }) => other);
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

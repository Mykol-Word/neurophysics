import * as fs from 'fs';
import * as THREE from 'three';
import { Sphere } from '../src/sphere.js';
import { Engine } from '../src/engine.js';
import { get_raycasts } from '../src/raycasts.js';

const NUM_SCENES = 6000;
const STEPS_PER_SCENE = 120;
const TEST_SCENE_EVERY = 10;
const TRAIN_ROWS_PER_GROUP = 10000;
const TEST_ROWS_PER_GROUP = 1000;

const MIN_RADIUS = 0.3;
const MAX_RADIUS = 1.2;
const MIN_MASS = 1;
const MAX_MASS = 10;
const MIN_BOUNCINESS = 0.1;
const MAX_BOUNCINESS = 1;

const HZ = 60;
const MIN_Y = -6.5;
const FLOOR_WIDTH = 20;
const DEFAULT_GRAVITY = -0.0681;
const MAX_FRICTION = 0.0005;

const MAX_BALLS = 30;
const SPAWN_HEIGHT = 15;
const MAX_START_SPEED = 0.075;

// click scenes copy the real sim where balls are added one at a time at rest
const CLICK_SCENE_CHANCE = 0.5;
const CLICK_SCENE_STEPS = 600;
const CLICK_CHANCE = 0.05;

const PERTURB_CHANCE = 0.25;
const POSITION_NOISE = 0.3;
const VELOCITY_NOISE = 0.01;

const PAIR_DISTANCE = 2 * MAX_RADIUS + 1.7; 
const NEAR_GAP = 0.5;
const BORDER_CLOSE = 0.000001;
const NO_BALL = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];


function random_engine()
{
    let gravity = DEFAULT_GRAVITY * THREE.MathUtils.randFloat(0.25, 2);
    let friction = THREE.MathUtils.randFloat(0, MAX_FRICTION);

    return new Engine(gravity, HZ, friction, 0, MIN_Y, -FLOOR_WIDTH / 2, FLOOR_WIDTH / 2);
}


function random_sphere(spawn_width, spawn_height, max_speed)
{
    let radius = THREE.MathUtils.randFloat(MIN_RADIUS, MAX_RADIUS);
    let mass = THREE.MathUtils.randFloat(MIN_MASS, MAX_MASS);
    let bounciness = THREE.MathUtils.randFloat(MIN_BOUNCINESS, MAX_BOUNCINESS);

    let x = THREE.MathUtils.randFloat(-spawn_width / 2 + radius, spawn_width / 2 - radius);
    let y = THREE.MathUtils.randFloat(MIN_Y + radius, MIN_Y + spawn_height);

    let sphere = new Sphere(x, y, radius, mass, bounciness);

    let angle = THREE.MathUtils.randFloat(0, 2 * Math.PI);
    let speed = THREE.MathUtils.randFloat(0, max_speed);
    sphere.velocity.set(Math.cos(angle) * speed, Math.sin(angle) * speed);

    return sphere;
}


function random_scene()
{
    let spheres = [];
    let num_balls = THREE.MathUtils.randInt(2, MAX_BALLS);

    // a random sized spawn box makes some scenes crowded and some spread out
    let spawn_width = FLOOR_WIDTH * THREE.MathUtils.randFloat(0.2, 1);
    let spawn_height = SPAWN_HEIGHT * THREE.MathUtils.randFloat(0.2, 1);
    let start_speed = THREE.MathUtils.randFloat(0, MAX_START_SPEED);

    for (let i = 0; i < num_balls; i++)
        spheres.push(random_sphere(spawn_width, spawn_height, start_speed));

    return spheres;
}


// pushes every ball a random amount so some end up a bit inside each other or the floor and walls
// like they do when the neural engine is a little off
function perturb(spheres)
{
    let strength = THREE.MathUtils.randFloat(0, 1);

    for (const sphere of spheres)
    {
        sphere.position.x += THREE.MathUtils.randFloat(-1, 1) * POSITION_NOISE * strength;
        sphere.position.y += THREE.MathUtils.randFloat(-1, 1) * POSITION_NOISE * strength;
        sphere.velocity.x += THREE.MathUtils.randFloat(-1, 1) * VELOCITY_NOISE * strength;
        sphere.velocity.y += THREE.MathUtils.randFloat(-1, 1) * VELOCITY_NOISE * strength;
    }
}


function ball_inputs(sphere, spheres, engine)
{
    let state = [sphere.position.x, sphere.position.y, sphere.velocity.x, sphere.velocity.y, sphere.radius, sphere.mass, sphere.bounciness];

    return state.concat(get_raycasts(sphere, spheres, engine));
}


function velocity_of(sphere)
{
    return [sphere.velocity.x, sphere.velocity.y];
}


// inputs then outputs, in the order listed in model.py
function make_row(A_before, B_before, relative, engine, A_after, B_after)
{
    let settings = [engine.gravity, engine.friction];

    return A_before.concat(B_before, relative, settings, A_after, B_after);
}


// the same row flipped left to right, which is just as valid since the walls are the same distance from the center
function mirror_row(row)
{
    let mirrored = row.slice();

    let x_columns = [0, 2, 11, 13, 22, 26, 28]; // A.x, A.vx, B.x, B.vx, relative_x, A.vx after, B.vx after
    for (const column of x_columns)
        mirrored[column] = -mirrored[column];

    // the right and left rays swap
    mirrored[7] = row[8];
    mirrored[8] = row[7];
    mirrored[18] = row[19];
    mirrored[19] = row[18];

    return mirrored;
}


function is_touching(sphere_A, sphere_B)
{
    return sphere_A.position.distanceTo(sphere_B.position) < sphere_A.radius + sphere_B.radius;
}


function count_touching(sphere, spheres)
{
    let count = 0;
    for (const other of spheres)
        if (other !== sphere && is_touching(sphere, other))
            count++;

    return count;
}


function on_floor(sphere)
{
    return sphere.position.y - sphere.radius <= MIN_Y + BORDER_CLOSE;
}


function on_wall(sphere)
{
    return Math.abs(sphere.position.x) + sphere.radius >= FLOOR_WIDTH / 2 - BORDER_CLOSE;
}


function get_group(sphere_A, sphere_B, spheres)
{
    // sphere_B is null for a ball with no other ball within PAIR_DISTANCE
    if (sphere_B === null)
    {
        let other_balls = Math.min(count_touching(sphere_A, spheres), 3);
        return ['alone', other_balls, on_floor(sphere_A), on_wall(sphere_A)].join(',');
    }

    let touching = is_touching(sphere_A, sphere_B);
    let gap = sphere_A.position.distanceTo(sphere_B.position) - sphere_A.radius - sphere_B.radius;
    let near = !touching && gap < NEAR_GAP;

    let other_balls = count_touching(sphere_A, spheres) + count_touching(sphere_B, spheres);
    if (touching)
        other_balls -= 2;
    other_balls = Math.min(other_balls, 3);

    let floor = on_floor(sphere_A) || on_floor(sphere_B);
    let wall = on_wall(sphere_A) || on_wall(sphere_B);

    return ['pair', other_balls, floor, wall, touching, near].join(',');
}


// reservoir sampling keeps a fair random sample of every row the group has seen
function add_row(dataset, group, row)
{
    if (!(group in dataset.groups))
        dataset.groups[group] = { rows: [], num_seen: 0 };

    let sample = dataset.groups[group];
    sample.num_seen++;

    // every group is capped at the same count so no one kind of situation dominates
    if (sample.rows.length < dataset.rows_per_group)
    {
        sample.rows.push(row);
        return;
    }

    let index = THREE.MathUtils.randInt(0, sample.num_seen - 1);
    if (index < dataset.rows_per_group)
        sample.rows[index] = row;
}


// each ball is recorded once with every ball within PAIR_DISTANCE, or once by itself if there are none
function record_step(engine, spheres, dataset)
{
    let perturbed = Math.random() < PERTURB_CHANCE;
    if (perturbed)
        perturb(spheres);

    let before = [];
    for (const sphere of spheres)
        before.push(ball_inputs(sphere, spheres, engine));

    engine.step_once(spheres);

    for (let i = 0; i < spheres.length; i++)
    {
        let sphere_A = spheres[i];
        let has_neighbor = false;

        for (let j = 0; j < spheres.length; j++)
        {
            let sphere_B = spheres[j];
            let relative_x = before[j][0] - before[i][0];
            let relative_y = before[j][1] - before[i][1];

            if (i === j || Math.hypot(relative_x, relative_y) >= PAIR_DISTANCE)
                continue;

            has_neighbor = true;

            let row = make_row(before[i], before[j], [relative_x, relative_y], engine, velocity_of(sphere_A), velocity_of(sphere_B));
            let group = (perturbed ? 'perturbed,' : 'normal,') + get_group(sphere_A, sphere_B, spheres);
            add_row(dataset, group, row);
            add_row(dataset, group, mirror_row(row));
        }

        if (!has_neighbor)
        {
            let row = make_row(before[i], NO_BALL, [0, 0], engine, velocity_of(sphere_A), [0, 0]);
            let group = (perturbed ? 'perturbed,' : 'normal,') + get_group(sphere_A, null, spheres);
            add_row(dataset, group, row);
            add_row(dataset, group, mirror_row(row));
        }
    }
}


function save(dataset, name)
{
    let file = fs.openSync(new URL(`./data/${name}.csv`, import.meta.url), 'w');

    console.log(name);
    for (const group of Object.keys(dataset.groups).sort())
    {
        let sample = dataset.groups[group];
        console.log(`  ${group.padEnd(32)} kept ${sample.rows.length} of ${sample.num_seen}`);

        // written one group at a time since the whole file is too big for one string
        let lines = [];
        for (const row of sample.rows)
            lines.push(row.map(value => value.toPrecision(7)).join(','));

        fs.writeSync(file, lines.join('\n') + '\n');
    }

    fs.closeSync(file);
}


let train = { groups: {}, rows_per_group: TRAIN_ROWS_PER_GROUP };
let test = { groups: {}, rows_per_group: TEST_ROWS_PER_GROUP };

for (let scene = 0; scene < NUM_SCENES; scene++)
{
    let engine = random_engine();
    let dataset = (scene % TEST_SCENE_EVERY === 0) ? test : train;
    let is_click_scene = Math.random() < CLICK_SCENE_CHANCE;

    let spheres = is_click_scene ? [] : random_scene();
    let num_steps = is_click_scene ? CLICK_SCENE_STEPS : STEPS_PER_SCENE;

    for (let step = 0; step < num_steps; step++)
    {
        if (is_click_scene && spheres.length < MAX_BALLS && Math.random() < CLICK_CHANCE)
            spheres.push(random_sphere(FLOOR_WIDTH, SPAWN_HEIGHT, 0));

        record_step(engine, spheres, dataset);
    }

    if ((scene + 1) % 1000 === 0)
        console.log(`scene ${scene + 1} / ${NUM_SCENES}`);
}

fs.mkdirSync(new URL('./data/', import.meta.url), { recursive: true });
save(train, 'train');
save(test, 'test');

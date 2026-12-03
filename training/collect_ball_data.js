import * as fs from 'fs';
import * as THREE from 'three';
import { Sphere } from '../src/sphere.js';
import { Engine } from '../src/engine.js';
import { get_model_inputs, get_neighbors } from '../src/ball_inputs.js';

const { randFloat, randInt } = THREE.MathUtils;

const NUM_SCENES = 6000;
const TEST_SCENE_EVERY = 10;
const TRAIN_ROWS_PER_GROUP = 8000;
const TEST_ROWS_PER_GROUP = 800;

const MIN_Y = -6.5;
const FLOOR_WIDTH = 20;
const DEFAULT_GRAVITY = -0.0681;
const MAX_FRICTION = 0.0005;

const MAX_BALLS = 30;
const SPAWN_HEIGHT = 15;
const MAX_START_SPEED = 0.075;
const STEPS_PER_SCENE = 120;

// balls added one at a time like clicking in the sim
const CLICK_SCENE_CHANCE = 0.4;
const CLICK_SCENE_STEPS = 600;
const CLICK_CHANCE = 0.05;

// a few balls pushed along the floor, to learn friction and wall bounces
const ROLL_SCENE_CHANCE = 0.2;
const ROLL_SCENE_STEPS = 600;
const MAX_ROLL_BALLS = 6;
const MAX_ROLL_SPEED = 0.01;

// balls pushed a bit inside each other, to learn to recover when the model is off
const PERTURB_CHANCE = 0.25;
const POSITION_NOISE = 0.3;
const VELOCITY_NOISE = 0.01;

// rolling balls and bounces get their own groups so resting balls don't crowd them out
const MOVING_SPEED = 0.0005;
const IMPACT_SPEED = 0.003;
const BORDER_CLOSE = 0.000001;


function random_engine()
{
    let gravity = DEFAULT_GRAVITY * randFloat(0.25, 2);
    return new Engine(gravity, 60, randFloat(0, MAX_FRICTION), 0, MIN_Y, -FLOOR_WIDTH / 2, FLOOR_WIDTH / 2);
}


function random_sphere(spawn_width, spawn_height, max_speed)
{
    let radius = randFloat(0.3, 1.2);
    let x = randFloat(-spawn_width / 2 + radius, spawn_width / 2 - radius);
    let y = randFloat(MIN_Y + radius, MIN_Y + spawn_height);
    let sphere = new Sphere(x, y, radius, randFloat(1, 10), randFloat(0.1, 1));

    let angle = randFloat(0, 2 * Math.PI);
    let speed = randFloat(0, max_speed);
    sphere.velocity.set(Math.cos(angle) * speed, Math.sin(angle) * speed);

    return sphere;
}


// a random sized spawn box makes some scenes crowded and some spread out
function random_scene()
{
    let width = FLOOR_WIDTH * randFloat(0.2, 1);
    let height = SPAWN_HEIGHT * randFloat(0.2, 1);
    let speed = randFloat(0, MAX_START_SPEED);

    return Array.from({ length: randInt(2, MAX_BALLS) }, () => random_sphere(width, height, speed));
}


function rolling_scene()
{
    return Array.from({ length: randInt(1, MAX_ROLL_BALLS) }, () => {
        let sphere = random_sphere(FLOOR_WIDTH, SPAWN_HEIGHT, 0);
        sphere.position.y = MIN_Y + sphere.radius;
        sphere.velocity.x = randFloat(-MAX_ROLL_SPEED, MAX_ROLL_SPEED);
        return sphere;
    });
}


function new_scene()
{
    let pick = Math.random();

    if (pick < CLICK_SCENE_CHANCE)
        return { spheres: [], num_steps: CLICK_SCENE_STEPS, clicks: true };
    if (pick < CLICK_SCENE_CHANCE + ROLL_SCENE_CHANCE)
        return { spheres: rolling_scene(), num_steps: ROLL_SCENE_STEPS, clicks: false };

    return { spheres: random_scene(), num_steps: STEPS_PER_SCENE, clicks: false };
}


function perturb(spheres)
{
    let strength = randFloat(0, 1);

    for (const sphere of spheres)
    {
        sphere.position.x += randFloat(-1, 1) * POSITION_NOISE * strength;
        sphere.position.y += randFloat(-1, 1) * POSITION_NOISE * strength;
        sphere.velocity.x += randFloat(-1, 1) * VELOCITY_NOISE * strength;
        sphere.velocity.y += randFloat(-1, 1) * VELOCITY_NOISE * strength;
    }
}


// neighbors, touching, on floor, on wall, moving
function get_group(sphere, spheres)
{
    let neighbors = get_neighbors(sphere, spheres);
    let touching = neighbors.filter(other => sphere.position.distanceTo(other.position) < sphere.radius + other.radius);
    let on_floor = sphere.position.y - sphere.radius <= MIN_Y + BORDER_CLOSE;
    let on_wall = Math.abs(sphere.position.x) + sphere.radius >= FLOOR_WIDTH / 2 - BORDER_CLOSE;
    let moving = Math.abs(sphere.velocity.x) > MOVING_SPEED;

    return [Math.min(neighbors.length, 3), Math.min(touching.length, 3), on_floor, on_wall, moving].join(',');
}


// the velocity changed by more than gravity alone would change it
function is_impact(engine, start_velocity, velocity)
{
    let kick = velocity.clone().sub(start_velocity);
    kick.y -= engine.gravity * engine.physics_step / 1000;

    return kick.length() > IMPACT_SPEED;
}


// reservoir sampling keeps a fair random sample of up to rows_per_group rows for every group
function add_row(dataset, group, row)
{
    let sample = dataset.groups[group] ??= { rows: [], num_seen: 0 };
    sample.num_seen++;

    if (sample.rows.length < dataset.rows_per_group)
        sample.rows.push(row);
    else
    {
        let index = randInt(0, sample.num_seen - 1);
        if (index < dataset.rows_per_group)
            sample.rows[index] = row;
    }
}


// one row per ball, its inputs then its velocity and how far it moved after the step
function record_step(engine, spheres, dataset)
{
    let perturbed = Math.random() < PERTURB_CHANCE;
    if (perturbed)
        perturb(spheres);

    let inputs = spheres.map(sphere => get_model_inputs(sphere, spheres, engine));
    let groups = spheres.map(sphere => (perturbed ? 'perturbed,' : 'normal,') + get_group(sphere, spheres));
    let start_positions = spheres.map(sphere => sphere.position.clone());
    let start_velocities = spheres.map(sphere => sphere.velocity.clone());

    engine.step_once(spheres);

    spheres.forEach((sphere, i) => {
        let moved = sphere.position.clone().sub(start_positions[i]);
        let row = inputs[i].concat([sphere.velocity.x, sphere.velocity.y, moved.x, moved.y]);
        add_row(dataset, groups[i] + ',' + is_impact(engine, start_velocities[i], sphere.velocity), row);
    });
}


// written one group at a time since the whole file is too big for one string
function save(dataset, name)
{
    let file = fs.openSync(new URL(`./data/${name}.csv`, import.meta.url), 'w');

    console.log(name);
    for (const group of Object.keys(dataset.groups).sort())
    {
        let sample = dataset.groups[group];
        console.log(`  ${group.padEnd(46)} kept ${sample.rows.length} of ${sample.num_seen}`);

        let lines = sample.rows.map(row => row.map(value => value.toPrecision(7)).join(','));
        fs.writeSync(file, lines.join('\n') + '\n');
    }

    fs.closeSync(file);
}


let train = { groups: {}, rows_per_group: TRAIN_ROWS_PER_GROUP };
let test = { groups: {}, rows_per_group: TEST_ROWS_PER_GROUP };

for (let scene = 0; scene < NUM_SCENES; scene++)
{
    let engine = random_engine();
    let dataset = scene % TEST_SCENE_EVERY === 0 ? test : train;
    let { spheres, num_steps, clicks } = new_scene();

    for (let step = 0; step < num_steps; step++)
    {
        if (clicks && spheres.length < MAX_BALLS && Math.random() < CLICK_CHANCE)
            spheres.push(random_sphere(FLOOR_WIDTH, SPAWN_HEIGHT, 0));

        record_step(engine, spheres, dataset);
    }

    if ((scene + 1) % 1000 === 0)
        console.log(`scene ${scene + 1} / ${NUM_SCENES}`);
}

fs.mkdirSync(new URL('./data/', import.meta.url), { recursive: true });
save(train, 'ball_train');
save(test, 'ball_test');

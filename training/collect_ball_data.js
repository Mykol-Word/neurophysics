import * as fs from 'fs';
import * as THREE from 'three';
import { Sphere } from '../src/sphere.js';
import { Engine } from '../src/engine.js';
import { BallEngine } from '../src/ball_engine.js';
import { get_model_inputs, get_neighbors } from '../src/ball_inputs.js';

const NUM_SCENES = 6000;
const STEPS_PER_SCENE = 120;
const TEST_SCENE_EVERY = 10;
const TRAIN_ROWS_PER_GROUP = 8000;
const TEST_ROWS_PER_GROUP = 800;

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

const BORDER_CLOSE = 0.000001;

// once there is a trained model, some scenes are moved by the model instead of the engine (dagger)
// every step is still labeled by the engine, so the model learns how to get out of the spots its own mistakes lead to
const MODEL_FILE = new URL('../public/ball_model.onnx', import.meta.url);
const MODEL_SCENE_CHANCE = 0.3;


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


function is_touching(sphere_A, sphere_B)
{
    return sphere_A.position.distanceTo(sphere_B.position) < sphere_A.radius + sphere_B.radius;
}


function on_floor(sphere)
{
    return sphere.position.y - sphere.radius <= MIN_Y + BORDER_CLOSE;
}


function on_wall(sphere)
{
    return Math.abs(sphere.position.x) + sphere.radius >= FLOOR_WIDTH / 2 - BORDER_CLOSE;
}


function get_group(sphere, spheres)
{
    let neighbors = get_neighbors(sphere, spheres);
    let touching = neighbors.filter(other => is_touching(sphere, other)).length;

    return [Math.min(neighbors.length, 3), Math.min(touching, 3), on_floor(sphere), on_wall(sphere)].join(',');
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


function copy_sphere(sphere)
{
    let copy = new Sphere(sphere.position.x, sphere.position.y, sphere.radius, sphere.mass, sphere.bounciness);
    copy.velocity.copy(sphere.velocity);

    return copy;
}


// one row per ball, its inputs before the step then its velocity and how far it moved after one engine step
// with a model_engine the model moves the balls instead, so the next step starts from wherever the model put them
async function record_step(engine, spheres, dataset, model_engine)
{
    let perturbed = !model_engine && Math.random() < PERTURB_CHANCE;
    if (perturbed)
        perturb(spheres);

    let kind = model_engine ? 'model,' : (perturbed ? 'perturbed,' : 'normal,');
    let inputs = spheres.map(sphere => get_model_inputs(sphere, spheres, engine));
    let groups = spheres.map(sphere => kind + get_group(sphere, spheres));

    let targets = spheres.map(copy_sphere);
    engine.step_once(targets);

    for (let i = 0; i < spheres.length; i++)
    {
        let moved = targets[i].position.clone().sub(spheres[i].position);
        let row = inputs[i].concat([targets[i].velocity.x, targets[i].velocity.y, moved.x, moved.y]);

        add_row(dataset, groups[i], row);
    }

    if (model_engine)
    {
        await model_engine.step_once(spheres);
        return;
    }

    for (let i = 0; i < spheres.length; i++)
    {
        spheres[i].position.copy(targets[i].position);
        spheres[i].velocity.copy(targets[i].velocity);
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

let model_engine = null;
if (fs.existsSync(MODEL_FILE))
{
    model_engine = new BallEngine(DEFAULT_GRAVITY, HZ, 0, 0, MIN_Y, -FLOOR_WIDTH / 2, FLOOR_WIDTH / 2, fs.readFileSync(MODEL_FILE));
    await model_engine.ready;
    console.log('found a trained model, using it for some scenes');
}

for (let scene = 0; scene < NUM_SCENES; scene++)
{
    let engine = random_engine();
    let dataset = (scene % TEST_SCENE_EVERY === 0) ? test : train;
    let is_click_scene = Math.random() < CLICK_SCENE_CHANCE;

    let spheres = is_click_scene ? [] : random_scene();
    let num_steps = is_click_scene ? CLICK_SCENE_STEPS : STEPS_PER_SCENE;

    let use_model = model_engine !== null && Math.random() < MODEL_SCENE_CHANCE;
    if (use_model)
    {
        model_engine.gravity = engine.gravity;
        model_engine.friction = engine.friction;
    }

    for (let step = 0; step < num_steps; step++)
    {
        if (is_click_scene && spheres.length < MAX_BALLS && Math.random() < CLICK_CHANCE)
            spheres.push(random_sphere(FLOOR_WIDTH, SPAWN_HEIGHT, 0));

        await record_step(engine, spheres, dataset, use_model ? model_engine : null);
    }

    if ((scene + 1) % 1000 === 0)
        console.log(`scene ${scene + 1} / ${NUM_SCENES}`);
}

fs.mkdirSync(new URL('./data/', import.meta.url), { recursive: true });
save(train, 'ball_train');
save(test, 'ball_test');

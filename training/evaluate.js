import * as fs from 'fs';
import * as ort from 'onnxruntime-web';
import { Sphere } from '../src/sphere.js';
import { Engine } from '../src/engine.js';
import { NeuralEngine } from '../src/neural_engine.js';
import { BallEngine } from '../src/ball_engine.js';

// runs every engine on the same random scenes and prints how well each one keeps balls where they belong,
// then a few simple tests where we know what the real physics should do
// run from the repo root: node training/evaluate.js
// add more ball model files to compare them too: node training/evaluate.js old_model.onnx

const NUM_SCENES = 10;
const STEPS = 900;       // 15 seconds
const WARMUP_STEPS = 30; // balls can spawn inside each other, so give them time to separate before measuring
const MIN_BALLS = 10;
const MAX_BALLS = 40;
const SEED = 1;          // same scenes every run so results can be compared between models

const MIN_RADIUS = 0.3;
const MAX_RADIUS = 1.2;
const MIN_MASS = 1;
const MAX_MASS = 10;
const MIN_BOUNCINESS = 0.1;
const MAX_BOUNCINESS = 1;

// same as main.js
const MIN_Y = -6.5;
const FLOOR_WIDTH = 20;
const SPAWN_TOP = 8;
const SETTINGS = [-0.0681, 60, 0.0001, 0.8, MIN_Y, -FLOOR_WIDTH / 2, FLOOR_WIDTH / 2];
const ESCAPED = 1; // a ball this far past the floor or a wall is gone for good

// pile test, balls are dropped and left for a minute, a resting ball that suddenly moves is a wake up
const PILE_SEEDS = [7, 11, 23];
const PILE_BALLS = 25;
const PILE_STEPS = 3600;
const CHECK_EVERY = 30; // look at the balls twice a second
const STILL = 0.05;     // moved less than this over 2 seconds
const JUMP = 0.15;      // then moved more than this in half a second

// hide the engines' failed url model loads, the models are loaded by hand below
console.error = () => {};


// Math.random can't be seeded, this is a small random number generator that can (mulberry32)
let seed = SEED;
function random()
{
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function random_between(min, max)
{
    return min + random() * (max - min);
}


// plain numbers so every engine gets the exact same scenes
function random_scene(num_balls = Math.floor(random_between(MIN_BALLS, MAX_BALLS + 1)))
{
    let balls = [];

    for (let i = 0; i < num_balls; i++)
    {
        let radius = random_between(MIN_RADIUS, MAX_RADIUS);
        balls.push({
            x: random_between(-FLOOR_WIDTH / 2 + radius, FLOOR_WIDTH / 2 - radius),
            y: random_between(MIN_Y + radius, SPAWN_TOP),
            radius: radius,
            mass: random_between(MIN_MASS, MAX_MASS),
            bounciness: random_between(MIN_BOUNCINESS, MAX_BOUNCINESS),
        });
    }

    return balls;
}


// keeps the worst value seen and the average over every ball on every measured step
function new_stat()
{
    return { worst: 0, total: 0 };
}

function add(stat, value)
{
    stat.worst = Math.max(stat.worst, value);
    stat.total += Math.max(value, 0);
}


function measure(spheres, results)
{
    for (const sphere of spheres)
    {
        add(results.floor_sink, MIN_Y - (sphere.position.y - sphere.radius));
        add(results.wall_sink, Math.abs(sphere.position.x) + sphere.radius - FLOOR_WIDTH / 2);

        // each ball's overlap is how far it is inside every other ball added up
        let overlap = 0;
        for (const other of spheres)
            if (other !== sphere)
                overlap += Math.max(sphere.radius + other.radius - sphere.position.distanceTo(other.position), 0);

        add(results.overlap, overlap);
        results.samples++;
    }
}


async function evaluate(engine, scenes)
{
    let results = { floor_sink: new_stat(), wall_sink: new_stat(), overlap: new_stat(), samples: 0,
                    end_speed: 0, escaped: 0, ms_per_step: 0 };

    for (const scene of scenes)
    {
        let spheres = scene.map(ball => new Sphere(ball.x, ball.y, ball.radius, ball.mass, ball.bounciness));
        let start = performance.now();

        for (let step = 0; step < STEPS; step++)
        {
            await engine.step_once(spheres);
            if (step >= WARMUP_STEPS)
                measure(spheres, results);
        }

        results.ms_per_step += (performance.now() - start) / STEPS / scenes.length;

        for (const sphere of spheres)
        {
            // engine velocity is per ms, show per second like the hover info
            results.end_speed += sphere.velocity.length() * 1000 / spheres.length / scenes.length;

            let gone = MIN_Y - sphere.position.y > ESCAPED || Math.abs(sphere.position.x) - FLOOR_WIDTH / 2 > ESCAPED;
            if (gone || !isFinite(sphere.position.x) || !isFinite(sphere.position.y))
                results.escaped++;
        }
    }

    return results;
}


// the neural engines try to load their model from a url, which only works in the browser, so set it by hand
async function with_model(engine, model_file)
{
    engine.session = await ort.InferenceSession.create(fs.readFileSync(model_file), { logSeverityLevel: 3 });
    return engine;
}


// average / worst
function show(stat, samples)
{
    return `${(stat.total / samples).toFixed(4)} / ${stat.worst.toFixed(3)}`;
}


// a lone ball dropped from up high, the real engine drops it straight down
async function drop_drift(engine, x)
{
    let sphere = new Sphere(x, 6, 0.6, 5, 0.6);
    for (let step = 0; step < 180; step++)
        await engine.step_once([sphere]);

    return Math.abs(sphere.position.x - x);
}


// a ball rolling into the right wall at 6 per second, how fast it comes back
async function wall_bounce(engine, bounciness)
{
    let sphere = new Sphere(6, MIN_Y + 0.6, 0.6, 5, bounciness);
    sphere.velocity.x = 0.006;

    let fastest_back = 0;
    for (let step = 0; step < 60; step++)
    {
        await engine.step_once([sphere]);
        fastest_back = Math.max(fastest_back, -sphere.velocity.x);
    }

    return fastest_back * 1000;
}


// a ball rolling along the floor from 3 per second, friction should slow it down
async function roll_speed(engine)
{
    let sphere = new Sphere(-8, MIN_Y + 0.6, 0.6, 5, 0.5);
    sphere.velocity.x = 0.003;
    for (let step = 0; step < 300; step++)
        await engine.step_once([sphere]);

    return Math.abs(sphere.velocity.x) * 1000;
}


// counts resting balls that suddenly jump, and balls still moving at the end
async function pile_test(engine)
{
    let wake_ups = 0;
    let moving = 0;

    for (const pile_seed of PILE_SEEDS)
    {
        seed = pile_seed;
        let spheres = random_scene(PILE_BALLS).map(ball => new Sphere(ball.x, ball.y, ball.radius, ball.mass, ball.bounciness));
        let history = spheres.map(() => []);

        for (let step = 1; step <= PILE_STEPS; step++)
        {
            await engine.step_once(spheres);
            if (step % CHECK_EVERY !== 0)
                continue;

            spheres.forEach((sphere, i) => {
                let past = history[i];
                past.push(sphere.position.clone());

                if (past.length >= 6 && past.at(-6).distanceTo(past.at(-2)) < STILL && past.at(-2).distanceTo(past.at(-1)) > JUMP)
                    wake_ups++;
            });
        }

        moving += history.filter(past => past.at(-1).distanceTo(past.at(-3)) > STILL).length;
    }

    return { wake_ups, moving };
}


let engines = [
    { name: 'Regular', engine: new Engine(...SETTINGS) },
    { name: 'Neural', engine: await with_model(new NeuralEngine(...SETTINGS), 'public/pair_model.onnx') },
    { name: 'Ball', engine: await with_model(new BallEngine(...SETTINGS), 'public/ball_model.onnx') },
];

for (const file of process.argv.slice(2))
    engines.push({ name: file.split(/[\\/]/).pop().replace('.onnx', ''), engine: await with_model(new BallEngine(...SETTINGS), file) });

seed = SEED;
let scenes = [];
for (let i = 0; i < NUM_SCENES; i++)
    scenes.push(random_scene());

let total_balls = scenes.reduce((sum, scene) => sum + scene.length, 0);
console.log(`${NUM_SCENES} scenes, ${total_balls} balls, ${STEPS} steps each, sinks and overlap are average / worst\n`);
console.log('engine              floor sink          wall sink           overlap      speed at end   escaped   ms/step');

for (const { name, engine } of engines)
{
    let r = await evaluate(engine, scenes);

    console.log(name.padEnd(16),
                show(r.floor_sink, r.samples).padStart(16),
                show(r.wall_sink, r.samples).padStart(18),
                show(r.overlap, r.samples).padStart(18),
                r.end_speed.toFixed(3).padStart(14),
                `${r.escaped}/${total_balls}`.padStart(9),
                r.ms_per_step.toFixed(2).padStart(9));
}

console.log('\ndrop drift should be 0, wall bounce should be negative, roll speed should match regular');
console.log(`pile test is ${PILE_SEEDS.length} piles of ${PILE_BALLS} balls for a minute, fewer wake ups and moving is better\n`);
console.log('engine           drop open  drop wall  bounce 0.5  bounce 0.9  roll speed  wake ups  still moving');

for (const { name, engine } of engines)
{
    let drop_open = Math.max(await drop_drift(engine, 0), await drop_drift(engine, 5));
    let drop_wall = await drop_drift(engine, -8);
    let { wake_ups, moving } = await pile_test(engine);

    console.log(name.padEnd(16),
                drop_open.toFixed(2).padStart(9),
                drop_wall.toFixed(2).padStart(10),
                (await wall_bounce(engine, 0.5)).toFixed(2).padStart(11),
                (await wall_bounce(engine, 0.9)).toFixed(2).padStart(11),
                (await roll_speed(engine)).toFixed(2).padStart(11),
                String(wake_ups).padStart(9),
                `${moving}/${PILE_SEEDS.length * PILE_BALLS}`.padStart(13));
}

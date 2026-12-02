import * as fs from 'fs';
import * as THREE from 'three';
import * as ort from 'onnxruntime-web';
import { Sphere } from '../src/sphere.js';
import { Engine } from '../src/engine.js';
import { NeuralEngine } from '../src/neural_engine.js';
import { BallEngine } from '../src/ball_engine.js';

// runs every engine on the same random scenes and prints how well each one keeps balls where they belong
// run from the repo root: node training/evaluate.js

const NUM_SCENES = 10;
const STEPS = 900;       // 15 seconds
const WARMUP_STEPS = 30; // balls can spawn inside each other, so give them time to separate before measuring
const MIN_BALLS = 10;
const MAX_BALLS = 40;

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

// hide the engines' failed url model loads, the models are loaded by hand below
console.error = () => {};


// plain numbers so every engine gets the exact same scenes
function random_scene()
{
    let balls = [];
    let num_balls = THREE.MathUtils.randInt(MIN_BALLS, MAX_BALLS);

    for (let i = 0; i < num_balls; i++)
    {
        let radius = THREE.MathUtils.randFloat(MIN_RADIUS, MAX_RADIUS);
        balls.push({
            x: THREE.MathUtils.randFloat(-FLOOR_WIDTH / 2 + radius, FLOOR_WIDTH / 2 - radius),
            y: THREE.MathUtils.randFloat(MIN_Y + radius, SPAWN_TOP),
            radius: radius,
            mass: THREE.MathUtils.randFloat(MIN_MASS, MAX_MASS),
            bounciness: THREE.MathUtils.randFloat(MIN_BOUNCINESS, MAX_BOUNCINESS),
        });
    }

    return balls;
}


function measure(spheres, results)
{
    for (const sphere of spheres)
    {
        let floor_sink = MIN_Y - (sphere.position.y - sphere.radius);
        let wall_sink = Math.abs(sphere.position.x) + sphere.radius - FLOOR_WIDTH / 2;

        results.floor_sink = Math.max(results.floor_sink, floor_sink);
        results.wall_sink = Math.max(results.wall_sink, wall_sink);
    }

    for (let i = 0; i < spheres.length; i++)
    {
        for (let j = i + 1; j < spheres.length; j++)
        {
            let overlap = spheres[i].radius + spheres[j].radius - spheres[i].position.distanceTo(spheres[j].position);
            results.overlap = Math.max(results.overlap, overlap);
        }
    }
}


async function evaluate(engine, scenes)
{
    let results = { floor_sink: 0, wall_sink: 0, overlap: 0, end_speed: 0, escaped: 0, ms_per_step: 0 };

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


let engines = [
    { name: 'Regular', engine: new Engine(...SETTINGS) },
    { name: 'Neural', engine: await with_model(new NeuralEngine(...SETTINGS), 'public/pair_model.onnx') },
    { name: 'Ball', engine: await with_model(new BallEngine(...SETTINGS), 'public/ball_model.onnx') },
];

let scenes = [];
for (let i = 0; i < NUM_SCENES; i++)
    scenes.push(random_scene());

let total_balls = scenes.reduce((sum, scene) => sum + scene.length, 0);
console.log(`${NUM_SCENES} scenes, ${total_balls} balls, ${STEPS} steps each (sinks and overlap are the worst seen)
`);
console.log('engine     floor sink   wall sink   overlap   speed at end   escaped   ms/step');

for (const { name, engine } of engines)
{
    let r = await evaluate(engine, scenes);

    console.log(name.padEnd(10),
                r.floor_sink.toFixed(3).padStart(10),
                r.wall_sink.toFixed(3).padStart(11),
                r.overlap.toFixed(3).padStart(9),
                r.end_speed.toFixed(3).padStart(14),
                `${r.escaped}/${total_balls}`.padStart(9),
                r.ms_per_step.toFixed(2).padStart(9));
}

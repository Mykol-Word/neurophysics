import * as THREE from 'three';
import * as ort from 'onnxruntime-web';
import { Engine } from './engine.js';
import { get_raycasts } from './raycasts.js';

const PAIR_DISTANCE = 2 * 1.2 + 1.7;
const NO_BALL = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

export class NeuralEngine extends Engine
{
    constructor(gravity, hz, friction, momentum_preserve, min_y, min_x, max_x)
    {
        super(gravity, hz, friction, momentum_preserve, min_y, min_x, max_x);

        this.session = null;
        this.running = false;

        ort.InferenceSession.create('/pair_model.onnx')
            .then(session => this.session = session)
            .catch(error => console.error('could not load the neural engine model', error));
    }

    step(spheres)
    {
        let now = performance.now();
        if (this.session === null || this.running || now - this.last_step < this.physics_step)
            return;

        this.last_step = now;
        this.running = true;
        this.step_once(spheres.slice()).then(() => this.running = false);
    }

    async step_once(spheres)
    {
        if (spheres.length === 0)
            return;

        // the first rows are every ball by itself, then every pair within PAIR_DISTANCE
        let rows = [];
        let pairs = [];

        for (const sphere of spheres)
            rows.push(this.make_row(sphere, null, spheres));

        for (let i = 0; i < spheres.length; i++)
        {
            for (let j = i + 1; j < spheres.length; j++)
            {
                if (spheres[i].position.distanceTo(spheres[j].position) < PAIR_DISTANCE)
                {
                    pairs.push([i, j]);
                    rows.push(this.make_row(spheres[i], spheres[j], spheres));
                }
            }
        }

        let input = new ort.Tensor('float32', Float32Array.from(rows.flat()), [rows.length, rows[0].length]);
        let results = await this.session.run({ pairs: input });
        let output = results.velocities.data;

        // start with what each ball would do with no other balls around
        let new_velocities = [];
        for (let i = 0; i < spheres.length; i++)
            new_velocities.push(velocity_at(output, i, 0));

        // each pair adds how much it changes each ball compared to being alone
        for (let p = 0; p < pairs.length; p++)
        {
            let i = pairs[p][0];
            let j = pairs[p][1];
            let row = spheres.length + p;

            new_velocities[i].add(velocity_at(output, row, 0).sub(velocity_at(output, i, 0)));
            new_velocities[j].add(velocity_at(output, row, 2).sub(velocity_at(output, j, 0)));
        }

        for (let i = 0; i < spheres.length; i++)
        {
            spheres[i].velocity.copy(new_velocities[i]);
            spheres[i].position.addScaledVector(new_velocities[i], this.physics_step);
        }
    }

    make_row(sphere_A, sphere_B, spheres)
    {
        let settings = [this.gravity, this.friction];

        if (sphere_B === null)
            return this.ball_inputs(sphere_A, spheres).concat(NO_BALL, [0, 0], settings);

        let relative = [sphere_B.position.x - sphere_A.position.x, sphere_B.position.y - sphere_A.position.y];

        return this.ball_inputs(sphere_A, spheres).concat(this.ball_inputs(sphere_B, spheres), relative, settings);
    }

    ball_inputs(sphere, spheres)
    {
        let state = [sphere.position.x, sphere.position.y, sphere.velocity.x, sphere.velocity.y, sphere.radius, sphere.mass, sphere.bounciness];

        return state.concat(get_raycasts(sphere, spheres, this));
    }
}

function velocity_at(output, row, offset)
{
    return new THREE.Vector2(output[row * 4 + offset], output[row * 4 + offset + 1]);
}

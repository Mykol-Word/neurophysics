import * as ort from 'onnxruntime-web';
import { Engine } from './engine.js';
import { get_model_inputs, NUM_INPUTS } from './ball_inputs.js';

const NUM_OUTPUTS = 4; // new vx, vy, moved x, y

export class BallEngine extends Engine
{
    constructor(gravity, hz, friction, momentum_preserve, min_y, min_x, max_x)
    {
        super(gravity, hz, friction, momentum_preserve, min_y, min_x, max_x);

        this.session = null;
        this.running = false;

        ort.InferenceSession.create('/ball_model.onnx')
            .then(session => this.session = session)
            .catch(error => console.error('could not load the ball model', error));
    }

    // the model runs async, so skip steps while the last one is still running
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

        let rows = spheres.flatMap(sphere => get_model_inputs(sphere, spheres, this));
        let input = new ort.Tensor('float32', Float32Array.from(rows), [spheres.length, NUM_INPUTS]);
        let output = (await this.session.run({ balls: input })).moves.data;

        spheres.forEach((sphere, i) => {
            let row = i * NUM_OUTPUTS;
            sphere.velocity.set(output[row], output[row + 1]);
            sphere.position.x += output[row + 2];
            sphere.position.y += output[row + 3];
        });
    }
}

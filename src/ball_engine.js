import * as ort from 'onnxruntime-web';
import { Engine } from './engine.js';
import { get_model_inputs, NUM_INPUTS } from './ball_inputs.js';

// new vx, vy, then how far the ball moved x, y
const NUM_OUTPUTS = 4;

export class BallEngine extends Engine
{
    // model is a url in the browser, or the file's bytes when running in node
    constructor(gravity, hz, friction, momentum_preserve, min_y, min_x, max_x, model='/ball_model.onnx')
    {
        super(gravity, hz, friction, momentum_preserve, min_y, min_x, max_x);

        this.session = null;
        this.running = false;

        this.ready = ort.InferenceSession.create(model)
            .then(session => this.session = session)
            .catch(error => console.error('could not load the ball model', error));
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

    // one row per ball, the model looks at each ball with its closest neighbors
    async step_once(spheres)
    {
        if (spheres.length === 0)
            return;

        let rows = spheres.map(sphere => get_model_inputs(sphere, spheres, this));
        let input = new ort.Tensor('float32', Float32Array.from(rows.flat()), [spheres.length, NUM_INPUTS]);
        let results = await this.session.run({ balls: input });
        let output = results.moves.data;

        for (let i = 0; i < spheres.length; i++)
        {
            let row = i * NUM_OUTPUTS;
            spheres[i].velocity.set(output[row], output[row + 1]);
            spheres[i].position.x += output[row + 2];
            spheres[i].position.y += output[row + 3];
        }
    }
}

import * as THREE from 'three';

export class Engine
{
    constructor(gravity, hz, friction, momentum_preserve, min_y, min_x, max_x,
                resolution_iters=10, allowed_overlap=0.01, percent_restore=0.75)
    {
        this.last_step = performance.now(); // ms
        this.gravity = gravity;
        this.physics_step = 1.0/hz * 1000; // ms
        this.friction = friction;
        this.momentum_preserve = momentum_preserve;

        // borders
        this.min_y = min_y;
        this.min_x = min_x;
        this.max_x = max_x;
        
        // have defaults
        this.allowed_overlap = allowed_overlap;
        this.percent_restore = percent_restore;
        this.resolution_iters = resolution_iters;
    }

    // main physics step
    step(spheres)
    {
        let now = performance.now();
        let dt = now - this.last_step;

        if (dt < this.physics_step)
            return; // not time to step yet

        if (dt > this.physics_step * 5) // i.e. if you skip more than 5 physics steps, don't try to catch up
            this.last_step = now - this.physics_step;

        while (now - this.last_step >= this.physics_step)
        {
            this.last_step += this.physics_step;
            this.step_once(spheres);
        }
    }

    step_once(spheres)
    {
        this.apply_gravity(spheres, this.physics_step);
        this.resolve_velocities(spheres);
        this.resolve_positions(spheres);
        this.resolve_boundaries(spheres);
        this.apply_friction(spheres, this.physics_step);
    }

    apply_gravity(spheres, dt)
    {
        for (const sphere of spheres)
        {
            sphere.velocity.y += this.gravity * dt / 1000.0;
            sphere.position.addScaledVector(sphere.velocity, dt);
        }
    }

    apply_friction(spheres, dt)
    {
        let friction_loss =  Math.pow(1.0 - this.friction, dt);
        for (const sphere of spheres)
        {
            sphere.velocity.y *= friction_loss;
            sphere.velocity.x *= friction_loss;
        }
    }

    resolve_velocities(spheres)
    {
        let collisions = this.get_collision_pairs(spheres);

        for (let iters = 0; iters < this.resolution_iters; iters++)
        {
            for (let [sphere_A, sphere_B] of collisions)
            {
                let sphere_B_pos = sphere_B.position.clone();
                let displacement = sphere_B_pos.sub(sphere_A.position);
                let distance = displacement.length();
                if (distance === 0)
                    continue; // no divide by 0 errors
                let normal = displacement.divideScalar(distance);
                
                let sphere_B_vel = sphere_B.velocity.clone();
                let relative_vel_of_B = sphere_B_vel.sub(sphere_A.velocity);
                let speed_along_normal = relative_vel_of_B.dot(normal);
                if (speed_along_normal >= 0)
                    continue; // this means B is colliding with A but moving away from it already

                let bounciness = Math.min(sphere_A.bounciness, sphere_B.bounciness);
                let impulse = (-1 * (1 + bounciness) * speed_along_normal) / (1.0 / sphere_A.mass + 1.0 / sphere_B.mass);
                sphere_A.velocity.addScaledVector(normal, -impulse / sphere_A.mass);
                sphere_B.velocity.addScaledVector(normal, impulse / sphere_B.mass);
            }
        }
    }

    resolve_positions(spheres)
    {
        for (let iters = 0; iters < this.resolution_iters; iters++)
        {
            let collisions = this.get_collision_pairs(spheres);

            for (let [sphere_A, sphere_B] of collisions)
            {
                let sphere_B_pos = sphere_B.position.clone();
                let displacement = sphere_B_pos.sub(sphere_A.position);
                let distance = displacement.length();
                if (distance === 0)
                    continue // no divide by 0 errors again
                let normal = displacement.divideScalar(distance);
                let overlap = sphere_A.radius + sphere_B.radius - distance;

                let correction = Math.max(overlap - this.allowed_overlap, 0) * this.percent_restore;
                let mass_sum = sphere_A.mass + sphere_B.mass;

                sphere_A.position.addScaledVector(normal, -correction * sphere_B.mass / mass_sum);
                sphere_B.position.addScaledVector(normal, correction * sphere_A.mass / mass_sum);
            }
        }
    }

    get_collision_pairs(spheres)
    {
        let collisions = [];

        for (let i = 0; i < spheres.length; i++)
            for (let j = i + 1; j < spheres.length; j++)
                if (this.is_collision(spheres[i], spheres[j]))
                    collisions.push([spheres[i], spheres[j]]);

        return collisions;
    }

    is_collision(sphere_A, sphere_B)
    {
        let radius_sum = sphere_A.radius + sphere_B.radius;
        let sphere_distance = sphere_A.position.distanceTo((sphere_B.position));

        if (sphere_distance < radius_sum)
        {
            return true;
        }

        return false;
    }

    resolve_boundaries(spheres)
    {
        for (let iters = 0; iters < this.resolution_iters; iters++)
        {
            for (const sphere of spheres)
            {
                const position = sphere.position;
                const velocity = sphere.velocity;
                const radius = sphere.radius;
                const bounciness = sphere.bounciness;

                // left
                if (position.x - radius < this.min_x)
                {
                    position.x = this.min_x + radius;
                    if (velocity.x < 0) velocity.x *= -bounciness;
                }

                // right
                if (position.x + radius > this.max_x)
                {
                    position.x = this.max_x - radius;
                    if (velocity.x > 0) velocity.x *= -bounciness;
                }

                // floor
                if (position.y - radius < this.min_y)
                {
                    position.y = this.min_y + radius;
                    if (velocity.y < 0) velocity.y *= -bounciness;
                }
            }
        }
    }

}
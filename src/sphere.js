import * as THREE from 'three';

const sphere_geometry = new THREE.SphereGeometry(1, 32, 16);

export class Sphere
{
    constructor(x, y, radius, mass, bounciness=0.8, color=0xff0000)
    {
        this.position = new THREE.Vector2(x, y);
        this.velocity = new THREE.Vector2(0, 0);

        this.radius = radius;
        this.mass = mass;
        this.bounciness = bounciness;

        this.color = color;
        this.mesh = null;
    }

    create_sphere(scene)
    {
        // bouncier spheres look shinier
        const material = new THREE.MeshStandardMaterial( {
            color: this.color,
            roughness: 1 - this.bounciness,
            metalness: 0
        } );
        this.mesh = new THREE.Mesh(sphere_geometry, material);
        this.mesh.scale.setScalar(this.radius);
        this.mesh.castShadow = true;
        this.mesh.receiveShadow = true;
        this.update_mesh();

        scene.add(this.mesh);

        return this.mesh;
    }

    update_mesh()
    {
        this.mesh.position.x = this.position.x;
        this.mesh.position.y = this.position.y;
    }
}

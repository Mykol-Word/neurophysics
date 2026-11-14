import * as THREE from 'three';

const sphere_geometry = new THREE.SphereGeometry(1, 32, 16);

export class Sphere
{
    constructor(x, y, radius, mass, color=0xff0000)
    {
        this.position = new THREE.Vector2(x, y);
        this.velocity = new THREE.Vector2(0, 0);

        this.radius = radius;
        this.mass = mass;

        this.color = color;
        this.mesh = null;
    }

    create_sphere(scene)
    {
        const material = new THREE.MeshStandardMaterial( { color: this.color } );
        this.mesh = new THREE.Mesh(sphere_geometry, material);
        this.mesh.scale.setScalar(this.radius);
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

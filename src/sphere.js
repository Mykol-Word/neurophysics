import * as THREE from 'three';

const sphere_geometry = new THREE.SphereGeometry(1, 32, 16);
const Z_AXIS = new THREE.Vector3(0, 0, 1);

export class Sphere
{
    constructor(x, y, radius, mass, bounciness=0.8, color=0xff0000, texture=null)
    {
        this.position = new THREE.Vector2(x, y);
        this.velocity = new THREE.Vector2(0, 0);

        this.radius = radius;
        this.mass = mass;
        this.bounciness = bounciness;

        this.color = color;
        this.mesh = null;
        this.texture = texture;
    }

    create_sphere(scene)
    {
        // bouncier spheres look shinier
        const material = new THREE.MeshStandardMaterial( {
            color: this.color,
            map: this.texture,
            roughness: 1 - this.bounciness,
            metalness: 0
        } );
        this.mesh = new THREE.Mesh(sphere_geometry, material);
        this.mesh.userData.sphere = this; // lets a raycast hit find its sphere
        this.mesh.scale.setScalar(this.radius);
        this.mesh.castShadow = true;
        this.mesh.receiveShadow = true;

        // random rotation
        this.mesh.rotation.z = THREE.MathUtils.degToRad(THREE.MathUtils.randFloat(-45, 45));
        this.mesh.rotation.x = THREE.MathUtils.degToRad(THREE.MathUtils.randFloat(-45, 45));
        this.mesh.rotation.y = THREE.MathUtils.degToRad(THREE.MathUtils.randFloat(-45, 45));
        this.mesh.scale.setScalar(this.radius);

        this.update_mesh();

        scene.add(this.mesh);

        return this.mesh;
    }

    update_mesh()
    {
        let dx = this.position.x - this.mesh.position.x;
        this.mesh.rotateOnWorldAxis(Z_AXIS, -dx / this.radius); // this fakes rolling, rolling actually has no ties to the engine

        this.mesh.position.x = this.position.x;
        this.mesh.position.y = this.position.y;
    }

    remove_sphere(scene)
    {
        scene.remove(this.mesh);
        this.mesh.material.dispose(); // geometry is shared so only free the material
    }
}

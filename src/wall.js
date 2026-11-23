import * as THREE from 'three';

export class Wall
{
    constructor(x, y, length, width, height, color=0x00ff00)
    {
        this.x = x;
        this.y = y;

        this.length = length;
        this.width = width;
        this.height = height;

        this.color = color;
    }

    create_wall(scene)
    {
        const geometry = new THREE.BoxGeometry( this.width, this.height, this.length);
        const material = new THREE.MeshStandardMaterial( { color: this.color } );
        const wall = new THREE.Mesh( geometry, material );
        wall.receiveShadow = true;
        wall.position.x = this.x;
        wall.position.y = this.y;

        scene.add(wall);

        return wall;
    }
}
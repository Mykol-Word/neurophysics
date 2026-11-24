import * as THREE from 'three';

const texture_loader = new THREE.TextureLoader();
const texture_files = ['1ball.png', '4ball.png', '8ball.png', 'earth.jpg', 'golf.jpg', 'marble.jpg', 'moon.jpg'];

// load all textures into SPHERE_TEXTURES
export const SPHERE_TEXTURES = [];
for (const file of texture_files) {
        const texture = texture_loader.load('/textures/' + file);
        texture.colorSpace = THREE.SRGBColorSpace;
        SPHERE_TEXTURES.push(texture);
}
import * as THREE from 'three';
import { Wall } from "./wall.js";
import { Sphere } from "./sphere.js";
import { Engine } from "./engine.js";
import { update_info } from "./info.js";
import { SPHERE_TEXTURES } from "./texture.js";

// set wall constants
const CAMERA_Z = 12;
const CAMERA_FOV = 75;
const WALL_THICKNESS = 1;
const WALL_DEPTH = 2;
const FLOOR_Z = -7;
const FLOOR_WIDTH = 20;
const WALL_HEIGHT = 15;
const WALL_COLOR = 0x828382;

// computed wall constants
const LEFT_WALL_X = -FLOOR_WIDTH/2 - WALL_THICKNESS/2;
const RIGHT_WALL_X = FLOOR_WIDTH/2 + WALL_THICKNESS/2;
const WALL_Y = FLOOR_Z + (WALL_HEIGHT - WALL_THICKNESS) / 2;

// sphere constants
const MIN_RADIUS = 0.3;
const MAX_RADIUS = 1.2;
const MIN_MASS = 1;
const MAX_MASS = 10;
const MIN_BOUNCINESS = 0.1;
const MAX_BOUNCINESS = 1;

// light constants
const AMBIENT_INTENSITY = 0.6;
const SUN_INTENSITY = 2.5;
const SUN_POSITION = new THREE.Vector3(5, 10, 10);
const SHADOW_MAP_SIZE = 2048;
const SHADOW_AREA = 15;

// create scene and camera
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera( CAMERA_FOV, window.innerWidth / window.innerHeight, 0.1, 1000 );

// setup renderer and animation loop
const renderer = new THREE.WebGLRenderer();
renderer.setSize( window.innerWidth, window.innerHeight );
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.setAnimationLoop( animate );
document.body.appendChild( renderer.domElement );

// setup lighting, sun casts shadows from spheres onto floor and walls
const ambient_light = new THREE.AmbientLight(0xffffff, AMBIENT_INTENSITY);
scene.add(ambient_light);

const sun_light = new THREE.DirectionalLight(0xffffff, SUN_INTENSITY);
sun_light.position.copy(SUN_POSITION);
sun_light.castShadow = true;
sun_light.shadow.mapSize.set(SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);
sun_light.shadow.camera.left = -SHADOW_AREA;
sun_light.shadow.camera.right = SHADOW_AREA;
sun_light.shadow.camera.top = SHADOW_AREA;
sun_light.shadow.camera.bottom = -SHADOW_AREA;
sun_light.shadow.camera.far = 50;
sun_light.shadow.normalBias = 0.02;
scene.add(sun_light);

// Reference for how to add geometry based on the first assignment

// const geometry = new THREE.BoxGeometry( 1, 1, 1 );
// const material = new THREE.MeshBasicMaterial( { color: 0x00ff00 } );
// const cube = new THREE.Mesh( geometry, material );
// scene.add( cube );

const floor_obj = new Wall(0, FLOOR_Z, WALL_DEPTH, FLOOR_WIDTH, WALL_THICKNESS, WALL_COLOR);
const floor = floor_obj.create_wall(scene);

const left_wall_obj = new Wall(LEFT_WALL_X, WALL_Y, WALL_DEPTH, WALL_THICKNESS, WALL_HEIGHT, WALL_COLOR);
const left_wall = left_wall_obj.create_wall(scene);

const right_wall_obj = new Wall(RIGHT_WALL_X, WALL_Y, WALL_DEPTH, WALL_THICKNESS, WALL_HEIGHT, WALL_COLOR);
const right_wall = right_wall_obj.create_wall(scene);

camera.position.z = CAMERA_Z;

const spheres = [];

const raycaster = new THREE.Raycaster();
const click_plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
const mouse = new THREE.Vector2();
const click_pos = new THREE.Vector3();

const engine = new Engine(
    -0.0681,  // gravity
    60,    // physics Hz
    0.0001,      // friction
    0.8,    // momentum_preserve
	FLOOR_Z + WALL_THICKNESS / 2, // min y (floor)
	-FLOOR_WIDTH / 2, 			  // min x (left wall)
	FLOOR_WIDTH / 2,			  // max x (right wall)
);

window.addEventListener('click', (event) => {
	mouse.x = (event.clientX / window.innerWidth) * 2 - 1;
	mouse.y = -(event.clientY / window.innerHeight) * 2 + 1;

	raycaster.setFromCamera(mouse, camera);
	if (raycaster.ray.intersectPlane(click_plane, click_pos)) {
		spawn_sphere(click_pos.x, click_pos.y);
	}
});

function spawn_sphere(x, y) {
	const radius = THREE.MathUtils.randFloat(MIN_RADIUS, MAX_RADIUS);
	const mass = THREE.MathUtils.randFloat(MIN_MASS, MAX_MASS);
	const bounciness = THREE.MathUtils.randFloat(MIN_BOUNCINESS, MAX_BOUNCINESS);
	const texture = SPHERE_TEXTURES[THREE.MathUtils.randInt(0, SPHERE_TEXTURES.length - 1)];

	x = THREE.MathUtils.clamp(x, -FLOOR_WIDTH/2 + radius, FLOOR_WIDTH/2 - radius);
	y = Math.max(y, FLOOR_Z + WALL_THICKNESS/2 + radius);

	const sphere = new Sphere(x, y, radius, mass, bounciness, Math.random() * 0xffffff, texture);
	sphere.create_sphere(scene);
	spheres.push(sphere);
}

// press r to remove all spheres
window.addEventListener('keydown', (event) => {
	if (event.key.toLowerCase() === 'r') {
		reset_spheres();
	}
});

function reset_spheres() {
	for (const sphere of spheres) {
		sphere.remove_sphere(scene);
	}
	spheres.length = 0;
}

function animate() {

	// cube.rotation.x += 0.01;
	// cube.rotation.y += 0.01;

	// step physics then move meshes to new positions
	engine.step(spheres);

	for (const sphere of spheres) {
		sphere.update_mesh();
	}

	// set info text like number of spheres and framerate
	update_info(spheres.length);
	renderer.render( scene, camera );
}
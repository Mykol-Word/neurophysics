import * as THREE from 'three';
import { Wall } from "./wall.js";
import { Sphere } from "./sphere.js";
import { Engine } from "./engine.js";
import { NeuralEngine } from "./neural_engine.js";
import { BallEngine } from "./ball_engine.js";
import { update_info, update_hover_info } from "./info.js";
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

// keep camera and canvas matched to the window size
window.addEventListener('resize', () => {
	camera.aspect = window.innerWidth / window.innerHeight;
	camera.updateProjectionMatrix();
	renderer.setSize(window.innerWidth, window.innerHeight);
});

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
const mouse_screen = new THREE.Vector2(); // pixels, used for hover info
let mouse_on_page = false;

const ENGINE_SETTINGS = [
    -0.0681,  // gravity
    60,    // physics Hz
    0.0001,      // friction
    0.8,    // momentum_preserve
	FLOOR_Z + WALL_THICKNESS / 2, // min y (floor)
	-FLOOR_WIDTH / 2, 			  // min x (left wall)
	FLOOR_WIDTH / 2,			  // max x (right wall)
];

// all engines share the same settings, press e to switch between them
const engines = [
	{ name: 'Regular', engine: new Engine(...ENGINE_SETTINGS) },
	{ name: 'Neural', engine: new NeuralEngine(...ENGINE_SETTINGS) },
	{ name: 'Neural2', engine: new BallEngine(...ENGINE_SETTINGS) },
];
let engine_index = 0;

// point the raycaster from the camera through a pixel on screen
function set_ray_from_screen(x, y) {
	mouse.x = (x / window.innerWidth) * 2 - 1;
	mouse.y = -(y / window.innerHeight) * 2 + 1;
	raycaster.setFromCamera(mouse, camera);
}

window.addEventListener('click', (event) => {
	set_ray_from_screen(event.clientX, event.clientY);
	if (raycaster.ray.intersectPlane(click_plane, click_pos)) {
		spawn_sphere(click_pos.x, click_pos.y);
	}
});

// only save the mouse here, the raycast happens once per frame in animate
window.addEventListener('mousemove', (event) => {
	mouse_screen.set(event.clientX, event.clientY);
	mouse_on_page = true;
});

document.documentElement.addEventListener('mouseleave', () => {
	mouse_on_page = false;
});

function get_hovered_sphere() {
	if (!mouse_on_page || spheres.length === 0) {
		return null;
	}

	set_ray_from_screen(mouse_screen.x, mouse_screen.y);
	const hits = raycaster.intersectObjects(spheres.map(s => s.mesh), false);
	return hits.length > 0 ? hits[0].object.userData.sphere : null;
}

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

// press r to remove all spheres, e to switch engines
window.addEventListener('keydown', (event) => {
	const key = event.key.toLowerCase();
	if (key === 'r') {
		reset_spheres();
	}
	else if (key === 'e') {
		switch_engine();
	}
});

function switch_engine() {
	engine_index = (engine_index + 1) % engines.length;
	engines[engine_index].engine.last_step = performance.now(); // so it doesnt try to catch up on time it wasnt running
}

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
	const { name, engine } = engines[engine_index];
	engine.step(spheres);

	for (const sphere of spheres) {
		sphere.update_mesh();
	}

	// set info text like number of spheres and framerate
	update_info(spheres.length, name);
	update_hover_info(get_hovered_sphere(), mouse_screen.x, mouse_screen.y);
	renderer.render( scene, camera );
}
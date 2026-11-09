import * as THREE from 'three';
import { Wall } from "./wall.js";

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

// create scene and camera
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera( CAMERA_FOV, window.innerWidth / window.innerHeight, 0.1, 1000 );

// setup renderer and animation loop
const renderer = new THREE.WebGLRenderer();
renderer.setSize( window.innerWidth, window.innerHeight );
renderer.setAnimationLoop( animate );
document.body.appendChild( renderer.domElement );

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

function animate() {

	// cube.rotation.x += 0.01;
	// cube.rotation.y += 0.01;

	renderer.render( scene, camera );

}
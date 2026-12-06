# NeuroPhysics

A 2D physics simulation that compares a traditional physics engine with a neural network trained engine to predict object movement.

## Setup

1. Clone the repo:
```
git clone https://github.com/Mykol-Word/neurophysics
cd neurophysics
```

2. Install dependencies:
```
npm install
```

3. Start dev server and open local URL displayed:
```
npx vite
```

## Controls

- Click: spawn a sphere with random size, mass, and bounciness
- E: switch between the Regular, Neural, and Neural2 engines
- R: remove all spheres
- Hover over a sphere to see its mass, radius, bounciness, and speed

## Demo

### Neural Engine

![Regular Engine and Neural Engine side by side in Bounce, Collide, and Pile, from top to bottom](recordings/neural_engine_comparisons.gif)

### Neural2 Engine

![Regular Engine and Neural2 Engine side by side in Bounce, Collide, and Pile, from top to bottom](recordings/neural2_engine_comparisons.gif)

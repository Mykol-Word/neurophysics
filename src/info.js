let last_time = 0;
let frames = 0;
let fps = 0;
const fps_update_rate = 100; // ms 

export function update_info(num_spheres)
{
    // update framerate
    frames += 1;
    let now = performance.now();

    if (now - last_time >= fps_update_rate)
    {
        fps = (frames * 1000) / (now - last_time); 
        frames = 0;
        last_time = now;
    }

    // set text
	let info_text = 'Spheres: ' + num_spheres + '\n' + 'FPS: ' + fps.toFixed(1);
	document.getElementById("info").textContent = info_text;
}
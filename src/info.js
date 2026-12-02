let last_time = 0;
let frames = 0;
let fps = 0;
const fps_update_rate = 100; // ms 

export function update_info(num_spheres, engine_name)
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
	let info_text = 'Engine: ' + engine_name + '\n' + 'Spheres: ' + num_spheres + '\n' + 'FPS: ' + fps.toFixed(1);
	document.getElementById("info").textContent = info_text;
}

// show stats of the sphere under the mouse, or hide if there is none
export function update_hover_info(sphere, mouse_x, mouse_y)
{
    const hover_info = document.getElementById("hover_info");

    if (!sphere)
    {
        hover_info.style.display = 'none';
        return;
    }

    const speed = sphere.velocity.length() * 1000; // engine velocity is per ms, show per second

    hover_info.textContent =
        'Mass: ' + sphere.mass.toFixed(2) + '\n' +
        'Radius: ' + sphere.radius.toFixed(2) + '\n' +
        'Bounciness: ' + sphere.bounciness.toFixed(2) + '\n' +
        'Speed: ' + speed.toFixed(2);

    hover_info.style.left = (mouse_x + 15) + 'px';
    hover_info.style.top = (mouse_y + 15) + 'px';
    hover_info.style.display = 'block';
}
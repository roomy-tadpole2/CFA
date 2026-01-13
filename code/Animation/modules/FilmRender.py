"""
MousePose 3D Rendering Module - Refactored for Jupyter Notebook
Provides functions to render 3D mouse skeleton animations with multiprocessing support.
"""

import numpy as np
import multiprocessing as mp
import imageio
from functools import partial
from tqdm.auto import tqdm
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for multiprocessing

from modules.dataloader import load
from modules import mouse_skeleton
from modules.Normalization import normalize
from modules.Lims import Calculate_Coordinate_Range
from modules import config

preds, coms = None, None  # Global variables to be set in render_video

def init_data():
    global preds, coms
    
    if preds is None or coms is None:
        preds, coms = load()

def render_video(
    time_range=(0, 1),
    output_name='output_video',
    speed=1,
    line_color="#484848",
    dot_color="#0A0A0D",
    dot_flanger_color="#A9A9A9",
    n_workers=None,
    ticksize=60,
    margin=-10
):
    """
    Render a 3D mouse pose video from prediction data.
    
    Parameters
    ----------
    base_dir : str
        Base directory containing the data files, this is taken from main config
    time_range : tuple of (float, float), default=(0, 1)
        Time range in minutes (start_minute, end_minute)
    fps : int, default=30
        Frames per second for rendering
    elev : float, default=20
        Elevation angle for 3D view
    azim : float, default=45
        Azimuth angle for 3D view
    rotate : bool, default=False
        Whether to apply rotation normalization
    output_name : str, default='output_video'
        Output video file name (without extension)
    speed : float, default=1
        Playback speed multiplier
    line_color : str, default="#484848"
        Color for skeleton lines
    dot_color : str, default="#0A0A0D"
        Color for joint dots
    dot_flanger_color : str, default="#A9A9A9"
        Color for joint dot edges
    n_workers : int, optional
        Number of worker processes (default: CPU count)
    
    Returns
    -------
    str
        Path to the saved video file
    
    Examples
    --------
    >>> # Simple usage with default parameters
    >>> render_video('/path/to/data', time_range=(0, 2))
    
    >>> # Custom camera angles and styling
    >>> render_video(
    ...     base_dir='/path/to/data',
    ...     time_range=(1, 3),
    ...     elev=30,
    ...     azim=60,
    ...     rotate=45,
    ...     output_path='my_video.mp4'
    ... )
    """
    base_dir = config.BASE_DIR
    fps = config.FPS; elev = config.ELEV; azim = config.AZIM
    shift = config.SHIFT; rotate = config.ROTATE; Render_Time_Limit = config.Render_Time_Limit
    
    if base_dir is None or base_dir == 'None':
        raise ValueError("base_dir must be specified")
    
    if len(time_range) != 2:
        raise ValueError("time_range must be a tuple of (start_minute, end_minute)")
    
    if (time_range[1] - time_range[0]) <= 0:
        raise ValueError("time_range end must be greater than start")
    
    if (time_range[1] - time_range[0]) > Render_Time_Limit:
        raise ValueError(f"\033[93mWarning: Rendering more than {Render_Time_Limit} minutes is not allowed.\033[0m")
    
    if (shift or rotate):
        output_path = f"{base_dir}/{output_name}_S{shift}_R{rotate}.mp4"
    else:
        output_path = f"{base_dir}/{output_name}_R{azim}.mp4"
    
    init_data()
    
    # Calculate time range in frames
    time_start = int(60 * time_range[0])  # seconds
    time_end = int(60 * time_range[1])    # seconds
    frame_start = time_start * fps
    frame_end = time_end * fps
    
    print(f"Time range: {time_range[0]:.2f} - {time_range[1]:.2f} minutes")
    print(f"Frame range: {frame_start} - {frame_end}")
    
    # Calculate coordinate ranges for consistent plotting

    if (shift):
        xlim = (-100, 100)
        ylim = (-100, 100)
        ticksize = config.ticksize_norm
    else:
        xlim, ylim = Calculate_Coordinate_Range(preds, coms, frame_start, frame_end, margin=margin)
    # Prepare rendering parameters
    render_params = {
        'xlim': xlim,
        'ylim': ylim,
        'zlim': config.ZLIM,
        'fps': fps,
        'elev': elev,
        'azim': azim,
        'shift': shift,
        'rotate': rotate,
        'line_color': line_color,
        'dot_color': dot_color,
        'dot_flanger_color': dot_flanger_color,
        'ticksize': ticksize
    }
    
    # Create partial function with fixed parameters
    render_func = partial(_render_single_frame, **render_params)
    
    # Render frames using multiprocessing
    print(f"Rendering frames with {n_workers or mp.cpu_count()} workers...")
    
    frame_indices = range(frame_start, frame_end)
    
    if n_workers is None:
        n_workers = mp.cpu_count()
    
    with mp.Pool(
        processes=n_workers,
        initializer=init_data
    ) as pool:
        frames = list(tqdm(
            pool.imap(render_func, frame_indices),
            total=len(frame_indices),
            desc="Rendering"
        ))
    
    # Save video
    print(f"Saving video to: {output_path}")
    imageio.mimsave(output_path, frames, fps=fps*speed, format='ffmpeg')
    
    # use green color for success message
    print("\033[92m Video saved successfully!\033[0m")
    print(f"  Duration: {(frame_end - frame_start) / fps:.2f}s")
    print(f"  Frames: {len(frames)}")
    print(f"  Resolution: {frames[0].shape[1]}x{frames[0].shape[0]}")
    
    return output_path


def _render_single_frame(
    i,
    xlim,
    ylim,
    zlim,
    fps,
    elev,
    azim,
    shift,
    rotate,
    line_color,
    dot_color,
    dot_flanger_color,
    ticksize
):
    """
    Render a single frame of the 3D mouse pose.
    
    This function is designed to be called by multiprocessing workers.
    
    Parameters
    ----------
    i : int
        Frame index to render
    preds & coms
        Successively loaded global variables
    xlim, ylim : tuple
        Axis limits for consistent plotting
    fps : int
        Frames per second (for time display)
    elev, azim : float
        Camera angles
    rotate : bool
        Whether to apply rotation normalization
    line_color, dot_color, dot_flanger_color : str
        Color specifications
    
    Returns
    -------
    np.ndarray
        Rendered frame as RGB image array
    """

    global preds, coms
    
    init_data()

    if (preds is None or coms is None):
        raise ValueError("Data not loaded. Ensure preds and coms are initialized.")
    
    # Import matplotlib here for each worker process
    import matplotlib.pyplot as plt
    
    # Create figure
    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(111, projection='3d')
    
    # Get coordinates for this frame
    coords = preds[i]
    coords = np.append(coords, coms[i].reshape(1, 3), axis=0)
    
    # Normalize coordinates

    coords_ = normalize(coords, SHIFT=shift, ROTATE=rotate)
    
    # Extract COM and remove it from plotting coords
    xc, yc, zc = coords_[-1, 0], coords_[-1, 1], coords_[-1, 2]
    coords_ = coords_[:-1, :]
    xs, ys, zs = coords_[:, 0], coords_[:, 1], coords_[:, 2]
    
    # Plot joint points
    ax.scatter(
        xs, ys, zs,
        c=dot_color,
        alpha=0.5,
        s=45,
        edgecolors=dot_flanger_color,
        linewidths=3
    )
    
    # Plot center of mass with glow effect
    ax.scatter(xc, yc, zc, c='red', s=15, alpha=0.4)
    for j, alpha in enumerate(np.linspace(0.3, 0.0, 10)):
        ax.scatter(
            xc, yc, zc,
            c='red',
            s=25*(j+2),
            alpha=alpha,
            edgecolors='none'
        )
    
    # Plot skeleton lines
    for (a, b) in mouse_skeleton.mouse_tail:
        ax.plot(
            [xs[a], xs[b]], [ys[a], ys[b]], [zs[a], zs[b]],
            line_color, linewidth=1, alpha=0.8
        )
    for (a, b) in mouse_skeleton.mouse_limb:
        ax.plot(
            [xs[a], xs[b]], [ys[a], ys[b]], [zs[a], zs[b]],
            line_color, linewidth=1, alpha=0.8
        )
    for (a, b) in mouse_skeleton.mouse_head:
        ax.plot(
            [xs[a], xs[b]], [ys[a], ys[b]], [zs[a], zs[b]],
            line_color, linewidth=1, alpha=0.8
        )
    for (a, b) in mouse_skeleton.mouse_body:
        ax.plot(
            [xs[a], xs[b]], [ys[a], ys[b]], [zs[a], zs[b]],
            line_color, linewidth=1, alpha=0.8
        )
    
    # Set axis properties
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_zlim(0, zlim)
    
    ax.set_xticks(np.arange(ax.get_xlim()[0], ax.get_xlim()[1] + 1, ticksize))
    ax.set_yticks(np.arange(ax.get_ylim()[0], ax.get_ylim()[1] + 1, ticksize))
    
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect([1.5, 1.5, 1])  # X, Y, Z
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    # set grid 
    
    # Add text annotations
    ax.text2D(
        0.95, 0.95,
        f"view_init({elev}, {azim})",
        transform=ax.transAxes,
        fontsize=12,
        ha='right',
        va='top',
        color='gray'
    )
    ax.text2D(
        0.95, 0.85,
        f"COM: ({xc:.1f}, {yc:.1f}, {zc:.1f})",
        transform=ax.transAxes,
        fontsize=12,
        ha='right',
        va='top',
        color='gray'
    )
    
    ax.set_title(f'Frame {i}, Time = {i/fps:.2f}s', fontsize=20, pad=20)
    
    plt.tight_layout()
    
    # Convert figure to image array
    fig.canvas.draw()
    image = np.frombuffer(fig.canvas.buffer_rgba(), dtype='uint8')
    image = image.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    image = image[..., :3]  # Remove alpha channel
    
    plt.close(fig)
    
    return image
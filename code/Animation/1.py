import numpy as np
import multiprocessing as mp
import imageio

from scipy.io import loadmat
from tqdm import tqdm

base_dir = r'..\..\CFA-A\controlCFA_1A'

TIME_START = 60*3; TIME_END = (int)(60*3.5) # SECONDS

FPS = 60
ELEV = 12
# AZIM = 205
AZIM = 255
ROTATE = False

line_color = "#484848"
dot_color = "#0A0A0D"
dot_flanger_color = "#A9A9A9"

file_path = rf'{base_dir}\DANNCE\predict_results\MAX_1layer\save_data_AVG0.mat'
com_file_path = rf'{base_dir}\COM\predict_results\com3d0_fixed.mat'

data = loadmat(file_path)
com_data = loadmat(com_file_path)

preds = data['pred'].transpose(0, 2, 1)  # shape: (frames, landmarks, xyz)
coms = com_data['com']

xyz_all = preds.reshape(-1, 3)

x_all, y_all = xyz_all[:, 0], xyz_all[:, 1]

x_range = x_all.min(), x_all.max()
y_range = y_all.min(), y_all.max()

x_pad = (x_range[1] - x_range[0]) * -0.02
y_pad = (y_range[1] - y_range[0]) * -0.02

xlim = (-80, 80)
ylim = (-80, 80)

mouse_head = [
    (0, 1), (1, 2), (0, 2),
    # (2, 3),
    (1, 3), (0, 3),
    (2, 15), (2, 11)
]
mouse_body = [
    (3, 4), (4, 5),
    # (4, 18), (4, 21),
    (11, 15),
    (3, 11), (3, 15), (11, 18), (15, 21),
    (5, 18), (5, 21)
]
mouse_tail = [
    (5, 6),           
    (6, 7)
]
mouse_limb = [
    (21, 20), (20, 19),
    (18, 17), (17, 16),
    (11, 10), (10, 9), (9, 8),
    (15, 14), (14, 13), (13, 12)
]

n_frames = preds.shape[0]

def rotate(coords, theta):

    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotation_matrix = np.array([
        [cos_theta, -sin_theta, 0],
        [sin_theta, cos_theta, 0],
        [0, 0, 1]
    ])
    return coords @ rotation_matrix.T

def normalize(coords, ROTATE=True):

    xs, ys, zs = coords[:, 0], coords[:, 1], coords[:, 2]
    offset = [xs[4], ys[4], zs[4]]

    for i in range(len(xs)):
        xs[i] -= offset[0]
        ys[i] -= offset[1]
    
    coords = np.stack([xs, ys, zs], axis=1)

    if (ROTATE==False): return coords
    
    while (True):
        if (xs[5]>=0 and ys[5]<=0): break
        coords_ = rotate(coords, np.pi/2)
        xs, ys, zs = coords_[:, 0], coords_[:, 1], coords_[:, 2]
        coords = coords_

    if (ys[4]!=0): raise ValueError("ys[4] should be 0 after rotation")
    theta = np.arctan(np.abs((ys[5]-ys[4])/(xs[5]-xs[4])))

    coords = rotate(coords, theta)
    return coords

def render_frame(i):
    
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(111, projection='3d')

    coords = preds[i]
    coords = np.append(coords, coms[i].reshape(1, 3), axis=0)

    coords_ = normalize(coords, ROTATE=ROTATE)
    # remove the last point (COM) for plotting dots
    xc, yc, zc = coords_[-1, 0], coords_[-1, 1], coords_[-1, 2]
    coords_ = coords_[:-1, :]
    xs, ys, zs = coords_[:, 0], coords_[:, 1], coords_[:, 2]

    offset = [xs[4], ys[4], zs[4]]
    
    xc -= offset[0]
    yc -= offset[1]

    ax.scatter(xs, ys, zs, c=dot_color, alpha=0.5, s=45, edgecolors=dot_flanger_color, linewidths=3)

    # COM
    ax.scatter(xc, yc, zc, c='red', s=15, alpha=0.4)

    for j, alpha in enumerate(np.linspace(0.3, 0.0, 10)):
        ax.scatter(xc, yc, zc, c='red', s=25*(j+2), alpha=alpha, edgecolors='none')
        
    for (a, b) in mouse_tail:
        ax.plot([xs[a], xs[b]], [ys[a], ys[b]], [zs[a], zs[b]], line_color, linewidth=1, alpha=0.8)
    for (a, b) in mouse_limb:
        ax.plot([xs[a], xs[b]], [ys[a], ys[b]], [zs[a], zs[b]], line_color, linewidth=1, alpha=0.8)
    for (a, b) in mouse_head:
        ax.plot([xs[a], xs[b]], [ys[a], ys[b]], [zs[a], zs[b]], line_color, linewidth=1, alpha=0.8)
    for (a, b) in mouse_body:
        ax.plot([xs[a], xs[b]], [ys[a], ys[b]], [zs[a], zs[b]], line_color, linewidth=1, alpha=0.8)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_zlim(0, 100)

    ax.set_xticks(np.arange(ax.get_xlim()[0], ax.get_xlim()[1] + 1, 30))
    ax.set_yticks(np.arange(ax.get_ylim()[0], ax.get_ylim()[1] + 1, 30))

    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_box_aspect([1.5, 1.5, 1]) # X, Y, Z

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    ax.text2D(0.95, 0.95, f"view_init({ELEV}, {AZIM})", transform=ax.transAxes,
            fontsize=12, ha='right', va='top', color='gray')
    #text comd xyz
    ax.text2D(0.95, 0.85, f"COM: ({xc:.1f}, {yc:.1f}, {zc:.1f})", transform=ax.transAxes,
            fontsize=12, ha='right', va='top', color='gray')

    ax.set_title(f'Frame {i}, Time = {i/FPS:.2f}s', fontsize=20, pad=20)

    plt.tight_layout()

    fig.canvas.draw()
    image = np.frombuffer(fig.canvas.buffer_rgba(), dtype='uint8')
    image = image.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    image = image[..., :3]
    plt.close(fig)
    return image

if __name__ == "__main__":

    RENDER_FRAME_START = TIME_START * FPS
    RENDER_FRAME_END = TIME_END * FPS

    print("rendering frames:", RENDER_FRAME_START, "to", RENDER_FRAME_END)

    with mp.Pool(mp.cpu_count()) as pool:
        frames = list(tqdm(pool.imap(render_frame, range(RENDER_FRAME_START, RENDER_FRAME_END)),
                            total=RENDER_FRAME_END - RENDER_FRAME_START))

    # output_path = rf'videos\dannce_prediction_{RENDER_FRAME_START}_{RENDER_FRAME_END}.mp4'
    output_path = f'{base_dir}/1_video_tmp_rotate_{ROTATE}.mp4'

    SPEED = 1
    imageio.mimsave(output_path, frames, fps=FPS*SPEED, format='ffmpeg')

    print(f"Saved 3D pose video to: {output_path}")

import numpy as np
import modules.mouse_skeleton as mouse_skeleton
import modules.Normalization as Nor
import matplotlib.pyplot as plt

from scipy.io import loadmat

def SingleFrameRender(i):

    from . import config

    base_dir = config.BASE_DIR
    FPS = config.FPS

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

    xlim = (-80, 80)
    ylim = (-80, 80)

    mouse_head = mouse_skeleton.mouse_head
    mouse_body = mouse_skeleton.mouse_body
    mouse_tail = mouse_skeleton.mouse_tail
    mouse_limb = mouse_skeleton.mouse_limb

    n_frames = preds.shape[0]

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(111, projection='3d')

    coords = preds[i]
    coords = np.append(coords, coms[i].reshape(1, 3), axis=0)

    coords_ = Nor.normalize(coords, ROTATE=ROTATE)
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

    return fig, ax
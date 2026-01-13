import os
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from scipy.io import loadmat
import matplotlib.pyplot as plt
import imageio

def single_frame_render(base_dir, key_frame, save=None, Text=False):

    DEBUG = False

    FPS = 60
    ELEV = 12
    AZIM = 205

    file_path = rf'{base_dir}\DANNCE\predict_results\MAX_1layer\save_data_AVG0.mat'
    com_file_path = rf'{base_dir}\COM\predict_results\com3d0_fixed.mat'

    data = loadmat(file_path)
    com_data = loadmat(com_file_path)

    if DEBUG:
        for key in data.keys():
            print(key)
            print(data[key])
        # print(data['pred'].shape)

    preds = data['pred'].transpose(0, 2, 1)  # shape: (frames, landmarks, xyz)
    coms = com_data['com']

    xyz_all = preds.reshape(-1, 3)

    x_all, y_all = xyz_all[:, 0], xyz_all[:, 1]

    x_range = x_all.min(), x_all.max()
    y_range = y_all.min(), y_all.max()

    x_pad = (x_range[1] - x_range[0]) * -0.02
    y_pad = (y_range[1] - y_range[0]) * -0.02

    xlim = (x_range[0] - x_pad, x_range[1] + x_pad)
    ylim = (y_range[0] - y_pad, y_range[1] + y_pad)

    mouse_head = [
        (0, 1), (1, 2), (0, 2), (2, 3), (1, 3), (0, 3)    # 鼠头
    ]
    mouse_body = [
        (3, 4), (4, 5), (4, 18), (4, 21),
        (11, 15),
        (3, 11), (3, 15), (11, 18), (15, 21),
        (5, 18), (5, 21)
    ]
    mouse_tail = [
        (5, 6),           
        (6, 7)                             # 鼠尾
    ]
    mouse_limb = [
        (21, 20), (20, 19),
        (18, 17), (17, 16),
        (11, 10), (10, 9), (9, 8),
        (15, 14), (14, 13), (13, 12)
    ]

    from tqdm import tqdm
    import imageio
    import multiprocessing as mp

    n_frames = preds.shape[0]

    def render_frame(i):

        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')

        coords = preds[i]
        xs, ys, zs = coords[:, 0], coords[:, 1], coords[:, 2]
        xc, yc, zc = coms[i]

        ax.scatter(xs, ys, zs, c='blue', alpha=0.7, s=3)

        # COM
        # ax.scatter(xc, yc, zc, c='red', s=25, alpha=1.0)

        # for j, alpha in enumerate(np.linspace(0.3, 0.0, 10)):
            # ax.scatter(xc, yc, zc, c='red', s=25*(j+2), alpha=alpha, edgecolors='none')

        if Text:
            for j in range(len(xs)):
                if (j==8 or j==13): continue
                ax.text(xs[j], ys[j], zs[j], str(j), color='black', fontsize=6)

        for (a, b) in mouse_tail:
            ax.plot([xs[a], xs[b]], [ys[a], ys[b]], [zs[a], zs[b]], 'green', alpha=0.9)
        for (a, b) in mouse_limb:
            ax.plot([xs[a], xs[b]], [ys[a], ys[b]], [zs[a], zs[b]], 'green', alpha=0.75)
        for (a, b) in mouse_head:
            ax.plot([xs[a], xs[b]], [ys[a], ys[b]], [zs[a], zs[b]], 'red', alpha=0.85)
        for (a, b) in mouse_body:
            ax.plot([xs[a], xs[b]], [ys[a], ys[b]], [zs[a], zs[b]], 'orange', alpha=0.85)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_zlim(0, 135)

        ax.set_xticks(np.arange(ax.get_xlim()[0], ax.get_xlim()[1] + 1, 50))
        ax.set_yticks(np.arange(ax.get_ylim()[0], ax.get_ylim()[1] + 1, 40))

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

        return fig, ax
    
    fig, ax = render_frame(key_frame)

    if (save=='default'):
        dir = base_dir.split('\\')[-1]

        #check dir first
        if not os.path.exists(r'..\figure'):
            os.makedirs(r'..\figure', exist_ok=False)
            print(f'Create directory ..\\figure')

        os.makedirs(r'..\figure\Singles', exist_ok=True)
        plt.savefig(rf'..\figure\Singles\single_frame{key_frame}_render_{dir}_{Text}.png', dpi=300)
        print(f'Saved figure to ..\\figure\\Singles\\single_frame{key_frame}_render_{dir}_{Text}.png')

        plt.close(fig)
    else:
        plt.show()
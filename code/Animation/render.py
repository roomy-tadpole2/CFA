import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from scipy.io import loadmat
import imageio

# 加载数据

DEBUG = False

FPS = 60
ELEV = 12
AZIM = 205 # increase to rotate clockwise
#fit cam5

TIME_START = 60*1; TIME_END = (int)(60*1.5) # SECONDS

base_dir = "controlCFA_5A"

file_path = rf'..\..\CFA-A\{base_dir}\DANNCE\predict_results\MAX_1layer\save_data_AVG0.mat'
com_file_path = rf'..\..\CFA-A\{base_dir}\COM\predict_results\com3d0_fixed.mat'

# cap = TIME_START*FPS
cap = 0

data = loadmat(file_path)
com_data = loadmat(com_file_path)

if DEBUG:
    for key in data.keys():
        print(key)
        print(data[key])
    # print(data['pred'].shape)

preds = data['pred'].transpose(0, 2, 1)  # shape: (frames, landmarks, xyz)
coms = com_data['com']

# 全部 landmark 坐标：shape (frames, landmarks, 3)
xyz_all = preds.reshape(-1, 3)

# 取出 x, y 坐标
x_all, y_all = xyz_all[:, 0], xyz_all[:, 1]

# 找到 min/max
x_range = x_all.min(), x_all.max()
y_range = y_all.min(), y_all.max()

x_pad = (x_range[1] - x_range[0]) * -0.02
y_pad = (y_range[1] - y_range[0]) * -0.02

xlim = (x_range[0] - x_pad, x_range[1] + x_pad)
ylim = (y_range[0] - y_pad, y_range[1] + y_pad)

# print(f"xlim: {xlim}, ylim: {ylim}")

# 设置连接骨架结构
mouse_head = [
    (0, 1), (1, 2), (0, 2), (2, 3), (1, 3), (0, 3)    # 鼠头！
]
mouse_body = [
    (3, 4), (4, 5), (4, 18), (4, 21),
    (11, 15),
    (3, 11), (3, 15), (11, 18), (15, 21),
    (5, 18), (5, 21)
]
mouse_tail = [
    (5, 6),           
    (6, 7)                             # 鼠尾巴？
    # ... ← 你可以自定义连接规则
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

TEXT = False

n_frames = preds.shape[0]

def render_frame(i):
    import matplotlib.pyplot as plt  # 必须在子进程内导入

    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(111, projection='3d')

    coords = preds[i - cap]  # (22, 3)
    xs, ys, zs = coords[:, 0], coords[:, 1], coords[:, 2]
    xc, yc, zc = coms[i]

    ax.scatter(xs, ys, zs, c='blue', alpha=0.7, s=8)

    # COM
    ax.scatter(xc, yc, zc, c='red', s=50, alpha=1.0)

    for j, alpha in enumerate(np.linspace(0.3, 0.0, 10)):
        ax.scatter(xc, yc, zc, c='red', s=50*(j+2), alpha=alpha, edgecolors='none')

    if TEXT:
        for j in range(len(xs)):
            ax.text(xs[j], ys[j], zs[j], str(j), color='black', fontsize=10)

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
    ax.set_box_aspect([1.5, 1.7, 1]) # X, Y, Z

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

# 并行生成所有帧
if __name__ == "__main__":

    #use red color to remind user if cap!=0
    if cap != 0:
        print("\033[91m" + "Warning: TIME_START is set, the dannce pred will start from frame " + str(cap) + "\033[0m")
    print("total frames:", n_frames)

    RENDER_FRAME_START = TIME_START * FPS
    RENDER_FRAME_END = TIME_END * FPS

    print("rendering frames:", RENDER_FRAME_START, "to", RENDER_FRAME_END)

    with mp.Pool(mp.cpu_count()) as pool:
        frames = list(tqdm(pool.imap(render_frame, range(RENDER_FRAME_START, RENDER_FRAME_END)),
                           total=RENDER_FRAME_END - RENDER_FRAME_START))

    # output_path = rf'videos\dannce_prediction_{RENDER_FRAME_START}_{RENDER_FRAME_END}.mp4'
    output_path = rf'tmp\dannce_prediction_{RENDER_FRAME_START}_{RENDER_FRAME_END}.mp4'

    SPEED = 1
    imageio.mimsave(output_path, frames, fps=FPS*SPEED, format='ffmpeg')

    print(f"Saved 3D pose video to: {output_path}")

import numpy as np

def shift(coords, offset_point_index=4):
    xs, ys, zs = coords[:, 0], coords[:, 1], coords[:, 2]
    offset = [xs[offset_point_index], ys[offset_point_index], zs[offset_point_index]]

    for i in range(len(xs)):
        xs[i] -= offset[0]
        ys[i] -= offset[1]
    
    coords = np.stack([xs, ys, zs], axis=1)
    return coords

def rotate(coords, theta):

    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    rotation_matrix = np.array([
        [cos_theta, -sin_theta, 0],
        [sin_theta, cos_theta, 0],
        [0, 0, 1]
    ])
    return coords @ rotation_matrix.T

def normalize(coords, SHIFT=True, ROTATE=True):

    if (SHIFT==False): return coords

    coords = shift(coords, offset_point_index=4)

    if (ROTATE==False): return coords

    xs, ys, zs = coords[:, 0], coords[:, 1], coords[:, 2]
    
    while (True):
        if (xs[5]>=0 and ys[5]<=0): break
        coords_ = rotate(coords, np.pi/2)
        xs, ys, zs = coords_[:, 0], coords_[:, 1], coords_[:, 2]
        coords = coords_

    if (ys[4]!=0): raise ValueError("ys[4] should be 0 after rotation")
    theta = np.arctan(np.abs((ys[5]-ys[4])/(xs[5]-xs[4])))

    coords = rotate(coords, theta)
    return coords
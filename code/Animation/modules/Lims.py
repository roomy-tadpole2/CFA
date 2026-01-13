import numpy as np

def Calculate_Coordinate_Range(preds, coms, frame_start, frame_end, margin=-10):

    xyz_all = preds[frame_start:frame_end].reshape(-1, 3)
    coms_all = coms[frame_start:frame_end].reshape(-1, 3)
    xyz_all = np.vstack((xyz_all, coms_all))
    
    x_all, y_all = xyz_all[:, 0], xyz_all[:, 1]
    
    x_min, x_max = x_all.min(), x_all.max()
    y_min, y_max = y_all.min(), y_all.max()
    
    xlim = (x_min - margin, x_max + margin)
    ylim = (y_min - margin, y_max + margin)
    
    return xlim, ylim
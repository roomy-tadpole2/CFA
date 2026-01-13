from scipy.io import loadmat

def load(base_dir = 'None'):

    if (base_dir == 'None'):
        from modules import config
        base_dir = config.BASE_DIR
        if (base_dir == 'None'):
            raise ValueError("Please set BASE_DIR in config or pass base_dir argument")
    
    file_path = rf'{base_dir}\DANNCE\predict_results\MAX_1layer\save_data_AVG0.mat'
    com_file_path = rf'{base_dir}\COM\predict_results\com3d0_fixed.mat'

    data = loadmat(file_path)
    com_data = loadmat(com_file_path)

    preds = data['pred'].transpose(0, 2, 1)  # shape: (frames, landmarks, xyz)
    # print("\033[92mdataloader: Loaded preds with shape:\033[0m", preds.shape)
    coms = com_data['com']

    return preds, coms
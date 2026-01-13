from modules.SingleFrameRender import SingleFrameRender
from modules.dataloader import load
from modules.TwoDim_FrameRender import TwoDim_FrameRender

class Config:
    
    BASE_DIR = 'None'
    FPS = 60

    #render config
    ELEV = 12
    AZIM = 255 # increase to rotate clockwise

    SHIFT = False
    ROTATE = False

    Render_Time_Limit = 3 # in minutes
    Time_minute_tuple = ()

    ZLIM = 120
    ticksize_norm = 40

config = Config()

def init_module(**kwargs):
    for k, v in kwargs.items():
        if hasattr(config, k):
            setattr(config, k, v)
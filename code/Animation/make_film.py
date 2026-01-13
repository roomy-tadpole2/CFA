import modules.FilmRender as FilmRender
import modules

shift, rotate = True, True

modules.init_module(BASE_DIR = r'..\..\CFA-A\controlCFA_1A',
                    SHIFT = shift,
                    ROTATE = rotate,
                    AZIM = 235,
                    )

if __name__ == '__main__':
    FilmRender.init_data()
    video_output_path = FilmRender.render_video(
        time_range=(2, 2.5),
        output_name='FilmRender_test', margin=-15, ticksize=50
    )
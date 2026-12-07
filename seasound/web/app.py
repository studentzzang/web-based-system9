import os
from pathlib import Path

from flask import Flask, render_template
from data_io.project_config import project_settings
from web.stft_api import stft_bp
from web.explorer_api import explorer_bp
from web.traffic_api import traffic_bp
from web.simulator_api import simulator_bp
from web.robustness_api import bp as robustness_bp
from web.classifier_api import classifier_bp 
from web.experiments_api import bp as experiments_bp

app = Flask(__name__)
app.register_blueprint(stft_bp)
settings = project_settings()
app.config.update(
    RUNS_ROOT=str(settings["runs_root"]),
    EXPLORER_LOG_ROOT=os.environ.get("EXPLORER_LOG_ROOT", str(settings["runs_root"] / "explorer")),
    AUDIO_ROOT=str(settings["wav_root"]),
    RECORDINGS_CSV=str(settings["catalog_csv"]),
    AIS_CSV=str(settings["ais_csv"]),
    SIMULATOR_CONFIG=str(settings["simulator_config"]),
    SIMULATOR_RUNS_ROOT=os.environ.get('SEASOUND_SIMULATOR_RUNS_ROOT', str(settings["runs_root"])),
    ROBUSTNESS_RUNS_ROOT=str(settings["runs_root"]),
    AUDIO_PLAYBACK_CACHE=str(Path(app.instance_path) / 'playback'),
)
app.register_blueprint(robustness_bp)
app.register_blueprint(explorer_bp)
app.register_blueprint(traffic_bp)
app.register_blueprint(simulator_bp)
app.register_blueprint(classifier_bp)   
app.register_blueprint(experiments_bp)


@app.get('/')
def index():
    return render_template('index.html', page='index', title='프로젝트 홈')


@app.get('/explorer')
def explorer():
    return render_template('explorer.html', page='explorer', title='음향 분석')


@app.get('/classifier')
def classifier():
    return render_template('classifier.html', page='classifier', title='AI 선종 분류')


@app.get('/traffic')
def traffic():
    return render_template('traffic.html', page='traffic', title='AIS 항적 지도')


@app.get('/simulator')
def simulator():
    return render_template('simulator.html', page='simulator', title='가상 수중청음기')


if __name__ == '__main__':
    app.run(debug=True)

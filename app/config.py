import logging
import os
from pathlib import Path

from app import APP_NAME as APP_NAME

VERSION = "1.0"
PROJECT_URL = "https://github.com/Yukionshitan/VideoCaptione2"
YEAR = 2025

# 路径
ROOT_PATH = Path(__file__).parent
APP_ICON_PATH = ROOT_PATH / "assets" / "jimaku-studio.ico"

RESOURCE_PATH = ROOT_PATH.parent / "resource"
_DATA_ROOT = Path(
    os.environ.get("JIMAKU_STUDIO_DATA_ROOT") or os.environ.get("VIDEOCAPTIONER_DATA_ROOT") or ROOT_PATH.parent
)
APPDATA_PATH = _DATA_ROOT / "AppData"
WORK_PATH = _DATA_ROOT / "work-dir"


BIN_PATH = RESOURCE_PATH / "bin"
ASSETS_PATH = RESOURCE_PATH / "assets"
SUBTITLE_STYLE_PATH = RESOURCE_PATH / "subtitle_style"

LOG_PATH = APPDATA_PATH / "logs"
SETTINGS_PATH = APPDATA_PATH / "settings.json"
CACHE_PATH = APPDATA_PATH / "cache"
MODEL_PATH = APPDATA_PATH / "models"

FASER_WHISPER_PATH = BIN_PATH / "Faster-Whisper-XXL"
_XXL_CANDIDATE_PATH = BIN_PATH / "Faster-Whisper-XXL-r245.4"
if (_XXL_CANDIDATE_PATH / "activated.json").is_file() and (
    _XXL_CANDIDATE_PATH / "faster-whisper-xxl.exe"
).is_file():
    FASER_WHISPER_PATH = _XXL_CANDIDATE_PATH

# 日志配置
LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# 环境变量添加 bin 路径，添加到PATH开头以优先使用
os.environ["PATH"] = str(BIN_PATH) + os.pathsep + os.environ["PATH"]
os.environ["PATH"] = str(FASER_WHISPER_PATH) + os.pathsep + os.environ["PATH"]

# An invalid override makes python-vlc exit before it can discover system VLC.
if (BIN_PATH / "vlc" / "libvlc.dll").is_file():
    os.environ.setdefault("PYTHON_VLC_MODULE_PATH", str(BIN_PATH / "vlc"))

# 创建路径
for p in [CACHE_PATH, LOG_PATH, WORK_PATH, MODEL_PATH]:
    p.mkdir(parents=True, exist_ok=True)

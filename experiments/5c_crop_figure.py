# ── 저장소 루트 기준으로 실행: 어느 폴더에서 실행해도 data/, models/, results*/ 상대 경로와
#    루트 모듈(heatmap_engine, core.net) import 가 동작하도록 한다.
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import cv2
for name in ["forward", "reverse", "merged"]:
    img = cv2.imread(f"fig_video_03_frame_0169_{name}.png")
    crop = img[300:1300, 150:2800]   # 확인하며 조정
    cv2.imwrite(f"crop_0169_{name}.png", crop)
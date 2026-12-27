"""Single owner for camera/video creation and Windows capture options."""
import os
from typing import Optional
import cv2

def open_source(source: int | str) -> Optional[cv2.VideoCapture]:
    """카메라 핸들을 만든다. 자동 재연결에서도 같은 함수를 사용한다."""
    if os.name == "nt" and isinstance(source, int) and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        return None
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if isinstance(source,int):
            for key,prop in (("KKWAK_CAMERA_AUTO_EXPOSURE","CAP_PROP_AUTO_EXPOSURE"),("KKWAK_CAMERA_EXPOSURE","CAP_PROP_EXPOSURE"),("KKWAK_CAMERA_AUTOFOCUS","CAP_PROP_AUTOFOCUS"),("KKWAK_CAMERA_FOCUS","CAP_PROP_FOCUS")):
                if key in os.environ and hasattr(cv2,prop):
                    try:cap.set(getattr(cv2,prop),float(os.environ[key]))
                    except (ValueError,cv2.error):pass
    except (AttributeError, cv2.error):
        pass
    return cap


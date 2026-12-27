"""Latest-frame adapters; preserve capture timestamp and never invent a measurement."""
import json
import os
import threading
from pathlib import Path

class LatestFrame:
    """Single-writer memory channel for offline A/B; identical validation to JSON."""
    def __init__(self):
        self._lock=threading.Lock(); self._data=None
    def publish(self, row):
        # Serialize outside the lock: caller cannot mutate a published record.
        data=json.dumps(row,allow_nan=False)
        with self._lock:self._data=data
    def read_record(self):
        with self._lock:data=self._data
        if data is None:raise FileNotFoundError('No camera frame published')
        return json.loads(data)

def read_text_shared(path):
    """Windows reader explicitly allows atomic replacement of the JSON file."""
    if os.name!='nt' or not isinstance(path,(str,os.PathLike)):
        return path.read_text(encoding='utf-8') if hasattr(path,'read_text') else Path(path).read_text(encoding='utf-8')
    import ctypes, msvcrt
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    create=kernel.CreateFileW
    create.argtypes=(wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE)
    create.restype=wintypes.HANDLE
    close=kernel.CloseHandle;close.argtypes=(wintypes.HANDLE,);close.restype=wintypes.BOOL
    handle=create(str(path),0x80000000,0x7,None,3,0x80,None)
    if handle==ctypes.c_void_p(-1).value:
        code=ctypes.get_last_error()
        if code in (2,3):raise FileNotFoundError(str(path))
        if code in (5,32,33):raise PermissionError(str(path))
        raise ctypes.WinError(code)
    try:fd=msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY)
    except BaseException:close(handle);raise
    with os.fdopen(fd,'r',encoding='utf-8') as stream:return stream.read()

class BufferedCamera:
    """Background file reader. Never restamp or reuse a frame after a failed read.

    Only the latest successfully parsed record is retained. Source failures are
    exposed to the controller; the original camera freshness checks remain active.
    """
    def __init__(self,path,poll_s=.010):
        self.path=Path(path);self.poll_s=poll_s;self._lock=threading.Lock()
        self._stop=threading.Event();self._row=None;self._error=FileNotFoundError(str(path));self._thread=None
    def __enter__(self):
        self._thread=threading.Thread(target=self._loop,daemon=True);self._thread.start();return self
    def __exit__(self,*_):
        self._stop.set();self._thread.join(1.)
    def _loop(self):
        while not self._stop.is_set():
            try:
                row=shared_camera_record(self.path)
                if row is None: row=json.loads(read_text_shared(self.path))
                row=ordered_camera_record(self.path,row)
                error=None
            except (PermissionError,FileNotFoundError,json.JSONDecodeError) as exc:
                # Retry a torn publication only. Never restamp or reuse a failed frame.
                row=None;error=exc
                for _ in range(3):
                    if self._stop.wait(.002):return
                    try:
                        current=shared_camera_record(self.path)
                        if current is None:current=json.loads(read_text_shared(self.path))
                        row=ordered_camera_record(self.path,current)
                        error=None
                        break
                    except (OSError,ValueError) as retry_error:
                        error=retry_error
                        if not isinstance(error,(PermissionError,FileNotFoundError,json.JSONDecodeError)):break
            except (OSError,ValueError) as exc:
                row=None;error=exc
            with self._lock:self._row=row;self._error=error
            self._stop.wait(self.poll_s)
    def read_record(self):
        with self._lock:
            if self._error is not None:raise self._error
            return self._row


# Cross-process latest-frame transport. A commit header and CRC detect torn reads;
# one GUI writer only (existing launcher process lock). Capture stamps are unchanged.
import hashlib
import mmap
import struct
import time
import zlib

class SharedFrame:
    SIZE=65536
    HEADER=struct.Struct('<QQI4x')
    def __init__(self,path=None,*,mapping=None):
        if mapping is None:
            if os.name!='nt': raise OSError('Named camera mapping is Windows-only')
            identity=os.path.normcase(os.path.abspath(os.fspath(path)))
            name='Local\\KKWAK_CAMERA_'+hashlib.sha256(identity.encode('utf-8')).hexdigest()[:32]
            mapping=mmap.mmap(-1,self.SIZE,tagname=name,access=mmap.ACCESS_WRITE)
        self.mapping=mapping
    def publish(self,row):
        payload=json.dumps(row,allow_nan=False,separators=(',',':')).encode('utf-8')
        if not payload or len(payload)>self.SIZE-self.HEADER.size:raise ValueError('Camera frame exceeds shared mapping')
        seq=time.perf_counter_ns() or 1
        self.mapping[:self.HEADER.size]=self.HEADER.pack(0,0,0)
        self.mapping[self.HEADER.size:self.HEADER.size+len(payload)]=payload
        self.mapping[:self.HEADER.size]=self.HEADER.pack(seq,len(payload),zlib.crc32(payload))
    def read_record(self):
        for _ in range(3):
            first=self.mapping[:self.HEADER.size]
            seq,n,crc=self.HEADER.unpack(first)
            if not seq or not 0<n<=self.SIZE-self.HEADER.size:continue
            payload=self.mapping[self.HEADER.size:self.HEADER.size+n]
            if first!=self.mapping[:self.HEADER.size] or zlib.crc32(payload)!=crc:continue
            return json.loads(payload)
        raise FileNotFoundError('No committed shared camera frame')
    def close(self):self.mapping.close()

_shared_readers={}
def shared_camera_record(path, max_age=.18):
    if os.name!='nt' or not isinstance(path,(str,os.PathLike)) or Path(path).name!='observer_state.json':return None
    if os.environ.get('KKWAK_CAMERA_FILE_ONLY')=='1':return None
    try:
        key=os.path.normcase(os.path.abspath(os.fspath(path)))
        if key not in _shared_readers:_shared_readers[key]=SharedFrame(path)
        row=_shared_readers[key].read_record()
        # Do not let an abandoned mapping mask a newer JSON camera process.
        from kkwak_comm.core.control_clock import camera_stamp,control_now
        age=control_now()-camera_stamp(row)
        return row if 0<=age<=max_age else None
    except (OSError,ValueError,TypeError,KeyError):return None

# A torn shared-memory read may fall back to an older disk record. Never
# forward it as a newer frame or convert that expected race into fatal clock regression.
_latest_live_stamps={}
def ordered_camera_record(path,row):
    if not isinstance(path,(str,os.PathLike)) or Path(path).name!='observer_state.json':return row
    from kkwak_comm.core.control_clock import camera_stamp
    stamp=camera_stamp(row)
    key=os.path.normcase(os.path.abspath(os.fspath(path)))
    last=_latest_live_stamps.get(key)
    if last is not None and stamp<last:
        raise FileNotFoundError('Camera publication in progress; disk fallback is older than last observation')
    _latest_live_stamps[key]=stamp
    return row

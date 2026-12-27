"""Default nonblocking UDP I/O worker for the R3.1 command contract.

One transaction at a time. No queued motor targets, speculative observer state,
clock restamping, or changes to firmware. The controller must consume the ACK
before advancing its action history. All normal socket I/O belongs to the worker.
"""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import hmac
import select
import threading
import time

from ..core.control_clock import control_now
from ..wifi.wifi_transport import Wifi, WifiNoResponse, signed, MAX_PACKET, PORT, connect


class _Job:
    def __init__(self, deadline, motion):
        self.deadline = deadline
        self.motion = motion
        self.cancelled = threading.Event()
        self.gate = threading.Lock()
        self.future = None

    def cancel(self):
        # Same gate as nonblocking send: no send can begin after cancel returns.
        with self.gate:
            self.cancelled.set()

    def check(self):
        if self.cancelled.is_set():
            raise WifiNoResponse('UDP transaction cancelled; delivery unknown')


class AsyncWifi(Wifi):
    async_io = True

    def __init__(self, connection, key, timeout=.080):
        super().__init__(connection, key, timeout)
        self.socket.setblocking(False)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='kkwak-udp')
        self._tx = ThreadPoolExecutor(max_workers=1, thread_name_prefix='kkwak-tx')
        self._local = threading.local()
        self._pending = None
        self._lock = threading.RLock()
        self._uncertain = False
        self._closed = False
        self.async_submissions = self.async_cancelled = 0

    def _submit(self, fn, deadline, motion=False):
        with self._lock:
            if self._closed:
                raise OSError('UDP worker closed')
            if self._pending is not None:
                raise OSError('UDP transaction already pending; no queue allowed')
            if motion and self._uncertain:
                raise OSError('Previous SET delivery uncertain; stop and reconnect required')
            job = _Job(deadline, motion)
            self._pending = job
            self.async_submissions += 1
            def run():
                self._local.job = job
                try:
                    job.check()
                    return fn()
                except BaseException:
                    if job.motion:
                        self._uncertain = True
                    raise
                finally:
                    self._local.job = None
            try:
                job.future = self._pool.submit(run)
            except BaseException:
                job.cancel()
                if job.motion:
                    self._uncertain = True
                self._pending = None
                raise
            return job

    def _release(self, job):
        with self._lock:
            if self._pending is job and job.future.done():
                self._pending = None

    def cancel_pending(self):
        with self._lock:
            job = self._pending
        if job is None:
            return
        job.cancel()
        if job.motion:
            self._uncertain = True
        self.async_cancelled += 1
        # Worker uses nonblocking I/O and checks cancel at least every 5ms when
        # scheduled. Keep the pending slot occupied if it has not actually ended.
        try:
            job.future.result(timeout=.25)
        except FutureTimeout:
            if not job.future.done():
                raise OSError('UDP worker did not stop; use physical power switch')
        except Exception:
            pass
        finally:
            self._release(job)

    def finish(self, job):
        with self._lock:
            if self._pending is not job:
                raise OSError('UDP transaction handle is not current')
        try:
            # Worker enforces actual original deadline; extra wait here is only
            # for handing off its result, not for permission to send/accept ACK.
            try:
                result = job.future.result(timeout=max(0., job.deadline-time.perf_counter())+.05)
            except FutureTimeout:
                if job.future.done():
                    return job.future.result()  # preserve WifiNoResponse type
                self.cancel_pending()
                raise WifiNoResponse('Wi-Fi no response on SET (UDP 42120): worker handoff timeout')
            return result
        except BaseException:
            if not job.future.done():
                self.cancel_pending()
            raise
        finally:
            self._release(job)

    def submit_set(self, angles, timeout=None, *, send_before=None):
        wait = self.timeout if timeout is None else min(.115 if self.supports_set_retry else self.timeout, float(timeout))
        deadline = time.perf_counter()+wait
        values = tuple(int(a) for a in angles)  # immutable candidate snapshot
        if len(values)!=8:
            raise ValueError('Expected 8 motor targets')
        if wait<=0 or (send_before is not None and control_now()>=send_before):
            raise WifiNoResponse('No remaining safe SET time')
        def run():
            # The R3.1.0 retry schedule and same-sequence semantics are retained.
            remaining = deadline-time.perf_counter()
            if remaining<=0:
                raise WifiNoResponse('No remaining safe SET time')
            super(AsyncWifi,self).set(values,timeout=remaining,send_before=send_before)
            return time.perf_counter()
        return self._submit(run,deadline,motion=True)

    def set(self, angles, timeout=None, *, send_before=None):
        return self.finish(self.submit_set(angles,timeout,send_before=send_before))

    def request(self, command, expected, prefix=False, timeout=None, *, send_before=None, receive_only=False, hard_deadline=None):
        wait = self.timeout if timeout is None else timeout
        deadline = time.perf_counter()+wait
        hard = deadline if hard_deadline is None else hard_deadline
        job = getattr(self._local,'job',None)
        if job is None:
            if self._uncertain and command.startswith('ARM '):
                raise OSError('Previous SET delivery uncertain; stop and reconnect required')
            job = self._submit(lambda: self._exchange(command,expected,prefix,deadline,hard,send_before,receive_only),hard)
            return self.finish(job)
        return self._exchange(command,expected,prefix,deadline,hard,send_before,receive_only)

    def _exchange(self, command, expected, prefix, deadline, hard, send_before, receive_only):
        job = self._local.job
        hard = min(hard,job.deadline)
        deadline = min(deadline,hard)
        error = f'Wi-Fi no response on {command.split()[0]} (UDP {PORT}).'
        job.check()
        if time.perf_counter()>=deadline:
            raise WifiNoResponse(error)
        if not receive_only:
            # Single-flight contract also covers this worker. Cancellation is
            # serialized with send, including when the executor starts late.
            def transmit():
                payload = signed(self.key,b'req',command)
                with job.gate:
                    job.check()
                    if time.perf_counter()>=deadline or (send_before is not None and control_now()>=send_before):
                        raise WifiNoResponse('No remaining safe SET time')
                    try:
                        if self.socket.send(payload)!=len(payload):
                            raise OSError('Incomplete UDP write')
                        self.tx_datagrams += 1
                    except OSError as exc:
                        raise WifiNoResponse(error) from exc
            self._tx.submit(transmit).result()
        while True:
            job.check()
            remaining = deadline-time.perf_counter()
            if remaining<=0:
                raise WifiNoResponse(error)
            try:
                ready,_,_ = select.select([self.socket],[],[],min(.005,remaining))
                if not ready:
                    continue
                try:
                    data=self.socket.recv(MAX_PACKET+1)
                except BlockingIOError:
                    continue
            except OSError as exc:
                raise WifiNoResponse(error) from exc
            job.check()
            if time.perf_counter()>=hard:
                self.rx_late+=1
                raise WifiNoResponse(error)
            if len(data)>MAX_PACKET:
                continue
            try:
                _,body=data.split(b' ',1)
                body=body.decode('ascii')
            except (ValueError,UnicodeError):
                continue
            if not hmac.compare_digest(data,signed(self.key,b'resp',body)):
                self.rx_bad_auth+=1
                continue
            if body=='ERR RADIO_BUSY' and command.startswith('INFO '):
                raise WifiNoResponse('Robot is changing Wi-Fi connection; waiting safely.')
            if body.startswith('ERR '):
                raise OSError(f'Robot Wi-Fi: {body}')
            if body==expected or (prefix and body.startswith(expected+' ')):
                job.check()
                if time.perf_counter()>=hard:
                    self.rx_late+=1
                    raise WifiNoResponse(error)
                return body
            self.rx_unmatched+=1

    def reconnect(self, host):
        self.cancel_pending()
        with self._lock:
            if self._closed or self._pending is not None:
                raise OSError('UDP worker unavailable for reconnect')
            new=connect(host)
            try:
                new.setblocking(False)
            except BaseException:
                new.close();raise
            self.socket.close()
            retries,rtt,jitter=self.set_retries,self.set_rtt_s,self.ack_jitter_s
            totals={n:getattr(self,n) for n in ('rx_late','rx_bad_auth','rx_unmatched','tx_datagrams')}
            Wifi.__init__(self,new,self.key,self.timeout)
            self.set_retries,self.set_rtt_s,self.ack_jitter_s=retries,rtt,jitter
            for n,v in totals.items():setattr(self,n,v)
            self._uncertain=False

    def close(self):
        with self._lock:
            self._closed=True
        try:
            self.cancel_pending()
        finally:
            self._pool.shutdown(wait=True,cancel_futures=True)
            self._tx.shutdown(wait=True,cancel_futures=True)
            self.socket.close()

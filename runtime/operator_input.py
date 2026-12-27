"""Local GUI pipe. Losing the parent cancels motion through the normal cleanup path."""

import os
import queue
import threading

answers = queue.Queue()
cancelled = threading.Event()
managed = False


class StopRequested(KeyboardInterrupt):
    pass


def checkpoint():
    if cancelled.is_set():
        raise StopRequested("GUI stop requested")


def listen():
    global managed
    managed = True

    def read_commands():
        pending = b""
        try:
            while True:
                chunk = os.read(0, 256)
                if not chunk:
                    return
                pending += chunk
                while b"\n" in pending:
                    raw, pending = pending.split(b"\n", 1)
                    command = raw.strip().decode("ascii")
                    if command == "STOP":
                        return
                    answers.put(command)
        finally:
            cancelled.set()
            answers.put("STOP")

    threading.Thread(target=read_commands, daemon=True).start()


def prompt(message):
    if not managed:
        return input(message)
    checkpoint()
    print("APPROVAL " + message, flush=True)
    reply = answers.get()
    checkpoint()
    return reply

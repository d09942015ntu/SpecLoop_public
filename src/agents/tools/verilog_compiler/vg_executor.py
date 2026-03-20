import contextlib
import io
import signal
import subprocess
from threading import Timer


class TimeoutException(Exception):
    pass


class WriteOnlyStringIO(io.StringIO):
    """ StringIO that throws an exception when it's read from """

    def read(self, *args, **kwargs):
        raise IOError

    def readline(self, *args, **kwargs):
        raise IOError

    def readlines(self, *args, **kwargs):
        raise IOError

    def readable(self, *args, **kwargs):
        """ Returns True if the IO object can be read. """
        return False


class redirect_stdin(contextlib._RedirectStream):  # type: ignore
    _stream = 'stdin'


@contextlib.contextmanager
def time_limit(seconds: float):
    def signal_handler(signum, frame):
        raise TimeoutException("Timed out!")

    signal.setitimer(signal.ITIMER_REAL, seconds)
    signal.signal(signal.SIGALRM, signal_handler)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


@contextlib.contextmanager
def swallow_io():
    stream = WriteOnlyStringIO()
    with contextlib.redirect_stdout(stream):
        with contextlib.redirect_stderr(stream):
            with redirect_stdin(stream):
                yield


def execute(cmd: str, timeout: int):
    try:
        with swallow_io():
            with time_limit(timeout):
                p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                timer = Timer(timeout, p.kill)
                try:
                    timer.start()
                    out, err = p.communicate()
                finally:
                    timer.cancel()

                out, err = out.decode("utf-8"), err.decode("utf-8")
    except TimeoutException:
        out = err = "timed out"
    except BaseException as e:
        out = err = f"failed: {e}"
    finally:
        return out, err


def iverlog_compile(input_filename: str):

    out, err = execute(
        f"iverilog -Wall -Winfloop -Wno-timescale -g2012 {input_filename}",
        100
    )
    return err



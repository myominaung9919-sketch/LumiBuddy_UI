"""Optional local Mac microphone. Wake word is decoded locally; only the next question is returned to the authenticated phone."""
import argparse
import base64
import io
import math
import threading
import time
import wave
from array import array

RATE = 16000
BLOCK = 800  # 50 ms


def rms(raw):
    a = array('h', raw)
    return math.sqrt(sum(x*x for x in a) / max(1, len(a)))


def wav64(raw):
    b = io.BytesIO()
    with wave.open(b, 'wb') as w:
        w.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        w.writeframes(raw)
    return base64.b64encode(b.getvalue()).decode('ascii')


class QuestionCapture:
    """Collect one question after wake; stop after silence or a hard cap."""
    def __init__(self, threshold):
        self.threshold = threshold
        self.blocks = []
        self.voiced = 0
        self.quiet = 0
        self.frames = 0

    def feed(self, raw):
        self.frames += 1
        loud = rms(raw) >= self.threshold
        if loud:
            self.voiced += 1
            self.quiet = 0
        else:
            self.quiet += 1
        self.blocks.append(raw)
        if self.voiced >= 4 and self.quiet >= 22 or self.frames >= 240:
            return ('done', b''.join(self.blocks)) if self.voiced >= 4 else ('timeout', None)
        if self.voiced < 4 and self.frames >= 140:
            return 'timeout', None
        return 'listening', None


class WakeMic:
    def __init__(self, device=None, sensitivity=1e-25):
        self.device, self.sensitivity = device, sensitivity
        self.lock = threading.Lock()
        self.lease = 0
        self.owner = None
        self.audio = None
        self.state = 'off'
        self.error = ''
        self.level = 0
        self.closed = False
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def poll(self, listen, owner):
        with self.lock:
            now = time.monotonic()
            if self.owner != owner and self.lease > now:
                return {'state':'off','error':'Another page owns the Mac microphone','audio':None,'level':0}
            if listen:
                self.owner = owner
                self.lease = now + 4
            else:
                self.lease = 0
                self.audio = None
            data = {'state':self.state if listen else 'off', 'error':self.error, 'audio':self.audio if listen else None, 'level':self.level}
            if self.audio is not None and listen:
                self.audio = None
                self.lease = 0  # avoid capturing the robot answer before client can pause
            return data

    def active(self):
        with self.lock:
            return not self.closed and self.lease > time.monotonic()

    def set_state(self, state, error=''):
        with self.lock:
            self.state, self.error = state, error

    def close(self):
        with self.lock:
            self.closed = True
            self.lease = 0
            self.audio = None
        self.thread.join(timeout=2)

    def run(self):
        decoder = None
        while not self.closed:
            if not self.active():
                with self.lock:
                    if self.lease <= time.monotonic():
                        self.audio = None
                        self.level = 0
                self.set_state('off')
                time.sleep(.1)
                continue
            try:
                if decoder is None:
                    self.set_state('loading')
                    import sounddevice as sd
                    from pocketsphinx import Decoder
                    decoder = Decoder(lm=None, samprate=RATE, kws_threshold=self.sensitivity, loglevel='ERROR')
                    if not decoder.lookup_word('lumi'):
                        decoder.add_word('lumi', 'L UW M IY', False)
                    decoder.set_keyphrase('lumi-wake', 'hey lumi')
                    decoder.activate_search('lumi-wake')
                self.set_state('opening')
                with sd.RawInputStream(samplerate=RATE, blocksize=BLOCK, channels=1, dtype='int16', device=self.device) as mic:
                    noise = 80.0
                    capture = None
                    decoder.start_utt()
                    try:
                        self.set_state('waiting')
                        while self.active():
                            raw, overflow = mic.read(BLOCK)
                            raw = bytes(raw)
                            level = rms(raw)
                            with self.lock:
                                self.level = round(level)
                            if overflow:
                                continue
                            if capture is None:
                                if level < max(350, noise*3):
                                    noise = .97*noise + .03*level
                                decoder.process_raw(raw, False, False)
                                if decoder.hyp() is not None:
                                    decoder.end_utt()
                                    decoder.start_utt()
                                    capture = QuestionCapture(max(180, noise*3))
                                    self.set_state('listening')
                                    print('[Wake] Hey Lumi detected. Ask your question now.', flush=True)
                            else:
                                result, audio = capture.feed(raw)
                                if result == 'done':
                                    with self.lock:
                                        if self.lease > time.monotonic() and not self.closed:
                                            self.audio = wav64(audio)
                                            self.state = 'ready'
                                    # Keep only one question in memory until consumed or lease ends.
                                    while self.active():
                                        with self.lock:
                                            if self.audio is None: break
                                        time.sleep(.05)
                                    break
                                if result == 'timeout':
                                    capture = None
                                    self.set_state('waiting')
                    finally:
                        decoder.end_utt()
            except Exception as e:
                self.set_state('error', f'{type(e).__name__}: {e}')
                print('[Wake] Microphone:', type(e).__name__, str(e), flush=True)
                # No retry storm: user must toggle hands-free off and back on.
                while self.active(): time.sleep(.2)


def mic_test(device=None):
    import sounddevice as sd
    print('Input:', sd.query_devices(device, 'input')['name'])
    print('Speak for 5 seconds. No Gemini requests are made.')
    with sd.RawInputStream(samplerate=RATE, blocksize=BLOCK, channels=1, dtype='int16', device=device) as mic:
        levels=[]
        for i in range(100):
            raw, _ = mic.read(BLOCK)
            levels.append(rms(bytes(raw)))
            if i % 10 == 9: print('RMS:', round(max(levels[-10:])))
    print('Peak RMS:', round(max(levels)))
    print('If the value rises when speaking, microphone input is reaching Python.')

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--mic-test', action='store_true')
    mode.add_argument('--wake-test', action='store_true')
    p.add_argument('--device', type=int)
    a=p.parse_args()
    if a.mic_test:
        mic_test(a.device)
    else:
        mic=WakeMic(a.device)
        print('Say Hey Lumi, pause briefly, then ask a question. No Gemini requests; audio stays in memory.')
        last=None
        try:
            while True:
                d=mic.poll(True,'local-test')
                if d['state']!=last:
                    print(d['state'], d['error'], flush=True);last=d['state']
                if d['error']: break
                if d['audio']:
                    print('Question captured (WAV); test complete. No cloud request.');break
                time.sleep(.25)
        except KeyboardInterrupt: pass
        finally: mic.close()

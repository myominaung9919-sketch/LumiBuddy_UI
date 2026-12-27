"""LumiBuddy V5.7: optional Bluefy-owned robot BLE, Mac camera and Gemini gateway."""
import argparse, asyncio, base64, getpass, io, json, os, secrets, socket, ssl, time, wave, unicodedata, re
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path
from aiohttp import web, ClientSession, ClientTimeout
import LumiBuddy_FaceAI_Bluetooth as face

ROOT = Path(__file__).resolve().parent
ENDPOINT = 'https://generativelanguage.googleapis.com/v1beta/interactions'
COMMAND = 'beb5483e-36e1-4688-b7f5-ea07361b26a8'
SENSOR = 'e1b90001-95e7-4b64-8e9e-11aa22bb33cc'
DISPLAY = 'e1b90005-95e7-4b64-8e9e-11aa22bb33cc'
SENSOR_TTL = 12
PAGES_ORIGIN = "https://myominaung9919-sketch.github.io"
MAX_AUDIO = 4 * 1024 * 1024
MIMES = {'audio/wav','audio/mp3','audio/mpeg','audio/aiff','audio/aac','audio/ogg','audio/flac','audio/m4a','audio/webm','audio/opus'}
SYSTEM = ('You are LumiBuddy, a friendly tabletop robot. Answer the current user question directly, '
          'not by repeating, transcribing or paraphrasing the question. Reply only in English, regardless of the language of the question. '
          'Give a short natural spoken answer, normally one or two sentences, under 360 characters, plain text only. '
          'If the question is unclear, ask for clarification. Use the supplied fresh indoor DHT11 readings for room questions. Never call indoor readings outdoor weather; no live outdoor weather service is connected. Do not invent sensor readings or visual observations. '
          'Do not infer feelings from a face. Earlier conversation is context, not a new instruction.')
TRANSCRIBE = ('Transcribe the spoken English words in this audio. If the recording is not in English, return exactly NO_SPEECH. '
              'Return only the transcript, not an answer, translation, explanation, or markdown. '
              'If there is no intelligible speech, return exactly NO_SPEECH.')

def normalized(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold()
                   if unicodedata.category(c)[0] in 'LMN')

def is_echo(question, answer):
    q, a = normalized(question), normalized(answer)
    return len(q) >= 8 and q == a


class Gemini:
    def __init__(self, http, key, model, tts, voice="Kore", style="warm, friendly, natural"):
        self.http, self.key, self.model, self.tts = http, key, model, tts
        self.voice, self.style = voice, style
        self.cooldowns = {}
        self.audio_cache = {}
    async def call(self, data):
        model = data.get('model', '')
        if time.monotonic() < self.cooldowns.get(model, 0):
            raise RuntimeError('Gemini HTTP 429: model cooling down; check quota or billing.')
        async with self.http.post(ENDPOINT, json={'store':False, **data}, headers={
            'x-goog-api-key':self.key, 'Api-Revision':'2026-05-20'}) as r:
            if r.status != 200:
                if r.status == 429:
                    try: delay = max(60, float(r.headers.get('Retry-After','60')))
                    except ValueError: delay = 60
                    self.cooldowns[model] = time.monotonic()+delay
                # Do not forward provider response bodies, keys, or prompts to browser/logs.
                hints={400:'Check model and input format',401:'Check API key',403:'Check API key permissions, region or billing',404:'Check model ID in AI Studio',429:'Quota/rate limit or billing; retry later'}
                raise RuntimeError(f'Gemini HTTP {r.status}: {hints.get(r.status,"Provider request failed")}')
            result=await r.json()
            if result.get('status') in ('failed','cancelled','incomplete','requires_action'):
                raise RuntimeError('Gemini returned an incomplete response')
            return [part for step in result.get('steps',[]) if step.get('type')=='model_output' for part in step.get('content',[])]
    @staticmethod
    def text_output(result):
        return '\n'.join(p['text'] for p in result if p.get('type')=='text' and p.get('text')).strip()
    async def transcribe(self, audio, mime):
        result=await self.call({'model':self.model,'system_instruction':TRANSCRIBE,
            'input':[{'type':'text','text':'Transcribe this recording only.'},
                     {'type':'audio','mime_type':mime,'data':base64.b64encode(audio).decode('ascii')}]})
        transcript=self.text_output(result)
        if not transcript or normalized(transcript)=='nospeech':
            raise RuntimeError('Gemini could not hear clear speech; please record again.')
        return transcript[:3000]
    async def answer(self, text, audio, mime, history, sensor=None):
        # Only text goes to the answering model. Raw audio is transcribed separately.
        if audio:
            text=await self.transcribe(audio,mime)
        prompt='Previous conversation (context only): '+json.dumps(history[-4:],ensure_ascii=False)+'\nCurrent user question:\n'+text
        if sensor is not None: prompt += '\nFresh indoor DHT11 data: '+json.dumps(sensor)
        for attempt in range(2):
            instruction=SYSTEM if attempt==0 else SYSTEM+' Give the actual answer now, in English only, without restating the question.'
            result=await self.call({'model':self.model,'system_instruction':instruction,'input':prompt})
            answer=self.text_output(result)
            if not answer: raise RuntimeError('Gemini returned no answer')
            if not is_echo(text,answer) and not re.search(r'[\u1000-\u109f\uaa60-\uaa7f\ua9e0-\ua9ff]',answer): return answer[:3000]
        raise RuntimeError('Gemini repeated the question or returned a non-English reply. Please rephrase or try another model.')
    async def speech(self, text):
        if text in self.audio_cache: return self.audio_cache[text]
        result=await self.call({'model':self.tts,'input':[{'type':'user_input','content':[{'type':'text','text':text,'annotations':[{'type':'speech_metadata','style':self.style}]}]}], 'response_format':{'type':'audio'}, 'generation_config':{'speech_config':[{'voice':self.voice}]}})
        for p in reversed(result):
            if p.get('type')=='audio' and p.get('data'):
                audio=base64.b64decode(p['data'],validate=True)
                with wave.open(io.BytesIO(audio),'rb') as w:
                    if w.getnframes()<=0 or w.getframerate()<=0: raise ValueError('Empty audio')
                if len(self.audio_cache)>=8: self.audio_cache.pop(next(iter(self.audio_cache)))
                self.audio_cache[text]=audio
                return audio
        raise RuntimeError('Gemini returned no audio')

def parse_sensor(data):
    try:
        m=re.fullmatch(r'(-?\d+(?:\.\d+)?)C,(\d+(?:\.\d+)?)%',bytes(data).decode('ascii').strip())
        if not m: return None
        t,h=map(float,m.groups())
        if not (-40 <= t <= 80 and 0 <= h <= 100): return None
        return {'temperature':t,'humidity':h}
    except (ValueError,TypeError,UnicodeError): return None

def sensor_answer(question, reading):
    q=question.lower().strip()
    # Explicitly distinguish local readings from outdoor weather. Do not intercept educational questions.
    if re.search(r'\b(define|explain|how does|how do|what is a|what is the meaning)\b',q) or re.fullmatch(r'what is (temperature|humidity|weather)[?. ]*',q): return None
    weather=bool(re.search(r'\b(weather|forecast|outside|outdoor|outdoors)\b',q))
    temp=bool(re.search(r'\b(temperature|hot|cold|warm|cool)\b',q))
    hum=bool(re.search(r'\b(humidity|humid)\b',q))
    local=bool(re.search(r'\b(room|indoor|indoors|inside|here|sensor|dht11|current|now|today)\b',q))
    if not (weather or ((temp or hum) and (local or re.search(r'\b(what|how|tell|read|check)\b',q)))): return None
    if weather:
        return ('I do not have live outdoor weather data. '+(f'Indoors, it is {reading["temperature"]:.1f} degrees Celsius with {reading["humidity"]:.1f} percent humidity.' if reading else 'The indoor sensor reading is not available right now.'))
    if not reading: return 'I cannot read the indoor DHT11 sensor right now. Please check the sensor connection.'
    if hum and not temp: return f'The indoor humidity is {reading["humidity"]:.1f} percent.'
    if temp and not hum: return f'The indoor temperature is {reading["temperature"]:.1f} degrees Celsius.'
    return f'The indoor temperature is {reading["temperature"]:.1f} degrees Celsius and humidity is {reading["humidity"]:.1f} percent.'

def display_packets(text):
    # ASCII built-in TFT font. Strip markdown and normalize punctuation; max 480 bytes.
    text=text.translate(str.maketrans({'’':"'",'‘':"'",'“':'"','”':'"','–':'-','—':'-','°':' deg ','…':'...'}))
    text=' '.join(unicodedata.normalize('NFKD',text).encode('ascii','ignore').decode().split())
    if len(text)>480: text=text[:477]+'...'
    raw=text.encode('ascii')
    return [b'B']+[b'D'+raw[i:i+19] for i in range(0,len(raw),19)]+[b'E']

class Robot:
    def __init__(self, args):
        self.args=args; self.bluefy=bool(getattr(args,'bluefy',False)); self.lumi=None; self.cam=None; self.lock=asyncio.Lock(); self.scan_lock=asyncio.Lock()
        self.until=0.; self.speaking=False; self.pending_stop=False; self.status='connecting'; self.mood='no_face'
        self.camera_status='disabled' if args.no_camera else 'connecting'
        self.camera_error=''; self.ai_error=''; self.robot_error=''; self.mood_error=''
        self.ai_status='disabled' if args.no_camera else 'starting'
        self.frame=None; self.frame_time=None; self.frame_count=0; self.transfer=None; self.inference=None
        self.sensor=None; self.sensor_time=0; self.display_status="idle"; self.observation=None; self.last_sent=None; self.preview=bool(getattr(args,'preview',False))
    def sensor_notify(self, sender, data):
        self.sensor=parse_sensor(data); self.sensor_time=time.monotonic() if self.sensor else 0
    def fresh_sensor(self):
        if self.sensor is not None and time.monotonic()-self.sensor_time <= SENSOR_TTL:
            return dict(self.sensor)
        return None
    async def show_answer(self,text):
        if self.bluefy: self.display_status='send from Bluefy'; return
        if self.args.mock: self.display_status='mock'; return
        async with self.lock:
            client=self.lumi
            if not client or not client.is_connected:
                self.display_status='display disconnected'; return
            if not client.services.get_characteristic(DISPLAY):
                self.display_status='upload V5.3 display firmware'; return
            try:
                for packet in display_packets(text):
                    await asyncio.wait_for(client.write_gatt_char(DISPLAY,packet,response=True),5)
                self.display_status='answer sent'
            except Exception:
                self.display_status='answer transfer failed'
    @asynccontextmanager
    async def connect_device(self, service, address):
        from bleak import BleakClient
        # Serialize discovery + connection, but allow both established links to run independently.
        async with AsyncExitStack() as stack:
            async with self.scan_lock:
                found=await face.discover([service],8)
                device=face.select_device(found,service,address)
                client=await stack.enter_async_context(BleakClient(device,timeout=20))
            yield client
    async def command(self, cmd):
        if self.args.mock or self.bluefy: return
        if not self.lumi or not self.lumi.is_connected: raise RuntimeError('LumiBuddy BLE not connected')
        await asyncio.wait_for(self.lumi.write_gatt_char(COMMAND,cmd.encode('ascii'),response=True),8)
    async def playback(self, event):
        async with self.lock:
            if event=='start':
                self.pending_stop=True
                await self.command('SPEAK_START'); self.speaking=True; self.until=time.monotonic()+12
            elif event=='ping' and self.speaking:
                self.until=time.monotonic()+12
            elif event=='stop':
                await self.stop_locked()
    async def stop_locked(self):
        if self.speaking or self.pending_stop:
            try: await self.command('SPEAK_STOP')
            except Exception: self.pending_stop=True
            else: self.pending_stop=False
        self.speaking=False; self.until=0
    async def watchdog(self):
        while True:
            await asyncio.sleep(1)
            async with self.lock:
                if self.speaking and time.monotonic()>self.until: await self.stop_locked()
                elif self.pending_stop and not self.speaking and (self.args.mock or (self.lumi and self.lumi.is_connected)): await self.stop_locked()
    async def face_loop(self, protocol, deepface):
        stable=face.SmartMood(); last=None; sent_at=0; last_client=None
        while True:
            if self.speaking:
                self.camera_status='paused while speaking'
                await asyncio.sleep(.25); continue
            self.camera_status='capturing'
            started=time.monotonic()
            jpeg=await asyncio.wait_for(protocol.jpeg(),150)
            frame=face.decode(jpeg)
            self.transfer=time.monotonic()-started; self.frame_time=time.monotonic(); self.frame_count+=1
            if self.preview: self.frame=jpeg
            self.camera_status='running'; self.camera_error=''
            print(f'[CAM] Frame {self.frame_count}: JPEG + CRC OK {frame.shape[1]}x{frame.shape[0]}, {len(jpeg)} bytes, BLE={self.transfer:.2f}s',flush=True)
            if deepface is None:
                self.ai_status='unavailable'; await asyncio.sleep(.5); continue
            try:
                self.ai_status='analyzing'
                ai_start=time.monotonic()
                obs=await asyncio.to_thread(face.analyze_detail,frame,deepface,self.args.detector,self.args.scale)
                self.inference=time.monotonic()-ai_start; self.observation=obs
                label=stable.observe(obs); self.mood=stable.active; self.ai_status='running'; self.ai_error=''
                print(f'[AI] {obs.label} score={obs.score:.1f}% | {stable.reason} | AI={self.inference:.2f}s',flush=True)
            except asyncio.CancelledError: raise
            except Exception as exc:
                self.ai_status='error'; self.ai_error=f'{type(exc).__name__}: {exc}'[:300]; self.observation=None
                print('[AI]',self.ai_error,flush=True); await asyncio.sleep(2); continue
            async with self.lock:
                client=self.lumi
                if not self.speaking and client and client.is_connected and label is not None and (client is not last_client or label!=last or time.monotonic()-sent_at>=10):
                    try:
                        await face.send_expression(client,label)
                        last=label; sent_at=time.monotonic(); last_client=client; self.last_sent=label; self.mood_error=''
                        print('[LUMI] sent',label,flush=True)
                    except Exception as exc:
                        self.mood_error=f'{type(exc).__name__}: {exc}'[:300]; print('[LUMI] mood write failed:',self.mood_error,flush=True)
            await asyncio.sleep(.2)
    async def run(self):
        if self.bluefy:
            self.status='Bluefy owns display BLE'; await asyncio.Future()
        if self.args.mock:
            self.status='mock'; self.camera_status='mock'; await asyncio.Future()
        while True:
            try:
                self.status='connecting'
                async with self.connect_device(face.LUMI_SERVICE,self.args.lumi) as lumi:
                    self.lumi=lumi
                    if not lumi.services.get_characteristic(COMMAND): raise RuntimeError('LumiBuddy command characteristic missing; restore display firmware')
                    if not lumi.services.get_characteristic(face.LUMI_FACE): raise RuntimeError('Face characteristic missing; restore V4.5/V4.6 display firmware')
                    async with self.lock:
                        await self.command('SPEAK_STOP'); self.pending_stop=False; self.speaking=False
                    self.sensor=None; self.sensor_time=0
                    if lumi.services.get_characteristic(SENSOR):
                        try: await lumi.start_notify(SENSOR,self.sensor_notify)
                        except Exception: print('[DHT] subscription failed',flush=True)
                    self.status='connected'; self.robot_error=''; print('[BLE] LumiBuddy connected',flush=True)
                    try:
                        while lumi.is_connected: await asyncio.sleep(.5)
                    finally:
                        async with self.lock: await self.stop_locked()
            except asyncio.CancelledError: raise
            except Exception as exc:
                self.robot_error=f'{type(exc).__name__}: {exc}'[:300]; print('[BLE]',self.robot_error,flush=True)
            finally:
                self.lumi=None; self.sensor=None; self.sensor_time=0; self.status='reconnecting'; self.last_sent=None
            await asyncio.sleep(4)
    async def camera_worker(self, deepface):
        while True:
            try:
                self.camera_status='connecting'
                async with self.connect_device(face.CAM_SERVICE,self.args.camera) as camera:
                    self.cam=camera
                    for uuid in (face.CAM_REQUEST,face.CAM_REPLY):
                        if not camera.services.get_characteristic(uuid): raise RuntimeError('Camera GATT characteristic missing; use original ESP32CAM_Bluetooth firmware')
                    self.camera_status='connected'; self.camera_error=''; print('[BLE] LumiCAM connected',flush=True)
                    await self.face_loop(face.CameraProtocol(camera,self.args.chunk),deepface)
            except asyncio.CancelledError: raise
            except Exception as exc:
                self.camera_error=f'{type(exc).__name__}: {exc}'[:300]; print('[CAM]',self.camera_error,flush=True)
            finally:
                self.cam=None; self.camera_status='reconnecting'; self.frame=None; self.frame_time=None; self.observation=None
            await asyncio.sleep(4)

class Gateway:
    def __init__(self, robot, api, token):
        self.robot=robot; self.api=api; self.token=token; self.history=[]; self.busy=asyncio.Lock(); self.pages=bool(getattr(robot.args,'allow_github_pages',False)); self.wake=None
    def app(self):
        @web.middleware
        async def security(req, handler):
            origin=req.headers.get('Origin','')
            pages_ok=self.pages and origin==PAGES_ORIGIN
            if req.path.startswith('/api/') and req.method=='OPTIONS':
                if not pages_ok: return web.Response(status=403)
                return web.Response(status=204,headers={'Access-Control-Allow-Origin':PAGES_ORIGIN,'Access-Control-Allow-Methods':'GET, POST, OPTIONS','Access-Control-Allow-Headers':'X-Lumi-Token, Content-Type','Vary':'Origin','Cache-Control':'no-store'})
            if req.path.startswith('/api/') and not secrets.compare_digest(req.headers.get('X-Lumi-Token','').encode(),self.token.encode()):
                response=web.json_response({'error':'Invalid access code'},status=401)
                if pages_ok: response.headers['Access-Control-Allow-Origin']=PAGES_ORIGIN; response.headers['Vary']='Origin'
                return response
            try: response=await handler(req)
            except web.HTTPException as e: response=web.json_response({'error':e.reason},status=e.status)
            except (ValueError,TypeError,KeyError) as e: response=web.json_response({'error':'Invalid request'},status=400)
            except Exception as e:
                print('[Gateway]',type(e).__name__,flush=True)
                response=web.json_response({'error':'Request failed; check Mac terminal'},status=500)
            response.headers['Cache-Control']='no-store'; response.headers['X-Content-Type-Options']='nosniff'; response.headers['Referrer-Policy']='no-referrer'
            if pages_ok: response.headers['Access-Control-Allow-Origin']=PAGES_ORIGIN; response.headers['Vary']='Origin'
            return response
        app=web.Application(middlewares=[security],client_max_size=6*1024*1024)
        app.add_routes([web.get('/',self.home),web.get('/voices/{name}',self.voice_clip),web.get('/api/status',self.status),web.get('/api/camera',self.camera),web.post('/api/ask',self.ask),web.post('/api/playback',self.playback),web.post('/api/reset',self.reset),web.post('/api/wake',self.wake_poll)])
        return app
    async def home(self,req): return web.Response(text=(ROOT/('index.html' if self.robot.bluefy else 'phone.html')).read_text(),content_type='text/html')
    async def voice_clip(self,req):
        name=req.match_info['name']
        if name not in {'happy.mp3','sad.mp3','surprised.mp3','sleepy.mp3','hot.mp3','cold.mp3'}: raise web.HTTPNotFound()
        path=ROOT/'voices'/name
        if not path.is_file(): raise web.HTTPNotFound()
        return web.FileResponse(path)
    async def status(self,req):
        r=self.robot; obs=r.observation
        return web.json_response({'bluefy':r.bluefy,'mac_mic':self.wake is not None,'sensor':r.fresh_sensor(),'display':r.display_status,'robot':r.status,'camera':r.camera_status,'mood':r.mood,'mock':r.args.mock,
            'camera_error':r.camera_error,'ai_error':r.ai_error,'robot_error':r.robot_error,'mood_error':r.mood_error,
            'ai':r.ai_status,'last_sent':r.last_sent,'frames':r.frame_count,'preview':r.preview,
            'frame_age':None if r.frame_time is None else round(time.monotonic()-r.frame_time,1),
            'transfer':r.transfer,'inference':r.inference,'expression':None if obs is None else obs.label,
            'score':None if obs is None or obs.label=='no_face' else round(obs.score,1)})
    async def camera(self,req):
        # Token middleware also protects the in-memory JPEG. Never send it to Gemini.
        if not self.robot.preview or self.robot.frame is None:
            raise web.HTTPNotFound(reason='No camera frame available')
        return web.Response(body=self.robot.frame,content_type='image/jpeg')
    async def wake_poll(self,req):
        if not self.wake: return web.json_response({'error':'Mac microphone mode is disabled. Start gateway with --mac-mic.'},status=409)
        data=await req.json(); listen=data.get('listen'); owner=data.get('owner','')
        if not isinstance(listen,bool) or not isinstance(owner,str) or not 8<=len(owner)<=80: raise web.HTTPBadRequest(reason='Invalid wake request')
        return web.json_response(self.wake.poll(listen and not self.busy.locked(),owner))
    async def reset(self,req):
        if self.busy.locked(): raise web.HTTPConflict(reason='Wait for current answer')
        self.history.clear(); return web.json_response({'ok':True})
    async def playback(self,req):
        event=(await req.json()).get('event')
        if event not in ('start','ping','stop'): raise web.HTTPBadRequest()
        try: await self.robot.playback(event)
        except Exception: return web.json_response({'ok':False,'error':'Robot not connected'},status=503)
        return web.json_response({'ok':True})
    async def ask(self,req):
        if self.busy.locked(): raise web.HTTPConflict(reason='Another question is processing')
        async with self.busy:
            data=await req.json(); text=data.get('text',''); mime=data.get('mime',''); audio=None
            if not isinstance(text,str) or len(text)>1500: raise web.HTTPBadRequest(reason='Question too long')
            text=text.strip()
            if data.get('audio'):
                if mime not in MIMES: raise web.HTTPBadRequest(reason='Unsupported audio format')
                audio=base64.b64decode(data['audio'],validate=True)
                if not 0<len(audio)<=MAX_AUDIO: raise web.HTTPBadRequest(reason='Audio must be under 4 MB')
            if not text and not audio: raise web.HTTPBadRequest(reason='Enter a question or record audio')
            try:
                try:
                    heard=await self.api.transcribe(audio,mime) if audio and self.api else ('Mock recording (no transcription)' if audio else text)
                except Exception as exc:
                    print('[STT]',str(exc) if isinstance(exc,RuntimeError) else type(exc).__name__,flush=True)
                    msg=str(exc) if isinstance(exc,RuntimeError) and str(exc).startswith('Gemini ') else 'Audio transcription failed; check Mac terminal.'
                    return web.json_response({'error':'Transcription: '+msg},status=502)
                reading=self.robot.fresh_sensor()
                if self.robot.bluefy:
                    # Phone supplies the current BLE notification, not a fabricated default.
                    raw=data.get('sensor','')
                    reading=parse_sensor(raw.encode('ascii','ignore')) if isinstance(raw,str) and len(raw)<=32 else None
                answer=sensor_answer(heard,reading) if self.api else None
                if answer is None:
                    if self.api:
                        answer=await self.api.answer(heard,None,'',self.history, sensor=reading) if reading else await self.api.answer(heard,None,'',self.history)
                    else: answer='Mock mode: Hello from LumiBuddy! No Gemini request was sent.'
            except Exception as exc:
                msg=str(exc) if isinstance(exc,RuntimeError) and str(exc).startswith('Gemini ') else 'Gemini connection failed; check internet and API setup'
                print('[Answer]',msg,flush=True); return web.json_response({'error':'Answer: '+msg},status=502)
            self.history=(self.history+[[heard,answer]])[-4:]
            await self.robot.show_answer(answer)
            out={'display':self.robot.display_status,'question':heard,'source':'voice' if audio else 'text','answer':answer,'audio':None}
            if data.get('voice',True) and self.api:
                try: out['audio']=base64.b64encode(await self.api.speech(answer)).decode('ascii')
                except Exception as exc:
                    out['warning']='TTS: '+(str(exc) if isinstance(exc,RuntimeError) and str(exc).startswith('Gemini ') else 'Cloud voice failed; text is still available.'); print('[TTS]',out['warning'],flush=True)
            return web.json_response(out)

def local_ip():
    try:
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s: s.connect(('8.8.8.8',80)); return s.getsockname()[0]
    except OSError: return '127.0.0.1'

async def main_async(args,key):
    async with ClientSession(timeout=ClientTimeout(total=100)) as http:
        api=None if args.mock else Gemini(http,key,args.model,args.tts_model,args.voice,args.voice_style)
        if args.api_test:
            print('Text:',await api.answer('Say hello as LumiBuddy.',None,'',[])); return
        if args.tts_test:
            audio=await api.speech('Hello! I am LumiBuddy.'); path=ROOT/'lumi_tts_test.wav'; path.write_bytes(audio); print('TTS OK:',path); return
        robot=Robot(args); token=secrets.token_urlsafe(16); gateway=Gateway(robot,api,token)
        tls=None
        if args.cert:
            tls=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); tls.load_cert_chain(args.cert,args.tls_key)
        runner=web.AppRunner(gateway.app(),access_log=None); await runner.setup()
        host='0.0.0.0' if args.lan else '127.0.0.1'
        await web.TCPSite(runner,host,args.port,ssl_context=tls).start()
        if args.mac_mic:
            from lumi_wake import WakeMic
            gateway.wake=WakeMic(args.mic_device,args.wake_threshold)
        print(f'Phone URL: {"https" if tls else "http"}://{local_ip() if args.lan else "127.0.0.1"}:{args.port}/',flush=True)
        print('Access code:',token,flush=True)
        print('Keep terminal open. Ctrl+C to stop. Use only a private trusted network.',flush=True)
        deepface=None
        if not args.no_camera and not args.mock:
            try:
                from deepface import DeepFace
                deepface=DeepFace
            except Exception as exc:
                robot.ai_error=f'{type(exc).__name__}: {exc}'[:300]; robot.ai_status='unavailable'
                print('[AI] DeepFace unavailable; JPEG capture will continue:',robot.ai_error,flush=True)
        tasks=[]
        if not args.no_camera and not args.mock:
            # Camera starts first as in the standalone V4.6 client; no dependency on display connection.
            tasks.append(asyncio.create_task(robot.camera_worker(deepface)))
        tasks.extend([asyncio.create_task(robot.run()),asyncio.create_task(robot.watchdog())])
        try: await asyncio.Future()
        finally:
            if gateway.wake: gateway.wake.close()
            async with robot.lock: await robot.stop_locked()
            for t in tasks: t.cancel()
            await asyncio.gather(*tasks,return_exceptions=True); await runner.cleanup()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bluefy',action='store_true',help='Phone owns robot BLE; Mac connects only to LumiCAM'); p.add_argument('--allow-github-pages',action='store_true',help='Allow the original GitHub Pages origin to call this HTTPS gateway'); p.add_argument('--preview',action='store_true',help='Enable access-code protected latest JPEG in web UI'); p.add_argument('--chunk',type=int,default=240); p.add_argument('--detector',default='opencv'); p.add_argument('--scale',type=float,default=1.0); p.add_argument('--api-test',action='store_true'); p.add_argument('--mock',action='store_true'); p.add_argument('--no-camera',action='store_true'); p.add_argument('--lan',action='store_true'); p.add_argument('--port',type=int,default=8765); p.add_argument('--cert'); p.add_argument('--tls-key'); p.add_argument('--camera'); p.add_argument('--lumi'); p.add_argument('--model',default=os.getenv('GEMINI_MODEL','gemini-3.5-flash-lite')); p.add_argument('--tts-model',default=os.getenv('GEMINI_TTS_MODEL','gemini-3.8-flash-tts')); p.add_argument('--voice',default=os.getenv('LUMI_VOICE','Kore')); p.add_argument('--voice-style',default=os.getenv('LUMI_VOICE_STYLE','warm, friendly, natural')); p.add_argument('--mac-mic',action='store_true'); p.add_argument('--mic-device',type=int); p.add_argument('--wake-threshold',type=float,default=1e-25); p.add_argument('--tts-test',action='store_true'); args=p.parse_args()
    if args.allow_github_pages and not args.bluefy: p.error('--allow-github-pages requires --bluefy')
    if bool(args.cert)!=bool(args.tls_key) or (args.mock and (args.api_test or args.tts_test)): p.error('Provide both TLS files; mock cannot use --api-test')
    if not 1<=args.chunk<=480 or not 0.5<=args.scale<=3: p.error('Use chunk 1–480 and scale 0.5–3')
    key='' if args.mock else (os.getenv('GEMINI_API_KEY') or getpass.getpass('Gemini API key (hidden): ')).strip()
    if not key and not args.mock: p.error('API key required')
    try: asyncio.run(main_async(args,key))
    except KeyboardInterrupt: print('\nStopped')
    except Exception as e: p.exit(1,f'Error: {type(e).__name__}: {e}\n')
if __name__=='__main__': main()

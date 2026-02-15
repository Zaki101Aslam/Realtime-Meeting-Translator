import queue
import sys
import threading
import time
import numpy as np
import sounddevice as sd
import scipy.signal
import torch
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator

class RealTimeTranslator:
    def __init__(self, model_size="large-v3", src_lang="ja", target_lang="en", 
                 device_index=None, input_sr=None):
        # Configuration
        self.DEVICE_ID = device_index
        self.INPUT_SR = input_sr
        self.TARGET_SR = 16000
        self.CHANNELS = 1  # Process internally as mono
        
        # VAD / Segmentation Settings
        self.VAD_THRESHOLD = 0.1     # Confidence threshold
        self.MIN_SPEECH_DURATION = 0.4
        self.MAX_SPEECH_DURATION = 15.0
        self.SILENCE_DURATION = 0.8
        
        # State Variables
        self.running = False
        self.audio_queue = queue.Queue()
        self.speech_buffer = []
        self.silence_counter = 0
        self.speech_started = False
        self.speech_count = 0
        
        # Initialize Models
        self._init_models(model_size, src_lang, target_lang)

    def _init_models(self, model_size, src_lang, target_lang):
        """Initialize VAD, Whisper, and Translator models."""
        print(f"⏳ Loading Whisper model ({model_size})...")
        self.whisper = WhisperModel(model_size, device="cpu", compute_type="int8")
        
        self.src_lang = src_lang
        self.translator = GoogleTranslator(source=src_lang, target=target_lang)
        
        print("⏳ Loading Silero VAD...")
        try:
            torch.set_num_threads(1)
            self.vad_model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                onnx=False,
                trust_repo=True
            )
            self.vad_available = True
            print("✅ Models loaded successfully.")
        except Exception as e:
            print(f"⚠️ VAD load failed: {e}. Fallback to energy detection.")
            self.vad_available = False

    def _resample(self, audio, orig_sr):
        """Resample audio to TARGET_SR (16kHz) required by models."""
        if orig_sr == self.TARGET_SR:
            return audio
        number_of_samples = int(len(audio) * float(self.TARGET_SR) / orig_sr)
        return scipy.signal.resample(audio, number_of_samples)

    def _audio_callback(self, indata, frames, time_info, status):
        """Callback for sounddevice to capture audio."""
        if status:
            print(f"Audio Status: {status}", file=sys.stderr)
        self.audio_queue.put(indata.copy())

    def _is_speech(self, audio_chunk):
        """Determine if a chunk is speech using VAD or Energy fallback."""
        if not self.vad_available:
            return np.abs(audio_chunk).mean() > 0.01
        
        try:
            # Silero VAD expects float32 tensor
            audio_tensor = torch.from_numpy(audio_chunk.astype(np.float32))
            speech_prob = self.vad_model(audio_tensor, self.TARGET_SR).item()
            return speech_prob > self.VAD_THRESHOLD
        except Exception:
            return False

    def _process_segment(self, audio_data):
        """Transcribe and translate a finished speech segment."""
        try:
            # Whisper accepts float32 numpy array directly
            segments, _ = self.whisper.transcribe(
                audio_data,
                beam_size=5,
                language=self.src_lang,
                vad_filter=True 
            )
            
            text = " ".join([s.text.strip() for s in segments if s.text.strip()])
            
            if text:
                self.speech_count += 1
                timestamp = time.strftime('%H:%M:%S')
                
                # Translation
                try:
                    translation = self.translator.translate(text)
                except Exception:
                    translation = "[Translation Error]"

                print(f"\n[{timestamp}] Segment #{self.speech_count}")
                print(f"📝 Original: {text}")
                print(f"🌐 English:  {translation}")
                print("-" * 40)
            else:
                print(".", end="", flush=True)
                
        except Exception as e:
            print(f"\n❌ Processing error: {e}")

    def start(self):
        """Main execution loop."""
        self.running = True
        
        # 512 samples @ 16kHz is approx 32ms (standard window for VAD)
        VAD_WINDOW = 512 
        vad_accumulator = np.zeros(0, dtype=np.float32)

        print(f"\n🎧 Listening on device {self.DEVICE_ID} @ {self.INPUT_SR}Hz")
        print("▶️  Start speaking or playing video...\n")

        try:
            with sd.InputStream(device=self.DEVICE_ID, channels=self.CHANNELS,
                                samplerate=self.INPUT_SR, callback=self._audio_callback):
                
                while self.running:
                    if self.audio_queue.empty():
                        time.sleep(0.01)
                        continue
                    
                    # 1. Get Data & Resample
                    chunk = self.audio_queue.get()
                    if chunk.shape[1] > 1:
                        chunk = chunk.mean(axis=1) # Convert to mono
                    chunk = chunk.flatten()
                    
                    resampled_chunk = self._resample(chunk, self.INPUT_SR)
                    vad_accumulator = np.concatenate((vad_accumulator, resampled_chunk))
                    
                    # 2. Process in VAD windows
                    while len(vad_accumulator) >= VAD_WINDOW:
                        window = vad_accumulator[:VAD_WINDOW]
                        vad_accumulator = vad_accumulator[VAD_WINDOW:]
                        
                        is_speech = self._is_speech(window)
                        
                        if is_speech:
                            if not self.speech_started:
                                print("\n🗣️  Receiving...", end="", flush=True)
                                self.speech_started = True
                                self.speech_buffer = []
                            
                            self.speech_buffer.append(window)
                            self.silence_counter = 0
                        else:
                            if self.speech_started:
                                self.speech_buffer.append(window)
                                self.silence_counter += 1
                                
                                # Convert silence frames to seconds
                                silence_sec = (self.silence_counter * VAD_WINDOW) / self.TARGET_SR
                                
                                if silence_sec >= self.SILENCE_DURATION:
                                    # Segment ended due to silence
                                    self._finalize_segment(VAD_WINDOW)
                            
                        # Check Max Duration Force Split
                        if self.speech_started:
                            current_sec = (len(self.speech_buffer) * VAD_WINDOW) / self.TARGET_SR
                            if current_sec >= self.MAX_SPEECH_DURATION:
                                print(" [Max Duration Reached]")
                                self._finalize_segment(VAD_WINDOW)

        except KeyboardInterrupt:
            print("\n\n⏹️  Stopping...")
        except Exception as e:
            print(f"\n❌ Critical Error: {e}")
        finally:
            self.running = False

    def _finalize_segment(self, window_size):
        """Helper to compile buffer and trigger processing."""
        duration = (len(self.speech_buffer) * window_size) / self.TARGET_SR
        
        if duration >= self.MIN_SPEECH_DURATION:
            full_audio = np.concatenate(self.speech_buffer)
            self._process_segment(full_audio)
        else:
            # Too short, discard
            pass
            
        # Reset state
        self.speech_buffer = []
        self.speech_started = False
        self.silence_counter = 0


def select_audio_device():
    """Helper to select input device."""
    print("\n==== Audio Input Devices ====")
    devices = sd.query_devices()
    valid_devices = []
    
    for i, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            valid_devices.append(i)
            print(f"{i}: {dev['name']} (SR: {int(dev['default_samplerate'])})")
            
    # Try to auto-detect "Stereo Mix" or "Cable" (Virtual Audio)
    for idx in valid_devices:
        name = devices[idx]['name'].lower()
        if 'stereo mix' in name or 'cable output' in name:
            print(f"\n✅ Auto-selected device: {idx}")
            return idx, int(devices[idx]['default_samplerate'])

    try:
        selection = int(input("\nEnter device ID: "))
        return selection, int(devices[selection]['default_samplerate'])
    except:
        print("Invalid selection. Exiting.")
        sys.exit(1)

if __name__ == "__main__":
    device_id, sample_rate = select_audio_device()
    
    app = RealTimeTranslator(
        model_size="small",  # 'tiny', 'base', 'small', 'medium'
        src_lang="ja",
        target_lang="en",
        device_index=device_id,
        input_sr=sample_rate
    )
    
    app.start()
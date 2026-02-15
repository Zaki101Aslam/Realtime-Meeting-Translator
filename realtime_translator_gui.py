import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import sounddevice as sd
import numpy as np
import queue
import threading
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator
import time
from scipy.io import wavfile
import torch
import scipy.signal
import sys

#######################
# CONFIGURATION BLOCK #
#######################
CHANNELS = 2              
VAD_THRESHOLD = 0.1       
MIN_SPEECH_DURATION = 0.4 
MAX_SPEECH_DURATION = 6.0 
SILENCE_DURATION = 0.8    
TARGET_SAMPLE_RATE = 16000 # Universal target for VAD & Whisper
WHISPER_MODEL_SIZE = "base" 
SRC_LANG = "ja"
TARGET_LANG = "en"

class LiveTranslatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Live AI Translator (JA -> EN)")
        self.root.geometry("900x700")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # -- State Variables --
        self.is_running = False
        self.audio_queue = queue.Queue()
        self.gui_queue = queue.Queue()
        self.device_dict = {}
        self.total_speeches = 0
        self.vad_available = False
        self.model_loaded = False
        self.stream = None  
        
        # -- UI Setup --
        self.setup_ui()
        
        # -- Start Model Loading in Background --
        self.log("⏳ Initializing: Loading Whisper & VAD models... (This may take a moment)")
        threading.Thread(target=self.load_models, daemon=True).start()

        # -- Start GUI Updater Loop --
        self.root.after(100, self.process_gui_queue)

    def setup_ui(self):
        # 1. Top Control Panel
        control_frame = ttk.LabelFrame(self.root, text="Audio Settings")
        control_frame.pack(fill="x", padx=10, pady=5)

        # Device Selection
        ttk.Label(control_frame, text="Input Device:").pack(side="left", padx=5)
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(control_frame, textvariable=self.device_var, width=50, state="readonly")
        self.device_combo.pack(side="left", padx=5)
        self.populate_devices()

        # Refresh Button
        ttk.Button(control_frame, text="↻ Refresh", command=self.populate_devices, width=8).pack(side="left", padx=2)

        # Start/Stop Button
        self.btn_start = ttk.Button(control_frame, text="Start Listening", command=self.toggle_listening, state="disabled")
        self.btn_start.pack(side="left", padx=20)

        # 2. Output Area
        output_frame = ttk.LabelFrame(self.root, text="Live Transcript")
        output_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.text_area = scrolledtext.ScrolledText(output_frame, font=("Segoe UI", 11), state='disabled', padx=10, pady=10)
        self.text_area.pack(fill="both", expand=True, padx=5, pady=5)

        # Define text styles
        self.text_area.tag_config("timestamp", foreground="#888888", font=("Consolas", 9))
        self.text_area.tag_config("japanese", foreground="#0055ff", font=("Meiryo", 12, "bold"))
        self.text_area.tag_config("english", foreground="#008800", font=("Segoe UI", 12, "italic"))
        self.text_area.tag_config("error", foreground="red")
        self.text_area.tag_config("info", foreground="gray", font=("Segoe UI", 9, "italic"))

        # 3. Status Bar
        self.status_var = tk.StringVar(value="Initializing models...")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief="sunken", anchor="w")
        status_bar.pack(fill="x", side="bottom")

    def populate_devices(self):
        """List all audio input devices."""
        self.device_dict = {}
        device_list = []
        default_idx = 0
        
        try:
            devices = sd.query_devices()
            for i, device in enumerate(devices):
                if device['max_input_channels'] > 0:
                    # Ensure we treat the rate as an integer
                    rate = int(device['default_samplerate'])
                    name = f"{i}: {device['name']} ({rate}Hz)"
                    device_list.append(name)
                    self.device_dict[name] = (i, rate)
                    
                    if ('stereo mix' in device['name'].lower() or 'cable output' in device['name'].lower()):
                        default_idx = len(device_list) - 1
        except Exception as e:
            self.log(f"Error querying devices: {e}")

        self.device_combo['values'] = device_list
        if device_list:
            self.device_combo.current(default_idx)

    def load_models(self):
        try:
            torch.set_num_threads(1)
            self.model_vad, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                onnx=False
            )
            self.vad_available = True
            self.gui_queue.put(("info", "✅ Silero VAD loaded."))
        except Exception as e:
            self.gui_queue.put(("error", f"⚠️ VAD Failed to load: {e}"))
            self.vad_available = False

        try:
            self.model_whisper = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
            self.translator = GoogleTranslator(source=SRC_LANG, target=TARGET_LANG)
            self.model_loaded = True
            self.gui_queue.put(("model_ready", None))
        except Exception as e:
            self.gui_queue.put(("error", f"❌ CRITICAL: Whisper load failed: {e}"))

    # ===========================
    #  GUI ACTIONS & UPDATES
    # ===========================

    def toggle_listening(self):
        if self.is_running:
            self.stop_listening()
        else:
            self.start_listening()

    def start_listening(self):
        selection = self.device_var.get()
        if not selection:
            messagebox.showerror("Error", "Please select an input device.")
            return

        device_id, input_sample_rate = self.device_dict[selection]
        
        self.is_running = True
        self.btn_start.config(text="Stop Listening")
        self.status_var.set(f"Listening on {selection}...")
        
        # Log the exact pipeline we are setting up
        self.log(f"🎧 Device: {device_id} | Input Rate: {input_sample_rate}Hz")
        if input_sample_rate != TARGET_SAMPLE_RATE:
            self.log(f"🔄 Auto-Resampling: {input_sample_rate}Hz ➜ {TARGET_SAMPLE_RATE}Hz")
        else:
            self.log(f"✅ Native 16kHz mode (No resampling needed)")

        # Clear queue to prevent old data processing
        with self.audio_queue.mutex:
            self.audio_queue.queue.clear()

        # 1. Start the Processing Thread
        # We pass the ACTUAL input rate so the processor knows how to resample it
        self.thread = threading.Thread(
            target=self.process_audio_with_vad, 
            args=(input_sample_rate,), 
            daemon=True
        )
        self.thread.start()

        # 2. Start the Audio Stream
        try:
            # We ask the stream for the Device's Native Rate (e.g. 44100)
            # We set blocksize to ~100ms of that rate
            blocksize = int(input_sample_rate * 0.1) 
            
            self.stream = sd.InputStream(
                callback=self.audio_callback,
                device=device_id,
                channels=CHANNELS,
                samplerate=input_sample_rate,
                blocksize=blocksize
            )
            self.stream.start()
        except Exception as e:
            self.log(f"❌ Error starting stream at {input_sample_rate}Hz: {e}")
            
            # Automatic fallback attempt for 44100 if 48000 failed (or vice versa)
            alt_rate = 44100 if input_sample_rate == 48000 else 48000
            self.log(f"⚠️ Attempting fallback rate: {alt_rate}Hz...")
            try:
                input_sample_rate = alt_rate # Update variable for the processor
                blocksize = int(input_sample_rate * 0.1)
                self.stream = sd.InputStream(
                    callback=self.audio_callback,
                    device=device_id,
                    channels=CHANNELS,
                    samplerate=input_sample_rate,
                    blocksize=blocksize
                )
                self.stream.start()
                self.log(f"✅ Fallback success! Connected at {input_sample_rate}Hz")
                
                # RESTART processor with new rate
                self.is_running = False # Stop old thread if it started
                time.sleep(0.2)
                self.is_running = True
                with self.audio_queue.mutex:
                    self.audio_queue.queue.clear()
                self.thread = threading.Thread(
                    target=self.process_audio_with_vad, 
                    args=(input_sample_rate,), 
                    daemon=True
                )
                self.thread.start()
                
            except Exception as e2:
                self.log(f"❌ Fallback failed: {e2}")
                self.is_running = False
                self.btn_start.config(text="Start Listening")

    def stop_listening(self):
        self.is_running = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.btn_start.config(text="Start Listening")
        self.status_var.set("Stopped.")
        self.log("⏹️ Stopped.")

    def on_close(self):
        self.is_running = False
        self.root.destroy()
        sys.exit()

    def process_gui_queue(self):
        try:
            while True:
                msg_type, content = self.gui_queue.get_nowait()
                if msg_type == "text":
                    self.write_to_transcript(content[0], content[1], content[2])
                elif msg_type == "info":
                    self.write_to_log(content, "info")
                elif msg_type == "error":
                    self.write_to_log(content, "error")
                elif msg_type == "model_ready":
                    self.btn_start.config(state="normal")
                    self.status_var.set("Models ready. Select device and click Start.")
                    self.log("✅ Models loaded successfully.")
        except queue.Empty:
            pass
        self.root.after(100, self.process_gui_queue)

    def log(self, message):
        self.gui_queue.put(("info", message))

    def write_to_log(self, message, tag):
        self.text_area.config(state='normal')
        self.text_area.insert(tk.END, f"{message}\n", tag)
        self.text_area.see(tk.END)
        self.text_area.config(state='disabled')

    def write_to_transcript(self, timestamp, ja_text, en_text):
        self.text_area.config(state='normal')
        self.text_area.insert(tk.END, f"[{timestamp}] ", "timestamp")
        self.text_area.insert(tk.END, f"{ja_text}\n", "japanese")
        self.text_area.insert(tk.END, f"    ↳ {en_text}\n\n", "english")
        self.text_area.see(tk.END)
        self.text_area.config(state='disabled')

    # ===========================
    #  AUDIO PROCESSING LOGIC
    # ===========================

    def audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"Stream status: {status}")
        self.audio_queue.put((indata.copy(), frames))

    def resample_audio(self, audio, orig_sr, target_sr):
        """Resample a 1D numpy array to the target sample rate"""
        duration = audio.shape[0] / orig_sr
        target_length = int(duration * target_sr)
        return scipy.signal.resample(audio, target_length)

    def detect_speech(self, audio_chunk, sample_rate):
        # audio_chunk should already be 16kHz here
        if not self.vad_available:
            energy = np.abs(audio_chunk).mean()
            return energy > 0.01
        try:
            audio_tensor = torch.from_numpy(audio_chunk.astype(np.float32))
            speech_prob = self.model_vad(audio_tensor, sample_rate).item()
            return speech_prob > VAD_THRESHOLD
        except Exception:
            return False

    def process_speech_segment(self, audio_data, sample_rate):
        try:
            temp_file = "temp_audio.wav"
            audio_data = audio_data.astype(np.float32)
            
            # The audio_data coming here is ALREADY resampled to 16k by the main loop
            # But we double check just to be safe before writing to wav
            
            wavfile.write(temp_file, TARGET_SAMPLE_RATE, (audio_data * 32767).astype(np.int16))

            segments, info = self.model_whisper.transcribe(
                temp_file, beam_size=5, vad_filter=True, language=SRC_LANG
            )

            full_text = " ".join([seg.text.strip() for seg in segments if seg.text.strip()])
            
            if full_text:
                self.total_speeches += 1
                timestamp = time.strftime('%H:%M:%S')
                
                try:
                    translation = self.translator.translate(full_text)
                except Exception as e:
                    translation = f"[Translation Error]"

                self.gui_queue.put(("text", (timestamp, full_text, translation)))

        except Exception as e:
            self.gui_queue.put(("error", f"Processing Error: {e}"))

    def process_audio_with_vad(self, input_sample_rate):
        """
        Main Logic Loop:
        1. Get Audio Chunk (at input_sample_rate, e.g. 44100)
        2. Resample to 16000
        3. Buffer & Detect VAD (at 16000)
        """
        vad_buffer = np.zeros(0, dtype=np.float32) 
        buffer_sr = TARGET_SAMPLE_RATE # This is 16000
        silence_counter = 0
        speech_started = False
        current_speech_buffer = []

        self.log(f"🎤 VAD Worker started. Input: {input_sample_rate}Hz -> Target: {buffer_sr}Hz")

        try:
            while self.is_running:
                if not self.audio_queue.empty():
                    (chunk, frames) = self.audio_queue.get()
                    
                    # A. Convert to Mono
                    if chunk.shape[1] > 1:
                        chunk = chunk.mean(axis=1)
                    
                    # B. Resample immediately if rates differ
                    if input_sample_rate != buffer_sr:
                        chunk_resampled = self.resample_audio(chunk, input_sample_rate, buffer_sr)
                    else:
                        chunk_resampled = chunk

                    # C. Add to VAD Buffer (now definitely 16k)
                    vad_buffer = np.concatenate([vad_buffer, chunk_resampled])

                    # Process all 512-sample windows in vad_buffer
                    while len(vad_buffer) >= 512:
                        vad_window = vad_buffer[:512]
                        vad_buffer = vad_buffer[512:]

                        # VAD decision (always on 16k data)
                        is_speech = self.detect_speech(vad_window, buffer_sr)
                        
                        if is_speech:
                            if not speech_started:
                                self.status_var.set("🗣️ Speech started...")
                                speech_started = True
                                current_speech_buffer = []
                            
                            current_speech_buffer.append(vad_window)
                            silence_counter = 0
                            
                            current_duration = (len(current_speech_buffer) * 512) / buffer_sr
                            if current_duration >= MAX_SPEECH_DURATION:
                                self.log(f"⏱️ Max duration reached ({MAX_SPEECH_DURATION}s)")
                                audio_data = np.concatenate(current_speech_buffer)
                                current_speech_buffer = []
                                speech_started = False
                                self.process_speech_segment(audio_data, buffer_sr)
                                self.status_var.set("Listening...")
                        else:
                            if speech_started:
                                silence_counter += 1
                                silence_ms = silence_counter * (512 / buffer_sr)
                                
                                if silence_ms >= SILENCE_DURATION:
                                    current_duration = (len(current_speech_buffer) * 512) / buffer_sr
                                    if current_duration >= MIN_SPEECH_DURATION:
                                        # self.log(f"🔇 Speech ended (dur: {current_duration:.2f}s)")
                                        audio_data = np.concatenate(current_speech_buffer)
                                        self.process_speech_segment(audio_data, buffer_sr)
                                    else:
                                        # self.log(f"⏭️ Skipped short noise ({current_duration:.2f}s)")
                                        pass
                                    
                                    current_speech_buffer = []
                                    speech_started = False
                                    silence_counter = 0
                                    self.status_var.set("Listening...")
                else:
                    time.sleep(0.01)
        except Exception as e:
            self.gui_queue.put(("error", f"Thread Error: {e}"))
            self.is_running = False

if __name__ == "__main__":
    root = tk.Tk()
    app = LiveTranslatorApp(root)
    root.mainloop()
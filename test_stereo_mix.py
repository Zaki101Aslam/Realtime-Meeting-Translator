import sounddevice as sd
import numpy as np
import time

# Use device 1 (your Stereo Mix)
device_id = 1
sample_rate = 16000

print("Testing Stereo Mix audio capture...")
print("Play some audio NOW (YouTube, music, etc.)")
print("Monitoring for 10 seconds...\n")

def audio_callback(indata, frames, time_info, status):
    """Monitor audio levels"""
    if status:
        print(f"Status: {status}")
    
    # Calculate volume level
    volume_norm = np.linalg.norm(indata) * 10
    
    # Create visual meter
    bars = int(volume_norm)
    bar_display = "█" * min(bars, 50)
    
    if bars > 0:
        print(f"\rAudio Level: {bar_display} {volume_norm:.2f}", end='', flush=True)
    else:
        print(f"\r⚠️ NO AUDIO DETECTED - Level: {volume_norm:.4f}", end='', flush=True)

try:
    with sd.InputStream(
        device=device_id,
        channels=2,
        samplerate=sample_rate,
        callback=audio_callback
    ):
        time.sleep(10)
        print("\n\n✅ Test complete!")
        
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nTry a different device number or check your Stereo Mix settings.")

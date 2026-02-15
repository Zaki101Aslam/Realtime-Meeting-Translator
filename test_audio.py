import sounddevice as sd

print("Testing audio devices...\n")
devices = sd.query_devices()

for i, device in enumerate(devices):
    if device['max_input_channels'] > 0:
        print(f"{i}: {device['name']}")
        print(f"   Input channels: {device['max_input_channels']}")
        print()

print("\nIf you see 'Stereo Mix' above, you're ready to go!")

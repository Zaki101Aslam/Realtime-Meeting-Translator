import sounddevice as sd

print("Finding VB-Cable device...\n")
devices = sd.query_devices()

cable_device = None
for i, device in enumerate(devices):
    print(f"{i}: {device['name']} (Input channels: {device['max_input_channels']})")
    if 'cable output' in device['name'].lower() and device['max_input_channels'] > 0:
        cable_device = i
        print(f"   ✅ This is VB-Cable!")

if cable_device:
    print(f"\n🎯 Use device {cable_device} in your script")
else:
    print("\n⚠️ VB-Cable not found. Did you restart after installing?")

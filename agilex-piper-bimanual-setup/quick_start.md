# Piper Arm — CAN Interface Setup (Linux)

## Every reboot / new session
1. Plug in the USB-CAN adapter.
2. Check it's detected:
```
   ip link show
```
   Look for `can0` (or similar) in the list.
3. Bring the interface up at 1 Mbps (Piper's fixed bitrate):
```
   sudo ip link set can0 down
   sudo ip link set can0 type can bitrate 1000000
   sudo ip link set can0 up
```
4. Verify it's active:
```
   ip -details -statistics link show can0
```
   Confirm `state UP` and `bitrate 1000000`.

## If can0 doesn't show up
- Install the CAN tools: `sudo apt install can-utils ethtool iproute2`
- Check `dmesg | tail -20` to see if the adapter was detected.
- If piper_sdk is installed, its `can_activate.sh` script does steps 2–4 for you:
```
  bash can_activate.sh can0 1000000
```

## Quick traffic check
```
candump can0
```
You should see CAN frames once the arm is powered on and the cable is connected.

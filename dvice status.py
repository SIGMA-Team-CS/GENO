import subprocess as sp
import datetime as dt
import pypercl as pyp

# discribtion: Returns battery percentage, charging state, Wi-Fi status/SSID, and current time
# inpute: None
# output: dict

def get_system_status() -> dict:
    status = {
        "battery": "Unknown",
        "wifi": "Disconnected",
        "datetime": dt.datetime.now().strftime("%Y-%m-%d %I:%M %p")
    }

    try:
        capacity = sp.check_output(
            ["cat", "/sys/class/power_supply/BAT0/capacity"], text=True
        ).strip()
        charging_state = sp.check_output(
            ["cat", "/sys/class/power_supply/BAT0/status"], text=True
        ).strip()
        
        is_charging = "Plugged in" if charging_state.lower() == "charging" else "On battery"
        status["battery"] = f"{capacity}% ({is_charging})"
    except Exception:
        status["battery"] = "Unable to read battery state"

    try:
        wifi_output = sp.check_output(
            ["nmcli", "-t", "-f", "active,ssid", "dev", "wifi"], text=True
        )
        for line in wifi_output.strip().split("\n"):
            if line.startswith("yes:"):
                ssid = line.split(":", 1)[1]
                status["wifi"] = f"Connected to {ssid}"
                break
    except Exception:
        status["wifi"] = "Failed to query Wi-Fi status"

    return status
 
# discribtion: Controls active media playback (Play/Pause, Next, Previous) using playerctl
# inpute: action (str)
# output: str

def media_control(action: str) -> str:
    valid_actions = {
        "play-pause": "play-pause",
        "next": "next",
        "previous": "previous"
    }

    if action not in valid_actions:
        return f"Invalid action: {action}"

    try:
        sp.run(["playerctl", valid_actions[action]], check=True)
        return f"Executed media command: {action}"
    except sp.CalledProcessError:
        return "No active media player found"

# discribtion: Toggles Wi-Fi/Bluetooth or connects to a specific Bluetooth device
# inpute: device_type (str), state (str), mac_address (str, optional)
# output: str

def connectivity_control(device_type: str, state: str, mac_address: str = None) -> str:
    try:
        if device_type == "wifi":
            if state in ["on", "off"]:
                sp.run(["nmcli", "radio", "wifi", state], check=True)
                return f"Wi-Fi turned {state.upper()}"
        
        elif device_type == "bluetooth":
            if state in ["on", "off"]:
                action_cmd = "unblock" if state == "on" else "block"
                sp.run(["rfkill", action_cmd, "bluetooth"], check=True)
                return f"Bluetooth turned {state.upper()}"
            
            elif state == "connect" and mac_address:
                sp.run(["bluetoothctl", "connect", mac_address], check=True)
                return f"Connecting to Bluetooth device: {mac_address}"
                
        return "Invalid parameters provided"
    except sp.CalledProcessError:
        return f"Failed to perform operation on {device_type}"

# discribtion: Manages the system clipboard: reads text ('get') or copies text ('set')
# inpute: action (str), text (str, optional)
# output: str

def clipboard_manager(action: str, text: str = None) -> str:
    try:
        if action == "get":
            content = pyp.paste()
            return content if content else "Clipboard is empty"
        
        elif action == "set" and text is not None:
            pyp.copy(text)
            return "Text successfully copied to clipboard"
        
        return "Invalid clipboard action or missing text"
    except Exception as e:
        return f"Clipboard error: {e}"

#example usage
if __name__ == "__main__":
    print("--- System Status Report ---")[cite: 1]
    status = get_system_status()
    print(f"Date & Time: {status['datetime']}")[cite: 1]
    print(f"Battery: {status['battery']}")[cite: 1]
    print(f"Wi-Fi: {status['wifi']}\n")[cite: 1]

    print("--- Clipboard Operations ---")[cite: 1]
    print(clipboard_manager("set", "Testing basic actions functions."))[cite: 1]
    print(f"Current Clipboard: {clipboard_manager('get')}\n")[cite: 1]

    print("--- Media Control ---")[cite: 1]
    print(media_control("play-pause"))[cite: 1]    
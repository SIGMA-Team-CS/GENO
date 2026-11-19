import pulsectl as pulse
import subprocess as sp 
# action types = set, volume up, volume down, mute .unmute, shut down
puls= pulse.Pulse()
action_type="volume down"
v=20
def Basic_Actions(action_type, v):
    sink = puls.sink_list()[0]
    if action_type == "volume up":
        sink.volume.value_flat += v
    elif action_type == "volume down":
        sink.volume.value_flat -= v
    elif action_type == "mute" or action_type == "unmute":
        sink.mute = not sink.mute
    elif action_type == "set":
        sink.volume.value_flat = v    
    elif action_type == "shut down":
        sp.run(["sudo", "poweroff"])

if __name__=="__main__":
    Basic_Actions(action_type, v)
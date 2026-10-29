import pulsectl as pulse
import subprocess as sp 
# action types = set, volume up, volume down, mute .unmute, shut down
pilse= pulsectl.Pulse()
action_type=
v=
def Basic_Actions(action_type, v):
    sink = pilse.sink_list()[0]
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
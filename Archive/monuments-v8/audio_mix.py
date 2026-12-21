"""Explicit channel playback without SDL's reused-channel panning reset."""

def play_at(channel, sound, left, right=None, *, loops=0):
    # Finishing/replacing a chunk unregisters SDL panning effects. Stop first,
    # keep the channel scalar gain at zero during playback startup, then pan.
    # Ordering matters: setting stereo gain before play can produce full volume.
    channel.stop()
    channel.set_volume(0.)
    channel.play(sound, loops=loops)
    if right is None:
        channel.set_volume(left)
    else:
        channel.set_volume(left, right)

"""Start the Sensor Player on its own: the same server and the same browser code, with the solution ``player`` (solutions/player.toml).

    py -3.13 -I -B backend\\run_player.py [--port 8770] [other options of run_backend.py]

It shows original recordings with the stored facts of every object. The first start asks for the two folders in the browser. It only
listens on this computer (127.0.0.1). features/sensor_state.md says which folders are needed to run it without the rest.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gtdebug_backend.server import player_main  # noqa: E402

if __name__ == "__main__":
    sys.exit(player_main())

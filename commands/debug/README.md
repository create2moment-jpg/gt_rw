# Debug commands

Small commands that find out why something failed. They only read. Each file lists at its top what it runs, one after the other.
In the workbench: tab **Debug**, one click each. In a terminal: `sh commands/debug/<file>`. The output is also kept in the run folder.

| Command | Question |
|---|---|
| `01_why_did_it_fail.sh` | Why did the newest overnight run or rehearsal fail? |
| `02_what_is_it_doing.sh` | Is the running overnight job working, busy but silent, or hanging? |
| `03_why_left_out.sh` | Why do some recordings of the newest overnight run have no result? |

A new question gets a new numbered file here and an entry in `integrations/gtwb_integ_ref/launch_commands.py`.

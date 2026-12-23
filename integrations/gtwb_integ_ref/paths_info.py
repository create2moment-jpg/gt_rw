"""What Settings > Paths & variables needs to know about the reference project (data module ``paths_info`` of integ.ref)."""

# A folder is the model project when it holds this file (tools/sensor_state/overnight.py runs it).
PROJECT_MARKER = "xtorch_usecases/src/xtorch_usecases/multimodal/evaluate.py"

# Variables the scripts read that are no field of a form.
KNOWN = (
    ("TRIFOCAL_CHECKPOINT_PATH", "Default checkpoint of the trifocal config"),
    ("GT_CHECKPOINT_PATH", "Default checkpoint of the ground truth config"),
    ("REMOTE_SPLIT", "Split of the remote commands"),
    ("LOCAL_SPLIT", "Split of the local commands"),
    ("MIRROR_ROOT", "Folder of local copies of remote splits"),
    ("NIGHT_OVERRIDES", "Changes to the config for the night, for example to switch a task off (; between two)"),
    ("NIGHT_WORKERS", "Data workers of the night (auto)"),
    ("NIGHT_CAMERAS", "Camera set of the night"),
    ("NIGHT_SCORE_MIN", "Lowest score of a box that is kept"),
    ("NIGHT_WORK", "Work folder of the night (default: beside the results store)"),
    ("NIGHT_CHUNK_TIMEOUT_S", "Longest time one evaluator run of the night may take"),
)

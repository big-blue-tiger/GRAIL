"""Physical open/close commands accompanying a continuous visual hand pose."""
import numpy as np


def binary_commands(reference):
    if "finger_command" in reference:
        commands = reference["finger_command"]
    else:
        # Historical references only recorded motor travel. Preserve the
        # project's original zero-crossing after converting [0,1] to [-1,1].
        legacy = reference["hand_closure"]
        if not np.isfinite(legacy).all():
            raise ValueError("Nonfinite legacy finger travel")
        commands = legacy >= .5
    if commands.shape != (len(reference["timestamps"]), 2) or not np.isin(commands, [0, 1]).all():
        raise ValueError("Expected a binary left/right finger command per reference frame")
    return commands.astype(np.float32)

"""Training recorder: what the detection head does while it is trained (design HR-2, guide features/training_recorder.md).

``stats``    the calculations, plain functions on tensors
``collect``  reads them out of an ordinary training step with read-only hooks
``files``    the folder a training writes (the contract with the workbench)
``lightning`` the callbacks ``GtHeadRecorder`` and ``GtStepCheckpoints``, and the registration of all three

The training ledger (design HR-4) writes every batch down, in its own folder and with its own errors:
``ledger``      the callback ``GtTrainingLedger``
``ledger_math`` its values per frame, plain functions on tensors
``ledger_data`` which recording a frame comes from, and what the sampler draws from
``start_check`` the settings of a training, the comparison with its checkpoint and the fingerprint of the start weights
``ledger_part`` the interface of its optional parts (design HR-5): ``ledger_slices``, ``ledger_time``, ``ledger_signal``
"""

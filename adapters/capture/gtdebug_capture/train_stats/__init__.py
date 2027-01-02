"""Training recorder: what the detection head does while it is trained (design HR-2, guide features/training_recorder.md).

``stats``    the calculations, plain functions on tensors
``collect``  reads them out of an ordinary training step with read-only hooks
``files``    the folder a training writes (the contract with the workbench)
``lightning`` the two callbacks: ``GtHeadRecorder`` and ``GtStepCheckpoints``
"""

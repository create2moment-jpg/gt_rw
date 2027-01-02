"""``python -B -m gtdebug_capture.train_stats <the usual arguments of the project's training>``: makes the two callbacks
known, then calls the unchanged training. They run only when ``trainer.callbacks.<Name>.…`` names them."""
from __future__ import annotations


def nothing_leaves() -> None:
    """The training offers its config to a store of the company. It skips that when it finds no cloud job; a recording does
    not rely on it and switches every upload of that client off. Fails (and so stops the start) if the client has changed."""
    from xtorch_extensions.ai_training_data_product.client import AITrainingDPClient as Client

    names = [n for n in vars(Client) if n.startswith("upload")]
    if "upload_data" not in names:
        raise RuntimeError("the upload client of the training project has changed: cannot make sure that nothing is sent")
    for n in names:
        setattr(Client, n, lambda *_a, **_k: None)
    print("[recorder] uploads of the training are switched off", flush=True)


def main() -> None:
    from .lightning import register

    register()
    nothing_leaves()
    from xtorch_usecases.multimodal.train import main as train_main

    train_main()


if __name__ == "__main__":
    main()

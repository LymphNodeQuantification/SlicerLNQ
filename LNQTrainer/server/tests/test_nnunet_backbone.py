"""The nnU-Net backbone against stock nnU-Net inference, on a real model and a real CT.

Skipped unless both are provided, because neither belongs in the repository:

    LNQ_TRAINER_NNUNET_MODEL   a model folder (plans.json, dataset.json, fold_0/...)
    LNQ_TRAINER_NNUNET_CT      a CT volume the model produces at least one detection on

A minute on a GPU; about fifteen on a CPU. This test exists because two faults were invisible
without it: features were mis-scaled at volume corners, and a faster resampling of the input
changed what the network detected.
"""
import os

import numpy as np
import pytest
import torch

MODEL = os.environ.get("LNQ_TRAINER_NNUNET_MODEL")
CT = os.environ.get("LNQ_TRAINER_NNUNET_CT")
pytestmark = pytest.mark.skipif(not (MODEL and CT), reason="needs a real model and CT")


def test_features_plus_output_layer_reproduce_stock_inference():
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    from lnq_trainer_server import codec, evaluate, volio
    from lnq_trainer_server.backbone_nnunet import NNUNetBackbone

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ct, spacing = volio.read_volume(CT)
    bb = NNUNetBackbone(MODEL, fold=0, device=device)
    emb = bb.embed(ct, spacing)
    assert emb.shape == ct.shape and emb.dim == 32
    w, b = bb.head_init()
    mine = codec.decode_array(codec.codes_from_logits(emb.project(w, b)))

    stock = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                            perform_everything_on_device=(device == "cuda"),
                            device=torch.device(device), verbose=False, allow_tqdm=False)
    stock.initialize_from_trained_model_folder(MODEL, use_folds=(0,),
                                               checkpoint_name="checkpoint_final.pth")
    img, props = SimpleITKIO().read_images([CT])
    ref = stock.predict_single_npy_array(img, props, None, None, True)[1][1]

    assert (ref >= 0.1).sum() > 0, "pick a CT the model detects something on"
    assert evaluate.voxel_dice(mine >= 0.1, ref >= 0.1) > 0.85
    # nothing invented where stock inference is silent (the corner fault did exactly that)
    assert ((mine >= 0.5) & (ref < 1e-3)).sum() <= 0.05 * (ref >= 0.5).sum() + 5

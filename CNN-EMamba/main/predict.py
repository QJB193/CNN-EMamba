import argparse
import json
import glob
import os

import numpy as np

from pytorch_lightning import Trainer

from IceMamba_train import light_model
from IceMamba_train import data_transform


# ======================================
# safe ckpt
# ======================================
def get_ckpt(pattern):

    ckpts = glob.glob(
        pattern,
        recursive=True
    )

    ckpts = [

        c for c in ckpts

        if os.path.getsize(c) > 1024

    ]

    if len(ckpts) == 0:

        raise FileNotFoundError(
            f"No valid ckpt:\n{pattern}"
        )

    ckpts = sorted(ckpts)

    ckpt = ckpts[-1]

    print("Checkpoint:", ckpt)

    return ckpt


# ======================================
# predict
# ======================================
def predict_model(
        model,
        trainer,
        loader):

    preds = trainer.predict(
        model,
        loader
    )

    preds_list = []

    for pred in preds:

        pred = pred.detach()

        pred = pred.cpu().numpy()

        # (B,T,H,W)
        # ->
        # (B,H,W,T)

        pred = np.transpose(
            pred,
            (0,2,3,1)
        )

        preds_list.append(
            pred
        )

    preds = np.concatenate(

        preds_list,

        axis=0

    )

    print("Prediction Shape:", preds.shape)

    return preds


# ======================================
# main
# ======================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test_range",
        default="2015-2022"
    )

    parser.add_argument(
        "--num_forecast",
        default=12,
        type=int
    )

    args = parser.parse_args()

    ###########################################################
    # data path
    ###########################################################

    NSIDC_path = "../../data_preprocess/SIC/g2202_197901_202312.npy"

    ERA5_path = "../../data_preprocess/ERA5/"

    ORAS5_path = "../../data_preprocess/ORAS5/"

    mask_path = "../../data_preprocess/g2202_land.npy"

    trainer = Trainer(

        accelerator="gpu",

        devices=1

    )

    ###########################################################
    # save dir
    ###########################################################

    save_dir = "./prediction"

    os.makedirs(
        save_dir,
        exist_ok=True
    )

    ###########################################################
    # predict every experiment
    ###########################################################

    for i in range(10):

        train_type = f"4-{i}"

        print("\n")
        print("="*60)
        print("Predict:", train_type)

        #######################################################

        with open(
            f"../../train_json/time_dict{i}.json"
        ) as f:

            time_dict = json.load(f)

        with open(
            f"../../train_json/preprocess_dict{i}.json"
        ) as f:

            preprocess_dict = json.load(f)

        in_chans = sum(
            time_dict.values()
        )

        #######################################################
        ckpt = get_ckpt(f"/data/run01/scxj877/qi/newmodel/hybridnew/checkpoints/icemamba_edge_{train_type}/best_edge*.ckpt")
        #ckpt = get_ckpt(f"./checkpoints/"
        #  "**/icemamba_edge_{train_type}/*.ckpt"
        #)

        #######################################################

        model = light_model.load_from_checkpoint(

            ckpt,

            in_chans=in_chans,

            num_forecast=args.num_forecast,

            lr=1e-3,

            ssm_drop_rate=0.0,

            mlp_drop_rate=0.0

        )

        model.eval()

        #######################################################

        loader = data_transform(

            NSIDC_path,

            ERA5_path,

            ORAS5_path,

            mask_path,

            time_dict,

            preprocess_dict,

            num_forecast=args.num_forecast,

            bs=1,

            shuffle=False,

            year_range=args.test_range

        )

        #######################################################

        preds = predict_model(

            model,

            trainer,

            loader

        )

        #######################################################
        # save prediction
        #######################################################

        save_name = os.path.join(

            save_dir,

            f"I-C_{train_type}_2015_2022.npy"

        )

        np.save(

            save_name,

            preds

        )

        print("Saved:", save_name)

    print("\nPrediction Finished.")
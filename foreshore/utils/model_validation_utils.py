import torch
import os
import yaml
import json
import torch
import numpy as np
from rockpool.nn.networks import SynNet
from rockpool.nn.modules import LIFTorch


def get_json_ckpt(state_dict, replace_with_liftorch):
    """
    Gets the checkpoint, and restructures the dictionary keys with the format
    that rockpool models are expecting.
    If replace_with_liftorch is set to True, replaces the neuron model LIFExodus for LIFTorch
    """
    # removing loss as key
    del state_dict["losses.peak_loss.weight"]

    # the dictionary will have the name of the model as key,
    # if we change form Exodus to LIFTorch, we also need to change the key name
    if replace_with_liftorch:
        new_trained_state_dict = {}
        for k_ in state_dict.keys():
            if "Exodus" in k_:
                k = k_.replace("Exodus", "Torch")
            else:
                k = k_
            new_trained_state_dict[k] = state_dict[k_]
        state_dict = new_trained_state_dict

    # making the keys match to the SynNet dict
    new_json = {}
    for k in state_dict.keys():
        new_json[k.split("model.")[1]] = state_dict[k]

    return new_json


def load_ckpt_into_backbone(path_to_ckpt: str, ckpt: str, reset_json: bool = False):
    """
    Takes the path to trained checkpoint, generates backbone, removes extra keys
    and loads the checkpoint into the backbone

    Args:
        path_to_ckpt (str): path to the trained checkpoint
        ckpt (str): trained checkpoint

    Returns:
        model: backbone with the trained parameters loaded
        dt: of the trained model
    """
    # Read trained model params from the config file used during training/validation
    train_config_path = path_to_ckpt + "config.yaml"
    with open(train_config_path, "r") as f:
        train_config = yaml.safe_load(f)

    # gather all the parameters used to generate the model
    init_params = {}
    for key in train_config["model"]["backbone"]["init_args"].keys():
        init_params[key] = train_config["model"]["backbone"]["init_args"][key]

    # If the model was trained using LIFExodus, we need to change the deployment model to LIFTorch
    replace_with_liftorch = False
    N_mod = train_config["model"]["backbone"]["init_args"]["neuron_model"]
    if "LIFExodus" in N_mod:
        N_mod = LIFTorch  # neuron_model
        replace_with_liftorch = True
    else:
        # import model
        N_mod = globals()[N_mod.split(".")[-1]]

    # pass the model to the init parameters
    init_params["neuron_model"] = N_mod
    # read threshold_out from checkpoint and pass to init parameters
    best_th = float(ckpt.split("th=")[-1].split(".pt")[0])
    init_params["output"] = "spikes"
    init_params["threshold_out"] = best_th

    # building model architecture
    model = SynNet(**init_params)
    # check if json with state dictionary exist and if we want to reset the json dictionary or not
    json_ckpt = path_to_ckpt + "trained_model_dict.json"
    if os.path.exists(json_ckpt) and reset_json == False:
        model.load(json_ckpt)
    else:
        # loading the trained checkpoint from pytorch-lightning training pipeline
        trained_state_dict = torch.load(
            path_to_ckpt + ckpt, map_location=torch.device("cpu")
        )
        # getting back the json dictionary
        json_ckpt = get_json_ckpt(
            state_dict=trained_state_dict, replace_with_liftorch=replace_with_liftorch
        )
        model.load_state_dict(json_ckpt)
        # save the checkpoint with corrected keys
        trained_json = model.to_json()
        with open(path_to_ckpt + "trained_model_dict.json", "w") as f:
            json.dump(trained_json, f)

    dt = init_params["dt"]
    return model, dt


def predict_most_active_neuron(spike_sum_per_neuron):
    """
    Predict class whose signal reaches threshold most often if no neuron fires a class with
    label n_classes + 1 is predicted if there are two neurons with the highest activity a class
    with label n_classes + 2 is predicted.
    """
    num_classes = spike_sum_per_neuron.shape[0]
    new_spike_sum_per_neuron = np.copy(spike_sum_per_neuron)
    if np.sum(spike_sum_per_neuron) == 0:
        predicted_label = num_classes
        max_spikes = 0
    else:
        # save the neuron id that spike the most and the number of spikes it emitted
        predicted_label, max_spikes = np.argmax(spike_sum_per_neuron), np.max(
            spike_sum_per_neuron
        )
        # set activity of most active neuron to zero so we can register the second most active neuron
        new_spike_sum_per_neuron[predicted_label] = 0
        max_spikes_2nd = np.max(new_spike_sum_per_neuron)
        # if second most active neuron is as active as most active neuron pick n_classes+2
        if max_spikes == max_spikes_2nd:
            predicted_label = num_classes + 1

    return predicted_label


def confmat_elements(pred, labels, num_classes_metrics):
    """
    Calculates and returns the elements of the confussion matrix,
    true positives (tp), trues negatives (tn), false positives (fp), and false negatives (fn)
    """
    pred = pred.astype(int)
    tp = pred == labels
    tp_bins = labels[tp]

    if len(tp_bins):
        tp_sum = np.bincount(tp_bins, minlength=num_classes_metrics)
    else:
        true_sum = pred_sum = tp_sum = np.zeros(num_classes_metrics)

    if len(pred):
        pred_sum = np.bincount(pred, minlength=num_classes_metrics)
    if len(labels):
        true_sum = np.bincount(labels, minlength=num_classes_metrics)

    fp = pred_sum - tp_sum
    fn = true_sum - tp_sum
    tp = tp_sum

    tn = pred.shape[0] - tp - fp - fn

    return tp, tn, fp, fn

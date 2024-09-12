import torch
import numpy as np
import sys
import json
import torch
import yaml
from rockpool.nn.networks import SynNet
from rockpool.nn.modules import LIFTorch

sys.path.append("/home/karlaburelo/Repositories/rare-sound-detection/")
from metrics import * #NOTE: check metrics

def load_ckpt_into_backbone(path_to_ckpt:str,ckpt:str,replace_with_liftorch:bool=False): 
    """ takes the path to trained checkpoint, generates backbone, 
        removes extra keys and loads the checkpoint into the backbone

    Args:
        path_to_ckpt (str): path to the trained checkpoint
        ckpt (str): trained checkpoint

    Returns:
        model: backbone with the trained parameters loaded 
        dt: of the trained model 
    """
    # Read trained model params from the config file used during training/validation 
    train_config_path = path_to_ckpt + 'config.yaml'
    with open(train_config_path, 'r') as f:
        train_config = yaml.safe_load(f)

    Nc = train_config['model']['backbone']['init_args']['n_classes']  #n_classes 
    N_chan = train_config['model']['backbone']['init_args']['n_channels'] #n_channels
    N_hid = train_config['model']['backbone']['init_args']['size_hidden_layers'] #size_hidden_layers
    Tcs = train_config['model']['backbone']['init_args']['time_constants_per_layer'] #time_constants_per_layer

    # NOTE: we might define this as default Ture and think of even eliminating the parameter from the function
    if replace_with_liftorch:
        N_mod =  LIFTorch #neuron_model
    else:
        N_mod =  train_config['model']['backbone']['init_args']['neuron_model'] #neuron_model
        N_mod = globals()[N_mod.split('.')[-1]] #NOTE: what is this line doing?

    dt = train_config['model']['backbone']['init_args']['dt']

    # Read threshold_out from checkpoint
    best_th = float(ckpt.split('th=')[-1].split('.ckpt')[0])
    # building model architecture 
    model = SynNet(n_channels=N_chan, n_classes=Nc, size_hidden_layers=N_hid, time_constants_per_layer = Tcs, neuron_model= N_mod, threshold_out=best_th)
    # loading the trained checkpoint
    trained_ckpt = torch.load(path_to_ckpt + ckpt, map_location=torch.device('cpu'))
    trained_state_dict = trained_ckpt['state_dict']
    # removing loss as key
    del trained_state_dict['losses.peak_loss.weight']

    # NOTE: we might need to adjust this based on the changes to Synnet in August 2024, where the name of the 
    # layers changed and will result in a mistmatch of the names in the dictionaries of the new generated model
    # and the one saved in the checkpoint 
    if replace_with_liftorch:
        new_trained_state_dict = {}
        for k_ in trained_state_dict.keys():
            if 'Exodus' in k_:
                k = k_.replace('Exodus', 'Torch')
            else:
                k = k_    
            new_trained_state_dict[k] = trained_state_dict[k_]
        trained_state_dict = new_trained_state_dict
            
    #making the keys match to the SynNet dict
    new_json = {}
    for k in trained_state_dict.keys():
        new_json[k.split('model.')[1]] =  trained_state_dict[k]

    '''    
    temp_conversion = {'0_LinearTorch':'0_linear', '1_LIFTorch':'0_neurons','3_LinearTorch':'1_linear', '4_LIFTorch':'1_neurons', 
                       '6_LinearTorch':'2_linear', '7_LIFTorch':'2_neurons',  '9_LinearTorch':'out_linear', '10_LIFTorch':'out_neurons'}
    updated_dict = {}
    for k__ in temp_conversion.keys():
        for k in new_json.keys():
            if (k__) in k:
                k_ = k.replace(k__, temp_conversion[k__])
                updated_dict[k_] = new_json[k]
    '''

    #loading the trained checkpoint into 
    model.load_state_dict(new_json)
    #model.load_state_dict(updated_dict)
    # to save the checkpoint with corrected keys
    trained_json = model.to_json()
    with open(path_to_ckpt + 'to_deploy_inXyloSim.json','w') as f:
        json.dump(trained_json, f)

    return model , dt


def XyloSim_inference(data: torch.tensor, model, recording = False, output_mode = 'spikes'):
    """
        runs the inference on XyloSim model with given test data
    Args:
        data (torch.tensor): test data batch 
        model: XyloSim model to be tested 

    Returns:
        torch.tensor: prediction of the xylosim model for all test samples
        torch.tensor: output spikes of the xylosim model for all test samples


    """
    preds, all_spks = [], []
    with torch.no_grad():
        for i in range(np.shape(data)[0]):
            model.reset_state()
            input = data[i, :,:].numpy().astype(int)
            spks, state, rec  = model(input.clip(0, 15), record=recording, output_mode=  output_mode)
            pred = int(spks.sum() > 0)
            preds.append(pred)
            all_spks.append(spks)
    return torch.tensor(preds), torch.tensor(all_spks)



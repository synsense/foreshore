import torch
import os
import yaml
import json
import torch
import numpy as np
from rockpool.nn.networks import SynNet
from rockpool.nn.modules import LIFTorch

# sys.path.append("/home/karlaburelo/Repositories/rare-sound-detection/")
# from metrics import * #NOTE: check metrics\
# from training_testing.data_module import RaresoundsDataModule

def get_json_ckpt(state_dict,replace_with_liftorch):
    # removing loss as key
    del state_dict['losses.peak_loss.weight']

    # the dictionary will have the name of the model as key, 
    # if we change form Exodus to LIFTorch, we also need to change the key name
    if replace_with_liftorch:
        new_trained_state_dict = {}
        for k_ in state_dict.keys():
            if 'Exodus' in k_:
                k = k_.replace('Exodus', 'Torch')
            else:
                k = k_    
            new_trained_state_dict[k] = state_dict[k_]
        state_dict = new_trained_state_dict
        
    #making the keys match to the SynNet dict
    new_json = {}
    for k in state_dict.keys():
        new_json[k.split('model.')[1]] =  state_dict[k]
           
    return new_json

def load_ckpt_into_backbone(path_to_ckpt:str,ckpt:str,reset_json:bool=False): 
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

    # gather all the parameters used to generate the model
    init_params = {}
    for key in train_config['model']['backbone']['init_args'].keys():
        init_params[key] = train_config['model']['backbone']['init_args'][key]
    
    # If the model was trained using LIFExodus, we need to change the deployment model to LIFTorch
    replace_with_liftorch = False
    N_mod =  train_config['model']['backbone']['init_args']['neuron_model']
    if 'LIFExodus' in N_mod:
        N_mod =  LIFTorch #neuron_model
        replace_with_liftorch = True
    else:
        #import model 
        N_mod = globals()[N_mod.split('.')[-1]]

    # pass the model to the init parameters
    init_params['neuron_model'] = N_mod
    # read threshold_out from checkpoint and pass to init parameters
    best_th = float(ckpt.split('th=')[-1].split('.ckpt')[0])
    init_params['output'] = 'spikes'
    init_params['threshold_out'] = best_th

    # building model architecture 
    model = SynNet(**init_params)
    # check if json with state dictionary exist and if we want to reset the json dictionary or not
    json_ckpt = path_to_ckpt + 'trained_model_dict.json'
    if os.path.exists(json_ckpt) and reset_json == False:
        model.load(json_ckpt)
    else:
        # loading the trained checkpoint from pytorch-lightning training pipeline
        trained_ckpt = torch.load(path_to_ckpt + ckpt, map_location=torch.device('cpu'))
        trained_state_dict = trained_ckpt['state_dict']
        # getting back the json dictionary
        json_ckpt = get_json_ckpt(state_dict=trained_state_dict,replace_with_liftorch=replace_with_liftorch)
        model.load_state_dict(json_ckpt)
        # save the checkpoint with corrected keys
        trained_json = model.to_json()
        with open(path_to_ckpt + 'trained_model_dict.json','w') as f:
            json.dump(trained_json, f)

    dt = init_params['dt'] 
    return model , dt


def get_trained_model_config(model,thr_out, return_th = False):
    model_graph = model.as_graph()
    spec = x.mapper(model_graph, weight_dtype='float', threshold_dtype='float', dash_dtype='float')
    spec.update(q.channel_quantize(**spec))
    if thr_out is not None:
        # if only one value was given for the threshold out, we use the same for all the neurons
        print(f"Previous threhsold values: {spec['threshold_out']}")
        if (isinstance(thr_out, int)):
            spec['threshold_out'][:] = thr_out
        # if we got a list, we set the individual thresholds accordingly
        elif (isinstance(thr_out, list)):
            if len(thr_out) == len(spec['threshold_out']):
                spec['threshold_out'] = thr_out
            else:
                print("Threhsold out should either be a constant or a list with the lenght of the output neurons")
        print(f"New threshold values: {spec['threshold_out']}")

    xylo_conf , _, _ = config_from_specification(**spec)
    xylo_conf.input_source = samna.xyloAudio3.InputSource.DigitalMicrophone
    if return_th:
        return xylo_conf, spec['threshold_out']
    else:
        return xylo_conf 

def most_active_prediciton(spike_sum_per_neuron, extra_classes = 2):
    num_classes = spike_sum_per_neuron.shape[0]
    new_spike_sum_per_neuron = np.copy(spike_sum_per_neuron)
    # If no neuron spike, predict an extra class that indicates no neuron spike.
    # Here we define it as +1 from the number of classes. For example, if you have classe
    # 0, 1 ,and 2. When no neuron spike, the prediciton will be 3. 
    # On the other extreme case when there are more than one winner neuron, the predict class 
    # will be +2 from the number of classes. In this example the prediciton will be 4
    if np.sum(spike_sum_per_neuron) == 0:
        predicted_label = num_classes
        max_spikes = 0
    else:
        # save the neuron id that spike the most and the number of spikes it emitted
        predicted_label, max_spikes = np.argmax(spike_sum_per_neuron), np.max(spike_sum_per_neuron)
        # set activity of most active neuron to zero so we can register the second most active neuron
        new_spike_sum_per_neuron[predicted_label] = 0
        max_spikes_2nd = np.max(new_spike_sum_per_neuron)
        # if second most active neuron is as active as most active neuron pick n_classes+2
        if max_spikes == max_spikes_2nd:
            predicted_label = num_classes + 1 

    return predicted_label

def confmat_elements(pred, labels, num_classes_metrics):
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

# ------------------------------------------------------------------------ #  
# TODO: This fucntion should only receive the config file and retrieve the
# data parameters from there. At the moment, we are passing the transform parameters because 
# we are having trouble reading those.

def load_data_from_checkpoint(path_to_ckpt:str, partition, batch_size, save_path, transform, direct_cached_data = None): 
    config_path = path_to_ckpt + 'config.yaml'
    with open(config_path, 'r') as f:
        config_path = yaml.safe_load(f)

    # Get data parameters 
    params_dataset = config_path['data']['params_dataset']
    cache_path = config_path['data']['cache_path']

    '''    
    # Get data tranforms
    # this is usually a longer process since we have to retrieve each path and initial 
    # parameters of each transformed used to call the data during training
    used_transform = config_path['data']['transform']
    for transform in used_transform:
        module = transform['class_path']
        name_transform = module.spli('.')[-1]
        module_path = module.split(f".{name_transform}")[0]
        # import the transform
        exec(f"from {module_path} import {name_transform} as {name_transform}")
        # exec(f"{str(name_transform)} = {loaded_module}")

        # This should return the list with transforms
        transform = []
        '''
    

    if partition == 'val':
        batch_size_train = 10000
        batch_size_val = batch_size
        atch_size_test = 10000

    elif partition == 'test':
        batch_size_train = 10000
        batch_size_val = 100
        atch_size_test = batch_size

    if direct_cached_data:
        dl = RaresoundsDataModule(
            batch_size_train = batch_size_train, batch_size_val = batch_size_val, batch_size_test = atch_size_test,
            params_dataset = params_dataset,
            transform=transform,
            cache_path=cache_path, 
            reset_cache=False,
            direct_cached_data = direct_cached_data, 
        )

    else:
        dl = RaresoundsDataModule(
            batch_size_train = batch_size_train, batch_size_val = batch_size_val, batch_size_test = atch_size_test,
            params_dataset = params_dataset,
            transform=transform,
            cache_path=cache_path, 
            reset_cache=False, 
        )

    dl.setup()

    if partition == 'val':
        dataloader = dl.val_dataloader()

    elif partition == 'test':
        dataloader = dl.test_dataloader()

    data_test, label_test = next(iter(dataloader))
    data = {}
    data['data'] =  data_test.squeeze().detach().numpy()
    data['label'] = label_test.squeeze().detach().numpy()

    # np.save(save_name, data)


    save_name = os.path.join(save_path, f"{partition}_input_data.npy") 
    np.save(save_name, data)

    return data

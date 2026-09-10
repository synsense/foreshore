import hashlib
import os

def create_config_str(params_dict, not_cacheing_params,cache_path):
    """
    Creates a config string with the dataset parameters, bypassing those parameters
    specified in not_cacheing_params.
    Creates a text file that includes the dataset parameters inside the folder of each partition.
    This text file should help the user identify differences in different cached folders when 
    running multiple experiments with different dataset parameters.

    Args:
        params_dict (dict): a dictionary with the dataset parameter names and values 
        not_cacheing_params (list): list of keys that shuold be ignore inthe parameters dataset dictionary

    Returns:
        config_str_hash (sr): a hash string formed with the dataset parameters
            
    
    """
    config_str = ""
    for key in params_dict.keys():
        # drop arguments that are not necessary to identify unique configuration
        if key not in not_cacheing_params:
            config_str += key + str(params_dict[key])

    config_str_hash = hashlib.sha1(config_str.encode('utf-8')).hexdigest()

    cache_dir = os.path.join(cache_path, "cache", config_str_hash)
    # Only save a .txt file if the cache folders have been generated
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    # If .txt file with the cacheing info does not exist, create one
    if not os.path.exists(cache_dir + '/cache_info.txt'):
        with open(cache_dir + '/cache_info.txt', 'w') as f:
            for key in params_dict.keys():
                if key not in not_cacheing_params:
                    f.write(key)
                    f.write(':')
                    f.write(str(params_dict[key]))
                    f.write('\n')

    return config_str_hash

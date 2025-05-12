import os
import json
import sys
import os
from pathlib import Path
repo_path = str(Path(__file__).parent.parent)
sys.path.append(str(repo_path))
from utils.audio_test_utils import normalize_audios

class DemoAudios():
    """
    To succesfully run the rare-sound detection demo, the user needs to prepare the audios.
    This class gets the general config file that have the paths to the audios to be tested for the demo.
    This config file is located in the rare-sound detection repository under:
    
    "deployment/config_{id}_{partition}.json"

    The id helps us to identify the data that should be used to test the demo depending on 
    how the data was partitioned. For example, at the moment we are only providing the validation 
    partition. When we trained the model, the data was partition into train, val and test. The id
    points to the audios that indeed fell into the validation partition.
    In general, the id is a way for us to control the data that should be use for the demo.

    The paths in the config file, however, are not complete. The user must specify the path where the 
    dataset has been downloaded.

    - update_audio_paths will correct the audio paths with the local data path of the user

    Another important step for the demo is to modify the volume of the audio files.
    The reason of this modification is to have a more control setting. The model was trained in an 
    ideal scenario of audios, the reality is that when the audios are played, the absolute volume
    from one audio to another can vary. To overcome this issue, we use Sox library to set all the audios
    to the same volume scale.

    - modify_volume will take the original audio, apply the volume change, and save the modified audios

    Note that we can give any volume parameter to this funciton. For the rare-sound detection demo, we 
    are using 0db, which will simply maximize the amplitude of all the audios.

    Finally, once the audios are modified, a new config file, indicating the new paths for the de audios, 
    will be generated. This is the path that should be given to the RareSoundDemo.

    See demo/raresound_demo for more instruction in how to run the demo. 

    """
    def __init__(self, partition, config_id, data_repo_path):
        """Instantiate DemoAudios

        Args:
            partition (str): train, val, or test partition. Currently we are only providing the validation partition
            config_id (str): unique config hash to identify how the partition data was generated
            data_repo_path (str): path where the user has downloaded the data
        """
        self.general_config_path =  os.path.join(repo_path, f"deployment/config_{config_id}_{partition}.json")
        self.data_repo_path = data_repo_path
        self.config_id = config_id
        self.partition = partition

    def update_audio_paths(self):
        """
        This function takes the general config file and updates it with the local data path.
        The user must download the data beforehand.
        """

        new_config_name = os.path.join(repo_path,f"demo_config_{self.config_id}_{self.partition}_updated.json")
        with open(self.general_config_path) as f:
            general_config = json.load(f)

        if os.path.exists(new_config_name) == False:
            self.updated_config = []
            data_path = os.path.join(self.data_repo_path, "data/training/")
            for data in general_config:
                # Update config paths with local data repo path
                new_dict = {}
                updated_path = os.path.join(data_path, data['path'])
                assert os.path.exists(updated_path), "Path does not exist, make sure to provide the path where the audio data is cloned"
                new_dict['path'] = updated_path 
                new_dict['label'] = data['label']
                new_dict['label_idx'] = data['label_idx']
                self.updated_config.append(new_dict)

            with open(new_config_name, "w") as f:
                    json.dump(self.updated_config , f)
        
        return new_config_name 

    def modify_volume(self,volume_parameter=0):
        """
        This function loads the updated config, modify the volume of the original audios, 
        and saves the modified audios inside the data repo folder under 
        "/modified_audios/volume_{volume_parameter}"

        Args:
            volume_parameter (int, optional): int representing a range of normalization factor. 
                                              For more details see normalize_audios funciton Defaults to 0.

        Returns:
            new_config_name (str): config file with the paths to the new modified audios
        """
        modified_audio_config = []
        folders = ["modified_audios",f"volume_{abs(volume_parameter)}"]
        output_path = self.data_repo_path
        for name in folders:
            output_path = os.path.join(output_path, name)
            if not os.path.exists(output_path):
                os.mkdir(output_path)

        new_config_name = os.path.join(output_path,f"demo_config_{self.config_id}_{self.partition}.json")
        if os.path.exists(new_config_name) == False:
            for i, data in enumerate(self.updated_config):
                file_name = data['path'].split('/')[-1].split('.wav')[0]
                audio_path = data['path']
                new_audio_filename = os.path.join(output_path,f"{file_name}_db0=-{abs(volume_parameter)}.wav")
                normalize_audios(audio_path = audio_path,
                                out_path = output_path,
                                norm_param = volume_parameter)()

                new_dict = {}
                new_dict['path'] = new_audio_filename
                new_dict['label'] = data['label']
                new_dict['label_idx'] = data['label_idx']
                modified_audio_config.append(new_dict)

            with open(new_config_name, "w") as f:
                json.dump(modified_audio_config, f)
        
        return new_config_name

if __name__ == '__main__':

    partition = "val"
    config_id = "e629ae9704ff377e96ffa1e86431c56f06297e9d"
    data_repo_path = path_to_local_data_repository #"/opt/hdds/karla6/mivia-audio-events/"
    vol = 0

    demo_audios = DemoAudios(partition=partition, 
                        config_id=config_id, 
                        data_repo_path=data_repo_path)


    # Update the general config with the local data repo path
    _= demo_audios.update_audio_paths()

    # Modify the volume of the audio files to optimize the demo performance
    config_demo_audios = demo_audios.modify_volume(volume_parameter=vol)

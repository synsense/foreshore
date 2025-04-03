import streamlit as st
from PIL import Image
import numpy as np
import os
import json
import samna
from xylosim_utils import load_ckpt_into_backbone
from rockpool.devices.xylo.syns65302 import config_from_specification, mapper
from rockpool.devices.xylo.syns65302.xylo_monitor import XyloMonitor
from rockpool.transform import quantize_methods as q
from xylo_prediction_utils import most_active_prediciton
from xylo_live import get_wave_object

class DemoLive():
    def __init__(self, path_to_ckpt, trained_ckpt, record_power):
        self.path_to_ckpt = path_to_ckpt
        self.trained_ckpt = trained_ckpt
        self.record_power = record_power

    def load_model(self,set_thrs):
        model, self.model_dt = load_ckpt_into_backbone(self.path_to_ckpt, self.trained_ckpt, reset_json=False)

        spec = mapper(model.as_graph(), weight_dtype='float', threshold_dtype='float', dash_dtype='float')
        spec.update(q.channel_quantize(**spec))
        spec['threshold_out'] = set_thrs
        self.xylo_config, _, _ = config_from_specification(**spec)
        self.xylo_config.operation_mode = samna.xyloAudio3.OperationMode.RealTime
    
    def load_audio_files(self, config):
        # Read config with audios for the demo
        with open(config) as f:
            self.audio_demo_data = json.load(f)

    def streamlit(self, duration, board):
        st.title(" Live Rare Sound Detection")
        status_placeholder = st.empty()
        image_placeholder = st.empty()

        # Ensure session state exists
        st.session_state["glass"] = False
        st.session_state["gun"] = False 
        st.session_state["scream"] = False
        st.session_state["background"] = False
        st.session_state["indecise"] = False
        image_placeholder.image(background_img, use_container_width=True) 

        N = int((duration)/self.model_dt)
        self.sim_input_data = np.zeros((N,16))

        for i, data in enumerate(self.audio_demo_data):
            audio_file = data['path']
            if system == "demolap" or system == "mac":
                new_data_path = data['path'].split('/')[-1]
                new_data_path = os.path.join(audio_paths,new_data_path)
                audio_file = new_data_path
            xylo_monitor = XyloMonitor(device=board,config=self.xylo_config, dt=self.model_dt,
                                       dn_active=True,digital_microphone=True, output_mode = 'Spike')
            # passing input shape to the monitor
            duration, wave_obj = get_wave_object(audio_file)
            play_obj = wave_obj.play()    
            output, _, _ = xylo_monitor.evolve(input_data = self.sim_input_data,record_power=self.record_power)
            del xylo_monitor
            spike_sum_per_neuron = np.sum(output, axis=0)
            print(i, spike_sum_per_neuron)
            pred_label = most_active_prediciton(spike_sum_per_neuron, extra_classes = 2)
            if pred_label == 0:
                st.session_state["glass"] = True  # Store state
                status_placeholder.success("glass-break detected!")
                image_placeholder.image(glass_img, use_container_width=True)
            elif pred_label == 1:
                st.session_state["gun"] = True  # Store state
                status_placeholder.success("gun-shot detected!")
                image_placeholder.image(gun_img, use_container_width=True)
            elif pred_label == 2:
                st.session_state["scream"] = True  # Store state
                status_placeholder.success("scream detected!")
                image_placeholder.image(scream_img, use_container_width=True)
            elif pred_label == 3 or pred_label == 4:
                st.session_state["background"] = True  # Store state
                status_placeholder.success("no sound detcted")
                image_placeholder.image(background_img, use_container_width=True)
            elif pred_label == 5:
                st.session_state["indecise"] = True  # Store state
                status_placeholder.success("multiple prediction")
                image_placeholder.image(wrong_pred_img, use_container_width=True)


            st.session_state["glass"] = False
            st.session_state["gun"] = False 
            st.session_state["scream"] = False
            st.session_state["background"] = False
            st.session_state["indecise"] = False
            # image_placeholder.image(background_img, use_container_width=True) 

if __name__ == '__main__':

    # SYSTEM PATHS
    system = "demolap" #ubuntu or mac or demolap
    partition = 'val'
    data_config_id = "e629ae9704ff377e96ffa1e86431c56f06297e9d"

    if system == "mac":
        repo_path = "/Users/karla/Repositories/rare-sound-detection/" 
        # model_path = repo_path + "experiments/trained_checkpoints/ba641d5f5e714a08b4b801d4b1fa919f/"
        # trained_model = f"checkpoints/th=0.70.ckpt"

        # AUDIO PATHS
        audio_paths = os.path.join(repo_path, f"original_wav_files/{data_config_id}/{partition}/")

    elif system == "ubuntu":
        repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"
        # model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/521662576074647399/ba641d5f5e714a08b4b801d4b1fa919f/"
        # trained_model = "checkpoints/epoch=75-acc_macro=1.0000-th=0.70.ckpt"
        
        # AUDIO PATHS
        audio_paths = "/opt/hdds/karla6/mivia-audio-events/"

    elif system == "demolap":
        repo_path = "/home/synsense/git/karlita-experimets/rare-sound-detection/"
        model_path = repo_path + "experiments/trained_checkpoints/ba641d5f5e714a08b4b801d4b1fa919f/"
        trained_model = f"checkpoints/th=0.70.ckpt"

        # AUDIO PATHS
        audio_paths = os.path.join(repo_path, f"original_wav_files/{data_config_id}/{partition}/")


    # RESULTS PATHS
    folder_tag = "dist_15_cm_audiocompu_63_jabra_94"
    save_results_path = os.path.join(repo_path, "experiments/validated_results/xyloHdk")
    unique_exp_name = model_path.split('/')[-2]       
    save_results_path = os.path.join(save_results_path,unique_exp_name)
    results_folder = os.path.join(save_results_path,folder_tag)

    # CLASS IMAGES
    glass_img = Image.open(os.path.join(repo_path, "imgs/glass.jpg"))
    gun_img = Image.open(os.path.join(repo_path, "imgs/gun.jpg"))
    scream_img = Image.open(os.path.join(repo_path, "imgs/scream.jpg"))
    background_img = Image.open(os.path.join(repo_path, "imgs/background.jpg"))
    wrong_pred_img = Image.open(os.path.join(repo_path, "imgs/wrong_pred.jpg"))

    # DEMO AUDIO PATHS
    audio_config_path = os.path.join(results_folder, "audios/")
    audio_config_name = "correct_val_thr_300_150_550_600.json"
    audio_config_path = os.path.join(audio_config_path, audio_config_name)
    
    # Load model
    demo_object = DemoLive(path_to_ckpt = model_path,
                           trained_ckpt = trained_model,
                           record_power=False)
    
    # Give the model the output thresholds 
    set_thrs = [300,150,550,600]
    demo_object.load_model(set_thrs)

    # Load audios
    demo_object.load_audio_files(audio_config_path)

    # Read board
    board = samna.device.open_device("XyloAudio3TestBoard")
    duration = 3

    demo_object.streamlit(duration,board)

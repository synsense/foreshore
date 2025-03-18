import streamlit as st
from PIL import Image
import numpy as np
import os
import samna
from xylosim_utils import load_ckpt_into_backbone
from rockpool.devices.xylo.syns65302 import config_from_specification, mapper
from rockpool.devices.xylo.syns65302.xylo_monitor import XyloMonitor
from rockpool.transform import quantize_methods as q
from xylo_prediction_utils import most_active_prediciton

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

    def streamlit(self, duration, board):
        st.title(" Live Rare Sound Detection")
        status_placeholder = st.empty()
        image_placeholder = st.empty()

        # Ensure session state exists
        st.session_state["glass"] = False
        st.session_state["gun"] = False 
        st.session_state["scream"] = False
        st.session_state["indecise"] = False
        image_placeholder.image(background_img, use_container_width=True) 

        N = int((duration)/self.model_dt)
        self.sim_input_data = np.zeros((N,16))

        while True:
            xylo_monitor = XyloMonitor(device=board,config=self.xylo_config, dt=self.model_dt,
                                       dn_active=True,digital_microphone=True)
            # passing input shape to the monitor
            output, _, rec = xylo_monitor.evolve(input_data = self.sim_input_data,record_power=self.record_power)
            spike_sum_per_neuron = np.sum(output, axis=0)
            pred_label = most_active_prediciton(spike_sum_per_neuron, extra_classes = 2)
            if pred_label == 0:
                if not st.session_state["glass"]:
                    st.session_state["background"] = False
                    st.session_state["glass"] = True  # Store state
                    status_placeholder.success("glass-break detected! 🐾")
                    image_placeholder.image(glass_img, use_container_width=True)
            elif pred_label == 1:
                if not st.session_state["gun"]:
                    st.session_state["background"] = False
                    st.session_state["gun"] = True  # Store state
                    status_placeholder.success("gun-shot detected! 🐾")
                    image_placeholder.image(gun_img, use_container_width=True)
            elif pred_label == 2:
                if not st.session_state["scream"]:
                    st.session_state["background"] = False
                    st.session_state["scream"] = True  # Store state
                    status_placeholder.success("scream detected! 🐾")
                    image_placeholder.image(scream_img, use_container_width=True)
            elif pred_label == 3:
                if not st.session_state["background"]:
                    st.session_state["background"] = True  # Store state
                    status_placeholder.success("no sound detcted")
                    image_placeholder.image(background_img, use_container_width=True)
            elif pred_label == 4:
                if not st.session_state["indecise"]:
                    st.session_state["background"] = False
                    st.session_state["indecise"] = True  # Store state
                    status_placeholder.success("multiple prediction")
                    image_placeholder.image(wrong_pred_img, use_container_width=True)

                
            del xylo_monitor


if __name__ == '__main__':

    # SYSTEM PATHS
    system = "ubuntu" #ubuntu or mac or demolap

    if system == "mac":
        repo_path = "/Users/karla/Repositories/rare-sound-detection/" 
        model_path = repo_path + "experiments/trained_checkpoints/8f654c3751c549fc81d900840ed11829/"
        trained_model = f"{model_path}checkpoints/th=1.00.ckpt"

    elif system == "ubuntu":
        repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"
        model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/8f654c3751c549fc81d900840ed11829/"
        trained_model = "checkpoints/epoch=468-acc_macro=0.9656-th=1.00.ckpt"

    elif system == "demolap":
        repo_path = "/home/synsense/git/karlita-experimets/rare-sound-detection/"
        model_path = repo_path + "experiments/trained_checkpoints/8f654c3751c549fc81d900840ed11829/"
        trained_model = f"{model_path}checkpoints/th=1.00.ckpt"

    # CLASS IMAGES
    glass_img = Image.open(os.path.join(repo_path, "imgs/glass.jpg"))
    gun_img = Image.open(os.path.join(repo_path, "imgs/gun.jpg"))
    scream_img = Image.open(os.path.join(repo_path, "imgs/scream.jpg"))
    background_img = Image.open(os.path.join(repo_path, "imgs/background.jpg"))
    wrong_pred_img = Image.open(os.path.join(repo_path, "imgs/wrong_pred.jpg"))
    
    # Load model
    demo_object = DemoLive(path_to_ckpt = model_path,
                           trained_ckpt = trained_model,
                           record_power=False)
    
    # Give the model the output thresholds 
    set_thrs = [320,165,175]
    demo_object.load_model(set_thrs)

    # Read board
    board = samna.device.open_device("XyloAudio3TestBoard")
    duration = 3

    demo_object.streamlit(duration,board)

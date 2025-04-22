import streamlit as st
from PIL import Image
import numpy as np
import os
import json
import samna
import time
import threading
import queue
from utils.model_validation_utils import load_ckpt_into_backbone
from rockpool.devices.xylo.syns65302 import config_from_specification, mapper
from rockpool.devices.xylo.syns65302.xylo_monitor import XyloMonitor
from rockpool.transform import quantize_methods as q
from utils.model_validation_utils import most_active_prediciton
from utils.audio_test_utils import get_wave_object

class DemoLive():
    def __init__(self, path_to_ckpt, trained_ckpt, record_power):
        self.path_to_ckpt = path_to_ckpt
        self.trained_ckpt = trained_ckpt
        self.record_power = record_power
        self.prediction_queue = queue.Queue()
        self.running = False
        self.xylo_monitor = None
        
    def load_model(self, set_thrs):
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
    
    def initialize_xylo_monitor(self, board):
        """Initialize the Xylo monitor once and reuse it"""
        if self.xylo_monitor is None:
            self.xylo_monitor = XyloMonitor(
                device=board,
                config=self.xylo_config,
                dt=self.model_dt,
                dn_active=True,
                digital_microphone=True,
                output_mode='Spike'
            )
        return self.xylo_monitor
    
    def process_audio_thread(self, board, duration):
        """Process audio files in a separate thread, keeping the full 3-second window"""
        self.running = True
        
        # Initialize monitor once
        xylo_monitor = self.initialize_xylo_monitor(board)
        
        for i, data in enumerate(self.audio_demo_data):
            if not self.running:
                break
                
            audio_file = data['path']
            if system == "demolap" or system == "mac":
                new_data_path = data['path'].split('/')[-1]
                new_data_path = os.path.join(audio_paths, new_data_path)
                audio_file = new_data_path
            
            # Start playing audio and process simultaneously
            file_duration, wave_obj = get_wave_object(audio_file)
            
            # Create a status object to update UI with "processing" while keeping the 3-second window
            self.prediction_queue.put({"status": "processing", "file": os.path.basename(audio_file)})
            
            # Start playing audio (non-blocking)
            play_obj = wave_obj.play()
            
            # Process the full 3-second window (preserving NN requirements)
            N = int((duration)/self.model_dt)
            sim_input_data = np.zeros((N, 16))
            
            # Process with full window
            output, _, _ = xylo_monitor.evolve(
                input_data=sim_input_data,
                record_power=self.record_power
            )
            
            # Calculate prediction
            spike_sum_per_neuron = np.sum(output, axis=0)
            pred_label = most_active_prediciton(spike_sum_per_neuron, extra_classes=2)
            
            # Send detailed prediction to UI thread
            self.prediction_queue.put({
                "status": "complete",
                "prediction": pred_label,
                "file": os.path.basename(audio_file),
                "spikes": spike_sum_per_neuron.tolist()  # For debugging
            })
            
            # Wait for audio to finish playing before processing next file
            while play_obj.is_playing():
                time.sleep(0.1)
                if not self.running:
                    break
            
            # Small gap between audio files
            time.sleep(0.5)
    
    def streamlit(self, duration, board):
        st.title("Live Rare Sound Detection")
        
        # Create columns for better layout
        col1, col2 = st.columns([3, 1])
        
        with col1:
            status_placeholder = st.empty()
            image_placeholder = st.empty()
        
        with col2:
            st.write("Current file:")
            file_placeholder = st.empty()
            st.write("Processing status:")
            progress_placeholder = st.empty()
            
            # Optional: Debug information
            with st.expander("Debug Info", expanded=False):
                debug_placeholder = st.empty()
        
        # Ensure session state exists
        if "initialized" not in st.session_state:
            st.session_state["initialized"] = True
            st.session_state["current_file"] = ""
            st.session_state["last_update"] = time.time()
        
        # Set initial image
        image_placeholder.image(background_img, use_container_width=True)
        progress_placeholder.info("Ready to start")
        
        # Start the processing thread
        processing_thread = threading.Thread(
            target=self.process_audio_thread,
            args=(board, duration)
        )
        processing_thread.daemon = True
        processing_thread.start()
        
        try:
            # Main UI update loop
            while processing_thread.is_alive():
                # Check for new predictions
                try:
                    # Non-blocking queue check with timeout
                    prediction_data = self.prediction_queue.get(timeout=0.1)
                    
                    if prediction_data["status"] == "processing":
                        # Update UI to show processing status
                        progress_placeholder.info("Processing...")
                        file_placeholder.write(prediction_data["file"])
                        st.session_state["current_file"] = prediction_data["file"]
                    
                    elif prediction_data["status"] == "complete":
                        # Update progress indicator
                        progress_placeholder.success("Analysis complete")
                        
                        # Get prediction
                        pred_label = prediction_data["prediction"]
                        
                        # Optional: Show debug info
                        debug_placeholder.code(f"Prediction: {pred_label}\nSpikes: {prediction_data['spikes']}")
                        
                        # Update UI based on prediction
                        if pred_label == 0:
                            status_placeholder.success("glass-break detected!")
                            image_placeholder.image(glass_img, use_container_width=True)
                        elif pred_label == 1:
                            status_placeholder.success("gun-shot detected!")
                            image_placeholder.image(gun_img, use_container_width=True)
                        elif pred_label == 2:
                            status_placeholder.success("scream detected!")
                            image_placeholder.image(scream_img, use_container_width=True)
                        elif pred_label == 3 or pred_label == 4:
                            status_placeholder.success("no sound detected")
                            image_placeholder.image(background_img, use_container_width=True)
                        elif pred_label == 5:
                            status_placeholder.success("multiple prediction")
                            image_placeholder.image(wrong_pred_img, use_container_width=True)
                
                except queue.Empty:
                    # No new prediction, continue
                    pass
                
                # Small delay to prevent CPU hogging
                time.sleep(0.05)
                
        except (KeyboardInterrupt, st.script_runner.StopException):
            # Handle clean shutdown
            pass
        finally:
            # Cleanup
            self.running = False
            if processing_thread.is_alive():
                processing_thread.join(timeout=1.0)
            
            if self.xylo_monitor is not None:
                del self.xylo_monitor
                self.xylo_monitor = None


if __name__ == '__main__':

    # SYSTEM PATHS
    system = "demolap"  #ubuntu or mac or demolap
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
        model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/521662576074647399/ba641d5f5e714a08b4b801d4b1fa919f/"
        trained_model = "checkpoints/epoch=75-acc_macro=1.0000-th=0.70.ckpt"
        
        # AUDIO PATHS
        audio_paths = "/opt/hdds/karla6/mivia-audio-events/"

    elif system == "demolap":
        repo_path = "/home/synsense/git/karlita-experimets/rare-sound-detection/"
        model_path = repo_path + "experiments/trained_checkpoints/ba641d5f5e714a08b4b801d4b1fa919f/"
        trained_model = f"checkpoints/th=0.70.ckpt"

        # AUDIO PATHS
        audio_paths = os.path.join(repo_path, f"original_wav_files/{data_config_id}/{partition}/")

    # RESULTS PATHS
    folder_tag = "dist_15_cm_audiocompu_100_vol_8"
    save_results_path = os.path.join(repo_path, "experiments/validated_results/xyloHdk")
    unique_exp_name = model_path.split('/')[-2]       
    save_results_path = os.path.join(save_results_path, unique_exp_name)
    results_folder = os.path.join(save_results_path, folder_tag)

    # CLASS IMAGES
    glass_img = Image.open(os.path.join(repo_path, "imgs/glass_break_demo.jpeg"))
    gun_img = Image.open(os.path.join(repo_path, "imgs/gun_demo.png"))
    scream_img = Image.open(os.path.join(repo_path, "imgs/scream_demo.jpeg"))
    background_img = Image.open(os.path.join(repo_path, "imgs/background_demo.jpeg"))
    wrong_pred_img = Image.open(os.path.join(repo_path, "imgs/wrong_pred.jpg"))

    # DEMO AUDIO PATHS
    audio_config_path = os.path.join(results_folder, "audios/")
    audio_config_name = "correct_val_dist_15_cm_audiocompu_100_vol_8_thr_359_180_413_600_volume_0_spikes.json"
    audio_config_path = os.path.join(audio_config_path, audio_config_name)
    
    # Load model
    demo_object = DemoLive(path_to_ckpt=model_path,
                           trained_ckpt=trained_model,
                           record_power=False)
    
    # Give the model the output thresholds 
    set_thrs = [359, 180, 413, 600]
    demo_object.load_model(set_thrs)
    
    # Load audios
    demo_object.load_audio_files(audio_config_path)

    # Read board
    board = samna.device.open_device("XyloAudio3TestBoard")
    duration = 3

    demo_object.streamlit(duration, board)

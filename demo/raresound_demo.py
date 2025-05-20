import streamlit as st
from PIL import Image
import numpy as np
import os
import sys
import time
import threading
import queue
from pathlib import Path
repo_path = str(Path(__file__).parent.parent)
sys.path.append(repo_path)
from deployment.xylo_deployment import XyloExperimentXyloMonitor
from utils.audio_test_utils import get_wave_object
from data_preparation.prepare_demo_audios import DemoAudios

# Paths to the images used in the demo
glass_img = Image.open(os.path.join(repo_path, "demo/imgs/glass_break_demo.jpeg"))
gun_img = Image.open(os.path.join(repo_path, "demo/imgs/gun_demo.png"))
scream_img = Image.open(os.path.join(repo_path, "demo/imgs/scream_demo.jpeg"))
background_img = Image.open(os.path.join(repo_path, "demo/imgs/background_demo.jpeg"))

class RareSoundDemo(XyloExperimentXyloMonitor):
    """
    RareSoundDemo uses streamlit to show a live-output from XyloAudio3 chip when playing audios
    from the MIVIA audio events dataset (See https://mivia.unisa.it/datasets/audio-analysis/mivia-audio-events/
    for more details about the dataset) 

    Args:
        XyloExperimentXyloMonitor (_type_): _description_


    In addition to XyloExperimentXyloMonitor functionalities, RareSoundDemo loads the configuration
    that contains the audio paths, plays the demo audios, and predicts an output (run). Using multithreading,
    it simultaneously opens a browser to show an image of the predicted output using the streamlit library.

    """
    def __init__(self,test_type, model_path, checkpoint_name, output_mode, thrs):
        """
        Instantiates RareSoundDemo by initializing the parameters for the multithreading
        and reads the XyloAudio3 board

        Args:
            test_type (str): Xylo object from Rockpool that will be used by XyloExperiments ("xyloSim, xyloSamna, or xyloMonitor)
            model_path (str): path to the trained model specifications and checkpoints
            checkpoint_name (str): name of the checkpoints file 
            output_mode (str): mode in which the Xylo object will be set to ("Spike" or "Vmem")
            thrs (list, optional): List of thresholds to set for each of the output neurons in the model. Default None.
        """
        super().__init__(test_type, model_path, checkpoint_name,output_mode,thrs)
        self.prediction_queue = queue.Queue()
        self.running = False
        self.xylo_monitor = None
        self.read_board()
    
    def run(self,divisive_norm,record_power, verbose):
        """
        Reads the cofig with the demo audio paths, plays each audio, 
        records with xyloMonitor, and gets an output prediction

        Args:
            divisive_norm (bool): If True, divisive normalization will be active in xyloMonitor (See XyloMonitor from Rockpool for more info)
            record_power (bool): If True, a dictionary of power measurements will be available after each run
            verbose (bool): If True, the true label of the played audio and output prediction of the model will be displayed
        """
        #Process audio files in a separate thread, keeping the full 3-second window
        self.running = True

        # Instantiate power placeholder
        self.current_power = " "

        # Initialize monitor once
        self.set_up(divisive_norm)

        # Initialize object to register results
        self.results = {}
        self.recording_info = {}
        self.predictions, self.spike_activity, self.latencies = [],[],[]

        # While we can run XyloMonitor in "Vmem" mode, for the demo the model makes a 
        # prediciton based on the number of output spikes.
        if self.output_mode == "Vmem":
            print("Demo is intended to run in 'Spike' mode \n"+\
                  "Changing output mode to Spike...")
            self.output_mode = "Spike"
        
        # Loop over each audio in the configuration file 
        test_samples = [0,3,18,7,30,24,16]
        # for i, data in enumerate(self.input_data):
        for i in test_samples:
            data = self.input_data[i]
            if not self.running:
                break
                
            test_file = data['path']
            sound_label = data['label']
            num_label = data['label_idx']
            
            # Start playing audio and process simultaneously
            duration, wave_obj = get_wave_object(test_file)
            
            # Create a status object to update UI with "processing" while keeping the 3-second window
            self.prediction_queue.put({"status": "processing", "file": " "})
            
            # Process the full 3-second window (preserving NN requirements)
            N = int((duration)/self.model_dt)
            sim_input_data = np.zeros((N, 16))

            # Start playing audio (non-blocking)
            play_obj = wave_obj.play()
                        
            # Process with full window
            out, _, rec = self.Xmod.evolve(input_data = sim_input_data,record=False,record_power=record_power)
            
            # Calculate the prediction
            spike_sum_per_neuron = np.sum(out, axis=0)
            prediction = self.predict(out=out,output_mode=self.output_mode,record_power=record_power,rec=rec)
            power_calculation = np.around(np.mean(rec['digital_power'])*1e6)
            self.current_power = r"$\textsf{ \large %d} \mu W $ " % (power_calculation)

            # Send detailed prediction to UI thread
            self.prediction_queue.put({
                "status": "complete",
                "prediction": prediction,
                "file": self.current_power,
                "spikes": spike_sum_per_neuron.tolist()  # For debugging
            })
            
            # Wait for audio to finish playing before processing next file
            while play_obj.is_playing():
                time.sleep(0.1)
                if not self.running:
                    break
                    
            # Display the true label of the audio and the predicted class 
            if verbose:
                print(f"Sample:{i}, label {num_label}:{sound_label}, output:{prediction}")

            # Small gap between audio files
            time.sleep(0.5)
    
    def streamlit(self, divisive_norm,record_power, verbose=False):
        """
        Sets the UI to display an image correspoding to the predicted output of the model

        Args:
            divisive_norm (bool): If True, divisive normalization will be active in xyloMonitor (See XyloMonitor from Rockpool for more info)
            record_power (bool): If True, a dictionary of power measurements will be available after each run
            verbose (bool): If True, the true label of the played audio and output prediction of the model will be displayed
        """
        st.set_page_config(
            page_title="Rare Sound Detection",
            layout="wide"
)
        st.title("Rare Sound Detection")
        
        # Create columns for better layout
        col1, col2 = st.columns([2, 1])
        
        with col1:
            status_placeholder = st.empty()
            image_placeholder = st.empty()
        
        with col2:
            # st.write("Power consumption:")
            st.write(r"$\textsf{ \Large Power consumption:}$")
            file_placeholder = st.empty()
            # st.write("Processing status:")
            st.write(r"$\textsf{ \Large Processing status:}$")
            progress_placeholder = st.empty()
            
            # Optional: Debug information
            # with st.expander("Debug Info", expanded=False):
            #     debug_placeholder = st.empty()
        
        # Ensure session state exists
        if "initialized" not in st.session_state:
            st.session_state["initialized"] = True
            st.session_state["current_file"] = ""
            st.session_state["last_update"] = time.time()
        
        # Set initial image
        image_placeholder.image(background_img, use_container_width=True)
        # progress_placeholder.info("Ready to start")
        progress_placeholder.info(r"$\textsf{ \large Ready to start}$")
        
        # Start the processing thread
        processing_thread = threading.Thread(
            target=self.run,
            args=(divisive_norm,record_power,verbose)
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

                    st.session_state["current_file"] = prediction_data["file"]
                    file_placeholder.info(self.current_power)

                    if prediction_data["status"] == "processing":
                        # Update UI to show processing status
                        progress_placeholder.info(r"$\textsf{ \large Processing...}$")
                    
                    elif prediction_data["status"] == "complete":
                        # Update progress indicator
                        progress_placeholder.info(r"$\textsf{ \large Analysis complete}$")
                        
                        # Get prediction
                        pred_label = prediction_data["prediction"]
                        
                        # Optional: Show debug info
                        # debug_placeholder.code(f"Prediction: {pred_label}\nSpikes: {prediction_data['spikes']}")
                        
                        # Update UI based on prediction
                        if pred_label == 0:
                            status_placeholder.success(r"$\textsf{ \LARGE glass-break detected!}$")
                            image_placeholder.image(glass_img, use_container_width=True)
                        elif pred_label == 1:
                            status_placeholder.success(r"$\textsf{ \LARGE gun-shot detected!}$")
                            image_placeholder.image(gun_img, use_container_width=True)
                        elif pred_label == 2:
                            status_placeholder.success(r"$\textsf{ \LARGE scream detected!}$")
                            image_placeholder.image(scream_img, use_container_width=True)
                        elif pred_label == 3 or pred_label == 4:
                            status_placeholder.success(r"$\textsf{ \LARGE no sound detected}$")
                            image_placeholder.image(background_img, use_container_width=True)
                        elif pred_label == 5:
                            status_placeholder.success(" ")
                
                except queue.Empty:
                    # No new prediction, continue
                    pass
                
                # Small delay to prevent CPU hogging
                time.sleep(0.05)
                
        except: #(KeyboardInterrupt, st.script_runner.StopException):
            # Handle clean shutdown
            pass
        finally:
            # Cleanup
            self.running = False
            if processing_thread.is_alive():
                processing_thread.join(timeout=1.0)
            
            # Since XyloMonitor has not a reset function, we delete it and generate it again
            # for each audio 
            if self.Xmod is not None:
                del self.Xmod
                self.Xmod = None


if __name__ == '__main__':
    # data_repo_path = sys.argv[1] #"/opt/hdds/karla6/mivia-audio-events/"
    # ------------------------------------------- TEST PARAMS ------------------------------------------- #
    test_type = 'xyloHdk'
    record_power = True
    divisive_norm = True
    output_mode = "Spike"
    new_thrs = [359,180,413,600]

    # ------------------------------------------- AUDIO PATHS ------------------------------------------- #
    partition = "val"
    config_id = "e629ae9704ff377e96ffa1e86431c56f06297e9d"
    vol = 0

    config_demo_audios = "/home/karlaburelo/Repositories/rare-sound-detection/my_scripts/experiments/validated_results/xyloHdk/ba641d5f5e714a08b4b801d4b1fa919f/dist_15_cm_audiocompu_100_vol_8/audios/correct_val_dist_15_cm_audiocompu_100_vol_8_thr_359_180_413_600_volume_0_spikes.json"

    # demo_audios = DemoAudios(partition=partition, 
    #                          config_id=config_id, 
    #                          data_repo_path=data_repo_path)


    # # Update the general config with the local data repo path
    # _ = demo_audios.update_audio_paths()

    # # Modify the volume of the audio files to optimize the demo performance
    # config_demo_audios = demo_audios.modify_volume(volume_parameter=vol)

    # ------------------------------------------- MODEL PATHS ------------------------------------------- #
    # Model train with backgorund and only high SNR samples
    model_path = os.path.join(repo_path,"experiments/trained_checkpoints/ba641d5f5e714a08b4b801d4b1fa919f/")
    trained_model = "checkpoints/th=0.70.ckpt"

    # -------------------------------------------- RUN DEMO --------------------------------------------- #
    demo = RareSoundDemo(test_type=test_type, 
                         model_path=model_path,
                         checkpoint_name=trained_model,
                         output_mode=output_mode,
                         thrs = new_thrs)
    

    demo.load_input_data(input_path=config_demo_audios)
    demo.streamlit(divisive_norm=divisive_norm,
                   record_power=record_power, 
                   verbose=True)
    

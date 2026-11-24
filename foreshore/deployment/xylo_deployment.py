import os
import time
import samna
import numpy as np
import pytorch_lightning as pl
from foreshore.utils.xylohdk_utils import find_xylo
from foreshore.deployment.xylo_experiment import XyloExperiment
from foreshore.utils.audio_test_utils import get_wave_object
from foreshore.data_preparation.prepare_evaluation_data import (
    prepare_evaluation_data,
    prepare_audio_paths,
)


class XyloSimExperiment(XyloExperiment):
    """
    XyloSimExperiment sets and runs a XyloExperiment using XyloSim from rockpool/devices/xylo.syns65302

    """

    def __init__(
        self,
        device_type,
        model_path,
        checkpoint_name,
        partition="val",
        output_mode="Spike",
        thrs=None,
    ):
        """
        Instantiates XyloSimExperiment and the parent class

        Args:
            test_type (str): indicates which object from Xylo will be used for the experiemnt (xyloSim, xyloSamna, or xyloMonitor)
            device_type (str): indicates which device the user wants to use for deployment (XyloA2 or XyloA3)
            model_path (str): path to the trained model specifications and checkpoints
            checkpoint_name (str): name of the checkpoints file
            output_mode (str, optional): mode in which the Xylo object will be set to ("Spike" or "Vmem"). Default "Spike".
            thrs (list, optional): List of thresholds to set for each of the output neurons in the model. Default None.
        """
        test_type = "xyloSim"
        super().__init__(
            test_type,
            device_type,
            model_path,
            checkpoint_name,
            partition,
            output_mode,
            thrs,
        )
        # Set operation mode to Accelerated time for XyloA3
        self.set_operation_mode()
        self.set_up()

    def set_operation_mode(self):
        """
        Sets operation mode of the xylo configuration to Accelerated Time only for XyloA3
        """
        if self.device_type == "XyloA2":
            pass
        elif self.device_type == "XyloA3":
            self.xylo_conf.operation_mode = (
                samna.xyloAudio3.OperationMode.AcceleratedTime
            )

    def generate_save_name(self, experiment_tag=None):
        """
        Generates the save filename for the results.

        Args:
            experiment_tag (str, optional): Additional tag to add to the results filename. Defaults to None.
        """

        self.results_name_file = f"xylosim_{self.device_type}_{self.output_mode}_{self.partition}_chquantize_th_out"
        # Add the thresholds used in the experiment to the name
        for th in self.thr_out:
            self.results_name_file += f"_{th}"
        # Add the tag of the experiment if experiment_tag is not None
        if experiment_tag:
            self.results_name_file += f"_{experiment_tag}"

    def set_up(self):
        """
        Sets XyloSim from configuration.
        """
        # Import the XyloSim that corresponds to the device type
        if self.device_type == "XyloA2":
            from rockpool.devices.xylo.syns61201 import XyloSim
        elif self.device_type == "XyloA3":
            from rockpool.devices.xylo.syns65302 import XyloSim
        # Pass xyloconfig to samna object
        self.Xmod = XyloSim.from_config(
            config=self.xylo_conf, dt=self.model_dt, output_mode=self.output_mode
        )
        self.generate_save_name()

    def load_input_data(self, data_module_cls=None, input_path=None):
        """
        Loads the data from the default input path.
        By default, we provide the trained model together with the input data for XyloSim.
        However, if the user wishes to use another input data, they can provide the input_path.
        (See data_preparation/save_AFEsim_data.py for more information in how to generate
        the input data based on training parameters.

        Args:
            input_path (str, optional): specific path for the input data created by the user. Defaults to None.
        """
        if input_path is None:
            # Find data.txt file
            data_txt_file = os.path.join(self.model_path, "data.txt")
            # Find or create data path
            input_data_folder = os.path.join(self.model_path, f"data/")
            if not os.path.exists(input_data_folder):
                os.mkdir(input_data_folder)
            # Find or create input data
            input_filename = os.path.join(
                input_data_folder, f"{self.partition}_input_data.npy"
            )

            if os.path.exists(input_filename):
                data = np.load(input_filename, allow_pickle=True).item()
            elif os.path.exists(data_txt_file):
                (
                    f"The input data for {self.partition} has not been generated\n"
                    + f"Generating {self.partition} data from data.txt..."
                )
                if data_module_cls is None:
                    raise ValueError(
                        "`data_module_cls` is required when evaluation input data must be generated."
                    )
                if not isinstance(data_module_cls, type) or not issubclass(
                    data_module_cls, pl.LightningDataModule
                ):
                    raise TypeError(
                        "`data_module_cls` must be a `pytorch_lightning.LightningDataModule` subclass."
                    )
                prepare_evaluation_data(
                    txt_file=data_txt_file,
                    partition=self.partition,
                    model_path=self.model_path,
                    data_module_cls=data_module_cls,
                )

                data = np.load(input_filename, allow_pickle=True).item()
            else:
                (
                    "Input data path not found, please provide an input_path as input \n"
                    + "or make sure your data is located under model_path/val_data/val_input_AFESim_data.npy"
                )
        else:
            data = np.load(input_path, allow_pickle=True).item()

        self.input_data = data["data"]
        self.labels = data["label"]

    def run(self, record_states=False, record_power=False):
        """
        Runs XyloSim with each of the samples in the input data

        Args:
            record_states (bool, optional): If True, a dictionary with internal states
                                            will be available after each run. Defaults to False.
            record_power (bool): If True, it would be override to False since XyloSim does not support power measurements. Defaults to False.
        """
        # Override record power since power measurements are not available for XyloSim
        if record_power:
            record_power = False
            print("Record power is not supported for xyloSim")
        self.results = {}
        self.recording_info = {}
        self.predictions, self.spike_activity, self.latencies = [], [], []
        if self.output_mode == "Vmem":
            self.results["vmem_activity"] = []

        # Run AFEsim samples
        N_samples = np.shape(self.input_data)[0]
        for i in range(N_samples):
            sample = self.input_data[i, :, :]
            self.Xmod.reset_state()
            out, _, rec = self.Xmod(sample.astype(int), record=record_states)

            _ = self.predict(
                out=out,
                output_mode=self.output_mode,
                record_power=record_power,
                rec=rec,
            )
            self.save_results(i_sample=i, record_dict=record_states, rec=rec)


class XyloSamnaExperiment(XyloExperiment):
    """
    XyloSamnaExperiment sets and runs a XyloExperiment using XyloSamna from rockpool/devices/xylo.syns65302
    Note: This experiment requires a XyloAudio3 connected to your machine.
    """

    def __init__(
        self,
        device_type,
        model_path,
        checkpoint_name,
        partition="val",
        output_mode="Spike",
        thrs=None,
    ):
        """
        Instantiates XyloSamnaExperiment and the parent class

        Args:
            test_type (str): indicates which object from Xylo will be used for the experiemnt (xyloSim, xyloSamna, or xyloMonitor)
            device_type (str): indicates which device the user wants to use for deployment (XyloA2 or XyloA3)
            model_path (str): path to the trained model specifications and checkpoints
            checkpoint_name (str): name of the checkpoints file
            output_mode (str, optional): mode in which the Xylo object will be set to ("Spike" or "Vmem"). Default "Spike".
            thrs (list, optional): List of thresholds to set for each of the output neurons in the model. Default None.

        """
        test_type = "xyloSamna"
        super().__init__(
            test_type,
            device_type,
            model_path,
            checkpoint_name,
            partition,
            output_mode,
            thrs,
        )
        # Set operation mode to Accelerated time
        self.set_operation_mode()
        self.set_up()

    def set_operation_mode(self):
        """
        Sets operation mode of the xylo configuration to Accelerated Time
        """
        if self.device_type == "XyloA2":
            self.xylo_conf.operation_mode = (
                samna.xyloCore2.OperationMode.AcceleratedTime
            )
        elif self.device_type == "XyloA3":
            self.xylo_conf.operation_mode = (
                samna.xyloAudio3.OperationMode.AcceleratedTime
            )

    def generate_save_name(self, experiment_tag=None):
        """
        Generates the save filename for the results.

        Args:
            experiment_tag (str, optional): Additional tag to add to the results filename. Defaults to None.
        """
        # Set results name to xylosamna
        self.results_name_file = f"xylosamna_{self.device_type}_{self.output_mode}_{self.partition}_chquantize_th_out"
        for th in self.thr_out:
            self.results_name_file += f"_{th}"
        if experiment_tag:
            self.results_name_file += f"_{experiment_tag}"

    def set_up(self):
        """
        Sets XyloSamna. Note that in order to run XyloSamna, a Xylo board must be connected.
        """
        # Import the XyloSamna that corresponds to the device type
        if self.device_type == "XyloA2":
            from rockpool.devices.xylo.syns61201 import XyloSamna
        elif self.device_type == "XyloA3":
            from rockpool.devices.xylo.syns65302 import XyloSamna
        # Connect to xylohdk
        xylo_board = find_xylo(self.device_type)
        # Pass xyloconfig to samna object
        self.Xmod = XyloSamna(
            device=xylo_board, config=self.xylo_conf, output_mode=self.output_mode
        )
        self.generate_save_name()

    def load_input_data(self, input_path=None):
        """
        Loads the data from the default input path.
        By default, we provide the trained model together with the input data for XyloSamna.
        However, if the user wishes to use another input data, they can provide the input_path.
        (See data_preparation/save_AFEsim_data.py for more information in how to generate
        the input data based on training parameters.

        Args:
            input_path (str, optional): specific path for the input data created by the user. Defaults to None.
        """
        if input_path is None:
            # Find data.txt file
            data_txt_file = os.path.join(self.model_path, "data.txt")
            # Find or create data path
            input_data_folder = os.path.join(self.model_path, f"data/")
            if not os.path.exists(input_data_folder):
                os.mkdir(input_data_folder)
            # Find or create input data
            input_filename = os.path.join(
                input_data_folder, f"{self.partition}_input_data.npy"
            )

            if os.path.exists(input_filename):
                data = np.load(input_filename, allow_pickle=True).item()
            elif os.path.exists(data_txt_file):
                (
                    f"The input data for {self.partition} has not been generated\n"
                    + f"Generating {self.partition} data from data.txt..."
                )
                prepare_evaluation_data(
                    txt_file=data_txt_file,
                    partition=self.partition,
                    model_path=self.model_path,
                )

                data = np.load(input_filename, allow_pickle=True).item()
            else:
                (
                    "Input data path not found, please provide an input_path as input \n"
                    + "or make sure your data is located under model_path/val_data/val_input_AFESim_data.npy"
                )
        else:
            data = np.load(input_path, allow_pickle=True).item()

        self.input_data = data["data"]
        self.labels = data["label"]

    def run(self, record_states=False, record_power=False):
        """
        Runs XyloSamna with each of the samples in the input data

        Args:
            record_states (bool, optional): If True, a dictionary with internal states
                                            will be available after each run. Defaults to False.
            record_power (bool): If True, a dictionary of power measurements will be available
                                 after each run. Defaults to False.
        """
        self.results = {}
        self.recording_info = {}
        self.predictions, self.spike_activity, self.latencies = [], [], []
        if self.output_mode == "Vmem":
            self.results["vmem_activity"] = []

        # Run AFEsim samples
        N_samples = np.shape(self.input_data)[0]
        for i in range(N_samples):
            sample = self.input_data[i, :, :]
            self.Xmod = self.Xmod.reset_state()
            out, _, rec = self.Xmod.evolve(
                sample.astype(int), record=record_states, record_power=record_power
            )

            _ = self.predict(
                out=out,
                output_mode=self.output_mode,
                record_power=record_power,
                rec=rec,
            )

            if len(rec) != 0:
                record_dict = True
            else:
                record_dict = False

            self.save_results(i_sample=i, record_dict=record_dict, rec=rec)


class XyloMonitorExperiment(XyloExperiment):
    """
    XyloMonitorExperiment sets and runs a XyloExperiment using XyloMonitor from rockpool
    Note: This experiment requires a XyloA2 or XyloA3 connected to your machine. Additionally, to properly run the test,
    the user should place a good-quality-audio speaker next to the Xylo board with a distance of 15-30cm.
    """

    def __init__(
        self,
        device_type,
        model_path,
        checkpoint_name,
        partition="val",
        output_mode="Spike",
        thrs=None,
        main_clk_rate=50.0,
    ):
        """
        Instantiates XyloMonitorExperiment and the parent class

        Args:
            test_type (str): indicates which object from Xylo will be used for the experiemnt (xyloSim, xyloSamna, or xyloMonitor)
            device_type (str): indicates which device the user wants to use for deployment (XyloA2 or XyloA3)
            model_path (str): path to the trained model specifications and checkpoints
            checkpoint_name (str): name of the checkpoints file
            output_mode (str, optional): mode in which the Xylo object will be set to ("Spike" or "Vmem"). Default "Spike".
            thrs (list, optional): List of thresholds to set for each of the output neurons in the model. Default None.
            main_clk_rate (float): clock rate to run xylo board. Deafault 50.0 MHz

        """
        test_type = "xyloHdk"
        super().__init__(
            test_type,
            device_type,
            model_path,
            checkpoint_name,
            partition,
            output_mode,
            thrs,
        )
        self.main_clk_rate = main_clk_rate
        # Set operation mode to Real time
        self.set_operation_mode()
        self.generate_save_name()

    def read_board(self):
        """
        Reads the xylo board
        """
        self.xylo_board = find_xylo(self.device_type)

    def set_operation_mode(self):
        """
        Sets operation mode of the xylo configuration to Real Time
        """
        if self.device_type == "XyloA2":
            self.xylo_conf.operation_mode = samna.xyloCore2.OperationMode.RealTime
        elif self.device_type == "XyloA3":
            self.xylo_conf.operation_mode = samna.xyloAudio3.OperationMode.RealTime

    def generate_save_name(self, experiment_tag=None):
        """
        Generates the save filename for the results.

        Args:
            experiment_tag (str, optional): Additional tag to add to the results filename. Defaults to None.
        """

        # Set results name to xylosim
        self.results_name_file = f"xyloMonitor_{self.device_type}_{self.output_mode}_{self.partition}_chquantize_th_out"
        for th in self.thr_out:
            self.results_name_file += f"_{th}"
        if experiment_tag:
            self.results_name_file += f"_{experiment_tag}"

    def set_up(self, divisive_norm):
        """
        Sets XyloMonitor.

        Args:
            divisive_norm (bool): If True, divisive normalization will be active in xyloMonitor (See XyloMonitor from Rockpool for more info)
        """
        self.read_board()
        # Configure XyloMonitor board
        print(
            "Configuring XyloMonitor, please do not disturb the board and avoid making noise"
        )
        # Import the XyloMonitor that corresponds to the device type
        if self.device_type == "XyloA2":
            from rockpool.devices.xylo.syns61201 import XyloMonitor

            # Set up XyloMonitor object for XyloA2
            self.Xmod = XyloMonitor(
                device=self.xylo_board,
                config=self.xylo_conf,
                dt=self.model_dt,
                output_mode=self.output_mode,
                amplify_level="mid",
                main_clk_rate=int(self.main_clk_rate * 1e6),
                hibernation_mode=False,
                divisive_norm=divisive_norm,
                auto_calibrate=False,
            )
            # We wait extra 40 seconds to make sure the board has time to get the proper backgorund statistics
            time.sleep(40)

        elif self.device_type == "XyloA3":
            from rockpool.devices.xylo.syns65302 import XyloMonitor

            # Set up XyloMonitor object for XyloA3
            self.Xmod = XyloMonitor(
                device=self.xylo_board,
                config=self.xylo_conf,
                output_mode=self.output_mode,
                dt=self.model_dt,
                main_clk_rate=self.main_clk_rate,
                hibernation_mode=False,
                dn_active=divisive_norm,
            )

    def load_input_data(self, input_path=None, data_json_config=None):
        """
        By default, we provide the trained model together with a config.json file for XyloMonitor.
        This json file includes the paths to the audios that will be used for the experiment
        However, if the user wishes to use another input data, they can provide their own config.json.
        This json file should have the following structure:
        config={'train': list of dictionaries with training partition data,
                'val': list of dictionaries with validation partition data
                'test': list of dictionaries with testing partition data}
        Each item inside the list of dictionaries has the following information:
        {'path': path to the wav file
        'label_text': label of the current wav file
        'label': label number assign to this sound}

        Args:
            input_path (str, optional): specific path to a config.json file created by the user. Defaults to None.
        """
        if input_path is None:
            if data_json_config is not None:
                json_config=data_json_config
            else:
                # Find data.txt file
                data_txt_file = os.path.join(self.model_path, "data.txt")
                with open(data_txt_file, "r") as f:
                    data = dict(line.strip().split("=", 1) for line in f)
                json_config = data["config_data"]

        input_path = prepare_audio_paths(
            json_config=json_config, partition=self.partition
        )
        self.labels = []    
        self.input_data = input_path
        for i, data in enumerate(self.input_data):
            num_label = data["label"]
            self.labels.append(num_label)

        self.labels = np.asarray(self.labels).astype(int)

    def run(self, record_power, verbose=False):
        """
        Reads the cofig.json file with the demo audio paths, plays each audio,
        records the outut with xyloMonitor, and gets an output prediction.

        Args:
            record_power (bool): If True, a dictionary of power measurements will be available after each run
            verbose (bool, optional): If True, the true label of the played audio and output prediction of the model will be displayed. Default False.
        """
        self.results = {}
        self.recording_info = {}
        self.predictions, self.spike_activity, self.latencies = [], [], []
        if self.output_mode == "Vmem":
            self.results["vmem_activity"] = []
        for i, data in enumerate(self.input_data):
            test_file = data["path"]
            sound_label = data["label_text"]
            num_label = data["label"]

            duration, wave_obj = get_wave_object(test_file)
            N = int((duration) / self.model_dt)
            sim_input_data = np.zeros((N, 16))

            play_obj = wave_obj.play()
            out, _, rec = self.Xmod.evolve(
                input_data=sim_input_data, record=False, record_power=record_power
            )
            play_obj.wait_done()

            prediction = self.predict(
                out=out,
                output_mode=self.output_mode,
                record_power=record_power,
                rec=rec,
            )
            if verbose:
                print(
                    f"Sample:{i}, label {num_label}:{sound_label}, output:{prediction}"
                )
            if len(rec) != 0:
                record_dict = True
            else:
                record_dict = False
            self.save_results(i_sample=i, record_dict=record_dict, rec=rec)

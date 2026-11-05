import os
import sys
import numpy as np
from pathlib import Path
from torch import from_numpy
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torchmetrics import ConfusionMatrix as confmat_torch

sys.path.append(str(Path(__file__).parent.parent))
from rockpool.transform import quantize_methods as q
from utils.model_validation_utils import (
    confmat_elements,
    load_ckpt_into_backbone,
    predict_most_active_neuron,
)

repo_path = str(Path(__file__).parent.parent)


class XyloExperiment:
    """
    XyloExperiment contains all the shared functions to run a xylo experiment using one of the following modes:
    XyloSim: simulates only the SNN core and receives a 16xtimesteps input
    XyloSamna: runs the SNN core live in a XyloA2 or XyloA3 board and receives a 16xtimesteps input
    XyloMonitor: runs a complete audio experiments on the board, getting input from the microphone and running the SNN on the XyloA2 or XyloA3 board

    Note that XyloExperiment can not be used by itself. The user should instead instantiate XyloExperimentXyloSim, XyloExperimentXyloSamna,
    or XyloExperimentXyloMonitor (See deployment/xylo_deployment.py for extended information about each of these classes)

    """

    def __init__(
        self,
        test_type,
        device_type,
        model_path,
        checkpoint_name,
        partition,
        output_mode="Spike",
        thrs=None,
    ):
        """
        Instantiation of XyloExperiment

        Args:
            test_type (str): indicates which object from Xylo will be used for the experiemnt (xyloSim, xyloSamna, or xyloMonitor)
            device_type (str): indicates which device the user wants to use for deployment (XyloA2 or XyloA3)
            model_path (str): path to the trained model specifications and checkpoints
            checkpoint_name (str): name of the checkpoints file
            partition(str): Indicates the partition data to be used to evaluate the model. Options are: 'train', 'val', or 'test'
            output_mode (str): mode in which the Xylo object will be set to ("Spike" or "Vmem")
            thrs (list, optional): List of thresholds to set for each of the output neurons in the model. Default None.
        """
        self.test_type = test_type
        self.model_path = model_path
        self.device_type = device_type
        self.results_save_path = self.set_save_path()
        self.partition = partition
        self.output_mode = output_mode
        self.checkpoint_name = checkpoint_name
        self.load_model(thrs=thrs)

    def set_save_path(self):
        """
        Sets the saving folder for the experiments results.
        To have a better control of the experiments, we create a new folder in the users' working repository.
        We have previously ran a training loop, which generated a "experiments/trained_checkpoints" folder.
        The repository already includes the lattest ran experiment and includes the chekpoint.

        set_save_path generates a "validated_results" folder and adds a unique id for the current experiment.
        This unique name is to make sure we know from which checkpoint we are getting our results from.
        This is important if the user wishes to use another checkpoint from other training experiemnt ran locally.

        Returns:
            str: output path where the results will be saved
        """
        # We use the same folder name as the checkpoint to identify the results of this test
        unique_folder_name = self.model_path.split("/")[-2]
        # Save result paths
        if "experiments" in self.model_path.split("/"):
            # If the user followed the same structure for saving the model checkpoint, the path will have an
            # 'experiments' folder, then we can ensure the results are in the correct place. Otherwise by default
            # XyloExperiment will save the results on the library's 'experiments' folder
            results_save_path = self.model_path.split("experiments")[0]
        else:
            results_save_path = repo_path
        folder_names = [
            "experiments/",
            "validated_results/",
            f"{self.test_type}",
            unique_folder_name,
        ]
        for folder in folder_names:
            results_save_path = os.path.join(results_save_path, folder)
            if not os.path.exists(results_save_path):
                os.mkdir(results_save_path)

        return results_save_path

    def load_input_data(self):
        """
        Set up Xylo object in childs class
        """

    def load_results(self, load_states=False):
        """
        Loads results from an experiment ran with XyloExperimentXyloSim, XyloExperimentXyloSamna, or XyloExperimentXyloMonitor

        Args:
            load_states (bool, optional): Loads the recording dictionary if the user set the record_states to True, when running
            the xylo experiment. Defaults to False.
        """
        # Load experiment results
        try:
            self.results = np.load(
                os.path.join(
                    f"{self.results_save_path}", f"{self.results_name_file}.npy"
                ),
                allow_pickle=True,
            ).item()
        except:
            self.results = np.load(
                os.path.join(
                    f"{self.results_save_path}", f"{self.results_name_file}.npy"
                ),
                allow_pickle=True,
            )
        # Load recording dictionary if saved
        if load_states:
            try:
                self.recording_info = np.load(
                    os.path.join(
                        f"{self.results_save_path}", f"rec_{self.results_name_file}.npy"
                    ),
                    allow_pickle=True,
                ).item()
            except:
                print("No states where recorded for given experiment")

    def load_model(self, thrs, original_thr=False):
        """
        Loads the model parameters, maps and quantizes the model, and sets a configuration ready to be used by XyloSim, XyloSamna, and XyloMonitor
        provided that the configuration is valid. For more information about a a valid configuration see config_from_specification located in
        rockpool/devices/xylo/syns65302/xylo_samna.py
        The file checkpoint_name might not be used if the state dictionary containing the model parameters has already been generated.
        This is the case for the model we are sharing in the repo to run the latest rare-sound detection demo.
        For more information about how the model is loaded see utils/model_validation_utils/load_ckpt_into_backbone.py

        Args:
            thrs (list): List of thresholds to set for each of the output neurons in the model. Default None.
            original_thr (bool, optional): Indicates whether the model should use the original thresholds based on the quantization.
            This is only relevant when the user runs the experiment in "Vmem" mode and wishes to also run an analysis on
            the results. Defaults to False.
        """
        # Get the device's configuration and mapper
        if self.device_type == "XyloA2":
            from rockpool.devices.xylo.syns61201 import (
                config_from_specification,
                mapper,
            )
        elif self.device_type == "XyloA3":
            from rockpool.devices.xylo.syns65302 import (
                config_from_specification,
                mapper,
            )
        # Load model form checkpoints
        model, self.model_dt = load_ckpt_into_backbone(
            path_to_ckpt=self.model_path, ckpt=self.checkpoint_name, reset_json=False
        )
        # Get specs and xylo configuration
        spec = mapper(
            model.as_graph(),
            weight_dtype="float",
            threshold_dtype="float",
            dash_dtype="float",
        )
        spec.update(q.channel_quantize(**spec))
        # Save the original quantized thresholds
        original_thr_path = os.path.join(self.model_path, "original_quantized_thr.txt")
        if os.path.exists(original_thr_path) == False:
            with open(original_thr_path, "a") as f:
                f.write(",".join(map(str, spec["threshold_out"])) + "\n")

        # Rewrite the thresholds if given new thresholds
        if thrs:
            assert len(thrs) == len(
                spec["threshold_out"]
            ), "thr_out should be a list with one threhsold per output neuron"
            spec["threshold_out"] = thrs
        if self.output_mode == "Vmem" and original_thr == False:
            spec["threshold_out"] = [10000 for i in spec["threshold_out"]]
        self.thr_out = spec["threshold_out"]
        self.xylo_conf, _, _ = config_from_specification(**spec)

    def set_up(self):
        """
        Set up Xylo object in childs class
        """
        pass

    def predict(self, out, output_mode, record_power, rec):
        """
        If output mode is set to "Spike": predicts the output based on the output spikes,
        and registers the predictions, spike_activity, and latencies of each input sample.
        If output mode is set to "Vmem": registers the vmem_activity, which is the vmem of
        all the output neruons through the duration of the experiment.

        Args:
            out (array): output of Xylo (num__output_neurons x time_steps)
            output_mode (str): mode in which the Xylo object will be set to ("Spike" or "Vmem")
            record_power (bool): If True, a dictionary of power measurements will be available after each run
            rec(bool): If True, a dictionary with the internal states of Xylo will be available after each run

        Returns:
            int: If output mode is set to "Spike": returns the predicted label

            or

            list: If output mode is set to "Vmem" returns the spikesum of the neurons accross time
        """
        model_output = np.asarray(out)
        spike_sum_per_neuron = np.sum(model_output, axis=0)

        # If output mode is Spikes: perform model predicitons
        if output_mode == "Spike":
            # Sum activity of all the neurons by counting the spikes
            extra_classes = 2
            # Make prediction
            predicted_label = predict_most_active_neuron(spike_sum_per_neuron)
            if np.sum(spike_sum_per_neuron) == 0:
                latency = np.nan
            elif predicted_label == model_output.shape[1] + extra_classes - 1:
                latency = 0
            else:
                # Register the latency
                latency = np.where(model_output[:, predicted_label] != 0)[0][0]
            # ------------------------------------------------------------------------ #
            # Register predicitons, number of spikes, and latency
            self.predictions.append(predicted_label)
            self.spike_activity.append(spike_sum_per_neuron)
            self.latencies.append(latency)

            self.results["predictions"] = np.asarray(self.predictions)
            self.results["spike_activity"] = np.asarray(self.spike_activity)
            self.results["latencies"] = np.asarray(self.latencies)

        # If output mode is Vmem: Save the Vmem for all the audio samples
        elif output_mode == "Vmem":
            self.results["vmem_activity"].append(model_output)

        # Register power meassurements if recording
        if record_power == True:
            if "io_power" not in self.results.keys():
                self.results["io_power"] = []
                self.results["analog_power"] = []
                self.results["digital_power"] = []

            self.results["io_power"].append(list(rec["io_power"]))
            self.results["analog_power"].append(list(rec["analog_power"]))
            self.results["digital_power"].append(list(rec["digital_power"]))

        if output_mode == "Spike":
            return predicted_label
        elif output_mode == "Vmem":
            return spike_sum_per_neuron

    def save_results(self, i_sample, record_dict, rec):
        """
        Saves the results of the experiemnt

        Args:
            i_sample (int): id for the current sample. This id is important to save the recording dictionary of each sample
            record_dict (bool): If True, the recording dictionary with the internal states of Xylo will be saved
            rec (dict): dictionary with the recorded states. If the user did not set recording to True, this dictionary will be empty
        """
        # Save results
        np.save(
            os.path.join(f"{self.results_save_path}", f"{self.results_name_file}"),
            self.results,
        )

        # Save recording dictionary
        if record_dict:
            self.recording_info[f"sample{i_sample}"] = rec
            np.save(
                os.path.join(
                    f"{self.results_save_path}", f"rec_{self.results_name_file}"
                ),
                self.recording_info,
            )

    def run(self):
        """
        Set up Xylo object in childs class
        """

    def calculate_confusion_matrix(self, thr_out):
        """
        Calculates True Positives (TP), True Negatives (TN), False Positives (FP), and False Negatives (FN).
        For the rare-sound detection application, we add 2 classes that do not exist on the labels.
        These extra classes indicate if none of the output neurons spikes (prediciton = num_classes +1)
        or if more than one output neuron responded with equal number of spikes (prediciton = num_classes +2)
        For this reason, we can calculate the confussion matrix elements in two different ways.
        Refer to each of the functions used here in order to understand how these calcualtions are done.

        Args:
            thr_out (list): List of thresholds for each of the output neurons in the model.
                            These thresholds will only be used if the experiment was run in "Vmem" mode
                            The output vmem of each output neuron will be thresholded using these values.

        Returns:
            tuple: True Positives (TP), True Negatives (TN), False Positives (FP), and False Negatives (FN)
        """

        num_real_classes = 4  # np.unique(self.labels).size
        num_classes_metrics = num_real_classes + self.extra_num_classes

        if self.output_mode == "Vmem":
            # Load the thresholds to be used for Vmem
            if not thr_out:
                self.load_model(thrs=thr_out, original_thr=True)
                thr_out = self.thr_out
            else:
                assert len(thr_out) == len(
                    self.thr_out
                ), "thr_out should be a list with one threhsold per output neuron"
                self.thr_out = thr_out

            self.predictions, self.spike_activity, self.latencies = [], [], []
            N_samples = np.shape(self.input_data)[0]
            try:
                time_steps = self.input_data[0].shape[0]
            except:
                time_steps = self.results["vmem_activity"][0].shape[0]

            for i in range(N_samples):
                model_output = np.zeros((time_steps, num_real_classes))
                for neuron, th in zip(np.arange(num_real_classes), thr_out):
                    neuron_signal = self.results["vmem_activity"][i][:, neuron][
                        :time_steps
                    ]
                    missing_time_steps = time_steps - neuron_signal.shape[0]
                    if missing_time_steps > 0:
                        neuron_signal = np.concatenate(
                            (neuron_signal, np.zeros(missing_time_steps))
                        )
                    model_output[:, neuron] = (neuron_signal >= th) * 1.0

                _ = self.predict(
                    out=model_output, output_mode="Spike", record_power=False, rec=False
                )

        if self.output_mode == "Spike" and thr_out:
            print(
                "The given threshold won't be applied to the experiment"
                + "to use a new threshold in Spike mode, a new experiment should be set up and run"
            )

        TP, TN, FP, FN = confmat_elements(
            self.results["predictions"], self.labels, num_classes_metrics
        )
        # Get the general confusion matrix
        # Calculate also the torch confmat, which shows us the detailed confmat per class
        multiclass_confmat = confmat_torch(
            task="multiclass", num_classes=num_classes_metrics
        )
        multiclass_confmat.update(
            from_numpy(self.results["predictions"]), from_numpy(self.labels)
        )
        detailed_confmat = multiclass_confmat.compute()
        self.detailed_confmat = detailed_confmat.numpy()

        TP = TP[: -self.extra_num_classes]
        TN = TN[: -self.extra_num_classes]
        FP = FP[: -self.extra_num_classes]
        FN = FN[: -self.extra_num_classes]

        return TP, TN, FP, FN

    def calculate_metrics(self, thr_out=None):
        """
        Sets the dictionary containig the calculated metrics of the experiemnt

        Args:
            thr_out (list): List of thresholds for each of the output neurons in the model.
                            These thresholds will only be used if the experiment was run in "Vmem" mode
                            The output vmem of each output neuron will be thresholded using these values.
                            Defaults to None.
        """
        # Number of extra classes added to the predictions
        self.extra_num_classes = 2
        TP, TN, FP, FN = self.calculate_confusion_matrix(thr_out=thr_out)
        self.metric_dictionary = {}
        self.metric_dictionary["Accuracy"] = (TP + TN) / (TP + TN + FP + FN)
        self.metric_dictionary["MissRate"] = np.divide(FN, (TP + FN))
        self.metric_dictionary["FPR"] = np.divide(FP, (TN + FP))
        self.metric_dictionary["Precision"] = np.divide(TP, (TP + FP))
        self.metric_dictionary["TPR_Recall"] = np.divide(TP, (TP + FN))

    def get_save_fig_path(self):
        """
        Creates a "Figures" folder to save the results figures of the experiment.

        Returns:
            str: path where the results figure would be saved if save was set to True
        """
        save_fig_path = os.path.join(self.results_save_path, "Figures/")
        if not os.path.exists(save_fig_path):
            os.mkdir(save_fig_path)

        return save_fig_path

    def plot_metric_results(self, class_names, save_fig=False):
        """
        Generates a figure with the results of the experiment.
        The figure consist of:
        - three bar plots showing Accuracy, Miss rate (MR), and False Positive Rate (FPR) respectively, for each output class.
        - confusion matrix
        - table of results with Accuracy, MR, FPR, Precision, and Recall

        Args:
            class_names (list): list of the names for the output class
            extra_class_names (int): number of extra classes added to the original lables (See calculate_confusion_matrix for more info)
            save_fig (bool, optional): If True, the results figure will be saved. Defaults to False.

        Returns:
            figure: the results figure
        """
        extra_class_names = ["no spikes", "multiple outputs"]
        figure_size = (12, 4)
        # Colors
        colors = ["#ffc34d", "#ff6666", "#00bfff", "#8080ff"]
        # Font sizes
        fig_label_size = 12
        label_size = 10
        # Width of bars
        w = 0.58

        figure = plt.figure(figsize=figure_size, facecolor="white")
        axs = []
        gs = gridspec.GridSpec(2, 7)

        axs.append(figure.add_subplot(gs[0, 0:2]))
        axs.append(figure.add_subplot(gs[0, 2:4]))
        axs.append(figure.add_subplot(gs[0, 4:6]))

        axs.append(figure.add_subplot(gs[1, 0:3]))
        axs.append(figure.add_subplot(gs[1, 3:6]))

        # set the spacing between subplots
        figure.subplots_adjust(left=0.1, wspace=1.5, hspace=0.5)

        for s, slabel in enumerate(class_names):
            # ------------------#
            #  Accuracy
            # ------------------#
            axs[0].bar(
                s,
                self.metric_dictionary["Accuracy"][s],
                align="center",
                width=w,
                edgecolor="k",
                color=colors[s],
                label=slabel,
            )
            # ------------------#
            #  Miss rate
            # ------------------#
            axs[1].bar(
                s,
                self.metric_dictionary["MissRate"][s],
                align="center",
                width=w,
                edgecolor="k",
                color=colors[s],
                label=slabel,
            )
            # ------------------#
            #  FPR
            # ------------------#
            axs[2].bar(
                s,
                self.metric_dictionary["FPR"][s],
                align="center",
                width=w,
                edgecolor="k",
                color=colors[s],
                label=slabel,
            )

        # ------------------#
        # Confusion matrix
        # ------------------#
        confmat_flipped = np.flipud(self.detailed_confmat)
        _ = axs[3].pcolor(
            confmat_flipped, cmap="gray_r", edgecolors="k", vmin=0, vmax=0
        )

        # Add metric name, total cound and percentage of samples
        for x in range(confmat_flipped.shape[1]):
            for y in range(confmat_flipped.shape[0]):
                axs[3].text(
                    y + 0.5,
                    x + 0.5,
                    f"{confmat_flipped[x,y]} \n",
                    horizontalalignment="center",
                    verticalalignment="center",
                    fontsize=fig_label_size,
                )

        plot_labels = [item.get_text() for item in axs[0].get_xticklabels()]
        multiclass_labels = class_names + extra_class_names
        plot_labels = multiclass_labels
        # -location
        axs[3].set_yticks(np.arange(0, len(multiclass_labels), 1) + 0.5)
        axs[3].set_xticks(np.arange(0, len(multiclass_labels), 1) + 0.5)
        axs[3].set_yticklabels(plot_labels[::-1])
        axs[3].set_xticklabels(plot_labels, rotation=45, ha="right")

        # ------------------#
        # Metric table
        # ------------------#
        # Plot bars and create text labels for the table
        cell_text = []
        label_metrics_table = []
        for mlabel in self.metric_dictionary.keys():
            cell_text.append(
                list(np.around(self.metric_dictionary[mlabel] * 100, decimals=2))
            )
            label_metrics_table.append(mlabel + " [%]")

        # Add a table at the bottom of the axes
        cell_text = np.asarray(cell_text)
        the_table = axs[4].table(
            cellText=cell_text.T,
            rowLabels=multiclass_labels[: -len(extra_class_names)],
            colLabels=label_metrics_table,
            bbox=(0, 0.2, 1.2, 0.7),
            fontsize=fig_label_size,
        )

        the_table.auto_set_font_size(False)
        the_table.set_fontsize(fig_label_size - 2)
        # Titles and axis labels
        axs[4].set_title("Performance metrics", fontsize=fig_label_size + 2)

        # Limits
        axs[4].set_xlim(0, 1)
        axs[4].set_ylim(0, 1)
        # Hide frames
        axs[4].spines["top"].set_visible(False)
        axs[4].spines["bottom"].set_visible(False)
        axs[4].spines["right"].set_visible(False)
        axs[4].spines["left"].set_visible(False)

        # Hide ticks
        axs[4].tick_params(
            axis="both", bottom=False, left=False, labelbottom=False, labelleft=False
        )

        # labels
        axs[1].set_title(
            f"{self.test_type} {self.partition} results",
            fontsize=fig_label_size + 2,
            y=1.05,
        )

        axs[0].set_ylabel("Accuracy", fontsize=fig_label_size)
        axs[1].set_ylabel("Miss Rate", fontsize=fig_label_size)
        axs[2].set_ylabel("FPR", fontsize=fig_label_size)
        axs[3].set_title("Confusion matrix", fontsize=fig_label_size + 2)
        axs[3].set_ylabel("True class", fontsize=fig_label_size + 2)
        axs[3].set_xlabel("Predicted class", fontsize=fig_label_size + 2)
        axs[2].legend()

        for i in range(3):
            axs[i].set_xticks(range(0, len(class_names)))
            axs[i].set_xticklabels(class_names, fontsize=label_size, rotation=90)

            # limits
            axs[i].set_ylim(0, 1)
            axs[i].grid(axis="both")

        # figure.tight_layout()
        figure.set_size_inches(12, 10)
        if save_fig:
            self.generate_save_name()
            save_fig_path = self.get_save_fig_path()
            fig_name = os.path.join(save_fig_path, self.results_name_file)
            plt.savefig(fig_name, bbox_inches="tight")

        return figure

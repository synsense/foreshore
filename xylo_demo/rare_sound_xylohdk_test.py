import numpy as np
import os 
from xylo_live import XyloLive
import numpy as np

class basic_deployment(XyloLive):
    def __init__(self, path_to_ckpt, trained_ckpt, input_type, record_power):
        super().__init__(path_to_ckpt, trained_ckpt, input_type, record_power)

    def xylo_test(self, monitor_object, test_path ,save_tag, wav_path = None, wav_name= None, save_path = None):
        """_summary_

        Args:
            test_path (str): path containing the data specifications to be tested in xylo HDK
            save_tag (str): string that will be appended to the name file saving the test results
            wav_path (str, optional): path containing the wav files to be tested in xylo HDK
            wav_name (str, optional): extra string attached to the wavfile name

        Returns:
            tuple: tuple containing the results and labels of the test
        """
        # Prepare the path where the test results will be saved
        if save_path is not None:
            self.save_path = save_path
        else:
            self.save_path = './xylohdk_test_results/'

        if not os.path.exists(self.save_path):
            os.mkdir(self.save_path)

        self.save_tag = save_tag

        # Gather the test data information: batch size, labels and data in np.array format
        test_data = np.load(test_path, allow_pickle=True).item()
        batch_size , _ = test_data['data'].shape
        labels = test_data['label']
        results = {}

        # Prepare lists to save prediciton, spikes and some other power test results
        predictions, spike_number, latencies, core_powers, io_powers = [],[],[],[],[]

        for i in range(batch_size):
            if wav_path is None:
                test_file = (test_data['sample_rate'], test_data['data'][i, :])
            else:
                sample_name = f"sample_{str(i)}.wav"
                test_file = os.path.join(wav_path,sample_name)

            duration, wave_obj = self.get_wave_object(test_file)
            N = int((duration)/self.afe_dt)
            sim_input_data = np.zeros((N,16))
            play_obj = wave_obj.play()
            self.out, _, rec = monitor_object.evolve(input_data = sim_input_data,record=False, record_power=False)
            play_obj.wait_done()
            
            # Insert the prediction of your model here
            # Multiclass prediciton:

            # sum activity of all the neurons by counting the spikes
            model_output = np.asarray(self.out)
            spike_sum_per_neuron = np.sum(model_output, axis=0)
            if i ==  0:
                debug_results_spikenum = np.atleast_2d(np.copy(spike_sum_per_neuron))
            else:
                debug_results_spikenum = np.concatenate((debug_results_spikenum, np.atleast_2d(np.copy(spike_sum_per_neuron))), axis =0)
            print(f"Sample:{i}, label:{labels[i]}, output:{spike_sum_per_neuron} ")   
            self.num_classes = spike_sum_per_neuron.shape[0]
            # If no neuron spike, predict an extra class that indicates no neuron spike.
            # Here we define it as +1 from the number of classes. For example, if you have classe
            # 0, 1 ,and 2. When no neuron spike, the prediciton will be 3. 
            # On the other extreme case when there are more than one winner neuron, the predict class 
            # will be +2 from the number of classes. In this example the prediciton will be 4
            self.extra_classes = 2
            if np.sum(spike_sum_per_neuron) == 0:
                predicted_label = self.num_classes
                max_spikes = 0
                latency = np.nan
                print(f"Sample {i}: \nNo neuron respond to this audio, label is assigned to {predicted_label}\n"+ 
                      f"True label is {labels[i]}")
            else:
                # save the neuron id that spike the most and the number of spikes it emitted
                predicted_label, max_spikes = np.argmax(spike_sum_per_neuron), np.max(spike_sum_per_neuron)
                # Register the latency
                latency = np.where(model_output[:,predicted_label] != 0)[0][0]
                # set activity of most active neuron to zero so we can register the second most active neuron
                spike_sum_per_neuron[predicted_label] = 0
                max_spikes_2nd = np.max(spike_sum_per_neuron)
                # if second most active neuron is as active as most active neuron pick n_classes+2
                if max_spikes == max_spikes_2nd:
                    predicted_label = self.num_classes + 1 # We predict an extra class, which represents that more than one neuron spike
                    print(f"Sample {i}: \nMore than one neuron spike {max_spikes} times, not reliable output \n"+ 
                          f"True label is {labels[i]}")
                else:
                    print(f"Sample {i}: \nModel predicted label {predicted_label} with {max_spikes} number of spikes \n"+ 
                          f"True label is {labels[i]}")
                    
            # Register predicitons, number of spikes, and latency
            predictions.append(predicted_label)
            spike_number.append(max_spikes)
            latencies.append(latency)
            #time.sleep(3.0)
            results['predictions'] = np.asarray(predictions)
            results['spike_number'] = np.asarray(spike_number)
            results['latencies'] = np.asarray(latencies)  

            # Register power meassurements if recording
            if self.record_power:
                if 'io_power' not in results.keys():
                    results['io_power'] = []
                    results['analog_power'] = []
                    results['digital_power'] = []

                results['io_power'].append(list(rec['io_power']))
                results['analog_power'].append(list(rec['analog_power']))
                results['digital_power'].append(list(rec['digital_power']))
            
            # # Save results
            np.save(os.path.join(f"{self.save_path}", f"{self.save_tag}"), results)
            np.save(os.path.join(f"{self.save_path}", f"spikes_{self.save_tag}"), debug_results_spikenum)

            # Perform metrics on saved results
            # self.metrics(results, labels[:i+1])

        # return self.metrics(results, labels)
    
    def confmat_elements(self, pred, labels, num_classes_metrics):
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
    
    def metrics(self, results, labels):
        metrics = {}
        num_classes_metrics = self.num_classes + self.extra_classes

        # Calculate TP, TN, FP and FN
        TP,TN,FP,FN = self.confmat_elements(results['predictions'], labels, num_classes_metrics)

        # Calculate metrics
        Accuracy = (TP + TN)/(TP+TN+FP+FN)
        MissRate = np.divide(FN,(TP+FN))
        FPR = np.divide(FP,(TN+FP))
        Precision = np.divide(TP,(TP+FP))
        TPR_Recall = np.divide(TP,(TP+FN))

        # Add values to metrics table
        metrics['Accuracy'] = Accuracy[:-self.extra_classes]
        metrics['MissRate'] = MissRate[:-self.extra_classes]
        metrics['FPR'] = FPR[:-self.extra_classes]
        metrics['Precision'] = Precision[:-self.extra_classes]
        metrics['TPR_Recall']= TPR_Recall[:-self.extra_classes]

        # We maybe would like to implement a true positive and false positive latency in the future
        print('Accuracy', metrics['Accuracy'])
        np.save(os.path.join(f"{self.save_path}", f"metrics_{self.save_tag}"), metrics)

        return  metrics['MissRate'], metrics['FPR'] 

if __name__ == '__main__':

    # MODEL PATHS
    system = "ubuntu" #ubuntu or mac or demo
    partition = 'val'

    if system == "mac":
        repo_path = "/Users/karla/Repositories/rare-sound-detection"

        # Model trained with divisive normalizaiton but not removing transients:
        # model_path = os.path.join(repo_path, "experiments/trained_checkpoints/cf3b1784cc194f9f8a06df10bc9ddab1/")
        # trained_model = "checkpoints/th=0.80.ckpt"

        # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
        model_path = repo_path + "experiments/trained_checkpoints/8f654c3751c549fc81d900840ed11829/"
        trained_model = f"{model_path}checkpoints/th=1.00.ckpt"

        # AUDIO PATHS
        data_folder = os.path.join(repo_path, "array_data/")

        #SAVE PATHS
        save_results_path = f"{repo_path}/experiments/validated_results/xyloHdk/8f654c3751c549fc81d900840ed11829/"

        
    elif system == "ubuntu":
        repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"
        
        # Model trained with divisive normalizaiton but not removing transients:
        # model_path = os.path.join(repo_path,"experiments/trained_checkpoints/afesim3_external/mlruns/120795146835229447/cf3b1784cc194f9f8a06df10bc9ddab1/")
        # trained_model = "checkpoints/epoch=311-acc_macro=0.9690-th=0.80.ckpt"

        # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
        model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/8f654c3751c549fc81d900840ed11829/"
        trained_model = "checkpoints/epoch=468-acc_macro=0.9656-th=1.00.ckpt"

        # AUDIO PATHS
        data_repo_path = "/opt/hdds/karla6/mivia-audio-events/"
        data_folder = os.path.join(data_repo_path, "array_data/")

        #SAVE PATHS
        save_results_path = f"{repo_path}/experiments/validated_results/xyloHdk/8f654c3751c549fc81d900840ed11829/"


    elif system == "demolap":
        repo_path = "/home/git/karlita-experiments/rare-sound-detection/"
        
        # Model trained with divisive normalizaiton but not removing transients:
        # model_path = os.path.join(repo_path,"experiments/cf3b1784cc194f9f8a06df10bc9ddab1/")
        # trained_model = "checkpoints/epoch=311-acc_macro=0.9690-th=0.80.ckpt"

        # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
        model_path = repo_path + "experiments/8f654c3751c549fc81d900840ed11829/"
        trained_model = "checkpoints/th=1.00.ckpt"

        # AUDIO PATHS
        data_repo_path = "/opt/hdds/karla6/mivia-audio-events/"
        data_folder = os.path.join(repo_path, "array_data/")

        #SAVE PATHS
        save_results_path = f"{repo_path}/xylohdk_test_results/8f654c3751c549fc81d900840ed11829/"


    partition_folder = os.path.join(data_folder, f"{partition}_data")
    audio_data_folder = os.path.join(partition_folder, "28616bf33829798b84af3d20f3a8d2837e30c6ea/")
    wav_file_folder = os.path.join(audio_data_folder, "wav_files/")
    audio_array_data = os.path.join(audio_data_folder, "array_data.npy")


    exp = basic_deployment(model_path, trained_model, input_type = 'audio', record_power = False)
    xylo_monitor_obj = exp.xylo_setup()
    tag = "no_saturation"
    exp.xylo_test(monitor_object = xylo_monitor_obj, test_path = audio_array_data,save_tag=tag, wav_path=wav_file_folder, save_path = save_results_path)

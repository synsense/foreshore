import numpy as np
import torch
import os 
import sys
sys.path.append("/home/karlaburelo/Repositories/rare-sound-detection/")
from xylo_demo.xylo_live import XyloLive
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchmetrics import ConfusionMatrix as ConfusionMatrix_

class basic_deployment(XyloLive):
    def __init__(self, path_to_ckpt, trained_ckpt, input_type, record_power):
        super().__init__(path_to_ckpt, trained_ckpt, input_type, record_power)

    def xylo_test(self, test_path ,save_tag, wav_path = None, wav_name= None, save_path = None):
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

        # test_wav_files = [9,33,50,172,173,277,322,578,588,643,739,827,883,912,995] # CAMBIAR!
        # for j, i in enumerate(test_wav_files):  #CAMBIAR!
        for i in range(batch_size):
            if wav_path is None:
                test_file = (test_data['sample_rate'], test_data['data'][i, :])
            else:
                sample_name = f"sample_{str(i)}.wav"
                test_file = os.path.join(wav_path,sample_name)

            duration, wave_obj = self.get_wave_object(test_file)
            play_obj = wave_obj.play()
            self.out, rec = self.run_model(duration)
            play_obj.wait_done()
            
            # Insert the prediction of your model here
            # Multiclass prediciton:

            # sum activity of all the neurons by counting the spikes
            model_output = np.asarray(self.out)
            spike_sum_per_neuron = np.sum(model_output, axis=0)
            self.num_classes = spike_sum_per_neuron.shape[0]
            # If no neuron spike, predict an extra class that indicates no neuron spike.
            # Here we define it as +1 from the number of classes. For example, if you have classe
            # 0, 1 ,and 2. When no neuron spike, the prediciton will be 3. 
            # On the other extreme case when there are more than one winner neuron, the predict class 
            # will be +2 from the number of classes. In this example the prediciton will be 4
            self.extra_classes = 2
            if np.sum(spike_sum_per_neuron) == 0:
                predicted_label = self.num_classes + 1
                max_spikes = 0
                latency = 'Nan' 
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
                    predicted_label = self.num_classes + 2 # We predict an extra class, which represents that more than one neuron spike
                    print(f"Sample {i}: \nMore than one neuron spike {max_spikes} times, not reliable output \n"+ 
                          f"True label is {labels[i]}")
                else:
                    print(f"Sample {i}: \nModel predicted label {predicted_label} with {max_spikes} number of spikes \n"+ 
                          f"True label is {labels[i]}")
                    
            # Register predicitons, number of spikes, and latency
            predictions.append(predicted_label)
            spike_number.append(max_spikes)
            latencies.append(latency)
            # time.sleep(3.0)
            results['predictions'] = np.asarray(predictions)
            results['spike_number'] = np.asarray(latencies)
            results['latencies'] = np.asarray(latencies)  
        
            if self.record_power:
                results['core_power'], results['io_power'] = core_powers, io_powers
    
            # Save results
            np.save(os.path.join(f"{self.save_path}", f"results_{self.save_tag}"), results)

            # Perform metrics on saved results
            self.metrics(results, labels[:i+1])

        return self.metrics(results, labels)
    
    def calculate_TN(self,matrix,i):
        sum_elements = 0
        for j in range(matrix.shape[0]):
            for k in range(matrix.shape[0]):
                if i != j and i != k:
                    sum_elements += matrix[j,k]
        return sum_elements
    
    def metrics(self, results, labels):
        metrics = {}
        num_classes_metrics = self.num_classes + self.extra_classes

        confusion_matrix = ConfusionMatrix_(task="multiclass", num_classes=num_classes_metrics)
        # Change arrays into tensor to use torchmetrics
        pred_tensor = torch.from_numpy(results['predictions'])
        labels_tensor = torch.from_numpy(labels)  
        confusion_matrix.update(pred_tensor, labels_tensor)

        confmat = confusion_matrix.compute()

        # Initialize the metrics table that will contain Accuracy, MissRate and FPR
        TP = torch.zeros(num_classes_metrics)
        TN = torch.zeros(num_classes_metrics)
        FP = torch.zeros(num_classes_metrics)
        FN = torch.zeros(num_classes_metrics)

        # Calculate TP, TN, FP and FN
        for i in range(confmat.shape[0]):
            TP[i] = confmat[i,i]
            TN[i] = self.calculate_TN(confmat,i)
            FP[i] = torch.sum(confmat[:,i]) - confmat[i,i]
            FN[i] = torch.sum(confmat[i,:]) - confmat[i,i]

        # Calculate metrics
        Accuracy = (TP + TN)/(TP+TN+FP+FN)
        MissRate = FN/(TP+FP)
        FPR = FP/(TN+FN) 
        Precision = torch.divide(TP,(TP+FP))

        # Add values to metrics table
        metrics['Accuracy'] = Accuracy.numpy()[:-self.extra_classes]
        metrics['MissRate'] = MissRate.numpy()[:-self.extra_classes]
        metrics['FPR'] = FPR.numpy()[:-self.extra_classes]
        metrics['Precision'] = Precision.numpy()[:-self.extra_classes]
        metrics['TPR']= 1 - metrics['MissRate'] 

        # We maybe would like to implement a true positive and false positive latency in the future
        print('FPR, MissRate, Accuracy', metrics['FPR'],metrics['MissRate'],metrics['Accuracy'] )
        np.save(os.path.join(f"{self.save_path}", f"metrics_{self.save_tag}"), metrics)

        return  metrics['MissRate'], metrics['FPR'] 

if __name__ == '__main__':

    # Set your paths
    repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"
    model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/120795146835229447/0e481d254c7b4799a223b2bc9a3efa06/"
    trained_model = "checkpoints/epoch=99-acc_micro=0.9464-th=0.90.ckpt"
    partition = 'test'
    partition_folder = f"{partition}_original_data"
    audio_array_filename = "rare_sound_3_second_samples.npy"
    test_path = f"{repo_path}/{partition_folder}/{audio_array_filename}"
    wav_path = repo_path + "test_original_data/temporal_wav_folder/"

    thr_out = 200
    exp = basic_deployment(model_path, trained_model, input_type = 'audio', record_power = False)
    exp.xylo_setup(thr_out = thr_out)
    tag = "test_basic_deployment"
    exp.xylo_test(test_path = test_path,save_tag=tag, wav_path=wav_path, save_path = None)

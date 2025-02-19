import numpy as np

def most_active_prediciton(spike_sum_per_neuron, extra_classes = 2):
    num_classes = spike_sum_per_neuron.shape[0]
    new_spike_sum_per_neuron = np.copy(spike_sum_per_neuron)
    # If no neuron spike, predict an extra class that indicates no neuron spike.
    # Here we define it as +1 from the number of classes. For example, if you have classe
    # 0, 1 ,and 2. When no neuron spike, the prediciton will be 3. 
    # On the other extreme case when there are more than one winner neuron, the predict class 
    # will be +2 from the number of classes. In this example the prediciton will be 4
    if np.sum(spike_sum_per_neuron) == 0:
        predicted_label = num_classes
        max_spikes = 0
    else:
        # save the neuron id that spike the most and the number of spikes it emitted
        predicted_label, max_spikes = np.argmax(spike_sum_per_neuron), np.max(spike_sum_per_neuron)
        # set activity of most active neuron to zero so we can register the second most active neuron
        new_spike_sum_per_neuron[predicted_label] = 0
        max_spikes_2nd = np.max(new_spike_sum_per_neuron)
        # if second most active neuron is as active as most active neuron pick n_classes+2
        if max_spikes == max_spikes_2nd:
            predicted_label = num_classes + 1 
    # ------------------------------------------------------------------------ #  
    return predicted_label
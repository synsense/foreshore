import numpy as np
import lecroyreader as lcr
from rockpool.devices.xylo.syns65302.afe.pdm.poly_phase_fir import PolyPhaseFIR

def process_scope_data(scope_data_path, save_data_path, frequencies, sdm_values):
    """
    Load data in a .trc file containing PDM data recorded using an oscilloscope.
    Load the file containing the rising or falling edges of the PDM clock data (crossing edges)
    Process these crossing to have a single point per rising or falling PDm clock edge.
    Using the finall crossing edges, get the corresponding data point in PDM data and saved file (1bit PDm data).
    Pass the 1bit PDM data to the PolyPhaseFIR filtrer from Rockpool to get the 14bit PDM data and save this file

    Args:
        scope_data_path (string): path to the folder where .trc files are located
        save_data_path (string): path to save crossing edges
        frequencies (list): list of frequencies used to record PDM data
        sdm_values (list): list of sdm values used to record PDM data
    """
    for freq in frequencies:
        for sdm in sdm_values:
            filename_root = f"_{freq}Hz_sdm{sdm}.trc"
            # Get PDM clock data
            file_name = f"C2{filename_root}"
            metadata_pdm_clock, _, pdm_clock_data = lcr.read(scope_data_path+file_name)

            # Get PDM data
            file_name = f"C1{filename_root}"
            metadata_pdm, _, pdm_data = lcr.read(scope_data_path+file_name)

            # ------------------------------------------- #
            # Align data
            pdm_data = pdm_data-metadata_pdm['vertical_offset']
            pdm_data = pdm_data-np.min(pdm_data)

            pdm_clock_data = pdm_clock_data-metadata_pdm_clock['vertical_offset']
            pdm_clock_data = pdm_clock_data-np.min(pdm_clock_data)

            # ------------------------------------------- #
            # Get cross edges
            file_name = f"{scope_data_path}cross_edges/cross_edges{filename_root.split('.')[0]}.npy"
            crossing_edge_idx = np.load(file_name)

            # We re-create the crossing edges by checking what is the most reliable interval
            # between PDM clock edges
            bin_count = np.bincount((np.diff(crossing_edge_idx)))
            non_zero_bin_count = np.nonzero(bin_count)[0]
            # best_edge_estimate is the one that has the most samples in the original cross_edges
            best_edge_estimate = non_zero_bin_count[np.argsort(bin_count[non_zero_bin_count])[::-1]][0]
            # Create new, equally spread crossing edges indices
            clock_skip = best_edge_estimate
            new_crossing_edge_idx = np.arange(crossing_edge_idx[0],pdm_clock_data.size,clock_skip)

            # ------------------------------------------- #
            # Get PDM data at the raising edges
            thr_cross = 1.25
            PDM_1bit_data = []
            for i in new_crossing_edge_idx:
                if pdm_data[i] > thr_cross:
                    PDM_1bit_data.append(1)
                else:
                    PDM_1bit_data.append(-1)

            PDM_1bit_data = np.asarray(PDM_1bit_data)
            # Save 1-bit PDM data
            np.save(save_data_path +f"PDM_1bit_signal/PDM_1bit_data{filename_root.split('.')[0]}",PDM_1bit_data)

            # ------------------------------------------- #
            # Get PDM data after passing it trough 
            # the polypahse filter
            if sdm == 24:
                PDM_clock_value = 1e6
                decimation_factor = 20
                
            elif sdm == 15:
                PDM_clock_value = 1.56e6
                decimation_factor = 32
            
            # Instantiate Polyphase filter
            polyphasefilter = PolyPhaseFIR(decimation_factor=decimation_factor,fs=PDM_clock_value)

            # Get 14-bit PDM data using Polyphase filter
            PDM_14bit_data, _, _ = polyphasefilter(PDM_1bit_data)
            
            # Save 14-bit PDM data
            np.save(save_data_path +f"PDM_14bit_signal/PDM_14bit_data{filename_root.split('.')[0]}",PDM_14bit_data)


if __name__ == "__main__":
    # repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"
    # repo_path = "/Users/karla/Repositories/rare-sound-detection/"
    date_of_recording = "Nov26"
    scope_data_path= repo_path+ f"Scope_experiments/scope_data/{date_of_recording}/"
    save_data_path = repo_path+ f"Scope_experiments/processed_data/{date_of_recording}/"
    
    frequencies = [136,201,390,542,762]
    sdm_values = [15,24]
    process_scope_data(scope_data_path=scope_data_path,
                    save_data_path=save_data_path ,
                    frequencies=frequencies,
                    sdm_values=sdm_values)

    
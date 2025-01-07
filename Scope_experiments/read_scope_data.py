import numpy as np
import lecroyreader as lcr

def read_scope_data(scope_data_path, save_data_path, frequencies, sdm_values):
    """
    Load data in a .trc file containing PDM data recorded using an oscilloscope.
    Using the metadata, we center the data to zero.
    The code finds the rising or falling edges of the PDM clock data (crossing edges). 
    These crossing edges are saved for future processing.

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

            # Center to zero
            pdm_data = pdm_data-metadata_pdm['vertical_offset']
            pdm_data = pdm_data-np.min(pdm_data)
            
            pdm_clock_data = pdm_clock_data-metadata_pdm_clock['vertical_offset']
            pdm_clock_data = pdm_clock_data-np.min(pdm_clock_data)

            # Collect cross edges
            crossing_edge_idx = []
            i = 0
            while i < pdm_clock_data.shape[0]-1:
                current_value = pdm_clock_data[i]
                next_value = pdm_clock_data[i+1]
                # While signal is falling or on the same value, continue
                if current_value>=next_value:
                    i+=1
                elif next_value>current_value:        
                    if current_value > 1.3 and current_value < 1.5:
                        if i+1 in crossing_edge_idx or i-1 in crossing_edge_idx:
                            i+=1
                        else:
                            crossing_edge_idx.append(i)
                            i+=1
                    else:
                        i+=1
                else:
                    i+=1
                    
            crossing_edge_idx = np.asarray(crossing_edge_idx)
            # Save crossing edges
            np.save(save_data_path +f"cross_edges{filename_root.split('.')[0]}",crossing_edge_idx)


if __name__ == "__main__":
    # repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"
    # repo_path = "/Users/karla/Repositories/rare-sound-detection/"
    date_of_recording = "Nov26/"
    scope_data_path= repo_path+ f"Scope_experiments/scope_data/{date_of_recording}"
    cross_edges_path = scope_data_path + "cross_edges/"
    
    frequencies = [136,201,390,542,762]
    sdm_values = [15,24]
    read_scope_data(scope_data_path=scope_data_path,
                    save_data_path=cross_edges_path ,
                    frequencies=frequencies,
                    sdm_values=sdm_values)
    
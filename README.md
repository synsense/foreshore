# Rare-sounds-project
In this project we do some exploration of models for detecting rare sounds like glass, gun shot or scream.

## Python version and repository dependencies
Python 3.10.8
Create a new environment usign the `requirements.txt ` file 

## Dataset
This repository uses this dataset:
https://spinystellate.office.synsense.ai/research/datasets/mivia-audio-events
To train or play the demo the user needs to clone this dataset.

## Training a model
This repository has dependency on thunder. 
https://gitlab.com/synsense/thunder-experiments/thunder

In order to train a model, the user must provide a config yaml file spcecifying the parameters for training.
An example of this yaml file can be found under `training_testing/config/train.yaml`

Some of the information in this yaml is:
- Parameters of the dataset
- SNN model and init parameters
- Prediction method
- Metrics 

To run a training experiment:
- open a terminal 
- go to the rare-sound detection repository
- cd `./rare-sound-detection`
- `python training_testing/train_snn.py fit --config config/train.yaml`

We recommend to save the results under  `./experiments/trained_checkpoints/`
In the example `train.yaml` file, this path is already set as an example
(See logger under the trainer section)

## Model validation and deployment using XyloSim, XyloSamna, and XyloMonitor:
We provide a trained model as well as the validation dataset to validate the model.
The trained model is under `./rare-sound-detection/experiments/trained_checkpoints/{experiment_id}/`
In this folder the user can find the `trained_model_dict.json` containing all the trained parameters
(weights, time constants, etc) and the `config.yaml` which contains all the information used to train 
this model. For example, in this file the user can find the initialization of the Synnet model.

### Model deployment in XyloSim and XyloSamna
The input to `XyloSim` and `XyloSamna` is a num_AFE_channel**x**time_steps. 
In XyloAudio3 we have 16 filterbanks, or channels. 
For the rare-sound appplication, we used audios of 3 seconds. 
Using a `dt` of ~0.01 for AFESim results in a 16**x**300 array as input for both 
`XyloSim` and `XyloSmna`.

Using any of these modalities, means that only the SNN core of the board will be 'used'. While for `XyloSim`
this is a simulation of the SNN, `XyloSamna` actually maps the network and runs the SNN on the chip, hence, a 
XyloAudio3 board must be connected to the PC.
In these modes, we are not using the AFE front-end, which takes an audio and filters it using 16 bandpass filters.

An example on how to deploy the model in XyloSim and XyloSamna can be found under `./rare-sound-detection/deployment/xyloSim.py`
and `./rare-sound-detection/deployment/xyloSamna.py` respectively.

Note that in these examples we run an experiment and also plot and save the metrics. See the documentation of `XyloExperimentXyloSim` and `XyloExperimentXyloSamna` to better understand the use of `XyloExperiment`

### Model deployment in XyloMonitor
For this test, the user must connect a XyloAudio3 board and a speaker to the PC.
`XyloExperimentXyloMonitor` is very similar to the experiments using `XyloSim` and `XyloSamna`.
However, the input is different: in this mode, we are using the AFE front-end. 
Thus, the input of this test is a real audio.

We prodive the audio paths to run this test under `deployment/config_{data_id}_val`
However, note that this data can only be access once the user has cloned the data repo,
and re-structure the paths using DemoAudios:

```
partition = "val"
config_id = "e629ae9704ff377e96ffa1e86431c56f06297e9d"
data_repo_path = {path_to_local_data_repository}

demo_audios = DemoAudios(partition=partition, 
                    config_id=config_id, 
                    data_repo_path=data_repo_path)


# Update the general config with the local data repo path
config_test_audios = demo_audios.update_audio_paths()
```

## Instructions to run the demo on Xylo HDK:
We prodive the audio paths to run the demo under `deployment/config_{data_id}_val`
However, note that this data can only be access once the user has cloned the data repo, 
re-structure the paths, and modified the volume of the audios using DemoAudios.
All these steps are performed inside the main of `raresound_demo.py`.
```
# ------------------------------------------- AUDIO PATHS ------------------------------------------- #
partition = "val"
config_id = "e629ae9704ff377e96ffa1e86431c56f06297e9d"
vol = 0

demo_audios = DemoAudios(partition=partition, 
                            config_id=config_id, 
                            data_repo_path=data_repo_path)


# Update the general config with the local data repo path
_ = demo_audios.update_audio_paths()

# Modify the volume of the audio files to optimize the demo performance
config_demo_audios = demo_audios.modify_volume(volume_parameter=vol)
```
To run the demo:
- make sure you have cloned the data
- build the environment based on the the txt file in `requirements.txt`
- Connect a XyloAudio3 board to your PC
- Connect a speakre and place it with a distance of 15-30cm from the Xylo board
- Open a terminal and go to the demo folder cd `./rare-sound-detection/demo/`
- Run the demo: `streamlit run raresound_demo.py [path_to_the_dataset]`
- Note: in case of `Xylo timeout error` unplug and replug the board




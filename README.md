# Rockpool training pipeline
In this project we provide a training pipeline example for Rockpool.
The main branch contains templates for dataset, datamodule as well as general deployment and debugging example code.
We provide three branches with example code. 

- rare-sound
- neurbench
- baby-cry

The rare-sound and neurobench branches are fully worked examples that the user should be able to reproduce after dowloading the corresponding data.
Additionally, we provide a baby-cry branch. While the data for this case is not publicaly available, these are other good examples of how the Dataset and DataModule change for each dataset.
Moreover, since baby-cry is a binary classification problem, we use different metrics that migh be useful for the user to explore.

We mainly focus on the rare-sound branch as we have also provided a trained checkpoint and figures of the results at the deployment stage.

## Python version and repository dependencies
Python 3.10.8
Create a new environment usign the `requirements.txt ` file 

## Dataset
The first step is to work on the dataset. We provide a general template so the user familiarizes with how we prepare a dataset for our training pipeline.
The DataModule handles the load and preparation of the data together with the Dataset. Once again, in the main branch the Datamodule is a template that should be modified according to the dataset and use-case. However, we expect most of the changes to be done on the Dataset, while the strcuture of the DataModule will stay veyr similar to that of the template. 
See rare-sound, neurobench and baby-cry examples of Dataset and Datamodule for more concrete examples. Keep in mind, however, that the dataset might require extra functions depending on the formatting of the original dataset and will therefore vary accross datasets and applications.

## TrainingRockpoolModule and Datamodule
We porvide a TrainingRockpoolModule and a ThresholdSweep module. The TrainingRockpoolModule is the based for handling the training steps.
However we have extended this module to have a threshold sweep.
In this child class, the training, validation and test steps include an extra computation after passing the data through the model.
While we compute our model's loss using the vmem, we evaluate the model in spike mode. This decision allows us to have a better control on the mapping of the model in the xylo board.


## Training a model
In order to train a model, the user must provide a config yaml file spcecifying the parameters for training.
We have included templates for this yaml file in the `config` folder. Additionally we provide templates with examples for configurations used for XyloA2, XyloA3, as well as for binary and multiclass classification.

The information in this yaml file contains, but it is not limited to:
- Parameters of the dataset
- SNN model and init parameters
- Prediction method
- Metrics 

Once the user has updated their Dataset as well as their DataModule,they can run a training experiment:
- open a terminal 
- go to the parent folder of this repository
- run `python training_testing/train_snn.py fit --config config/train.yaml`

Where `train.yaml` should include the user's specifications for the training.

We recommend to save the results under  `./experiments/trained_checkpoints/`
In the example `train.yaml` file, this path is already set as an example
(See logger under the trainer section)

## Model validation and deployment using XyloSim, XyloSamna, and XyloMonitor:
After training a model, we recommend to move to the deployment stage.
In the rare-sound branch, we provide a trained model as well as the validation dataset to validate the model.
The trained model is under `./experiments/trained_checkpoints/{experiment_id}/`
In this folder the user can find the `trained_model_dict.json` containing all the trained parameters (weights, time constants, etc) and the `config.yaml` which contains all the information used to train  this model. For example, in this file the user can find the initialization of the Synnet model.

### Model deployment in XyloSim and XyloSamna
The input to `XyloSim` and `XyloSamna` is a num_AFE_channel**x**time_steps. 
In XyloAudio2 and XyloAudio3 we have 16 filterbanks, or channels. 
For the rare-sound appplication, we used audios of 3 seconds. 
Using a `dt` of ~0.01 for AFESim results in a 16**x**300 array as input for both `XyloSim` and `XyloSmna`.

Using any of these modalities, means that only the SNN core of the board will be 'used'. While for `XyloSim`
this is a simulation of the SNN, `XyloSamna` actually maps the network and runs the SNN on the chip, hence, a xylo board must be connected to the PC.
In these modes, we are not using the AFE front-end, which takes an audio and filters it using 16 bandpass filters.

An example code on how to deploy the model in XyloSim and XyloSamna can be found under `./deployment/xyloSim.py` and `./deployment/xyloSamna.py` respectively.

Note that in the rare-sound branch we have ran the experiemnts and also plot and save the metrics. See the documentation of `XyloExperimentXyloSim` and `XyloExperimentXyloSamna` to better understand the use of `XyloExperiment`

### Model deployment in XyloMonitor
For this test, the user must connect a xylo board and a speaker to the PC.
`XyloExperimentXyloMonitor` is very similar to the experiments using `XyloSim` and `XyloSamna`.
However, the input is different: in this mode, we are using the AFE front-end. 
Thus, the input of this test is a real audio.

We prodive the audio paths to run the rare-sound test under `deployment/config_{data_id}_val`
However, note that this data can only be access once the user has cloned the data repo, and re-structure the paths using DemoAudios:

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

The user can refer to the `XyloExperimentXyloMonitor` documentation and use `xyloMonitor_test.py` to run their XyloMonitor experiments

## Debugging tools 
'My results in XyloSim and XyloSamna are great but my model performance decays when using XyloMonitor, what do I do?'
This is a very common issue when users trained their model and try to deploy it to Xylo. We are hoping the steps above as well as the example scripts already help the user to train a good model.
However, it can happen that the accuracy drops when mapping to XyloMonitor. Remember that when we use XyloSim and XyloSamna, we are using the SNN core only. We feed pre-recorded samples from AFEsim, a simulator of the Analog-Front-End (AFE) of the xylo boards.
When we use XyloMonitor, the data is fed through the microphone, and the real AFE will process the audio.
This means that anything that affects the audio can affect our network performance. For example, the background noise, the sound quality of the speaker, the distance/direction between the speaker and the xylo board, among other possible factors.
In order to minimize this environment-condition mistmatch, we priovide a chirp test that should help the user see differences between the AFE in simulation and the real one in the chip. 
The user can simply run the `AFESamna_AFESim_chirp_test.py`. Note that a xylo board must be connected to run this experiment.
See also the `AFE_chirp_experiment` documentation to have a better understanding of how this experiment works.

We also provide a vmem analysis of the results form XyloMonitor experiments that should also help the user find a better threshold for their trained model.
See `vmem_analysis_xyloMonitor.py` for more details
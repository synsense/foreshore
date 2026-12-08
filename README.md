# Foreshore - the Rockpool training pipeline
This library provides a training pipeline for Rockpool.

The `train` folder contains the scripts needed to perform a training loop.
We provide metrics, predictions, transforms, and loss functions that we have previosly used to train models for our Xylo boards.
The TrainingRockpoolModule is a LightningModule based module that handles the training pipeline with some particular additions that are necessary for training a model for Xylo.

We provide a working example in docs/tutorial_rare_sound. The train_rare_sound.ipynb tutorial runs a training loop of 2 epochs using the MIVIAAudioEvents data. Other parameters for the training are specified in the train_rare_sound.yaml file.

We recommend going through these tutorial first to understand how you can modify the scripts and run a training loop for your dataset using Foreshore.

## Python version and repository dependencies
We recommend stay up-to-date with the latest python versions supported in Rockpool.
The latest python version at the moment is Python 3.13.
Make sure to follow the steps to install `Rockpool` (https://rockpool.ai/basics/installation.html)
Additionally, `Foreshore` uses `torch` and `pytorch_lightning`.
We recommend to do a CUDA installation for `torch`. This installation requires to find the version that fits your GPU. Refer to this page https://pytorch.org/get-started/previous-versions/ to find the correct version for you.
Once you have installed `Rockpool` and `torch`, you can continue with the installation of the packages in the `requirements.txt ` file 

## Installation

The simplest way to install Foreshore is from PyPI:
```
pip install foreshore
```

If you want to compile the docs, you can do:
```
pip install foreshore[docs]
```

## Dataset
The first step is to work on the dataset. We provide a general template so the user familiarizes with how we prepare a dataset for our training pipeline.
The DataModule handles the load and preparation of the data together with the Dataset. The DataModule template should be modified according to the dataset and use-case. However, we expect most of the changes to be done on the Dataset, while the structure of the DataModule will stay very similar to that of the template. 
See the `data_module_template` and `dataset_template` tutorials to understand the general idea of this scripts. Keep in mind that the dataset might require extra functions depending on the formatting of the original dataset and will therefore vary across datasets and applications.
See also  `data_module_rare_sound` and `dataset_rare_sound` for a concrete example. 

## TrainingRockpoolModule and Datamodule
We provide a TrainingRockpoolModule module, which handles the training, validation, and test steps. 
Even though the loss is calculated based on the membrane potential (Vmem) of the readout neurons, the model needs to be evaluated in spike mode in order to match the final evaluation in the Xylo HW. Therefore, by default the module performs a threshold sweep. This sweep consist of thresholding the Vmem and calculate the metrics for each of the thresholds specified in monitored_thresholds.
For the validation step, the best performing thresholds are saved along with the model checkpoint.

## Training a model
In order to train a model, the user must provide a config yaml file specifying the parameters for training.
We have included templates for this yaml file in the `docs/config` folder. 
Additionally we provide a tutorial `yaml_file_template` where we explain in more detail what is specified in this file.
We also providde examples for configurations used for XyloA2, XyloA3, as well as for binary and multiclass classification.

The information in the yaml file contains:
- Parameters of the dataset
- SNN model and init parameters
- Prediction method
- Metrics 

Once the user has updated their Dataset as well as their DataModule, they can run a training experiment:
- open a terminal 
- go to the parent folder of this repository
- run `python train/train_snn.py fit --config config/train.yaml`

Where `train.yaml` should include the user's specifications for the training.

Note that in the tutorial examples we use LIFExodus. [Sinabs-exodus](https://github.com/synsense/sinabs-exodus) is a plugin to the sinabs spiking neural network library. It can provide massive speedups in training and inference on GPU. If for some reason you are unable to use Sinabs-exodus, you can also use `LIFTorch` as neuron_model instead.

We recommend to save the results under  `./experiments/trained_checkpoints/`
In the example `train.yaml` file, this path is already set as an example
(See logger under the trainer section)

## Model validation and deployment using XyloSim, XyloSamna, and XyloMonitor:
After training a model, we recommend to move to the deployment stage.
In the tutorial_rare_sound folder we provide a trained model.
The trained model is under `docs/tutorial_rare_sound/experiments/trained_checkpoints/{experiment_id}/`
In this folder the user can find the `trained_model_dict.json` containing all the trained parameters (weights, time constants, etc) and the `config.yaml` which contains all the information used to train  this model. For example, in this file the user can find the initialization of the SynNet model.

### Model deployment in XyloSim and XyloSamna
The input to `XyloSim` and `XyloSamna` is a num_AFE_channel**x**time_steps. 
In XyloAudio2 and XyloAudio3 we have 16 filterbanks, or channels. 
For the rare-sound application, we used audios of 3 seconds. 
Using a `dt` of ~0.01 for AFESim results in a 16**x**300 array as input for both `XyloSim` and `XyloSamna`.

Using any of these modalities, means that only the SNN core of the board will be 'used'. While for `XyloSim`
this is a simulation of the SNN, `XyloSamna` actually maps the network and runs the SNN on the chip, hence, a xylo board must be connected to the PC.
In these modes, we are not using the AFE front-end, which takes an audio and filters it using 16 bandpass filters.

An example code on how to deploy the model in XyloSim and XyloSamna can be found under `./deployment/xyloSim.py` and `./deployment/xyloSamna.py` respectively.

Note that in the rare-sound branch we have ran the experiments and also plotted and save the metrics. See the documentation of `XyloSimExperiment` and `XyloSamnaExperiment` to better understand the use of `XyloExperiment`

### Model deployment in XyloMonitor
For this test, the user must connect a xylo board and a speaker to the PC.
`XyloMonitorExperiment` is very similar to the experiments using `XyloSim` and `XyloSamna`.
However, the input is different: in this mode, we are using the AFE front-end. 
Thus, the input of this test is a real audio. `XyloMonitorExperiment` finds the json file inside the data file saved during the training process (data.txt)
This json file contains a dictionary with the original audio paths used for training, validation and test. This is important since we want to make sure to use the correct audios for evaluation.
The user can refer to the `XyloMonitorExperiment` documentation and use `xyloMonitor_test.py` to run their own XyloMonitor experiments.

## Debugging tools 
'My results in XyloSim and XyloSamna are great but my model performance decays when using XyloMonitor, what do I do?'
This is a very common issue when users trained their model and try to deploy it to Xylo. We hope the steps above as well as the example scripts already help the user to train a good model.
However, it can happen that the accuracy drops when mapping to XyloMonitor. Remember that when we use XyloSim and XyloSamna, we are using the SNN core only. We feed pre-recorded samples from AFEsim, a simulator of the Analog-Front-End (AFE) of the xylo boards.
When we use XyloMonitor, the data is fed through the microphone, and the real AFE will process the audio.
This means that anything that affects the audio can affect our network performance. For example, the background noise, the sound quality of the speaker, the distance/direction between the speaker and the xylo board, among other possible factors.
In order to minimize this environment-condition mismatch, we provide a chirp test that should help the user see differences between the AFE in simulation and the real one in the chip. 
The user can simply run the `AFESamna_AFESim_chirp_test.py`. Note that a xylo board must be connected to run this experiment.
See also the `AFE_chirp_experiment` documentation to have a better understanding of how this experiment works.

We also provide a vmem analysis of the results from XyloMonitor experiments that should also help the user find a better threshold for their trained model.
See `vmem_analysis_xyloMonitor.py` for more details
